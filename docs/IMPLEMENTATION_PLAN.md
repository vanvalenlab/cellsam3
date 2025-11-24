# CellSAM3 Implementation Plan

## Overview

Four-phase plan to get CellSAM3 training from zero to full production run on RunPod.

**Timeline Estimate**: 3-5 days total
- Phase 1: 4-6 hours
- Phase 2: 1-2 days
- Phase 3: 4-8 hours
- Phase 4: 2-4 hours

---

## Phase 1: Docker Setup & HuggingFace Authentication

**Goal**: Build working Docker image that can access SAM3 checkpoints on cloud infrastructure

### Tasks

#### 1.1 Set Up HuggingFace Token
```bash
# Get HuggingFace token
# Visit: https://huggingface.co/settings/tokens
# Create token with "Read" permissions
# Accept SAM3 model license at: https://huggingface.co/facebook/sam3

# Store in .env file (local)
echo "HF_TOKEN=hf_xxxxxxxxxxxxx" > /home/vanvalen/libraries/cellsam3/.env
echo "WANDB_API_KEY=xxxxxxxxxxxxx" >> /home/vanvalen/libraries/cellsam3/.env
```

#### 1.2 Build Docker Image Locally
```bash
cd /home/vanvalen/libraries/cellsam3
docker build -t cellsam3:latest .

# Expected time: 15-20 minutes
# Expected size: ~8-10 GB
```

#### 1.3 Test Docker Locally
```bash
# Launch container with all mounts
docker run --gpus all -d --name cellsam3-test \
  -v /home/vanvalen/libraries/cellsam3:/workspace \
  -v /data1/cellsam:/data1/cellsam:ro \
  -e HF_TOKEN=$(grep HF_TOKEN .env | cut -d '=' -f2) \
  -e WANDB_API_KEY=$(grep WANDB_API_KEY .env | cut -d '=' -f2) \
  cellsam3:latest

# Test HuggingFace auth
docker exec -it cellsam3-test huggingface-cli whoami

# Test SAM3 import
docker exec -it cellsam3-test python test_setup.py

# Test SAM3 checkpoint download
docker exec -it cellsam3-test python -c "
from sam3.model_builder import build_sam3_image_model
model = build_sam3_image_model(bpe_path='/workspace/sam3/assets/bpe_simple_vocab_16e6.txt.gz')
print('✓ SAM3 model loaded successfully')
"
```

**Checkpoint**: Docker container runs, authenticates with HF, loads SAM3 model

#### 1.4 Prepare for Cloud Deployment
```bash
# Option A: Push to Docker Hub
docker tag cellsam3:latest yourusername/cellsam3:latest
docker push yourusername/cellsam3:latest

# Option B: Save as tar (for direct upload to RunPod)
docker save cellsam3:latest | gzip > cellsam3-docker-image.tar.gz
# Upload to cloud storage (S3, GCS, etc.)
```

#### 1.5 Test Data Access Pattern
```bash
# Verify compiled data is accessible
docker exec -it cellsam3-test python -c "
import numpy as np
images = np.load('/data1/cellsam/compiled/wholecell_train_images.npy', mmap_mode='r')
masks = np.load('/data1/cellsam/compiled/wholecell_train_masks.npy', mmap_mode='r')
print(f'Images: {images.shape}, dtype: {images.dtype}')
print(f'Masks: {masks.shape}, dtype: {masks.dtype}')
print(f'Memory-mapped: {images.filename}')
"
```

**Deliverables**:
- [ ] Docker image builds successfully
- [ ] HuggingFace authentication works
- [ ] SAM3 model loads without errors
- [ ] Data mounts are accessible
- [ ] Image pushed to registry or saved as tar

---

## Phase 2: Dataloader Implementation & Validation

**Goal**: Create PyTorch Dataset that converts .npy → SAM3 Datapoint format with heavy augmentation

### Tasks

#### 2.1 Create Dataset Class

**File**: `cellsam3/data/cell_dataset.py`

```python
"""
Custom dataset for loading compiled cell segmentation data
and converting to SAM3 Datapoint format.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A

from sam3.train.data.sam3_image_dataset import (
    Datapoint, FindQueryLoaded, Image, Object, InferenceMetadata
)


class CompiledCellDataset(Dataset):
    """
    Load compiled .npy cell data and convert to SAM3 format.

    Args:
        data_dir: Path to compiled data (e.g., /data1/cellsam/compiled)
        split: 'train', 'val', or 'test'
        dataset_type: 'wholecell' or 'nucleus'
        augment: Apply heavy augmentation (train only)
        max_cells_per_image: Maximum cells to include per image
    """

    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        dataset_type: str = 'wholecell',
        augment: bool = True,
        max_cells_per_image: int = 50,
    ):
        # Implementation from ALBUMENTATIONS_EXAMPLE.md
        pass

    def __getitem__(self, idx) -> Datapoint:
        # Load → Augment → Build Datapoint
        pass

    def __len__(self):
        return len(self.images)
```

**Implementation checklist**:
- [ ] Memory-mapped loading with mmap_mode='r'
- [ ] Instance ID extraction from masks
- [ ] Text prompt determination ("nucleus" vs "wholecell")
- [ ] Bbox extraction in pascal_voc format
- [ ] Albumentations pipeline with bbox_params
- [ ] Datapoint construction with all fields
- [ ] Proper error handling for empty images

#### 2.2 Create Augmentation Config

**File**: `cellsam3/data/augmentations.py`

```python
import albumentations as A

def get_train_transforms():
    """Heavy augmentation for training"""
    return A.Compose([
        # Geometric
        A.RandomRotate90(p=0.5),
        A.Flip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.2,
            rotate_limit=45,
            border_mode=0,
            p=0.7
        ),

        # Elastic deformation
        A.ElasticTransform(
            alpha=120,
            sigma=6,
            alpha_affine=3.6,
            border_mode=0,
            p=0.3
        ),

        # Photometric
        A.RandomBrightnessContrast(
            brightness_limit=0.3,
            contrast_limit=0.3,
            p=0.6
        ),
        A.RandomGamma(gamma_limit=(70, 130), p=0.4),

        # Noise
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0)),
            A.GaussianBlur(blur_limit=(3, 7)),
        ], p=0.3),

    ], bbox_params=A.BboxParams(
        format='pascal_voc',
        label_fields=['class_labels'],
        min_visibility=0.3
    ))


def get_val_transforms():
    """Minimal augmentation for validation"""
    return None  # No augmentation
```

#### 2.3 Create Dataset Wrapper for SAM3 Trainer

**File**: `cellsam3/data/dataset_wrapper.py`

```python
from sam3.train.data.torch_dataset import TorchDataset
from sam3.train.data.collator import collate_fn_api
from .cell_dataset import CompiledCellDataset


class CellDatasetWrapper:
    """
    Wrapper that creates TorchDataset compatible with SAM3 Trainer
    """

    def __init__(
        self,
        data_dir: str,
        split: str,
        batch_size: int = 2,
        num_workers: int = 4,
        augment: bool = True,
    ):
        # Create base dataset
        dataset = CompiledCellDataset(
            data_dir=data_dir,
            split=split,
            augment=augment
        )

        # Wrap with TorchDataset
        self.torch_dataset = TorchDataset(
            dataset=dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=(split == 'train'),
            pin_memory=True,
            drop_last=True,
            collate_fn=lambda batch: collate_fn_api(
                batch,
                dict_key=split,
                with_seg_masks=True
            )
        )

    def get_loader(self, epoch):
        return self.torch_dataset.get_loader(epoch)
```

#### 2.4 Create Test Script

**File**: `cellsam3/test_dataloader.py`

```python
"""Test dataloader with visualization"""

import numpy as np
import matplotlib.pyplot as plt
from cellsam3.data.dataset_wrapper import CellDatasetWrapper


def test_dataloader():
    # Create dataset
    wrapper = CellDatasetWrapper(
        data_dir='/data1/cellsam/compiled',
        split='train',
        batch_size=2,
        augment=True
    )

    # Get loader
    loader = wrapper.get_loader(epoch=0)

    # Load one batch
    batch = next(iter(loader))

    print(f"Batch keys: {batch.keys()}")
    print(f"Images shape: {batch['img_batch'].shape}")
    print(f"Num find_inputs: {len(batch['find_inputs'])}")
    print(f"Num find_targets: {len(batch['find_targets'])}")
    print(f"Text prompts: {batch['find_text_batch'][:5]}")

    # Visualize first image
    img = batch['img_batch'][0].cpu().numpy()  # (3, H, W)

    # Get masks
    targets = batch['find_targets'][0]
    if hasattr(targets, 'segments') and targets.segments is not None:
        masks = targets.segments[0].cpu().numpy()
        print(f"Masks shape: {masks.shape}")

    # Save visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img[0], cmap='gray')
    axes[0].set_title('Channel 0')
    axes[1].imshow(img[1], cmap='gray')
    axes[1].set_title('Channel 1 (Nuclear)')
    axes[2].imshow(img[2], cmap='gray')
    axes[2].set_title('Channel 2 (Wholecell)')
    plt.savefig('/workspace/test_batch.png')
    print("✓ Saved visualization to test_batch.png")


if __name__ == '__main__':
    test_dataloader()
```

#### 2.5 Run Tests

```bash
# Inside Docker container
docker exec -it cellsam3-test bash

# Test dataset creation
python -c "
from cellsam3.data.cell_dataset import CompiledCellDataset
dataset = CompiledCellDataset(
    data_dir='/data1/cellsam/compiled',
    split='train',
    augment=True
)
print(f'Dataset length: {len(dataset)}')
sample = dataset[0]
print(f'Sample type: {type(sample)}')
print(f'Num queries: {len(sample.find_queries)}')
print(f'Num objects: {len(sample.images[0].objects)}')
"

# Test dataloader
python cellsam3/test_dataloader.py

# Check output
ls -lh /workspace/test_batch.png
```

**Deliverables**:
- [ ] CompiledCellDataset returns valid Datapoint objects
- [ ] Augmentation works without errors
- [ ] Bboxes are correctly transformed
- [ ] Text prompts are assigned correctly
- [ ] Collate function batches data properly
- [ ] Visualization shows augmented data
- [ ] No memory leaks (check with `htop`)

---

## Phase 3: Small-Scale Training Test

**Goal**: Run training on 100 images to validate full pipeline + Wandb integration

### Tasks

#### 3.1 Create Training Configuration

**File**: `cellsam3/configs/cell_seg_small.yaml`

```yaml
# @package _global_

paths:
  compiled_data_dir: /data1/cellsam/compiled
  experiment_log_dir: /workspace/logs/cell_seg_small
  bpe_path: /workspace/sam3/assets/bpe_simple_vocab_16e6.txt.gz

# Launcher (local execution)
launcher:
  num_nodes: 1
  gpus_per_node: 1
  experiment_log_dir: ${paths.experiment_log_dir}

# Submitit (disable cluster for now)
submitit:
  use_cluster: false
  port_range: [29500, 29510]

# Model
scratch:
  resolution: 1008
  train_norm_mean: [0.485, 0.456, 0.406]
  train_norm_std: [0.229, 0.224, 0.225]
  max_ann_per_img: 50
  scale_by_find_batch_size: true
  consistent_transform: true

  matcher:
    _target_: sam3.train.matcher.HungarianMatcher
    cost_class: 20.0
    cost_bbox: 5.0
    cost_giou: 2.0
    cost_mask: 10.0
    cost_dice: 10.0

# Data
data:
  train:
    _target_: cellsam3.data.dataset_wrapper.CellDatasetWrapper
    data_dir: ${paths.compiled_data_dir}
    split: train
    batch_size: 2
    num_workers: 4
    augment: true

  val:
    _target_: cellsam3.data.dataset_wrapper.CellDatasetWrapper
    data_dir: ${paths.compiled_data_dir}
    split: val
    batch_size: 2
    num_workers: 4
    augment: false

# Model configuration
model:
  _target_: sam3.model_builder.build_sam3_image_model
  bpe_path: ${paths.bpe_path}

# Loss (use SAM3's full loss)
loss:
  train:
    _target_: sam3.train.loss.sam3_loss.Sam3LossWrapper
    matcher: ${scratch.matcher}
    o2m_weight: 2.0
    o2m_matcher:
      _target_: sam3.train.matcher.BinaryOneToManyMatcher
      alpha: 0.3
      threshold: 0.4
      topk: 4
    use_o2m_matcher_on_o2m_aux: false
    loss_fns_find:
      - _target_: sam3.train.loss.loss_fns.Boxes
        weight_dict:
          loss_bbox: 5.0
          loss_giou: 2.0
      - _target_: sam3.train.loss.loss_fns.IABCEMdetr
        weak_loss: false
        weight_dict:
          loss_ce: 20.0
          presence_loss: 20.0
        pos_weight: 10.0
        alpha: 0.25
        gamma: 2
        use_presence: true
        pos_focal: false
        pad_n_queries: 200
        pad_scale_pos: 1.0
      - _target_: sam3.train.loss.loss_fns.Masks
        focal_alpha: 0.25
        focal_gamma: 2.0
        weight_dict:
          loss_mask: 200.0
          loss_dice: 10.0
        compute_aux: false
    scale_by_find_batch_size: ${scratch.scale_by_find_batch_size}

# Optimizer
optim:
  optimizer:
    _target_: torch.optim.AdamW
    lr: 1.0e-4
    weight_decay: 0.05
  amp:
    enabled: true
    amp_dtype: bfloat16

# Trainer
trainer:
  _target_: sam3.train.trainer.Trainer
  max_epochs: 10
  mode: train
  accelerator: cuda
  seed_value: 42
  val_epoch_freq: 2
  gradient_accumulation_steps: 1

  data: ${data}
  model: ${model}
  logging: ${logging}
  checkpoint: ${checkpoint}
  optim: ${optim}
  loss: ${loss}

# Logging
logging:
  log_dir: ${paths.experiment_log_dir}
  log_freq: 10
  log_scalar_frequency: 10
  log_visual_frequency: 50
  tensorboard_writer:
    _target_: torch.utils.tensorboard.SummaryWriter
    log_dir: ${paths.experiment_log_dir}/tensorboard
  wandb_writer:
    _target_: cellsam3.utils.wandb_logger.WandbLogger
    project: cellsam3-development
    name: small_test_run
    config: ${.}

# Checkpointing
checkpoint:
  save_dir: ${paths.experiment_log_dir}/checkpoints
  save_freq: 5
  save_list: []
  skip_saving_parameters: []
  resume_from: null
```

#### 3.2 Create Wandb Logger Wrapper

**File**: `cellsam3/utils/wandb_logger.py`

```python
import wandb
from omegaconf import OmegaConf


class WandbLogger:
    def __init__(self, project, name, config):
        # Convert OmegaConf to dict
        config_dict = OmegaConf.to_container(config, resolve=True)

        wandb.init(
            project=project,
            name=name,
            config=config_dict
        )

    def log(self, metrics, step):
        wandb.log(metrics, step=step)
```

#### 3.3 Limit Dataset to 100 Images

**Modify**: `cellsam3/data/cell_dataset.py`

```python
def __init__(self, ..., limit_samples=None):
    # Load data
    self.images = np.load(...)
    self.masks = np.load(...)

    # Limit for testing
    if limit_samples is not None:
        self.images = self.images[:limit_samples]
        self.masks = self.masks[:limit_samples]
```

**Update config**:
```yaml
data:
  train:
    limit_samples: 100  # Only 100 images for testing
```

#### 3.4 Run Small Training Job

```bash
# Inside Docker
docker exec -it cellsam3-test bash

# Set environment
export HF_TOKEN=hf_xxxxx
export WANDB_API_KEY=xxxxx

# Run training
cd /workspace
python sam3/train/train.py -c /workspace/cellsam3/configs/cell_seg_small.yaml --use-cluster 0 --num-gpus 1

# Expected output:
# - Wandb run initialized
# - Training starts
# - Losses logged every 10 steps
# - Validation every 2 epochs
# - Checkpoints saved
```

#### 3.5 Monitor Training

```bash
# Check Wandb dashboard
# https://wandb.ai/your-username/cellsam3-development

# Watch logs
tail -f /workspace/logs/cell_seg_small/logs/*.log

# Check GPU usage
nvidia-smi -l 1

# Check checkpoints
ls -lh /workspace/logs/cell_seg_small/checkpoints/
```

**Key metrics to watch**:
- `loss_mask` - Should decrease
- `loss_dice` - Should decrease
- `loss_bbox` - Should decrease
- `loss_ce` - Classification loss
- GPU memory usage - Should be < 24GB for single GPU

**Deliverables**:
- [ ] Training runs without errors
- [ ] Losses decrease over time
- [ ] Wandb logs metrics correctly
- [ ] Checkpoints are saved
- [ ] Validation runs successfully
- [ ] GPU utilization is reasonable (>70%)
- [ ] No OOM errors

---

## Phase 4: RunPod Full Training Setup

**Goal**: Deploy to RunPod for full-scale training on entire dataset

### Tasks

#### 4.1 Prepare RunPod Pod

```bash
# On RunPod:
# 1. Create pod with:
#    - GPU: A100 80GB or H100 (recommended)
#    - Disk: 200GB+ SSD
#    - Template: PyTorch 2.7+ with CUDA 12.6

# 2. Upload data
# Option A: Mount cloud storage (S3, GCS)
# Option B: Upload compiled .npy files directly

# 3. Clone repository
git clone <your-repo-url> /workspace/cellsam3

# 4. Pull Docker image
docker pull yourusername/cellsam3:latest
# OR load from tar
docker load < cellsam3-docker-image.tar.gz
```

#### 4.2 Set Up RunPod Environment

```bash
# Set secrets
echo "HF_TOKEN=hf_xxxxx" > /workspace/cellsam3/.env
echo "WANDB_API_KEY=xxxxx" >> /workspace/cellsam3/.env

# Mount data (if using cloud storage)
# Example for S3:
s3fs cellsam-data /data1/cellsam -o use_cache=/tmp -o allow_other

# Or upload directly
rclone copy /local/data1/cellsam /workspace/data1/cellsam
```

#### 4.3 Create Full Training Config

**File**: `cellsam3/configs/cell_seg_full.yaml`

```yaml
# Copy from cell_seg_small.yaml with changes:

paths:
  experiment_log_dir: /workspace/logs/cell_seg_full

data:
  train:
    limit_samples: null  # Use full dataset
    batch_size: 4  # Increase for A100/H100
    num_workers: 8

  val:
    batch_size: 4
    num_workers: 8

trainer:
  max_epochs: 40  # Full training
  gradient_accumulation_steps: 2  # Effective batch size = 8

logging:
  wandb_writer:
    name: full_training_run_v1

checkpoint:
  save_freq: 2  # Save every 2 epochs
  save_best_meters: ['val_loss']  # Save best validation
```

#### 4.4 Launch Full Training

```bash
# Inside RunPod Docker container
docker run --gpus all -d --name cellsam3-train \
  -v /workspace/cellsam3:/workspace \
  -v /workspace/data1/cellsam:/data1/cellsam:ro \
  -e HF_TOKEN=$HF_TOKEN \
  -e WANDB_API_KEY=$WANDB_API_KEY \
  cellsam3:latest

# Start training
docker exec -it cellsam3-train bash -c "
cd /workspace && \
python sam3/train/train.py \
  -c /workspace/cellsam3/configs/cell_seg_full.yaml \
  --use-cluster 0 \
  --num-gpus 1
"
```

#### 4.5 Monitor & Logging

**Create monitoring script**: `cellsam3/scripts/monitor_training.sh`

```bash
#!/bin/bash

# Monitor GPU
watch -n 5 nvidia-smi

# Monitor logs
tail -f /workspace/logs/cell_seg_full/logs/*.log

# Check Wandb
echo "Wandb: https://wandb.ai/your-username/cellsam3-development"

# Check disk usage
df -h /workspace

# Check checkpoints
ls -lth /workspace/logs/cell_seg_full/checkpoints/
```

#### 4.6 Set Up Auto-Restart (Optional)

**File**: `cellsam3/scripts/train_with_restart.sh`

```bash
#!/bin/bash
# Auto-restart training if it crashes

MAX_RETRIES=3
RETRY_COUNT=0

while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
    echo "Starting training (attempt $((RETRY_COUNT+1))/$MAX_RETRIES)..."

    python sam3/train/train.py \
      -c /workspace/cellsam3/configs/cell_seg_full.yaml \
      --use-cluster 0 \
      --num-gpus 1

    EXIT_CODE=$?

    if [ $EXIT_CODE -eq 0 ]; then
        echo "Training completed successfully!"
        exit 0
    else
        echo "Training failed with exit code $EXIT_CODE"
        RETRY_COUNT=$((RETRY_COUNT+1))
        sleep 60
    fi
done

echo "Training failed after $MAX_RETRIES attempts"
exit 1
```

**Deliverables**:
- [ ] RunPod pod provisioned
- [ ] Data accessible in pod
- [ ] Docker container running
- [ ] Full training started
- [ ] Wandb logging full run
- [ ] Checkpoints saving to persistent storage
- [ ] Monitoring scripts working

---

## Success Criteria

### Phase 1 Complete:
- ✅ Docker builds and runs locally
- ✅ HuggingFace auth works
- ✅ SAM3 model loads
- ✅ Image ready for cloud deployment

### Phase 2 Complete:
- ✅ Dataset returns valid Datapoint objects
- ✅ Augmentation works correctly
- ✅ Batching works without errors
- ✅ Visualizations look correct

### Phase 3 Complete:
- ✅ Training runs for 10 epochs on 100 images
- ✅ Losses decrease
- ✅ Wandb tracks all metrics
- ✅ Checkpoints save/load correctly
- ✅ No memory leaks or crashes

### Phase 4 Complete:
- ✅ Full training runs on RunPod
- ✅ All ~20,000 images being used
- ✅ Training completes 40 epochs
- ✅ Best model checkpoint saved
- ✅ Wandb has complete training history

---

## Troubleshooting

### Common Issues

**OOM (Out of Memory)**:
```yaml
# Reduce batch size
batch_size: 1
gradient_accumulation_steps: 4  # Keep effective batch size

# Enable gradient checkpointing
model:
  use_act_checkpoint_seg_head: true
```

**Slow data loading**:
```yaml
# Increase workers
num_workers: 8

# Use faster augmentation
augment: false  # For val
```

**Wandb not logging**:
```bash
# Check API key
echo $WANDB_API_KEY

# Test connection
docker exec -it cellsam3-test python -c "import wandb; wandb.login()"
```

**HuggingFace auth fails**:
```bash
# Re-authenticate
docker exec -it cellsam3-test huggingface-cli login

# Check token
echo $HF_TOKEN
```

---

## Next Steps After Training

1. **Evaluate on test set**
2. **Compare to CellSAM2 baseline**
3. **Run inference on new images**
4. **Fine-tune hyperparameters** if needed
5. **Export final model** for deployment

---

## File Structure After Implementation

```
cellsam3/
├── CLAUDE.md                       # Project guide
├── IMPLEMENTATION_PLAN.md          # This file
├── SAM3_TRAINING_ANALYSIS.md       # SAM3 architecture analysis
├── SAM3_DATA_STRUCTURES.md         # Data format reference
├── ALBUMENTATIONS_EXAMPLE.md       # Augmentation guide
├── Dockerfile                      # Docker setup
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment template
├── .env                           # Secrets (git-ignored)
├── .dockerignore                  # Docker build exclusions
├── .gitignore                     # Git exclusions
├── configs/
│   ├── cell_seg_small.yaml        # 100-image test config
│   └── cell_seg_full.yaml         # Full training config
├── cellsam3/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── cell_dataset.py        # Core dataset
│   │   ├── dataset_wrapper.py     # TorchDataset wrapper
│   │   └── augmentations.py       # Albumentations configs
│   └── utils/
│       ├── __init__.py
│       └── wandb_logger.py        # Wandb integration
├── scripts/
│   ├── monitor_training.sh        # Monitoring script
│   └── train_with_restart.sh      # Auto-restart wrapper
├── test_setup.py                  # Environment test
└── test_dataloader.py             # Dataloader test
```
