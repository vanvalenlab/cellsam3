# CellSAM3 Training Guide

This document explains how to train CellSAM3 and track mask/bbox metrics.

## Quick Start

### 1. Basic Training Example

The `train.py` script provides a minimal example demonstrating:
- Loading compiled cell segmentation data
- Computing mask metrics (IoU, Dice)
- Computing bbox metrics (IoU, GIoU)
- Logging to Wandb

```python
python train.py
```

### 2. Current Implementation Status

✅ **Completed**:
- Dataset loading (`compiled_dataset.py`)
- Data augmentation (simple + advanced modes)
- Metric computation functions:
  - `compute_mask_iou()`: Mask IoU
  - `compute_dice_score()`: Dice coefficient
  - `compute_bbox_iou()`: Bbox IoU
  - `compute_bbox_giou()`: Generalized IoU
- Wandb logging integration
- Training loop structure

⚠️ **TODO** (for production use):
1. **SAM3 Model Forward Pass**: Integrate with SAM3's actual forward function
2. **Hungarian Matcher**: Use SAM3's matcher for pred-gt assignment
3. **Full Loss Computation**: Implement complete loss calculation
4. **Hydra Config Integration**: Move to SAM3's config system
5. **Distributed Training**: Add DDP support

## Metrics Tracked

### Mask Metrics
- **Mask IoU**: Intersection over Union for segmentation masks
- **Dice Score**: Sørensen–Dice coefficient (F1 score for masks)

### Bbox Metrics
- **Bbox IoU**: Standard box Intersection over Union
- **Bbox GIoU**: Generalized IoU (handles non-overlapping boxes)

### Loss Components
- **loss_bbox**: L1 loss for box coordinates
- **loss_giou**: GIoU loss for box overlap
- **loss_mask**: Focal loss for mask pixels
- **loss_dice**: Dice loss for mask regions

## Configuration

Edit `TrainingConfig` in `train.py`:

```python
@dataclass
class TrainingConfig:
    # Data
    data_dir: str = "/data1/cellsam/compiled"
    text_prompt: str = "wholecell"  # or "nucleus"

    # Training
    num_epochs: int = 10
    batch_size: int = 2
    learning_rate: float = 1e-4

    # Augmentation
    apply_augmentation: bool = True
    augmentation_type: str = "simple"  # or "advanced"

    # Loss weights (from SAM3's roboflow config)
    loss_bbox_weight: float = 5.0
    loss_giou_weight: float = 2.0
    loss_mask_weight: float = 200.0
    loss_dice_weight: float = 10.0

    # Wandb
    wandb_project: str = "cellsam3"
    wandb_name: Optional[str] = "cellsam3_wholecell_v1"
```

## Next Steps for Full Integration

### Step 1: Integrate SAM3 Forward Pass

SAM3 expects `BatchedDatapoint` format. Our dataset already returns `Datapoint` objects,
which can be collated into `BatchedDatapoint`:

```python
from sam3.train.data.collator import collate_fn_api

# In your dataloader
loader = DataLoader(
    dataset,
    collate_fn=lambda batch: collate_fn_api(
        batch,
        dict_key='wholecell',
        with_seg_masks=True,
    )
)

# Forward pass
outputs = model(batched_datapoint)
```

### Step 2: Use SAM3's Hungarian Matcher

```python
from sam3.train.matcher import BinaryHungarianMatcherV2

matcher = BinaryHungarianMatcherV2(
    cost_class=2.0,
    cost_bbox=5.0,
    cost_giou=2.0,
    alpha=0.25,
    gamma=2,
)

# Match predictions to ground truth
indices = matcher(outputs, targets)
```

### Step 3: Compute Full Losses

```python
from sam3.train.loss.loss_fns import Boxes, Masks, IABCEMdetr

# Bbox loss
box_loss = Boxes(
    weight_dict={'loss_bbox': 5.0, 'loss_giou': 2.0},
)
box_losses = box_loss.get_loss(outputs, targets, indices, num_boxes)

# Mask loss
mask_loss = Masks(
    focal_alpha=0.25,
    focal_gamma=2.0,
    weight_dict={'loss_mask': 200.0, 'loss_dice': 10.0},
)
mask_losses = mask_loss.get_loss(outputs, targets, indices, num_boxes)
```

### Step 4: Use SAM3's Full Trainer

For production, use SAM3's `Trainer` class with Hydra configs:

```python
from sam3.train.trainer import Trainer
from hydra import compose, initialize_config_module

# Initialize config
initialize_config_module("sam3.train", version_base="1.2")
cfg = compose(config_name="cellsam3_config")

# Create trainer
trainer = Trainer(**cfg.trainer)
trainer.run()
```

See `sam3/train/configs/roboflow_v100/roboflow_v100_full_ft_100_images.yaml` for config examples.

## Example Metrics Output

During training, you'll see:

```
Epoch 0 [0/5929] Loss: 2.3451
Epoch 0 [10/5929] Loss: 2.1234

Validation - Loss: 1.8765, Mask IoU: 0.7234, Bbox AP: 0.6543

✓ New best validation loss: 1.8765
✓ Saved checkpoint to checkpoints/checkpoint_latest.pt
✓ Saved best checkpoint to checkpoints/checkpoint_best.pt
```

Wandb will track:
- `train/loss_total`, `train/loss_bbox`, `train/loss_mask`, etc.
- `val/mask_iou`, `val/mask_dice`
- `val/bbox_iou`, `val/bbox_giou`

## Dataset Statistics

From `/data1/cellsam/compiled/`:

- **Training set**: 11,858 images (wholecell)
- **Validation set**: 1,482 images
- **Test set**: 1,482 images
- **Image size**: 1024×1024
- **Format**: Memory-mapped .npy files (zero RAM overhead)

## References

- SAM3 training code: `/home/vanvalen/libraries/sam3/sam3/train/`
- CellSAM2 (predecessor): `/home/vanvalen/libraries/cellsam2/`
- Roboflow config example: `sam3/train/configs/roboflow_v100/roboflow_v100_full_ft_100_images.yaml`
