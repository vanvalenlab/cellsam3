# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## General Instructions

- **Always report times in PST (Pacific Standard Time)**, not UTC

## Project Overview

CellSAM3 is a fine-tuning library for Meta's Segment Anything Model 3 (SAM3) specialized for cell segmentation in images and videos. This is a library for building training pipelines, not a complete application.

**Note**: SAM3 differs significantly from SAM2, so architecture-specific details will be discovered and documented during development.

## Related Projects

- **CellSAM2** (`/home/vanvalen/libraries/cellsam2`): Predecessor project for SAM2. Reference for established patterns in dataset handling, training infrastructure, Docker setup, and Wandb integration.
- **cellsam-data-utils** (`/home/vanvalen/libraries/cellsam-data-utils`): Data preprocessing pipeline that provides standardized datasets at `/data1/cellsam/compiled/`.

## Docker Environment

This library runs within a Docker container for reproducible execution.

### Building the Container

```bash
cd /home/vanvalen/libraries/cellsam3
docker build -t cellsam3 .
```

### Launching the Container

```bash
# Basic launch with GPU support and data mounts
docker run --gpus all -d --name cellsam3 \
  -v /home/vanvalen/libraries/cellsam3:/workspace \
  -v /data1/cellsam:/data1/cellsam:ro \
  cellsam3

# With Wandb API key
docker run --gpus all -d --name cellsam3 \
  -v /home/vanvalen/libraries/cellsam3:/workspace \
  -v /data1/cellsam:/data1/cellsam:ro \
  -e WANDB_API_KEY=$WANDB_API_KEY \
  cellsam3

# With Hugging Face token (required for SAM3 checkpoints)
docker run --gpus all -d --name cellsam3 \
  -v /home/vanvalen/libraries/cellsam3:/workspace \
  -v /data1/cellsam:/data1/cellsam:ro \
  -e HF_TOKEN=$HF_TOKEN \
  cellsam3
```

### Execute Commands Inside Container

```bash
# Test setup
docker exec -it cellsam3 python test_setup.py

# Interactive shell
docker exec -it cellsam3 bash

# Authenticate with Hugging Face (required for SAM3 checkpoints)
docker exec -it cellsam3 huggingface-cli login

# Run training
docker exec -it cellsam3 python train.py --config configs/cell_seg.yaml
```

### Container Management

```bash
# Stop container
docker stop cellsam3

# Start existing container
docker start cellsam3

# Remove container
docker rm cellsam3

# View logs
docker logs cellsam3
```

### Wandb Integration

Follow CellSAM2's pattern with `.env` file (git-ignored):

```bash
# Load API key and run training
export $(cat .env | xargs)
docker exec -it -e WANDB_API_KEY=$WANDB_API_KEY cellsam3 python train.py
```

## Data Format

Use the compiled dataset format from cellsam-data-utils:

**Location**: `/data1/cellsam/compiled/`

**Files**:
```
wholecell_train_images.npy          # (N, 3, 1024, 1024) float32 [0.0, 1.0]
wholecell_train_masks.npy           # (N, 1024, 1024) int64
wholecell_train_dataset_labels.npy  # (N,) str
wholecell_val_*.npy
wholecell_test_*.npy
```

**Format specifications**:
- **Images**: Shape `(N, 3, 1024, 1024)`, dtype `float32`, normalized `[0.0, 1.0]`
  - Channel 0: Reserved (often empty)
  - Channel 1: Nuclear fluorescence (if available)
  - Channel 2: Whole-cell channel (phase, brightfield, or fluorescence)
- **Masks**: Shape `(N, 1024, 1024)`, dtype `int64`, instance segmentation (0=background, 1,2,3...=cell IDs)
- **Dataset labels**: Source dataset name for each sample

**Loading**: Use memory-mapped loading (`mmap_mode='r'`) for zero-RAM access.

## Core Components to Implement

Based on CellSAM2's proven architecture:

### Dataset Module
- PyTorch Dataset for memory-mapped .npy loading
- Prompt generation: centroid points, bounding boxes, noised masks
- Data augmentation using albumentations
- Returns: image, masks, prompts, dataset_label

### Loss Functions
- Dice loss (measures mask overlap)
- Focal loss (handles class imbalance)
- Combined loss (weighted sum)

### Trainer Module
- SAM3-specific forward pass implementation
- Gradient-preserving logic (if needed)
- Training loop with validation
- Checkpointing

### Configuration
- Use dataclasses or YAML for configuration
- Training hyperparameters, model settings, data paths

## Training Strategy

**Freezing** (typical approach):
- Freeze image encoder (preserves pre-trained features, reduces memory)
- Train prompt encoder and mask decoder

**Loss weighting** (from CellSAM2 experience):
- Dice weight: 1.0
- Focal weight: 20.0

**Prompt types** (randomized during training):
- Centroid points
- Bounding boxes
- Noised/eroded masks

## Common Commands

Once implemented:

```bash
# Test setup
docker exec -it cellsam3 python test_setup.py

# Run training
export $(cat .env | xargs)
docker exec -it -e WANDB_API_KEY=$WANDB_API_KEY cellsam3 python train.py

# Test dataset loading
docker exec -it cellsam3 python test_dataset.py

# Run inference
docker exec -it cellsam3 python inference.py --checkpoint checkpoints/best_model.pth
```

## Development Approach

Since SAM3 architecture is new:
1. Start with basic SAM3 model loading and inference testing
2. Verify gradient flow through backpropagation
3. Document SAM3-specific dimensions and interfaces
4. Adapt dataset/trainer from CellSAM2 as needed
5. Test on small dataset before full training

## Reference Files from CellSAM2

Copy and adapt these implementations:
- `compiled_dataset.py` - Memory-mapped dataset loading
- `losses.py` - Dice and Focal loss
- `sam2_trainer.py` - Trainer structure (will need SAM3-specific changes)
- `config.py` - Configuration dataclasses
- `Dockerfile` - Docker environment

## Important Notes

- **Instance masks required**: Labels must be 0=background, 1,2,3...=cell IDs (not binary)
- **Image resolution**: Verify SAM3's expected input size (may differ from SAM2's 1024x1024)
- **Gradient flow**: Test early that backpropagation works correctly with SAM3
- **GPU memory**: Monitor usage and adjust batch size as needed

## Lambda Cloud Deployment

### Overview

Lambda Cloud is used for training on high-end GPUs (H100). This section documents the standard protocol for launching training jobs.

**Key Files**:
- `lambda/lambda_api.py` - Python API wrapper for Lambda Cloud REST API
- `.lambda.env` - Lambda API key (git-ignored): `LAMBDA_API_KEY=...`
- `.env` - Wandb API key (git-ignored): `WANDB_API_KEY=...`

**API Key Location**: `LAMBDA_API_KEY` stored in `.lambda.env`

### Prerequisites Before Launching

1. **Sync code to Lambda instance** - Critical! Always sync latest code including all Python files
2. **Sync HuggingFace cache** - SAM3 is a gated model; copy cached model files instead of relying on HF_TOKEN
3. **Transfer training data** - Either attach filesystem (us-south-2 only) or rsync data
4. **Read API keys from .env files** - Don't hardcode keys

### Standard Launch Protocol

#### Step 1: Launch Instance

```bash
# Check available instance types
LAMBDA_API_KEY=$(grep LAMBDA_API_KEY .lambda.env | cut -d= -f2) python -c "
import sys; sys.path.insert(0, 'lambda')
from lambda_api import LambdaCloudAPI
api = LambdaCloudAPI()
print(api.get_available_instances())
"

# Launch instance (example: 4x H100 in us-south-3)
# Use lambda/lambda_api.py launch_instances() method
```

#### Step 2: Sync Code and Data

```bash
# Get instance IP (replace with actual IP)
INSTANCE_IP=192.222.55.199

# Sync code (exclude large files)
rsync -avz --progress \
    -e "ssh -o StrictHostKeyChecking=no" \
    --exclude='sam3' \
    --exclude='*.npy' \
    --exclude='.git' \
    --exclude='__pycache__' \
    /home/vanvalen/libraries/cellsam3/ \
    ubuntu@$INSTANCE_IP:/home/ubuntu/cellsam3/

# Sync HuggingFace cache (SAM3 model ~3.3GB)
rsync -avz --progress \
    -e "ssh -o StrictHostKeyChecking=no" \
    ~/.cache/huggingface/hub/models--facebook--sam3/ \
    ubuntu@$INSTANCE_IP:/home/ubuntu/.cache/huggingface/hub/models--facebook--sam3/

# Sync training data (~275GB for v5 dataset)
rsync -avz --progress \
    -e "ssh -o StrictHostKeyChecking=no" \
    /data1/cellsam/compiled_v5/ \
    ubuntu@$INSTANCE_IP:/home/ubuntu/CellSAM3/compiled_v5/
```

#### Step 3: Build Docker Image

```bash
ssh ubuntu@$INSTANCE_IP "cd /home/ubuntu/cellsam3 && sudo docker build -t cellsam3 ."
```

#### Step 4: Launch Training

**Single GPU Training**:
```bash
# Read API keys
WANDB_KEY=$(grep WANDB_API_KEY .env | cut -d= -f2)

ssh ubuntu@$INSTANCE_IP "sudo docker run --gpus all -d \
    --name cellsam3-training \
    --shm-size=64g \
    -v /home/ubuntu/cellsam3:/workspace \
    -v /home/ubuntu/CellSAM3/compiled_v5:/data1/cellsam/compiled_v5:ro \
    -v /home/ubuntu/.cache/huggingface:/root/.cache/huggingface:ro \
    -e WANDB_API_KEY=$WANDB_KEY \
    cellsam3 \
    python run_training.py --config configs/cellsam3_v5_frozen_cosine.yaml"
```

**Multi-GPU Training (4x H100)**:
```bash
WANDB_KEY=$(grep WANDB_API_KEY .env | cut -d= -f2)

ssh ubuntu@$INSTANCE_IP "sudo docker run --gpus all -d \
    --name cellsam3-4gpu-training \
    --shm-size=64g \
    -v /home/ubuntu/cellsam3:/workspace \
    -v /home/ubuntu/CellSAM3/compiled_v5:/data1/cellsam/compiled_v5:ro \
    -v /home/ubuntu/.cache/huggingface:/root/.cache/huggingface:ro \
    -e WANDB_API_KEY=$WANDB_KEY \
    cellsam3 \
    torchrun --nproc_per_node=4 run_training.py --config configs/cellsam3_v5_frozen_cosine_multigpu.yaml"
```

#### Step 5: Monitor Training

```bash
# Check GPU utilization
ssh ubuntu@$INSTANCE_IP "nvidia-smi"

# View training logs
ssh ubuntu@$INSTANCE_IP "sudo docker logs -f cellsam3-training"

# Check container status
ssh ubuntu@$INSTANCE_IP "sudo docker ps"
```

### Multi-GPU Config Differences

When creating a multi-GPU config, adjust:
```yaml
# Batch size per GPU (not total)
train_batch_size: 2
val_batch_size: 2

# No gradient accumulation (GPUs handle parallelism)
gradient_accumulation_steps: 1

# Number of GPUs
launcher:
  gpus_per_node: 4
```

**Effective batch size**: `batch_size × num_gpus` (e.g., 2 × 4 = 8)

### Common Issues and Solutions

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: wandb_logger` | Sync latest code: `rsync -avz cellsam3/ ubuntu@IP:/home/ubuntu/cellsam3/` |
| HuggingFace `GatedRepoError` | Sync HF cache instead of using token: mount `-v ~/.cache/huggingface:/root/.cache/huggingface:ro` |
| Wandb `401 Unauthorized` | Read correct key from `.env`: `$(grep WANDB_API_KEY .env | cut -d= -f2)` |
| Instance stuck in "booting" | Terminate and try different region (us-south-3 if us-south-2 fails) |
| Filesystem not available | `CellSAM3` filesystem only exists in us-south-2; use rsync for other regions |

### Lambda Cloud Regions

- **us-south-2**: Has `CellSAM3` persistent filesystem (preferred when available)
- **us-south-3**: Alternative region, requires data transfer via rsync
- **us-west-3**: Another alternative

### Filesystem vs Rsync

**Persistent Filesystem** (us-south-2 only):
- Attach via Lambda API `file_system_names` parameter
- Data persists between instances
- No transfer time for subsequent launches

**Rsync Transfer** (any region):
- Transfer ~275GB takes ~30 minutes at ~150MB/s
- Required for regions without filesystem
- Data lost when instance terminates

### Terminating Instances

```bash
LAMBDA_API_KEY=$(grep LAMBDA_API_KEY .lambda.env | cut -d= -f2) python -c "
import sys; sys.path.insert(0, 'lambda')
from lambda_api import LambdaCloudAPI
api = LambdaCloudAPI()
result = api.terminate_instances(['INSTANCE_ID_HERE'])
print(result)
"
```

### Cost Awareness

- 1x H100: ~$2.50/hour
- 4x H100: ~$10/hour
- Always terminate instances when training completes
- Use `api.list_instances()` to check for running instances
