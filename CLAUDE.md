# CLAUDE.md

> # ⛔ FROZEN — DO NOT DEVELOP HERE
>
> This is the **upstream `vanvalenlab/cellsam3` import**, last touched **2026-07-07**. It is the
> ancestor of the live work, kept for provenance only. The same tree also sits inside the live
> repo as `cellsam3-training/vanvalen-archive/`.
>
> **The live repo is [`../cellsam3-training/`](../cellsam3-training/)** — go there, and read its
> [CLAUDE.md](../cellsam3-training/CLAUDE.md).
>
> **Everything below describes a machine and a layout that no longer exist.** Specifically:
> - Paths like `/home/vanvalen/libraries/…` and `/data1/cellsam/compiled/` are **not on this
>   cluster**. Compiled data is at `/resnick/groups/vanvalenlab/cellsam/compiled/`.
> - The **Docker/Lambda** workflow was replaced by **Apptainer + SLURM on B300**.
> - `run_accelerate_training*.py` launchers were **deleted 2026-07-12** — the live launcher is
>   the single `scripts/train.py`, and an arm is a `--patches` flag.
> - The root-level `dataset_*.py` loaders were **split into `data/`** on 2026-07-12.
>
> Do not take file paths, commands, or architecture claims from this file.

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

For training on Lambda Cloud with H100 GPUs, see the comprehensive Standard Operating Procedure:

**[docs/LAMBDA_TRAINING_SOP.md](docs/LAMBDA_TRAINING_SOP.md)**

This SOP covers:
1. Launching Lambda instances via API
2. Transferring codebase, SAM3 model cache, and training data
3. Building Docker and launching training
4. Monitoring and terminating instances

**Key Files**:
- `lambda/lambda_api.py` - Python API wrapper for Lambda Cloud REST API
- `.lambda.env` - Lambda API key (git-ignored)
- `.env` - Wandb and HF API keys (git-ignored)

**Quick Cost Reference**:
- 1x H100: ~$2.50/hour
- 4x H100: ~$10.00/hour
- 8x H100: ~$20.00/hour

**Always terminate instances when training completes!**
