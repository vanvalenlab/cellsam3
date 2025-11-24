# CellSAM3 Training with SAM3 Infrastructure

Complete guide for training CellSAM3 using SAM3's native trainer and Wandb logging.

## Overview

This setup uses SAM3's battle-tested training infrastructure:
- ✅ **SAM3's Trainer**: Full distributed training support, AMP, gradient clipping
- ✅ **Hydra Configs**: Clean configuration management
- ✅ **Wandb + TensorBoard**: Dual logging for experiment tracking
- ✅ **Automated Metrics**: Bbox IoU, GIoU, Mask focal loss, Dice loss

## Quick Start

### 1. Launch Training (Inside Docker Container)

```bash
# Enter the Docker container
docker exec -it cellsam3-test bash

# Navigate to workspace
cd /workspace

# Launch training
python launch_training.py --config cellsam3_wholecell
```

### 2. Monitor Training

**Wandb Dashboard**:
- Project: `cellsam3`
- Run name: `wholecell_v1`
- Metrics tracked:
  - `Losses/train_all_loss`, `Losses/train_all_loss_bbox`, `Losses/train_all_loss_giou`
  - `Losses/train_all_loss_mask`, `Losses/train_all_loss_dice`
  - `Losses/val_all_loss` (validation metrics)

**TensorBoard** (optional):
```bash
tensorboard --logdir experiments/wholecell_v1/tensorboard
```

## File Structure

```
cellsam3/
├── configs/
│   └── cellsam3_wholecell.yaml      # Hydra config
├── launch_training.py                # Training launcher
├── cellsam3_trainer.py               # Extended trainer with Wandb
├── cellsam3_dataset.py               # Dataset wrapper for SAM3
├── wandb_logger.py                   # Wandb logger implementation
├── compiled_dataset.py               # Core dataset loader
├── augmentation.py                   # Data augmentation
└── experiments/                      # Training outputs
    └── wholecell_v1/
        ├── checkpoints/
        ├── logs/
        └── tensorboard/
```

## Configuration

Edit `configs/cellsam3_wholecell.yaml` to customize training:

### Key Settings

```yaml
# Dataset
cellsam_config:
  text_prompt: wholecell  # or "nucleus"
  max_objects_per_image: 50
  train_augmentation: true
  train_augmentation_type: simple  # or "advanced"

# Training
trainer:
  max_epochs: 10
  val_epoch_freq: 1  # Validate every N epochs
  gradient_accumulation_steps: 1

# Batch sizes
scratch:
  train_batch_size: 2
  val_batch_size: 1
  num_train_workers: 4

# Learning rates (already scaled by 0.1)
scratch:
  lr_transformer: 8.0e-5
  lr_vision_backbone: 2.5e-5
  lr_language_backbone: 5.0e-6

# Loss weights
cellsam_config.loss.loss_fns_find:
  - weight_dict:
      loss_bbox: 5.0
      loss_giou: 2.0
  - weight_dict:
      loss_ce: 20.0
      presence_loss: 20.0
  - weight_dict:
      loss_mask: 200.0
      loss_dice: 10.0

# Wandb
logging:
  wandb_writer:
    project: cellsam3
    name: wholecell_v1
    tags: [wholecell, sam3, cell-segmentation]
```

## Metrics Tracked

SAM3's trainer automatically tracks and logs:

### Training Metrics
- **Loss Components**:
  - `loss_bbox`: L1 distance between predicted and GT boxes
  - `loss_giou`: Generalized IoU loss for boxes
  - `loss_ce`: Binary cross-entropy for object presence
  - `loss_mask`: Focal loss for mask pixels
  - `loss_dice`: Dice coefficient loss for masks

### Validation Metrics
- Same loss components computed on validation set
- Logged with `val/` prefix

### System Metrics
- `Batch Time`: Time per batch
- `Data Time`: Data loading time
- `Mem (GB)`: GPU memory usage

## Advanced Features

### 1. Multiple Prompts

To train on nucleus instead of wholecell:

```yaml
cellsam_config:
  text_prompt: nucleus
```

### 2. Advanced Augmentation

Enable albumentations-based augmentation:

```yaml
cellsam_config:
  train_augmentation: true
  train_augmentation_type: advanced
```

This includes:
- Elastic deformation
- Grid distortion
- Random brightness/contrast
- Gaussian blur
- CLAHE

### 3. Adjust Batch Size / Gradient Accumulation

For larger effective batch sizes:

```yaml
scratch:
  train_batch_size: 1  # Per-GPU batch size
  gradient_accumulation_steps: 4  # Effective batch = 1 * 4 = 4
```

### 4. Change Validation Frequency

```yaml
trainer:
  val_epoch_freq: 2  # Validate every 2 epochs
  skip_first_val: true  # Skip validation before training starts
```

### 5. Checkpoint Management

```yaml
checkpoint:
  save_freq: 1  # Save checkpoint every N epochs
  save_best_meters: null  # Or specify metrics to track best
```

## Wandb Integration Details

The `wandb_logger.py` provides:

**ExtendedLogger**: Drop-in replacement for SAM3's Logger
- Logs to both TensorBoard and Wandb simultaneously
- Automatically converts tensors to scalars
- Only logs on rank 0 (distributed training compatible)

**Configuration**:
```yaml
logging:
  wandb_writer:
    _target_: wandb_logger.make_wandb_logger
    project: cellsam3
    name: ${experiment_name}
    entity: null  # Your wandb team
    tags: [...]
    notes: "Experiment description"
```

## Troubleshooting

### Issue: Import errors

**Solution**: Make sure you're inside the Docker container with SAM3 installed:
```bash
docker exec -it cellsam3-test bash
cd /workspace
python launch_training.py --config cellsam3_wholecell
```

### Issue: CUDA out of memory

**Solution**: Reduce batch size or enable gradient accumulation:
```yaml
scratch:
  train_batch_size: 1
  gradient_accumulation_steps: 2
```

### Issue: Wandb not logging

**Solution**: Check that your `WANDB_API_KEY` is set:
```bash
echo $WANDB_API_KEY
# If empty, set it:
export WANDB_API_KEY=your_api_key_here
```

Or login:
```bash
wandb login
```

### Issue: Data loading slow

**Solution**: Increase num_workers:
```yaml
scratch:
  num_train_workers: 8  # Increase from 4
  num_val_workers: 4    # Increase from 2
```

## Dataset Information

**Location**: `/data1/cellsam/compiled/`

**Splits**:
- Train: 11,858 images
- Val: 1,482 images
- Test: 1,482 images

**Format**:
- Images: `(N, 3, 1024, 1024)` float32 [0, 1]
- Masks: `(N, 1024, 1024)` int64 (instance segmentation)
- Memory-mapped for zero RAM overhead

## Expected Training Time

On a single A100 GPU:
- **Epoch time**: ~30-40 minutes (11,858 samples, batch_size=2)
- **10 epochs**: ~5-7 hours
- **Validation**: ~5 minutes per epoch (1,482 samples)

## Next Steps

1. **Monitor initial training**: Check Wandb dashboard after first epoch
2. **Adjust hyperparameters**: Based on loss curves and validation metrics
3. **Experiment with augmentation**: Try both simple and advanced modes
4. **Scale up**: Increase batch size or use multiple GPUs

## Example Wandb Metrics

After training starts, you'll see in Wandb:

```
Step 0:
  Losses/train_all_loss_bbox: 0.423
  Losses/train_all_loss_giou: 0.156
  Losses/train_all_loss_mask: 2.341
  Losses/train_all_loss_dice: 0.678
  Losses/train_all_loss_ce: 0.234
  Step_Stats/train/Batch Time: 0.45s
  Step_Stats/train/Mem (GB): 12.3

Epoch 0 (val):
  Losses/val_all_loss: 1.234
  Losses/val_all_loss_bbox: 0.234
  ...
```

## References

- SAM3 Paper: [Meta SAM3](https://github.com/facebookresearch/sam3)
- Hydra Docs: https://hydra.cc/
- Wandb Docs: https://docs.wandb.ai/
