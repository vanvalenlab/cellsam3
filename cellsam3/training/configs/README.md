# CellSAM3 Configuration Reference

This document describes the configuration options for CellSAM3 training.

## Quick Start

Start from the baseline anchor and change **one key**:

```bash
accelerate launch --num_processes=8 scripts/train.py \
    --config configs/cellsam3_v4_baseline_short.yaml \
    --patches mxfp8,mask_chunk
```

In practice you submit a slurm rather than calling this by hand — see the
[README](../README.md). `--patches` names runtime patches from
[patches/registry.py](../patches/registry.py); the registry, not you, decides the order they are
applied in.

## Configuration File Format

CellSAM3 uses simple YAML configuration files. All paths should be absolute.

### Example Configuration

```yaml
# Paths
data_dir: /path/to/data
experiment_dir: /path/to/experiments/run_name
bpe_path: /path/to/sam3/assets/bpe_simple_vocab_16e6.txt.gz

# Dataset
data_prefix: combined        # Prefix for data files (e.g., combined_train_images.npy)
use_label_types: true        # Use per-sample label types from dataset
text_prompt: wholecell       # Text prompt for SAM3 ("wholecell" or "nucleus")
max_objects_per_image: 256   # Maximum objects to detect per image
min_mask_area: 100           # Minimum mask area in pixels
image_size: [1008, 1008]     # Input image size (SAM3 expects 1008x1008)
train_augmentation: true     # Enable data augmentation
augmentation_type: simple    # "simple" (rotations + flips) or "advanced"

# Training
num_epochs: 64
batch_size: 2                # Per-GPU batch size
gradient_accumulation_steps: 16  # Effective batch = batch_size * num_gpus * grad_accum
num_workers: 4               # DataLoader workers per GPU

# Learning Rates
lr_transformer: 2.0e-5       # Transformer encoder/decoder
lr_sam3_neck: 2.0e-5         # SAM3 neck (feature pyramid)
lr_vision_backbone: 0.0      # ViT backbone (usually frozen)
lr_language_backbone: 1.0e-6 # Text encoder
weight_decay: 0.1
max_grad_norm: 0.1           # Gradient clipping

# Mixed Precision
mixed_precision: bf16        # "no", "fp16", or "bf16"

# Model Freezing
freeze_vision_backbone: true    # Freeze ViT trunk
freeze_sam3_neck: false         # Train SAM3 neck
freeze_sam2_neck: true          # Freeze SAM2 neck (tracking, not used)
freeze_position_encoding: true  # Freeze positional encodings
num_queries: 384                # Number of object queries

# Stability
use_clamped_loss: true          # Use custom loss with logit clamping
logit_clamp_value: 10.0         # Clamp logits to ±this value
skip_prediction_sanitization: false

# Validation
compute_val_metrics: true
metrics_score_threshold: 0.5
metrics_downsample_size: 288

# Logging
log_freq: 10                 # Log every N steps
val_freq: 1                  # Validate every N epochs
save_freq: 4                 # Save checkpoint every N epochs

# Wandb
use_wandb: true
wandb_project: cellsam3
wandb_name: my_run_name

# Reproducibility
seed: 123
```

## Key Configuration Options

### Model Freezing Strategy

The default strategy freezes the ViT backbone but trains the SAM3 neck:

| Component | Default | Description |
|-----------|---------|-------------|
| `freeze_vision_backbone` | `true` | Freeze ViT trunk (446M params) |
| `freeze_sam3_neck` | `false` | **Train** SAM3 feature pyramid (7.8M params) |
| `freeze_sam2_neck` | `true` | Freeze SAM2 tracking neck (not used) |
| `freeze_position_encoding` | `true` | Freeze positional encodings |

This results in ~385M trainable parameters out of ~841M total.

### Stability Settings

For bf16 mixed-precision training, enable clamped losses:

```yaml
use_clamped_loss: true
logit_clamp_value: 10.0
```

This prevents NaN from logit overflow by clamping to ±10 before loss computation.
See `loss.py` for details on the NaN issue and fix.

### Learning Rate Schedule

Different components use different learning rates:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lr_transformer` | 2e-5 | Transformer encoder/decoder |
| `lr_sam3_neck` | 2e-5 | SAM3 feature pyramid |
| `lr_vision_backbone` | 0 | ViT (frozen, so 0) |
| `lr_language_backbone` | 1e-6 | Text encoder (very small) |

### Number of Queries

The `num_queries` parameter controls how many objects the model can detect per image.
SAM3's default is 200, but for dense cell images, increase to 384 or more:

```yaml
num_queries: 384  # Detect up to 384 objects per image
```

### Data Format

CellSAM3 expects data in the compiled format from `cellsam-data-utils`:

```
data_dir/
├── {prefix}_train_images.npy      # (N, 3, 1024, 1024) float32
├── {prefix}_train_masks.npy       # (N, 1024, 1024) int64
├── {prefix}_train_dataset_labels.npy  # (N,) str (optional)
├── {prefix}_train_label_types.npy     # (N,) str (optional)
├── {prefix}_val_images.npy
├── {prefix}_val_masks.npy
└── ...
```

## Production Configs

### Recommended: Neck Fine-tuning with Clamped Loss

File: `cellsam3_tissuenet_neck_clamped.yaml`

This is the tested production config that:
- Freezes ViT backbone (saves memory, preserves pretrained features)
- Trains SAM3 neck (adapts feature pyramid to cell images)
- Uses clamped losses (prevents NaN in bf16)

Successfully trained for 40+ epochs without NaN.

### Loss Configuration

The loss is configured in `loss_clamped.yaml`:

```yaml
cellsam_config:
  loss:
    _target_: sam3.train.loss.sam3_loss.Sam3LossWrapper
    loss_fns_find:
      # Classification + presence loss with clamping
      - _target_: loss.CellSAM3IABCEMdetr
        logit_clamp_min: -10.0
        logit_clamp_max: 10.0
        weight_dict:
          loss_ce: 20.0
          presence_loss: 20.0
        # ...

      # Mask loss with clamping
      - _target_: loss.CellSAM3Masks
        logit_clamp_min: -10.0
        logit_clamp_max: 10.0
        weight_dict:
          loss_mask: 200.0
          loss_dice: 10.0
```

## Troubleshooting

### NaN During Training

If you see NaN errors around epoch 8-9:
1. Ensure `use_clamped_loss: true` is set
2. Check that `logit_clamp_value` is 10.0 for bf16

### Out of Memory

Reduce memory usage:
1. Decrease `batch_size`
2. Increase `gradient_accumulation_steps` to maintain effective batch size
3. Ensure `freeze_vision_backbone: true`

### Slow Training

For multi-GPU training:
1. Use `accelerate launch --num_processes=N`
2. Ensure data is on fast storage (NVMe/local disk)
3. Set `num_workers` appropriately (usually 4-8 per GPU)
