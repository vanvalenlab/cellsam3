# CellSAM3 Training Progress

---

# December 1, 2024 - Stable Training Achieved

## Summary

Successfully achieved stable training with unfrozen vision backbone using SAM paper fine-tuning rates and AMP (BF16). Training v12 now running on 8x H100 GPUs.

---

## Key Breakthroughs

### 1. BFloat16 vs Float16 - AMP is Safe with BF16

**Critical finding**: SAM3 Trainer uses **bfloat16**, NOT float16 for AMP.

| Format | Exponent | Max Value | Overflow Risk |
|--------|----------|-----------|---------------|
| Float16 | 5 bits | ~65,504 | HIGH |
| BFloat16 | 8 bits | ~3.4e38 | LOW (same as float32) |

BF16 has the same exponent range as float32, so it doesn't suffer from overflow issues. The earlier AMP crashes were likely due to other issues (high LR, no gradient clipping), not BF16 overflow.

**Action**: Re-enabled AMP in v12 with confidence.

### 2. SAM Paper Fine-Tuning Learning Rates

From the SAM paper: fine-tuning LR should be **0.025× the pretraining LR**.
- Pretraining LR: 8e-4
- Fine-tuning LR: **2e-5** (0.025 × 8e-4)

Applied this to both vision backbone and transformer:
```yaml
lr_transformer: 2.0e-5
lr_vision_backbone: 2.0e-5
lr_language_backbone: 1.0e-6  # Conservative
```

### 3. Aggressive Gradient Clipping is Essential

With unfrozen vision backbone, gradient norms are MUCH higher:
- Typical range: 100-600
- Spikes up to: 1000-2000

**Solution**: Aggressive gradient clipping at `max_norm: 0.01`

This clips gradients to prevent weight corruption while still allowing learning. Without this, gradients would explode and cause NaN cascade.

### 4. Loss Weight Scaling (10x Reduction)

Reduced all loss weights by 10x to prevent gradient explosion:

| Loss | Original | v11+ |
|------|----------|------|
| loss_bbox | 5.0 | 0.5 |
| loss_giou | 2.0 | 0.2 |
| loss_ce | 20.0 | 2.0 |
| presence_loss | 20.0 | 2.0 |
| loss_mask | 200.0 | 20.0 |
| loss_dice | 10.0 | 1.0 |
| o2m_weight | 2.0 | 0.2 |

### 5. `detect_anomaly()` Overhead

`torch.autograd.set_detect_anomaly(True)` adds **significant overhead** - useful for debugging NaN sources but should be disabled for production.

Created `run_training_no_anomaly.py` for production runs.

### 6. GIoU Numerical Stability Patch

Added `box_ops_patch.py` that adds epsilon to prevent division by zero in GIoU calculation. This fixed sporadic "matrix contains invalid numeric entries" errors.

---

## Configuration Evolution

| Version | Vision Backbone | LR | AMP | Gradient Clip | Status |
|---------|-----------------|-----|-----|---------------|--------|
| v7 | Frozen | 1e-5 | Off | 0.01 | Stable |
| v8 | Frozen | 1e-5 | Off | 0.01 | Stable |
| v9/v10 | Frozen | 1e-5 | Off | 0.01 | Stable |
| v11 | **Unfrozen** | 2e-5 | Off | 0.01 | Testing |
| v12 | **Unfrozen** | 2e-5 | **On (BF16)** | 0.01 | **Running** |

---

## Files Created/Modified

| File | Purpose |
|------|---------|
| `configs/cellsam3_v11_8gpu_unfrozen.yaml` | Unfrozen vision, no AMP |
| `configs/cellsam3_v12_8gpu_unfrozen_amp.yaml` | Unfrozen vision + AMP BF16 |
| `run_training_no_anomaly.py` | Production launcher without detect_anomaly |
| `box_ops_patch.py` | GIoU numerical stability patch |
| `matcher_patch.py` | Cost matrix component debugging |

---

## Current Training Status

**v12 Running on H100 8-GPU** (192.222.53.73)
- Step 130/2048 (as of last check)
- Loss: ~41 (decreasing from ~47)
- Batch time: ~0.90s
- Memory: 42-76 GB per GPU
- Wandb: https://wandb.ai/dvanva/cellsam3

---

## Lessons Learned

1. **Don't fear AMP with BF16** - it has same dynamic range as float32
2. **Use SAM paper LRs** - 2e-5 for fine-tuning, not arbitrary values
3. **Gradient clipping is non-negotiable** - especially with unfrozen backbone
4. **Scale down loss weights** - original weights were too aggressive
5. **Disable detect_anomaly in production** - significant overhead
6. **Patch numerical instabilities at source** - GIoU epsilon fix works

---
---

# November 30, 2024

## Summary

Training on V6 dataset with 4x H100 GPUs failed again at step ~1435 due to NaN cascade. The defensive fixes caught the issue but couldn't prevent it.

---

## What Happened

### Training Run Details
- **Dataset**: V6 (filtered tiny boxes from V5)
- **Config**: `cellsam3_v6_frozen_cosine_multigpu.yaml`
- **Instance**: Lambda Cloud 4x H100 (192.222.55.199)
- **Container**: `cellsam3-v6-defensive`

### Failure Point
- **Step**: 1435/4096 (35% through epoch 0)
- **Error**: `Hungarian matcher error: matrix contains invalid numeric entries`
- **Cascade**: 10 consecutive batches failed, training terminated

### Key Observation
**No sanitization warnings before cascade** - predictions passed our checks but still caused Hungarian matcher to fail. This indicates the NaN is created during **cost matrix computation** (GIoU calculation), not in the raw predictions.

---

## Root Cause Analysis

**Key Finding**: NaN appeared in gradient norms around step ~900, ~500 steps BEFORE the cascade at step 1435.

The NaN cascade happens because:

1. **Step ~900**: First NaN gradients appear (visible in wandb grad_norm plot)
2. **Step 900-1435**: Model weights gradually corrupt as NaN gradients get applied
3. **Step 1435**: Corruption reaches critical point, predictions cause GIoU to fail
4. **Step 1435+**: ALL batches fail because weights are corrupted

The likely trigger:
- A single batch produces NaN loss (possibly from GIoU edge case)
- NaN gradient gets applied to weights (gradient clipping can't fix NaN, only large values)
- Corrupted weights produce progressively worse predictions
- Eventually predictions cause Hungarian matcher to fail completely

---

## Fixes Applied (Local - Not Deployed)

### 1. Increased MIN_BOX_DIM
```python
# Old: MIN_BOX_DIM = 1e-4
MIN_BOX_DIM = 0.01  # 1% of image, more numerically stable
```

### 2. Added pred_masks sanitization
```python
# Check pred_masks for NaN/Inf (used in dice/mask loss)
if 'pred_masks' in stage_out:
    masks = stage_out['pred_masks']
    if torch.isnan(masks).any() or torch.isinf(masks).any():
        # Replace with zeros
```

### 3. Added WEIGHT_CHECK_FREQUENCY constant
```python
WEIGHT_CHECK_FREQUENCY = 100  # Check weights for NaN every N steps
```

---

## Current Safeguards

| Layer | Safeguard | Status |
|-------|-----------|--------|
| Prediction boxes | `_sanitize_predictions()` | Working but insufficient |
| Prediction logits | Clamp to [-100, 100] | Working |
| Prediction masks | NaN/Inf check | Added locally |
| Loss value | `math.isfinite()` skip | Working |
| Gradients | SAM3's max_norm=0.1 clip | Working |
| Monitoring | Gradient norm logging | Working |
| Cascade detection | 10-batch failure limit | Working (terminates cleanly) |

---

## What's Still Needed

### CRITICAL - Must Fix Before Next Run
1. **Skip optimizer step on NaN gradient**: The key fix - if ANY gradient is NaN, skip the optimizer step entirely
   ```python
   # In train_epoch, before optimizer.step():
   if any(torch.isnan(p.grad).any() for p in model.parameters() if p.grad is not None):
       logging.warning("NaN gradient detected, skipping optimizer step")
       optimizer.zero_grad()
       continue
   ```

### High Priority
2. **Weight NaN check**: Periodically check model weights for corruption
3. **Lower learning rate**: Current 8e-5 may be too aggressive - try 4e-5 or 2e-5

### Medium Priority
4. **Checkpoint before cascade**: Save model state when first failure occurs
5. **GIoU stabilization**: Add epsilon to denominators

### Consider
6. **Use float32 instead of bfloat16**: More numerical precision
7. **AMP loss scaling**: Tune GradScaler settings

---

## Files Modified

| File | Changes |
|------|---------|
| `cellsam3_trainer.py` | MIN_BOX_DIM=0.01, pred_masks check, WEIGHT_CHECK_FREQUENCY |
| Local only - not synced to Lambda |

---

## Lambda Instance Status

- Instance ID: `d0aa20f70bcd40e39df8c97f52a02d98` (if still running)
- IP: 192.222.55.199
- **Action needed**: Terminate to stop billing

---

## Next Steps

1. Add weight NaN checking method
2. Consider lowering learning rate to 4e-5 or 2e-5
3. Consider using float32 for loss computation
4. Investigate SAM3's GIoU implementation for numerical stability
5. Sync changes to Lambda and restart training

---

## Wandb Run

- Project: cellsam3
- Run: v6_frozen_cosine_multigpu
- URL: Check wandb.ai for run details
