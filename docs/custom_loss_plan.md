# Plan: Custom Loss Functions with Unconditional Logit Clamping

## Goal

Add unconditional clamping of logits before loss computation to prevent NaN overflow in bf16 training. The issue is that SAM3's loss functions receive unbounded logits that can overflow bf16's dynamic range.

## Problem Analysis

Current flow (no clamping):
```
outputs["presence_logit_dec"] → IABCEMdetr → sigmoid_focal_loss → NaN if logits too large
```

The conditional clamping in `accelerate_trainer.py` only triggers on NaN/Inf detection, which is too late - by then the forward pass has already produced invalid values.

## Solution

Create custom loss wrappers that **unconditionally** clamp logits before loss computation:

```
outputs["presence_logit_dec"] → CellSAM3IABCEMdetr → clamp → sigmoid_focal_loss → stable
```

## Clamping Bounds

| Clamp | sigmoid(max) | sigmoid(min) | Max Confidence |
|-------|-------------|--------------|----------------|
| ±5    | 0.9933      | 0.0067       | 99.3%          |
| ±10   | 0.99995     | 0.000045     | 99.995%        |
| ±30   | ~1.0        | ~1e-13       | ~100%          |

**Recommendation:** Use ±10 for bf16 training:
- Prevents pathological confidence
- Still allows very confident predictions
- Creates observable loss floor for monitoring

## Implementation

### File: `cellsam3_loss.py`

```python
class CellSAM3IABCEMdetr(IABCEMdetr):
    """IABCEMdetr with unconditional logit clamping."""

    def __init__(self, *args, logit_clamp_min=-10.0, logit_clamp_max=10.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.logit_clamp_min = logit_clamp_min
        self.logit_clamp_max = logit_clamp_max

    def forward(self, outputs, targets, indices, num_boxes):
        outputs = {**outputs}  # Shallow copy

        # Clamp pred_logits
        if 'pred_logits' in outputs:
            outputs['pred_logits'] = outputs['pred_logits'].clamp(
                self.logit_clamp_min, self.logit_clamp_max)

        # Clamp presence_logit_dec
        if 'presence_logit_dec' in outputs:
            outputs['presence_logit_dec'] = outputs['presence_logit_dec'].clamp(
                self.logit_clamp_min, self.logit_clamp_max)

        return super().forward(outputs, targets, indices, num_boxes)


class CellSAM3Masks(Masks):
    """Masks loss with unconditional logit clamping."""
    # Similar pattern for pred_masks
```

### YAML Config Usage

```yaml
loss_fns_find:
  - _target_: cellsam3_loss.CellSAM3IABCEMdetr
    logit_clamp_min: -10.0
    logit_clamp_max: 10.0
    # ... rest of params

  - _target_: cellsam3_loss.CellSAM3Masks
    logit_clamp_min: -10.0
    logit_clamp_max: 10.0
    # ... rest of params
```

## Benefits

1. **Unconditional**: Always clamps, not just on NaN detection
2. **Non-invasive**: Doesn't modify SAM3 source code
3. **Configurable**: Bounds adjustable per-config
4. **Observable**: Presence loss will plateau when model saturates, confirming stability

## Files Created

- `cellsam3_loss.py` - Custom loss classes with clamping
- `docs/custom_loss_plan.md` - This documentation
