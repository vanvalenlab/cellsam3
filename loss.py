"""
CellSAM3 Custom Loss Functions with Numerical Stability Improvements

This module provides custom loss function wrappers that add unconditional logit
clamping to prevent NaN during bf16 mixed-precision training.

Problem Statement
-----------------
During training with bf16 mixed precision, SAM3's loss functions can receive
unbounded logits that cause numerical overflow. Specifically:

1. The `presence_logit_dec` tensor (presence/absence prediction) can grow
   unbounded during training as the model becomes more confident.

2. When these large logits are passed to `sigmoid_focal_loss`, the sigmoid
   function saturates, but the gradient computation can still overflow in bf16.

3. This causes NaN to appear in gradients, which propagates back through the
   network and corrupts model weights (including embedding tables).

4. We observed this failure mode consistently around epoch 8-9 in training,
   where the first NaN appeared in the language backbone's token embedding
   weights (corrupted by NaN gradients from the loss).

Solution
--------
We wrap SAM3's loss functions to unconditionally clamp logits before loss
computation. By limiting logits to ±10, we ensure:

- sigmoid(10) ≈ 0.99995 (99.995% confidence maximum)
- sigmoid(-10) ≈ 0.00005 (0.005% confidence minimum)
- Gradients remain numerically stable in bf16

This creates a small loss floor (model can't be 100% confident), but this is
actually beneficial as it provides a natural regularization effect.

Clamping Bounds Reference
-------------------------
| Bound | sigmoid(max) | sigmoid(min) | Max Confidence |
|-------|-------------|--------------|----------------|
| ±5    | 0.9933      | 0.0067       | 99.3%          |
| ±10   | 0.99995     | 0.000045     | 99.995%        |
| ±30   | ~1.0        | ~1e-13       | ~100%          |

Recommendation: Use ±10 for bf16/fp16 training, ±30 for fp32.

Usage
-----
In your training config YAML, use the clamped loss classes:

```yaml
loss_fns_find:
  - _target_: loss.CellSAM3IABCEMdetr
    logit_clamp_min: -10.0
    logit_clamp_max: 10.0
    # ... rest of IABCEMdetr params

  - _target_: loss.CellSAM3Masks
    logit_clamp_min: -10.0
    logit_clamp_max: 10.0
    # ... rest of Masks params
```

Or enable via TrainingConfig:
```python
config = TrainingConfig(
    use_clamped_loss=True,  # Uses ±10 by default
    logit_clamp_value=10.0,
)
```

Tested Configuration
--------------------
Successfully trained for 40+ epochs on TissueNet with:
- 8x H100 GPUs
- bf16 mixed precision
- Frozen ViT backbone, trainable SAM3 neck
- Loss decreased from 841 → 577 without NaN
"""

import logging
from typing import Dict, List, Any

import torch
import torch.nn as nn

# Import SAM3's original loss classes
from sam3.train.loss.loss_fns import (
    IABCEMdetr,
    Masks,
    Boxes,
    sigmoid_focal_loss,
    dice_loss,
)
from sam3.model.data_misc import interpolate

logger = logging.getLogger(__name__)


class CellSAM3IABCEMdetr(IABCEMdetr):
    """
    Classification and presence loss with unconditional logit clamping.

    Wraps SAM3's IABCEMdetr to clamp `pred_logits` and `presence_logit_dec`
    before computing sigmoid focal loss. This prevents NaN from bf16 overflow.

    The presence loss is particularly prone to instability because:
    1. It's a binary classification (object present vs absent)
    2. The model becomes very confident over training
    3. Unbounded logits cause gradient overflow in bf16

    Attributes:
        logit_clamp_min: Lower bound for clamping (default: -10.0)
        logit_clamp_max: Upper bound for clamping (default: 10.0)
    """

    def __init__(
        self,
        *args,
        logit_clamp_min: float = -10.0,
        logit_clamp_max: float = 10.0,
        **kwargs
    ):
        """
        Initialize with clamping bounds.

        Args:
            logit_clamp_min: Lower bound for logit clamping (default: -10)
            logit_clamp_max: Upper bound for logit clamping (default: 10)
            *args, **kwargs: Passed to parent IABCEMdetr
        """
        super().__init__(*args, **kwargs)
        self.logit_clamp_min = logit_clamp_min
        self.logit_clamp_max = logit_clamp_max
        logger.info(
            f"CellSAM3IABCEMdetr: clamping logits to "
            f"[{logit_clamp_min}, {logit_clamp_max}]"
        )

    def forward(
        self,
        outputs: Dict[str, Any],
        targets: List[Dict[str, Any]],
        indices: List[tuple],
        num_boxes: int,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with unconditional logit clamping.

        Clamps pred_logits and presence_logit_dec to prevent NaN.
        Also clamps aux_outputs for intermediate decoder layer losses.

        Args:
            outputs: Model predictions dict
            targets: Ground truth targets
            indices: Matching indices from Hungarian matcher
            num_boxes: Number of boxes for normalization
            **kwargs: Additional args (e.g., is_aux for auxiliary losses)

        Returns:
            Loss dictionary with classification and presence losses
        """
        # Create shallow copy to avoid modifying original tensors
        outputs = {**outputs}

        # Clamp pred_logits (classification logits)
        if 'pred_logits' in outputs and outputs['pred_logits'] is not None:
            outputs['pred_logits'] = outputs['pred_logits'].clamp(
                self.logit_clamp_min, self.logit_clamp_max
            )

        # Clamp presence_logit_dec (presence/absence prediction)
        # This is the primary source of NaN in our experiments
        if 'presence_logit_dec' in outputs and outputs['presence_logit_dec'] is not None:
            outputs['presence_logit_dec'] = outputs['presence_logit_dec'].clamp(
                self.logit_clamp_min, self.logit_clamp_max
            )

        # Also clamp auxiliary outputs (intermediate decoder layers)
        if 'aux_outputs' in outputs and outputs['aux_outputs'] is not None:
            clamped_aux = []
            for aux in outputs['aux_outputs']:
                aux = {**aux}
                if 'pred_logits' in aux and aux['pred_logits'] is not None:
                    aux['pred_logits'] = aux['pred_logits'].clamp(
                        self.logit_clamp_min, self.logit_clamp_max
                    )
                if 'presence_logit_dec' in aux and aux['presence_logit_dec'] is not None:
                    aux['presence_logit_dec'] = aux['presence_logit_dec'].clamp(
                        self.logit_clamp_min, self.logit_clamp_max
                    )
                clamped_aux.append(aux)
            outputs['aux_outputs'] = clamped_aux

        return super().forward(outputs, targets, indices, num_boxes, **kwargs)


class CellSAM3Masks(Masks):
    """
    Mask loss with unconditional logit clamping.

    Wraps SAM3's Masks loss to clamp `pred_masks` before computing
    dice loss and focal loss. This prevents NaN from bf16 overflow.

    Attributes:
        logit_clamp_min: Lower bound for clamping (default: -10.0)
        logit_clamp_max: Upper bound for clamping (default: 10.0)
    """

    def __init__(
        self,
        *args,
        logit_clamp_min: float = -10.0,
        logit_clamp_max: float = 10.0,
        **kwargs
    ):
        """
        Initialize with clamping bounds.

        Args:
            logit_clamp_min: Lower bound for logit clamping (default: -10)
            logit_clamp_max: Upper bound for logit clamping (default: 10)
            *args, **kwargs: Passed to parent Masks
        """
        super().__init__(*args, **kwargs)
        self.logit_clamp_min = logit_clamp_min
        self.logit_clamp_max = logit_clamp_max
        # Max (objects x H x W) elements per dense focal/dice call. The fused
        # Triton focal-loss kernel overflows int32 grid indexing past ~2.1e9
        # elements; cap well below so big, instance-dense batches don't crash.
        self.mask_chunk_max_elements = 1_000_000_000
        logger.info(
            f"CellSAM3Masks: clamping logits to "
            f"[{logit_clamp_min}, {logit_clamp_max}]"
        )

    def get_loss(self, outputs, targets, indices, num_boxes):
        """Dense mask loss computed in object-chunks (exact, full resolution).

        Identical to SAM3's ``Masks.get_loss`` dense branch, except the focal/dice
        computation is split into chunks of objects so no single fused-kernel
        launch exceeds the int32 grid limit. Both losses are per-object reductions
        normalized by the *global* ``num_boxes`` (focal additionally by the
        constant H*W), so summing the per-chunk results is numerically exact.

        Defers to the parent for the cases this does not need to touch:
        point-sampled loss, video grounding, and missing targets.
        """
        if self.num_sample_points is not None or outputs.get(
            "is_video_grounding_batch", False
        ):
            return super().get_loss(outputs, targets, indices, num_boxes)

        assert "pred_masks" in outputs
        assert "is_valid_mask" in targets
        src_masks = outputs["pred_masks"]

        if targets["masks"] is None:
            return {
                "loss_mask": src_masks.new_tensor(0.0),
                "loss_dice": src_masks.new_tensor(0.0),
            }

        # Mirror Masks.get_loss target/keep selection.
        target_masks = (
            targets["masks"] if indices[2] is None else targets["masks"][indices[2]]
        )
        target_masks = target_masks.to(src_masks)
        keep = (
            targets["is_valid_mask"]
            if indices[2] is None
            else targets["is_valid_mask"][indices[2]]
        )
        src_masks = src_masks[(indices[0], indices[1])]
        src_masks = src_masks[keep]
        target_masks = target_masks[keep]

        N = src_masks.shape[0]
        if N == 0:
            # Empty: mirror SAM3's degenerate-shape handling.
            src = src_masks.flatten(1)
            tgt = target_masks.reshape(src.shape)
            return {
                "loss_mask": sigmoid_focal_loss(
                    src, tgt, num_boxes, alpha=self.focal_alpha, gamma=self.focal_gamma
                ),
                "loss_dice": dice_loss(src, tgt, num_boxes),
            }

        H, W = target_masks.shape[-2:]
        per_obj = max(1, H * W)
        chunk = max(1, self.mask_chunk_max_elements // per_obj)

        loss_mask = src_masks.new_tensor(0.0)
        loss_dice = src_masks.new_tensor(0.0)
        for i in range(0, N, chunk):
            s = src_masks[i : i + chunk]
            t = target_masks[i : i + chunk]
            # Upsample predictions to the GT (target) resolution -- full res, no
            # downsampling -- exactly as SAM3's dense branch does.
            if s.dim() == 3:
                s = s[:, None]
            if s.dtype == torch.bfloat16:
                s = s.to(dtype=torch.float32)
            s = interpolate(s, size=(H, W), mode="bilinear", align_corners=False)
            s = s[:, 0].flatten(1)
            t = t.flatten(1)
            loss_mask = loss_mask + sigmoid_focal_loss(
                s, t, num_boxes, alpha=self.focal_alpha, gamma=self.focal_gamma
            )
            loss_dice = loss_dice + dice_loss(s, t, num_boxes)

        return {"loss_mask": loss_mask, "loss_dice": loss_dice}

    def forward(
        self,
        outputs: Dict[str, Any],
        targets: List[Dict[str, Any]],
        indices: List[tuple],
        num_boxes: int,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with unconditional logit clamping.

        Clamps pred_masks before computing dice and focal loss.

        Args:
            outputs: Model predictions dict
            targets: Ground truth targets
            indices: Matching indices from Hungarian matcher
            num_boxes: Number of boxes for normalization
            **kwargs: Additional args

        Returns:
            Loss dictionary with mask and dice losses
        """
        # Create shallow copy to avoid modifying original tensors
        outputs = {**outputs}

        # Clamp pred_masks (mask logits before sigmoid). Cast to float32: the
        # mask loss runs outside autocast, and the point-sampling branch feeds
        # pred_masks to F.grid_sample, which requires the input dtype to match the
        # float32 sample grid (the dense branch already upcasts internally).
        if 'pred_masks' in outputs and outputs['pred_masks'] is not None:
            outputs['pred_masks'] = outputs['pred_masks'].clamp(
                self.logit_clamp_min, self.logit_clamp_max
            ).float()

        # Also clamp auxiliary outputs
        if 'aux_outputs' in outputs and outputs['aux_outputs'] is not None:
            clamped_aux = []
            for aux in outputs['aux_outputs']:
                aux = {**aux}
                if 'pred_masks' in aux and aux['pred_masks'] is not None:
                    aux['pred_masks'] = aux['pred_masks'].clamp(
                        self.logit_clamp_min, self.logit_clamp_max
                    )
                clamped_aux.append(aux)
            outputs['aux_outputs'] = clamped_aux

        return super().forward(outputs, targets, indices, num_boxes, **kwargs)


class CellSAM3Boxes(Boxes):
    """
    Box loss with optional logit clamping.

    Box predictions are typically bounded (coordinates in [0,1] after sigmoid),
    so clamping is less critical. Provided for API consistency.

    Attributes:
        logit_clamp_min: Lower bound for clamping (default: -10.0)
        logit_clamp_max: Upper bound for clamping (default: 10.0)
    """

    def __init__(
        self,
        *args,
        logit_clamp_min: float = -10.0,
        logit_clamp_max: float = 10.0,
        **kwargs
    ):
        """
        Initialize with clamping bounds.

        Args:
            logit_clamp_min: Lower bound for logit clamping (default: -10)
            logit_clamp_max: Upper bound for logit clamping (default: 10)
            *args, **kwargs: Passed to parent Boxes
        """
        super().__init__(*args, **kwargs)
        self.logit_clamp_min = logit_clamp_min
        self.logit_clamp_max = logit_clamp_max
        logger.info(
            f"CellSAM3Boxes: clamping logits to "
            f"[{logit_clamp_min}, {logit_clamp_max}]"
        )

    def forward(
        self,
        outputs: Dict[str, Any],
        targets: List[Dict[str, Any]],
        indices: List[tuple],
        num_boxes: int,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass with unconditional logit clamping."""
        outputs = {**outputs}

        if 'pred_logits' in outputs and outputs['pred_logits'] is not None:
            outputs['pred_logits'] = outputs['pred_logits'].clamp(
                self.logit_clamp_min, self.logit_clamp_max
            )

        if 'aux_outputs' in outputs and outputs['aux_outputs'] is not None:
            clamped_aux = []
            for aux in outputs['aux_outputs']:
                aux = {**aux}
                if 'pred_logits' in aux and aux['pred_logits'] is not None:
                    aux['pred_logits'] = aux['pred_logits'].clamp(
                        self.logit_clamp_min, self.logit_clamp_max
                    )
                clamped_aux.append(aux)
            outputs['aux_outputs'] = clamped_aux

        return super().forward(outputs, targets, indices, num_boxes, **kwargs)


def get_recommended_clamp_bounds(precision: str = "bf16") -> tuple:
    """
    Get recommended clamping bounds for different precision modes.

    Args:
        precision: One of "bf16", "fp16", or "fp32"

    Returns:
        Tuple of (min, max) clamping bounds

    Examples:
        >>> get_recommended_clamp_bounds("bf16")
        (-10.0, 10.0)
        >>> get_recommended_clamp_bounds("fp32")
        (-30.0, 30.0)
    """
    if precision in ("bf16", "fp16"):
        return (-10.0, 10.0)
    else:  # fp32
        return (-30.0, 30.0)
