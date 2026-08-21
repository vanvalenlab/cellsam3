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
        clamp_pred_logits: bool = False,
        **kwargs
    ):
        """
        Initialize with clamping bounds.

        Args:
            logit_clamp_min: Lower bound for logit clamping (default: -10)
            logit_clamp_max: Upper bound for logit clamping (default: 10)
            clamp_pred_logits: ALSO clamp `pred_logits`. Default False -- see forward().
                Kept as a flag purely so the pre-2026-07-12 behavior can be reproduced
                for an A/B without reverting code.
            *args, **kwargs: Passed to parent IABCEMdetr
        """
        super().__init__(*args, **kwargs)
        self.logit_clamp_min = logit_clamp_min
        self.logit_clamp_max = logit_clamp_max
        self.clamp_pred_logits = clamp_pred_logits
        logger.info(
            f"CellSAM3IABCEMdetr: clamping presence_logit_dec to "
            f"[{logit_clamp_min}, {logit_clamp_max}]"
            f"{'; ALSO clamping pred_logits (legacy)' if clamp_pred_logits else ''}"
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
        Forward pass, clamping ONLY `presence_logit_dec`.

        `presence_logit_dec` is the one tensor here that genuinely needs the clamp, and
        ⚠️ SAM3's OWN presence clamp is DEAD CODE. `decoder.py:588-593` computes
        `intermediate_layer_presence_logits.clamp(min=..., max=...)` with NO ASSIGNMENT and
        not the in-place `clamp_`, so the result is discarded and the logits it appends are
        unclamped -- despite `clamp_presence_logits: bool = True` at decoder.py:215. THIS
        clamp is therefore the ONLY one that fires. Do not delete it as redundant; that
        reintroduces the epoch-8-9 language-embedding corruption.

        the reason is specific: `presence_gamma` defaults to **0.0** in SAM3 and our YAML
        never overrides it. SAM3's focal backward computes `pow(1 - p_t, gamma - 1)`,
        which at gamma=0 is `pow(1 - p_t, -1)` -- a DIVISION. `sigmoid()` saturates to
        exactly 1.0 in fp32 around |logit| ~= 17, so the denominator reaches 0 and the
        gradient becomes `-0 * inf = NaN`. That is the epoch 8-9 NaN in CLAUDE.md. The
        +/-10 bound sits safely below the ~17 saturation point. KEEP THIS CLAMP.

        `pred_logits` is NOT clamped by default any more. It cannot NaN -- `pos_focal` is
        false, so `loss_ce` is plain BCE-with-logits, which is unconditionally stable --
        and measured on the real anchor checkpoint its logits span only [-4.00, +3.02],
        nowhere near the +/-10 bound. The clamp there was inert. It is a latent trap
        though: `torch.clamp` has EXACTLY ZERO gradient outside its range, so if these
        logits ever did grow past the bound, `loss_ce` (pos_weight 10) would silently stop
        learning from the queries that most need it. Off by default; `clamp_pred_logits`
        restores the old behavior for an A/B.

        See CellSAM3Masks.forward for why `pred_masks` is no longer clamped either -- that
        one was not inert, it was actively deleting gradient from missed cells.
        """
        # Create shallow copy to avoid modifying original tensors
        outputs = {**outputs}

        if self.clamp_pred_logits:
            if 'pred_logits' in outputs and outputs['pred_logits'] is not None:
                outputs['pred_logits'] = outputs['pred_logits'].clamp(
                    self.logit_clamp_min, self.logit_clamp_max
                )

        # Clamp presence_logit_dec -- the real and only NaN source (see docstring).
        if 'presence_logit_dec' in outputs and outputs['presence_logit_dec'] is not None:
            outputs['presence_logit_dec'] = outputs['presence_logit_dec'].clamp(
                self.logit_clamp_min, self.logit_clamp_max
            )

        # Auxiliary outputs (intermediate decoder layers) carry their own
        # presence_logit_dec and go through the same focal backward -- they can NaN too.
        if 'aux_outputs' in outputs and outputs['aux_outputs'] is not None:
            clamped_aux = []
            for aux in outputs['aux_outputs']:
                aux = {**aux}
                if self.clamp_pred_logits:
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
    Mask loss with chunked focal/dice evaluation.

    NOTE (2026-07-12): this class used to clamp `pred_masks` to +/-10 before computing
    focal + dice, on the theory that it prevented bf16 NaN. **It did not, and it was
    doing real damage.** `pred_masks` uses `focal_gamma: 2.0`, so SAM3's focal backward
    computes `pow(1 - p_t, gamma - 1) = pow(1 - p_t, 1)` -- no division, nothing to
    overflow. Verified: the unclamped mask focal loss is finite with a finite gradient at
    a logit of 100. The clamp bought ZERO NaN protection here. (The genuine NaN is in
    `presence_logit_dec`, whose gamma defaults to 0.0 and DOES divide -- see
    CellSAM3IABCEMdetr.forward. That clamp is kept.)

    What the clamp cost: `torch.clamp` has EXACTLY ZERO gradient outside its range. A
    GT-foreground pixel on a matched query sitting below -10 -- i.e. a cell the model is
    confidently MISSING, the most informative pixel in the batch -- contributed exactly
    zero gradient to `loss_mask` (weight 200.0) AND `loss_dice` (weight 10.0), since both
    flow through this one tensor. Focal loss exists to up-weight hard examples; the clamp
    deleted them. Measured on the real E0.1 anchor checkpoint: 8.9% of GT-foreground
    pixels aggregate, but 31% and 38% of the foreground mask gradient on the two hardest
    images in the sample. It bit hardest exactly where the model was most wrong.

    `clamp_pred_masks=True` restores the old behavior, for an A/B only.

    Attributes:
        logit_clamp_min: Lower bound for clamping (default: -10.0)
        logit_clamp_max: Upper bound for clamping (default: 10.0)
        clamp_pred_masks: Restore the legacy (harmful) clamp on pred_masks.
    """

    def __init__(
        self,
        *args,
        logit_clamp_min: float = -10.0,
        logit_clamp_max: float = 10.0,
        clamp_pred_masks: bool = False,
        **kwargs
    ):
        """
        Initialize with clamping bounds.

        Args:
            logit_clamp_min: Lower bound for logit clamping (default: -10)
            logit_clamp_max: Upper bound for logit clamping (default: 10)
            clamp_pred_masks: Re-enable the legacy pred_masks clamp (default: False).
                Only for reproducing pre-2026-07-12 behavior in an A/B.
            *args, **kwargs: Passed to parent Masks
        """
        super().__init__(*args, **kwargs)
        self.logit_clamp_min = logit_clamp_min
        self.logit_clamp_max = logit_clamp_max
        self.clamp_pred_masks = clamp_pred_masks
        # Max (objects x H x W) elements per dense focal/dice call. The fused
        # Triton focal-loss kernel overflows int32 grid indexing past ~2.1e9
        # elements; cap well below so big, instance-dense batches don't crash.
        self.mask_chunk_max_elements = 1_000_000_000
        logger.info(
            "CellSAM3Masks: pred_masks NOT clamped (focal_gamma=2 cannot NaN; the clamp "
            "deleted gradient from confidently-missed cells)"
            if not clamp_pred_masks else
            f"CellSAM3Masks: LEGACY pred_masks clamp ENABLED "
            f"[{logit_clamp_min}, {logit_clamp_max}] -- deletes hard-example gradient"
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
        Forward pass. Casts pred_masks to float32; does NOT clamp it by default.

        The float32 cast is REQUIRED and unconditional: the mask loss runs outside
        autocast, and the point-sampling branch feeds pred_masks to F.grid_sample, which
        requires the input dtype to match the float32 sample grid (the dense branch
        already upcasts internally). Every campaign arm sets mask_num_sample_points, so
        the point-sampling branch is the live one -- do not drop this cast.

        The CLAMP that used to ride on the same line is gone: focal_gamma=2 cannot NaN,
        and clamping deleted the gradient of every confidently-missed cell. See the class
        docstring. `clamp_pred_masks=True` restores it for an A/B.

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

        if 'pred_masks' in outputs and outputs['pred_masks'] is not None:
            pm = outputs['pred_masks']
            if self.clamp_pred_masks:
                pm = pm.clamp(self.logit_clamp_min, self.logit_clamp_max)
            outputs['pred_masks'] = pm.float()

        # Auxiliary outputs: same reasoning as above -- clamp only if explicitly asked.
        # (Note SAM3's aux dicts carry no 'pred_masks' in practice, and compute_aux is
        # false in loss_clamped.yaml, so this branch is dead today. Kept consistent so it
        # doesn't silently reintroduce the clamp if aux masks ever appear.)
        if self.clamp_pred_masks and outputs.get('aux_outputs') is not None:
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
