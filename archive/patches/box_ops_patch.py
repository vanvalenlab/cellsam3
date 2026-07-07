"""
Box operations patch that adds epsilon protection to prevent NaN/Inf in GIoU computation.

This patches SAM3's box_ops functions to:
1. Add epsilon to division operations to prevent 0/0 = NaN
2. Add epsilon to union and area computations

This prevents NaN in the cost matrix during Hungarian matching.
"""

import torch
import logging

logger = logging.getLogger(__name__)

# Epsilon for numerical stability
EPS = 1e-7

_patch_applied = False
_original_box_iou = None
_original_generalized_box_iou = None


def _safe_box_iou(boxes1, boxes2):
    """
    Numerically stable version of box_iou that prevents division by zero.

    Boxes should be in [x0, y0, x1, y1] format.
    """
    from sam3.model.box_ops import box_area

    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    # boxes1: (..., N, 4) -> (..., N, 1, 4)
    # boxes2: (..., M, 4) -> (..., 1, M, 4)
    lt = torch.max(boxes1[..., :, None, :2], boxes2[..., None, :, :2])
    rb = torch.min(boxes1[..., :, None, 2:], boxes2[..., None, :, 2:])

    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]

    # area1: (..., N) -> (..., N, 1)
    # area2: (..., M) -> (..., 1, M)
    union = area1[..., :, None] + area2[..., None, :] - inter

    # Add epsilon to prevent division by zero
    iou = inter / (union + EPS)

    return iou, union


def _safe_generalized_box_iou(boxes1, boxes2):
    """
    Numerically stable version of generalized_box_iou.

    Boxes should be in [x0, y0, x1, y1] format.
    """
    iou, union = _safe_box_iou(boxes1, boxes2)

    # boxes1: (..., N, 4) -> (..., N, 1, 2)
    # boxes2: (..., M, 4) -> (..., 1, M, 2)
    lt = torch.min(boxes1[..., :, None, :2], boxes2[..., None, :, :2])
    rb = torch.max(boxes1[..., :, None, 2:], boxes2[..., None, :, 2:])

    wh = (rb - lt).clamp(min=0)  # (..., N, M, 2)
    area = wh[..., 0] * wh[..., 1]  # (..., N, M)

    # Add epsilon to prevent division by zero
    giou = iou - (area - union) / (area + EPS)

    return giou


def apply_patch():
    """
    Apply the box_ops patch to SAM3's box_iou and generalized_box_iou functions.
    """
    global _patch_applied, _original_box_iou, _original_generalized_box_iou

    if _patch_applied:
        logger.info("[box_ops_patch] Already applied, skipping")
        return

    try:
        import sam3.model.box_ops as box_ops

        # Store originals
        _original_box_iou = box_ops.box_iou
        _original_generalized_box_iou = box_ops.generalized_box_iou

        # Replace with safe versions
        box_ops.box_iou = _safe_box_iou
        box_ops.generalized_box_iou = _safe_generalized_box_iou

        _patch_applied = True
        logger.info("[box_ops_patch] Successfully patched box_iou and generalized_box_iou with epsilon protection")

    except ImportError as e:
        logger.warning(f"[box_ops_patch] Could not import box_ops: {e}")
    except AttributeError as e:
        logger.warning(f"[box_ops_patch] Could not find functions to patch: {e}")
    except Exception as e:
        logger.warning(f"[box_ops_patch] Failed to apply patch: {e}")


# Alias for compatibility
apply_box_ops_patch = apply_patch


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Testing box_ops_patch...")
    apply_patch()
    print("Patch applied successfully")

    # Quick test
    import torch
    boxes1 = torch.tensor([[0.0, 0.0, 0.0, 0.0]])  # Degenerate box (zero area)
    boxes2 = torch.tensor([[0.5, 0.5, 0.6, 0.6]])  # Normal box

    giou = _safe_generalized_box_iou(boxes1, boxes2)
    print(f"GIoU with degenerate box: {giou}")
    print(f"Contains NaN: {torch.isnan(giou).any()}")
    print(f"Contains Inf: {torch.isinf(giou).any()}")
