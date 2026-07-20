"""Runtime patch: apply greedy mask-IoU NMS to each tile's predictions inside validation.

WHY: the DETR head is "NMS-free" only while one-to-one matching holds; when queries fragment a
cell, the duplicate masks BOTH survive and one becomes a split false-positive. The eval never
deduped them. `scripts/nms_sweep.py` showed NMS@IoU0.5 recovers ~+0.0050 macro f1 on the anchor,
but that script is single-GPU. This patch injects the SAME greedy NMS into the trainer's own
8-GPU `validate()` path — by wrapping `metrics.CellMetrics.update`, which the val loop calls
per-tile with the core-owned survivor masks — so the full 8-GPU shard+reduce machinery is reused
and the eval is ~10x faster than the standalone sweep.

Greedy NMS: sort a tile's detections by score desc; keep the top, suppress any lower-score mask
whose mask-IoU with an already-kept mask >= VAL_NMS_IOU. Operates on the (already core-owned,
already host-side numpy) masks — no GPU work, no cross-rank state, so it is transparent to the
even_batches pad-drop and the per-dataset accumulators.

RECIPE-NEUTRAL for training: this only touches `CellMetrics.update` (an eval-time accumulator),
never the loss or the model. Enable via env ``VAL_NMS_IOU`` (float in (0,1]; unset/empty or >=1
=> disabled/no-op). Idempotent.
"""
import os
import logging
import numpy as np

logger = logging.getLogger(__name__)
_applied = False


def _nms_keep(masks, scores, nms_iou):
    """Indices surviving greedy mask-IoU NMS, highest score first."""
    K = len(scores)
    if K < 2 or nms_iou >= 1.0:
        return list(range(K))
    flat = np.stack([np.asarray(m).reshape(-1) for m in masks]).astype(np.float32)  # (K, HW)
    area = flat.sum(1)
    inter = flat @ flat.T                                                           # (K, K)
    union = area[:, None] + area[None, :] - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
    order = np.argsort(-np.asarray(scores))
    suppressed = np.zeros(K, dtype=bool)
    keep = []
    for i in order:
        if suppressed[i]:
            continue
        keep.append(int(i))
        dup = (iou[i] >= nms_iou) & (~suppressed)
        dup[i] = False
        suppressed |= dup
    return sorted(keep)          # ascending: preserve the loader's mask order for the matcher


def apply(enabled=None) -> None:
    global _applied
    if _applied:
        return
    raw = os.environ.get("VAL_NMS_IOU", "").strip()
    if enabled is False or not raw:
        logger.info("[val_nms_patch] disabled (set VAL_NMS_IOU=<float 0-1> to enable)")
        _applied = True
        return
    try:
        nms_iou = float(raw)
    except ValueError:
        raise RuntimeError(f"[val_nms_patch] VAL_NMS_IOU not a float: {raw!r}")
    if not (0.0 < nms_iou <= 1.0):
        raise RuntimeError(f"[val_nms_patch] VAL_NMS_IOU must be in (0,1], got {nms_iou}")

    import metrics
    orig_update = metrics.CellMetrics.update

    def update_with_nms(self, pred_masks, pred_boxes, pred_scores, gt_masks):
        if pred_masks is not None and len(pred_masks) > 1:
            keep = _nms_keep(pred_masks, pred_scores, nms_iou)
            if len(keep) < len(pred_masks):
                pred_masks = [pred_masks[i] for i in keep]
                pred_scores = np.asarray(pred_scores)[keep]
                pb = np.asarray(pred_boxes)
                pred_boxes = pb[keep] if pb.ndim == 2 and pb.shape[0] else pred_boxes
        return orig_update(self, pred_masks, pred_boxes, pred_scores, gt_masks)

    metrics.CellMetrics.update = update_with_nms
    _applied = True
    logger.info(f"[val_nms_patch] applied — greedy mask-IoU NMS in validation at IoU>={nms_iou}")
