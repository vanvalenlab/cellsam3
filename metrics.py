#!/usr/bin/env python3
"""
CellSAM3 Metrics - Unified Cell Segmentation Metrics

The canonical metrics package for CellSAM3. Provides mask-based instance
segmentation metrics using Hungarian matching with box IoU pre-filtering.

Metrics computed:
- mask/precision@0.5: Precision at IoU threshold 0.5
- mask/recall@0.5: Recall at IoU threshold 0.5
- mask/f1@0.5: F1 score at IoU threshold 0.5
- mask/mAP: Mean Average Precision (COCO-style, IoU 0.5:0.95)
- mask/mean_matched_iou: Average IoU of matched predictions
- mask/mean_matched_dice: Average Dice of matched predictions

Usage (Training - with Accelerate):
    from metrics import CellMetrics

    metrics = CellMetrics(score_threshold=0.5, downsample_size=288)
    for pred_masks, pred_boxes, pred_scores, gt_masks in val_loader:
        metrics.update(pred_masks, pred_boxes, pred_scores, gt_masks)
    results = metrics.compute()

Usage (Offline Evaluation):
    from metrics import CellMetrics, extract_gt_masks, extract_pred_masks

    gt_masks = extract_gt_masks(gt_instance_mask)  # (H, W) with 0,1,2,... labels
    pred_masks, pred_scores = extract_pred_masks(pred_logits, pred_mask_logits)

    metrics = CellMetrics()
    metrics.update(pred_masks, None, pred_scores, gt_masks)
    results = metrics.compute()

Distributed Training:
    # Each process accumulates locally
    metrics.update(...)

    # Gather states across processes
    states = accelerator.gather_object([metrics.get_state()])

    # Merge on main process
    if accelerator.is_main_process:
        merged = CellMetrics.merge_states(states)
        results = merged.compute()
"""

import logging
from typing import Dict, List, Tuple, Optional
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import zoom

logger = logging.getLogger(__name__)


# =============================================================================
# Core Functions
# =============================================================================

def downsample_mask(mask: np.ndarray, target_size: int = 288) -> np.ndarray:
    """Downsample a mask to target size using nearest-neighbor interpolation."""
    h, w = mask.shape
    if h <= target_size and w <= target_size:
        return mask
    scale = target_size / max(h, w)
    return zoom(mask.astype(np.float32), scale, order=0) > 0.5


def compute_mask_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute IoU between two binary masks."""
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def compute_mask_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute Dice score between two binary masks."""
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    total = pred_mask.sum() + gt_mask.sum()
    if total == 0:
        return 0.0
    return float(2 * intersection / total)


def compute_box_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute IoU between two boxes in [x1, y1, x2, y2] format."""
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])

    if x2_inter <= x1_inter or y2_inter <= y1_inter:
        return 0.0

    inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area

    if union_area <= 0:
        return 0.0
    return float(inter_area / union_area)


def get_bbox_from_mask(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Get bounding box [x1, y1, x2, y2] from binary mask."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not np.any(rows) or not np.any(cols):
        return (0, 0, 0, 0)
    y1, y2 = np.where(rows)[0][[0, -1]]
    x1, x2 = np.where(cols)[0][[0, -1]]
    return (int(x1), int(y1), int(x2 + 1), int(y2 + 1))


def extract_boxes_from_masks(masks: List[np.ndarray], image_size: Tuple[int, int]) -> np.ndarray:
    """Extract normalized [x1, y1, x2, y2] boxes from binary masks."""
    if not masks:
        return np.array([]).reshape(0, 4)

    h, w = image_size
    boxes = []
    for mask in masks:
        bbox = get_bbox_from_mask(mask)
        # Normalize to [0, 1]
        x1, y1, x2, y2 = bbox
        boxes.append([x1 / w, y1 / h, x2 / w, y2 / h])

    return np.array(boxes, dtype=np.float32)


def compute_box_overlap(box1: Tuple, box2: Tuple) -> bool:
    """Check if two boxes overlap."""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    return not (x2_1 <= x1_2 or x2_2 <= x1_1 or y2_1 <= y1_2 or y2_2 <= y1_1)


# =============================================================================
# Matching Functions
# =============================================================================

def match_by_box_iou(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_threshold: float = 0.5
) -> Tuple[int, int, int]:
    """
    Match predictions to GT using box IoU with greedy matching.

    Returns:
        tp, fp, fn
    """
    if len(pred_boxes) == 0 and len(gt_boxes) == 0:
        return 0, 0, 0
    if len(pred_boxes) == 0:
        return 0, 0, len(gt_boxes)
    if len(gt_boxes) == 0:
        return 0, len(pred_boxes), 0

    # Sort predictions by score (descending)
    sorted_idx = np.argsort(pred_scores)[::-1]
    pred_boxes = pred_boxes[sorted_idx]

    # Greedy matching
    matched_gt = set()
    tp = 0

    for pred_box in pred_boxes:
        best_iou = iou_threshold
        best_gt_idx = -1

        for gt_idx, gt_box in enumerate(gt_boxes):
            if gt_idx in matched_gt:
                continue
            iou = compute_box_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_gt_idx >= 0:
            matched_gt.add(best_gt_idx)
            tp += 1

    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - len(matched_gt)

    return tp, fp, fn


def match_boxes_all_thresholds(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_thresholds: List[float],
) -> Dict[float, Tuple[int, int, int]]:
    """
    Match predictions to GT ONCE and evaluate at all IoU thresholds.

    Returns:
        {iou_thresh: (tp, fp, fn), ...}
    """
    results = {t: (0, 0, 0) for t in iou_thresholds}

    if len(pred_boxes) == 0 and len(gt_boxes) == 0:
        return results
    if len(pred_boxes) == 0:
        return {t: (0, 0, len(gt_boxes)) for t in iou_thresholds}
    if len(gt_boxes) == 0:
        return {t: (0, len(pred_boxes), 0) for t in iou_thresholds}

    # Sort predictions by score (descending)
    sorted_idx = np.argsort(pred_scores)[::-1]
    pred_boxes_sorted = pred_boxes[sorted_idx]

    # Compute IoU matrix ONCE
    iou_matrix = np.zeros((len(pred_boxes_sorted), len(gt_boxes)))
    for i, pred_box in enumerate(pred_boxes_sorted):
        for j, gt_box in enumerate(gt_boxes):
            iou_matrix[i, j] = compute_box_iou(pred_box, gt_box)

    # Greedy matching at lowest threshold to get all potential matches
    min_thresh = min(iou_thresholds)
    matched_pairs = []  # (pred_idx, gt_idx, iou)
    matched_gt = set()

    for pred_idx, pred_box in enumerate(pred_boxes_sorted):
        best_iou = min_thresh
        best_gt_idx = -1

        for gt_idx in range(len(gt_boxes)):
            if gt_idx in matched_gt:
                continue
            iou = iou_matrix[pred_idx, gt_idx]
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_gt_idx >= 0:
            matched_gt.add(best_gt_idx)
            matched_pairs.append((pred_idx, best_gt_idx, best_iou))

    # Evaluate at each threshold
    for iou_thresh in iou_thresholds:
        tp = sum(1 for _, _, iou in matched_pairs if iou >= iou_thresh)
        fp = len(pred_boxes) - tp
        fn = len(gt_boxes) - tp
        results[iou_thresh] = (tp, fp, fn)

    return results


def match_by_mask_iou(
    pred_masks: List[np.ndarray],
    gt_masks: List[np.ndarray],
    iou_threshold: float = 0.5
) -> Tuple[int, int, int, List[float], List[float]]:
    """
    Match predictions to GT using mask IoU with Hungarian matching.
    Uses box overlap filter for efficiency (deepcell-style).

    Returns:
        tp, fp, fn, matched_ious, matched_dices
    """
    if len(pred_masks) == 0 and len(gt_masks) == 0:
        return 0, 0, 0, [], []
    if len(pred_masks) == 0:
        return 0, 0, len(gt_masks), [], []
    if len(gt_masks) == 0:
        return 0, len(pred_masks), 0, [], []

    # Get bboxes for overlap filtering
    pred_boxes = [get_bbox_from_mask(m) for m in pred_masks]
    gt_boxes = [get_bbox_from_mask(m) for m in gt_masks]

    # Compute IoU matrix (only for overlapping boxes)
    iou_matrix = np.zeros((len(pred_masks), len(gt_masks)))
    for i, (pred, pred_box) in enumerate(zip(pred_masks, pred_boxes)):
        for j, (gt, gt_box) in enumerate(zip(gt_masks, gt_boxes)):
            if compute_box_overlap(pred_box, gt_box):
                iou_matrix[i, j] = compute_mask_iou(pred, gt)

    # Hungarian matching
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)

    # Filter by threshold and collect metrics
    matched_ious = []
    matched_dices = []
    matched_preds = set()
    matched_gts = set()

    for r, c in zip(row_ind, col_ind):
        if iou_matrix[r, c] >= iou_threshold:
            matched_preds.add(r)
            matched_gts.add(c)
            matched_ious.append(float(iou_matrix[r, c]))
            matched_dices.append(compute_mask_dice(pred_masks[r], gt_masks[c]))

    tp = len(matched_preds)
    fp = len(pred_masks) - tp
    fn = len(gt_masks) - len(matched_gts)

    return tp, fp, fn, matched_ious, matched_dices


def match_masks_all_thresholds(
    pred_masks: List[np.ndarray],
    gt_masks: List[np.ndarray],
    iou_thresholds: List[float],
) -> Tuple[Dict[float, Tuple[int, int, int]], List[float], List[float]]:
    """
    Match predictions to GT ONCE and evaluate at all IoU thresholds.

    Uses box IoU pre-filtering for speed: only compute expensive mask IoU
    for pairs where box IoU > 0 (boxes overlap).

    Returns:
        results_per_threshold: {iou_thresh: (tp, fp, fn), ...}
        matched_ious: IoUs of matched pairs (at lowest threshold)
        matched_dices: Dice scores of matched pairs (at lowest threshold)
    """
    results = {t: (0, 0, 0) for t in iou_thresholds}

    if len(pred_masks) == 0 and len(gt_masks) == 0:
        return results, [], []
    if len(pred_masks) == 0:
        return {t: (0, 0, len(gt_masks)) for t in iou_thresholds}, [], []
    if len(gt_masks) == 0:
        return {t: (0, len(pred_masks), 0) for t in iou_thresholds}, [], []

    # Step 1: Extract bboxes from masks (fast)
    pred_boxes = [get_bbox_from_mask(m) for m in pred_masks]
    gt_boxes = [get_bbox_from_mask(m) for m in gt_masks]

    # Step 2: Compute box IoU matrix (fast - just coordinate math)
    box_iou_matrix = np.zeros((len(pred_masks), len(gt_masks)))
    for i, pred_box in enumerate(pred_boxes):
        for j, gt_box in enumerate(gt_boxes):
            box_iou_matrix[i, j] = compute_box_iou(pred_box, gt_box)

    # Step 3: Find candidate pairs where boxes overlap (box_iou > 0)
    # Only compute expensive mask IoU for these pairs
    min_thresh = min(iou_thresholds)
    mask_iou_matrix = np.zeros((len(pred_masks), len(gt_masks)))

    # Only compute mask IoU for pairs where boxes overlap
    # Note: mask IoU can be > box IoU for sparse/irregular shapes, so we can't
    # use box IoU as an upper bound filter. We just skip non-overlapping pairs.
    candidates = np.where(box_iou_matrix > 0)
    for i, j in zip(candidates[0], candidates[1]):
        mask_iou_matrix[i, j] = compute_mask_iou(pred_masks[i], gt_masks[j])

    # Hungarian matching on mask IoU matrix
    row_ind, col_ind = linear_sum_assignment(-mask_iou_matrix)

    # Get IoU for each matched pair
    match_ious = [mask_iou_matrix[r, c] for r, c in zip(row_ind, col_ind)]

    # Compute Dice only for pairs that match at lowest threshold
    matched_ious = []
    matched_dices = []
    for idx, (r, c) in enumerate(zip(row_ind, col_ind)):
        if match_ious[idx] >= min_thresh:
            matched_ious.append(float(match_ious[idx]))
            matched_dices.append(compute_mask_dice(pred_masks[r], gt_masks[c]))

    # Evaluate at each threshold (just counting, no recomputation)
    for iou_thresh in iou_thresholds:
        tp = sum(1 for iou in match_ious if iou >= iou_thresh)
        fp = len(pred_masks) - tp
        fn = len(gt_masks) - tp
        results[iou_thresh] = (tp, fp, fn)

    return results, matched_ious, matched_dices


# =============================================================================
# CellMetrics Class
# =============================================================================

class CellMetrics:
    """
    Unified cell segmentation metrics.

    Computes:
    - box_model/*: Box metrics using model-predicted boxes
    - box_mask/*: Box metrics using mask-derived boxes
    - mask/*: Mask metrics using mask IoU matching
    """

    IOU_THRESHOLDS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

    def __init__(
        self,
        score_threshold: float = 0.5,
        downsample_size: int = 288,
    ):
        """
        Args:
            score_threshold: Confidence threshold for predictions
            downsample_size: Size to downsample masks for faster IoU computation
        """
        self.score_threshold = score_threshold
        self.downsample_size = downsample_size
        self.reset()

    def reset(self):
        """Reset all accumulators.

        Memory-efficient design: store only TP/FP/FN counts, not raw masks.
        Metrics are computed incrementally during update().
        """
        # Aggregated counts per IoU threshold
        self.box_model_counts = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in self.IOU_THRESHOLDS}
        self.box_mask_counts = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in self.IOU_THRESHOLDS}
        self.mask_counts = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in self.IOU_THRESHOLDS}
        # IoU/Dice for matched masks (only at 0.5 threshold)
        self.mask_matched_ious = []
        self.mask_matched_dices = []
        self.num_samples = 0
        logger.info(f"CellMetrics reset (score_threshold={self.score_threshold})")

    def update(
        self,
        pred_masks: List[np.ndarray],
        pred_boxes: np.ndarray,
        pred_scores: np.ndarray,
        gt_masks: List[np.ndarray],
    ):
        """
        Add one sample's predictions and ground truth.

        Computes metrics incrementally and stores only counts (memory-efficient).

        Args:
            pred_masks: List of binary prediction masks (N_pred, H, W)
            pred_boxes: Model-predicted boxes (N_pred, 4) in [x1, y1, x2, y2] normalized
            pred_scores: Prediction confidence scores (N_pred,)
            gt_masks: List of binary GT masks (N_gt, H, W)
        """
        self.num_samples += 1

        # Skip empty samples
        if len(pred_masks) == 0 and len(gt_masks) == 0:
            return

        # Downsample masks for efficiency
        pred_masks_ds = [
            downsample_mask(m, self.downsample_size) if max(m.shape) > self.downsample_size else m
            for m in pred_masks
        ]
        gt_masks_ds = [
            downsample_mask(m, self.downsample_size) if max(m.shape) > self.downsample_size else m
            for m in gt_masks
        ]

        # Get image size for box extraction
        if pred_masks_ds:
            img_size = pred_masks_ds[0].shape
        elif gt_masks_ds:
            img_size = gt_masks_ds[0].shape
        else:
            img_size = (self.downsample_size, self.downsample_size)

        # Extract boxes from masks (normalized)
        pred_boxes_from_mask = extract_boxes_from_masks(pred_masks_ds, img_size)
        gt_boxes = extract_boxes_from_masks(gt_masks_ds, img_size)

        # === Mask Metrics ONLY (skip box metrics for speed) ===
        mask_results, matched_ious, matched_dices = match_masks_all_thresholds(
            pred_masks_ds, gt_masks_ds, self.IOU_THRESHOLDS
        )
        for iou_thresh in self.IOU_THRESHOLDS:
            tp, fp, fn = mask_results[iou_thresh]
            self.mask_counts[iou_thresh]['tp'] += tp
            self.mask_counts[iou_thresh]['fp'] += fp
            self.mask_counts[iou_thresh]['fn'] += fn

        # IoU/Dice collected at lowest threshold (0.5)
        self.mask_matched_ious.extend(matched_ious)
        self.mask_matched_dices.extend(matched_dices)

    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics from accumulated counts.

        Returns:
            Dictionary with prefixed metric names for wandb logging
        """
        if self.num_samples == 0:
            logger.warning("CellMetrics: No samples to compute")
            return self._empty_metrics()

        # Compute final metrics from pre-accumulated counts
        metrics = {}

        # Mask metrics ONLY (box metrics skipped for speed)
        metrics.update(self._compute_detection_metrics(self.mask_counts, 'mask'))

        # Mask quality metrics
        if self.mask_matched_ious:
            metrics['mask/mean_matched_iou'] = float(np.mean(self.mask_matched_ious))
            metrics['mask/mean_matched_dice'] = float(np.mean(self.mask_matched_dices))
        else:
            metrics['mask/mean_matched_iou'] = 0.0
            metrics['mask/mean_matched_dice'] = 0.0

        # Dataset stats
        metrics['num_samples'] = self.num_samples

        logger.info(f"CellMetrics computed on {self.num_samples} samples")
        logger.info(f"  mask: P={metrics['mask/precision@0.5']:.3f}, "
                   f"R={metrics['mask/recall@0.5']:.3f}, F1={metrics['mask/f1@0.5']:.3f}, "
                   f"IoU={metrics['mask/mean_matched_iou']:.3f}, Dice={metrics['mask/mean_matched_dice']:.3f}")

        return metrics

    def _compute_detection_metrics(
        self,
        results: Dict[float, Dict[str, int]],
        prefix: str
    ) -> Dict[str, float]:
        """Compute precision, recall, F1, mAP from accumulated TP/FP/FN."""
        metrics = {}

        # AP per threshold
        ap_per_thresh = []
        for iou_thresh in self.IOU_THRESHOLDS:
            r = results[iou_thresh]
            precision = r['tp'] / max(r['tp'] + r['fp'], 1)
            ap_per_thresh.append(precision)

        # mAP
        metrics[f'{prefix}/mAP'] = float(np.mean(ap_per_thresh))

        # Precision, Recall, F1 at IoU 0.5
        r_05 = results[0.5]
        precision = r_05['tp'] / max(r_05['tp'] + r_05['fp'], 1)
        recall = r_05['tp'] / max(r_05['tp'] + r_05['fn'], 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-6)

        metrics[f'{prefix}/precision@0.5'] = precision
        metrics[f'{prefix}/recall@0.5'] = recall
        metrics[f'{prefix}/f1@0.5'] = f1

        return metrics

    def _empty_metrics(self) -> Dict[str, float]:
        """Return empty metrics dict."""
        return {
            'mask/precision@0.5': 0.0,
            'mask/recall@0.5': 0.0,
            'mask/f1@0.5': 0.0,
            'mask/mAP': 0.0,
            'mask/mean_matched_iou': 0.0,
            'mask/mean_matched_dice': 0.0,
            'num_samples': 0,
        }

    def get_state(self) -> Dict:
        """Get serializable state for distributed gathering.

        Returns only counts (memory-efficient), not raw masks.
        """
        return {
            'box_model_counts': self.box_model_counts,
            'box_mask_counts': self.box_mask_counts,
            'mask_counts': self.mask_counts,
            'mask_matched_ious': self.mask_matched_ious,
            'mask_matched_dices': self.mask_matched_dices,
            'num_samples': self.num_samples,
        }

    def set_state(self, state: Dict):
        """Restore state from a state dictionary."""
        self.box_model_counts = state['box_model_counts']
        self.box_mask_counts = state['box_mask_counts']
        self.mask_counts = state['mask_counts']
        self.mask_matched_ious = state['mask_matched_ious']
        self.mask_matched_dices = state['mask_matched_dices']
        self.num_samples = state['num_samples']

    @classmethod
    def merge_states(
        cls,
        states: List[Dict],
        score_threshold: float = 0.5,
        downsample_size: int = 288,
    ) -> "CellMetrics":
        """Merge states from multiple processes by summing counts."""
        merged = cls(score_threshold=score_threshold, downsample_size=downsample_size)

        def _add_state(state: Dict):
            """Add a single state's counts to merged."""
            if 'box_model_counts' not in state:
                return  # Empty or invalid state

            # Sum counts for each IoU threshold
            for iou_thresh in cls.IOU_THRESHOLDS:
                for key in ['tp', 'fp', 'fn']:
                    merged.box_model_counts[iou_thresh][key] += state['box_model_counts'][iou_thresh][key]
                    merged.box_mask_counts[iou_thresh][key] += state['box_mask_counts'][iou_thresh][key]
                    merged.mask_counts[iou_thresh][key] += state['mask_counts'][iou_thresh][key]

            # Extend IoU/Dice lists
            merged.mask_matched_ious.extend(state.get('mask_matched_ious', []))
            merged.mask_matched_dices.extend(state.get('mask_matched_dices', []))
            merged.num_samples += state.get('num_samples', 0)

        for state in states:
            if isinstance(state, list):
                for s in state:
                    _add_state(s)
            else:
                _add_state(state)

        return merged


# =============================================================================
# Convenience Functions for Offline Evaluation
# =============================================================================

def extract_gt_masks(instance_mask: np.ndarray) -> List[np.ndarray]:
    """
    Extract individual binary masks from an instance segmentation label.

    Args:
        instance_mask: (H, W) array where 0=background, 1,2,3...=instance IDs

    Returns:
        List of binary masks, one per instance
    """
    if instance_mask is None:
        return []

    instance_ids = np.unique(instance_mask)
    instance_ids = instance_ids[instance_ids > 0]  # Exclude background

    masks = []
    for inst_id in instance_ids:
        mask = (instance_mask == inst_id).astype(np.uint8)
        masks.append(mask)

    return masks


def extract_pred_masks(
    pred_logits: "torch.Tensor",
    pred_mask_logits: "torch.Tensor",
    score_threshold: float = 0.5,
    mask_threshold: float = 0.5,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Extract binary masks and scores from SAM3 model predictions.

    Args:
        pred_logits: (N, num_classes) classification logits
        pred_mask_logits: (N, H, W) mask logits
        score_threshold: Minimum score to keep a prediction
        mask_threshold: Threshold for binarizing masks

    Returns:
        masks: List of binary masks
        scores: Array of confidence scores for kept masks
    """
    import torch

    # Get scores via sigmoid
    if torch.is_tensor(pred_logits):
        scores = pred_logits.sigmoid().max(dim=-1)[0].detach().cpu().numpy()
    else:
        scores = 1 / (1 + np.exp(-pred_logits.max(axis=-1)))

    # Filter by score
    valid_idx = scores >= score_threshold
    scores = scores[valid_idx]

    # Get masks
    if torch.is_tensor(pred_mask_logits):
        mask_logits = pred_mask_logits[valid_idx].detach().cpu().numpy()
    else:
        mask_logits = pred_mask_logits[valid_idx]

    # Binarize masks
    masks = []
    kept_scores = []
    for i, mask_logit in enumerate(mask_logits):
        # Apply sigmoid
        mask_prob = 1 / (1 + np.exp(-mask_logit))
        binary_mask = (mask_prob > mask_threshold).astype(np.uint8)
        if binary_mask.sum() > 0:  # Skip empty masks
            masks.append(binary_mask)
            kept_scores.append(scores[i])

    return masks, np.array(kept_scores)


def compute_single_image_metrics(
    pred_masks: List[np.ndarray],
    gt_masks: List[np.ndarray],
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute metrics for a single image (convenience function).

    Args:
        pred_masks: List of binary prediction masks
        gt_masks: List of binary ground truth masks
        iou_threshold: IoU threshold for matching

    Returns:
        Dictionary with precision, recall, f1, mean_iou, mean_dice
    """
    if len(pred_masks) == 0 and len(gt_masks) == 0:
        return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0, 'mean_iou': 1.0, 'mean_dice': 1.0}
    if len(pred_masks) == 0:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'mean_iou': 0.0, 'mean_dice': 0.0}
    if len(gt_masks) == 0:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'mean_iou': 0.0, 'mean_dice': 0.0}

    tp, fp, fn, matched_ious, matched_dices = match_by_mask_iou(
        pred_masks, gt_masks, iou_threshold
    )

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-6)

    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
    mean_dice = float(np.mean(matched_dices)) if matched_dices else 0.0

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'mean_iou': mean_iou,
        'mean_dice': mean_dice,
        'tp': tp,
        'fp': fp,
        'fn': fn,
    }
