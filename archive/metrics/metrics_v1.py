#!/usr/bin/env python3
"""
CellSAM3 Instance Segmentation Metrics

Deepcell-style metrics with optimizations:
- Bounding box overlap filtering before mask IoU (skip non-overlapping pairs)
- Use SAM3's native 288x288 output for fast metrics (only downsample GT)
- Hungarian matching with scipy.optimize.linear_sum_assignment

Usage:
    from metrics import InstanceSegmentationMetrics

    metrics = InstanceSegmentationMetrics(downsample_size=288)
    for pred_masks, gt_masks in dataloader:
        metrics.update(pred_masks, gt_masks)
    results = metrics.compute()
"""

from typing import Dict, List, Tuple, Optional
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import zoom


# =============================================================================
# Core Metric Functions
# =============================================================================

def downsample_mask(mask: np.ndarray, target_size: int = 288) -> np.ndarray:
    """Downsample a mask to target size using nearest-neighbor interpolation.

    Args:
        mask: Binary mask array (H, W)
        target_size: Target size for the larger dimension

    Returns:
        Downsampled binary mask
    """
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


def get_bbox_from_mask(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Get bounding box [x1, y1, x2, y2] from binary mask."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not np.any(rows) or not np.any(cols):
        return (0, 0, 0, 0)
    y1, y2 = np.where(rows)[0][[0, -1]]
    x1, x2 = np.where(cols)[0][[0, -1]]
    return (int(x1), int(y1), int(x2 + 1), int(y2 + 1))


def compute_box_overlap(box1: Tuple, box2: Tuple) -> bool:
    """Check if two boxes overlap."""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    return not (x2_1 <= x1_2 or x2_2 <= x1_1 or y2_1 <= y1_2 or y2_2 <= y1_1)


def match_instances_hungarian(
    pred_masks: List[np.ndarray],
    gt_masks: List[np.ndarray],
    pred_boxes: Optional[List[Tuple]] = None,
    gt_boxes: Optional[List[Tuple]] = None,
    iou_threshold: float = 0.5
) -> Tuple[List[Tuple[int, int]], int, int, List[float]]:
    """
    Match predicted instances to ground truth using Hungarian algorithm.

    Uses bounding box overlap to skip expensive mask IoU computation for
    non-overlapping pairs (deepcell-style optimization).

    Args:
        pred_masks: List of binary prediction masks
        gt_masks: List of binary ground truth masks
        pred_boxes: Optional precomputed bboxes for predictions
        gt_boxes: Optional precomputed bboxes for ground truth
        iou_threshold: Minimum IoU for a valid match

    Returns:
        matches: List of (pred_idx, gt_idx) pairs
        fp: Number of false positives
        fn: Number of false negatives
        matched_ious: IoU values for matched pairs
    """
    if len(pred_masks) == 0 and len(gt_masks) == 0:
        return [], 0, 0, []
    if len(pred_masks) == 0:
        return [], 0, len(gt_masks), []
    if len(gt_masks) == 0:
        return [], len(pred_masks), 0, []

    # Get bboxes if not provided
    if pred_boxes is None:
        pred_boxes = [get_bbox_from_mask(m) for m in pred_masks]
    if gt_boxes is None:
        gt_boxes = [get_bbox_from_mask(m) for m in gt_masks]

    # Compute IoU matrix - only for overlapping boxes (deepcell optimization)
    iou_matrix = np.zeros((len(pred_masks), len(gt_masks)))
    for i, (pred, pred_box) in enumerate(zip(pred_masks, pred_boxes)):
        for j, (gt, gt_box) in enumerate(zip(gt_masks, gt_boxes)):
            # Only compute mask IoU if boxes overlap
            if compute_box_overlap(pred_box, gt_box):
                iou_matrix[i, j] = compute_mask_iou(pred, gt)

    # Hungarian matching (maximize IoU = minimize negative IoU)
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)

    # Filter matches by IoU threshold
    matches = []
    matched_ious = []
    for r, c in zip(row_ind, col_ind):
        if iou_matrix[r, c] >= iou_threshold:
            matches.append((r, c))
            matched_ious.append(float(iou_matrix[r, c]))

    matched_preds = set(m[0] for m in matches)
    matched_gts = set(m[1] for m in matches)

    fp = len(pred_masks) - len(matched_preds)
    fn = len(gt_masks) - len(matched_gts)

    return matches, fp, fn, matched_ious


# =============================================================================
# Instance Extraction Functions
# =============================================================================

def extract_instance_masks(
    pred_masks: "torch.Tensor",
    pred_scores: "torch.Tensor",
    score_threshold: float = 0.1,
    mask_threshold: float = 0.5
) -> List[np.ndarray]:
    """Extract binary instance masks from SAM3 predictions.

    Args:
        pred_masks: Tensor of shape [num_queries, H, W]
        pred_scores: Tensor of shape [num_queries]
        score_threshold: Minimum score to keep a prediction
        mask_threshold: Threshold for binarizing mask probabilities

    Returns:
        List of binary masks as numpy arrays
    """
    import torch

    if pred_masks is None or len(pred_masks) == 0:
        return []

    # Convert to numpy
    if torch.is_tensor(pred_masks):
        pred_masks = pred_masks.detach().float().cpu().numpy()
    if torch.is_tensor(pred_scores):
        pred_scores = pred_scores.detach().float().cpu().numpy()

    # Filter by score
    valid_idx = pred_scores >= score_threshold
    pred_masks = pred_masks[valid_idx]

    # Binarize masks
    binary_masks = []
    for mask in pred_masks:
        # Apply sigmoid if needed (check if values are logits)
        if mask.min() < 0 or mask.max() > 1:
            mask = 1 / (1 + np.exp(-mask))
        binary_mask = (mask > mask_threshold).astype(np.uint8)
        if binary_mask.sum() > 0:  # Skip empty masks
            binary_masks.append(binary_mask)

    return binary_masks


def extract_gt_instance_masks(gt_mask: np.ndarray) -> List[np.ndarray]:
    """Extract individual instance masks from instance segmentation label.

    Args:
        gt_mask: Instance segmentation mask where 0=background, 1,2,3...=instances

    Returns:
        List of binary masks, one per instance
    """
    if gt_mask is None:
        return []

    instance_ids = np.unique(gt_mask)
    instance_ids = instance_ids[instance_ids > 0]  # Exclude background

    masks = []
    for inst_id in instance_ids:
        mask = (gt_mask == inst_id).astype(np.uint8)
        masks.append(mask)

    return masks


# =============================================================================
# Metrics Class with Accumulator Pattern
# =============================================================================

class InstanceSegmentationMetrics:
    """Compute AP, precision, recall, IoU, Dice for instance segmentation.

    Uses accumulator pattern (update/compute) for distributed training:
    - Each rank calls update() with local predictions
    - States are gathered with get_state() / merge_states()
    - compute() produces final metrics from merged state

    Example:
        metrics = InstanceSegmentationMetrics()
        for pred, gt in dataloader:
            metrics.update(pred, gt)
        results = metrics.compute()
    """

    DEFAULT_IOU_THRESHOLDS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

    def __init__(
        self,
        iou_thresholds: Optional[List[float]] = None,
        downsample_size: int = 288,
    ):
        """Initialize metrics computer.

        Args:
            iou_thresholds: IoU thresholds for AP computation (default: COCO-style 0.5:0.95:0.05)
            downsample_size: Size to downsample masks for faster IoU (default: 288 = SAM3 native)
        """
        self.iou_thresholds = iou_thresholds or self.DEFAULT_IOU_THRESHOLDS
        self.downsample_size = downsample_size
        self.reset()

    def reset(self):
        """Reset all accumulators for a new epoch."""
        self.results_per_threshold = {
            t: {'tp': 0, 'fp': 0, 'fn': 0} for t in self.iou_thresholds
        }
        self.matched_ious: List[float] = []
        self.matched_dices: List[float] = []
        self.num_samples = 0
        self.total_pred = 0
        self.total_gt = 0

    def update(
        self,
        pred_masks: List[np.ndarray],
        gt_masks: List[np.ndarray],
        pred_boxes: Optional[List[Tuple]] = None,
        gt_boxes: Optional[List[Tuple]] = None,
    ):
        """Add one sample's predictions and ground truth to accumulators.

        Args:
            pred_masks: List of binary prediction masks (already at target resolution)
            gt_masks: List of binary ground truth masks (will be downsampled if needed)
            pred_boxes: Optional precomputed bboxes for predictions
            gt_boxes: Optional precomputed bboxes for ground truth
        """
        # Downsample masks if needed
        pred_masks_ds = [
            downsample_mask(m, self.downsample_size) if max(m.shape) > self.downsample_size else m
            for m in pred_masks
        ]
        gt_masks_ds = [
            downsample_mask(m, self.downsample_size) if max(m.shape) > self.downsample_size else m
            for m in gt_masks
        ]

        # Compute bboxes on downsampled masks
        if pred_boxes is None:
            pred_boxes = [get_bbox_from_mask(m) for m in pred_masks_ds]
        if gt_boxes is None:
            gt_boxes = [get_bbox_from_mask(m) for m in gt_masks_ds]

        self.num_samples += 1
        self.total_pred += len(pred_masks)
        self.total_gt += len(gt_masks)

        # Compute metrics at each IoU threshold
        for iou_thresh in self.iou_thresholds:
            matches, fp, fn, match_ious = match_instances_hungarian(
                pred_masks_ds, gt_masks_ds,
                pred_boxes=pred_boxes,
                gt_boxes=gt_boxes,
                iou_threshold=iou_thresh
            )
            self.results_per_threshold[iou_thresh]['tp'] += len(matches)
            self.results_per_threshold[iou_thresh]['fp'] += fp
            self.results_per_threshold[iou_thresh]['fn'] += fn

            # Collect IoUs and Dices for matched pairs (at threshold 0.5)
            if iou_thresh == 0.5:
                self.matched_ious.extend(match_ious)
                for pred_idx, gt_idx in matches:
                    dice = compute_mask_dice(pred_masks_ds[pred_idx], gt_masks_ds[gt_idx])
                    self.matched_dices.append(dice)

    def compute(self) -> Dict[str, float]:
        """Compute final metrics from accumulated results.

        Returns:
            Dictionary with metrics:
            - mAP: Mean AP across IoU thresholds (COCO-style)
            - AP@0.50, AP@0.75: AP at specific thresholds
            - precision@0.5, recall@0.5, f1@0.5: P/R/F1 at IoU 0.5
            - mean_matched_iou, mean_matched_dice: Quality of matched predictions
            - num_samples, total_predictions, total_gt_instances: Dataset stats
        """
        metrics = {}

        # AP per threshold
        ap_per_thresh = []
        for iou_thresh in self.iou_thresholds:
            r = self.results_per_threshold[iou_thresh]
            precision = r['tp'] / max(r['tp'] + r['fp'], 1)
            ap_per_thresh.append(precision)
            metrics[f'AP@{iou_thresh:.2f}'] = precision

        # mAP (COCO-style: average over thresholds)
        metrics['mAP'] = float(np.mean(ap_per_thresh))
        metrics['AP@0.50'] = ap_per_thresh[0]
        metrics['AP@0.75'] = ap_per_thresh[5] if len(ap_per_thresh) > 5 else 0.0

        # Precision, Recall, F1 at IoU 0.5
        r_05 = self.results_per_threshold[0.5]
        precision_05 = r_05['tp'] / max(r_05['tp'] + r_05['fp'], 1)
        recall_05 = r_05['tp'] / max(r_05['tp'] + r_05['fn'], 1)
        f1_05 = 2 * precision_05 * recall_05 / max(precision_05 + recall_05, 1e-6)

        metrics['precision@0.5'] = precision_05
        metrics['recall@0.5'] = recall_05
        metrics['f1@0.5'] = f1_05

        # Mask quality for matched pairs
        if self.matched_ious:
            metrics['mean_matched_iou'] = float(np.mean(self.matched_ious))
            metrics['mean_matched_dice'] = float(np.mean(self.matched_dices))
        else:
            metrics['mean_matched_iou'] = 0.0
            metrics['mean_matched_dice'] = 0.0

        # Dataset statistics
        metrics['num_samples'] = self.num_samples
        metrics['total_predictions'] = self.total_pred
        metrics['total_gt_instances'] = self.total_gt
        metrics['avg_pred_per_image'] = self.total_pred / max(self.num_samples, 1)
        metrics['avg_gt_per_image'] = self.total_gt / max(self.num_samples, 1)

        return metrics

    def get_state(self) -> Dict:
        """Get serializable state for distributed gathering.

        Returns:
            Dictionary containing all accumulator state
        """
        return {
            'results_per_threshold': self.results_per_threshold,
            'matched_ious': self.matched_ious,
            'matched_dices': self.matched_dices,
            'num_samples': self.num_samples,
            'total_pred': self.total_pred,
            'total_gt': self.total_gt,
        }

    def set_state(self, state: Dict):
        """Restore state from a state dictionary."""
        self.results_per_threshold = state['results_per_threshold']
        self.matched_ious = state['matched_ious']
        self.matched_dices = state['matched_dices']
        self.num_samples = state['num_samples']
        self.total_pred = state['total_pred']
        self.total_gt = state['total_gt']

    @classmethod
    def merge_states(cls, states: List[Dict], iou_thresholds: Optional[List[float]] = None) -> "InstanceSegmentationMetrics":
        """Merge states from multiple processes into a single metrics object.

        Args:
            states: List of state dicts from get_state() across processes
            iou_thresholds: IoU thresholds (uses default if not provided)

        Returns:
            New InstanceSegmentationMetrics with merged state
        """
        if not states:
            return cls(iou_thresholds=iou_thresholds)

        # Flatten nested lists (gather_object returns [[state1], [state2], ...])
        flat_states = []
        for s in states:
            if isinstance(s, list):
                flat_states.extend(s)
            else:
                flat_states.append(s)

        if not flat_states:
            return cls(iou_thresholds=iou_thresholds)

        # Determine thresholds from first state
        thresholds = list(flat_states[0]['results_per_threshold'].keys())
        merged = cls(iou_thresholds=thresholds)

        # Merge all states
        for state in flat_states:
            # Merge per-threshold results
            for t in thresholds:
                if t in state['results_per_threshold']:
                    merged.results_per_threshold[t]['tp'] += state['results_per_threshold'][t]['tp']
                    merged.results_per_threshold[t]['fp'] += state['results_per_threshold'][t]['fp']
                    merged.results_per_threshold[t]['fn'] += state['results_per_threshold'][t]['fn']

            # Merge lists
            merged.matched_ious.extend(state.get('matched_ious', []))
            merged.matched_dices.extend(state.get('matched_dices', []))

            # Merge counters
            merged.num_samples += state.get('num_samples', 0)
            merged.total_pred += state.get('total_pred', 0)
            merged.total_gt += state.get('total_gt', 0)

        return merged
