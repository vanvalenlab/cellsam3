"""
Cell Segmentation Metrics Meter for SAM3 Training.

Computes instance segmentation metrics using bounding boxes:
- mAP (mean Average Precision) at IoU thresholds 0.5:0.95
- Precision @ IoU 0.5
- Recall @ IoU 0.5
- F1 Score @ IoU 0.5

Supports two modes for predicted boxes:
- Model-predicted boxes (default)
- Boxes extracted from predicted masks (more accurate if masks are better calibrated)
"""

import logging
import numpy as np
import torch
from typing import Dict, List, Optional
from sam3.train.utils.distributed import (
    all_gather,
    is_main_process,
    get_rank,
)


def extract_boxes_from_masks(masks, image_size=None, normalized=True):
    """
    Extract bounding boxes from binary masks.

    Args:
        masks: Binary masks of shape (N, H, W) as numpy array or torch tensor
        image_size: Optional (H, W) tuple for normalization. If None, uses mask shape.
        normalized: If True, return boxes in [0, 1] range. If False, return pixel coords.

    Returns:
        boxes: Array of shape (N, 4) in [x1, y1, x2, y2] format
    """
    if masks is None or len(masks) == 0:
        return np.array([]).reshape(0, 4)

    # Convert to numpy if needed
    if torch.is_tensor(masks):
        masks = masks.detach().cpu().numpy()

    # Ensure binary
    masks = (masks > 0.5).astype(np.uint8)

    h, w = masks.shape[1], masks.shape[2]
    if image_size is None:
        image_size = (h, w)

    boxes = []
    for mask in masks:
        # Find non-zero pixels
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)

        if not rows.any() or not cols.any():
            # Empty mask - use zero box
            boxes.append([0, 0, 0, 0])
            continue

        y1, y2 = np.where(rows)[0][[0, -1]]
        x1, x2 = np.where(cols)[0][[0, -1]]

        # Convert to x1, y1, x2, y2 format (add 1 to x2, y2 for exclusive bound)
        x2 += 1
        y2 += 1

        if normalized:
            # Normalize to [0, 1]
            x1 = x1 / w
            y1 = y1 / h
            x2 = x2 / w
            y2 = y2 / h

        boxes.append([x1, y1, x2, y2])

    return np.array(boxes, dtype=np.float32)


def compute_box_iou(box1, box2):
    """
    Compute IoU between two bounding boxes.

    Args:
        box1: Bounding box in format [x1, y1, x2, y2]
        box2: Bounding box in format [x1, y1, x2, y2]

    Returns:
        IoU score (float)
    """
    # Compute intersection coordinates
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])

    # Compute intersection area
    if x2_inter < x1_inter or y2_inter < y1_inter:
        return 0.0

    inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)

    # Compute areas of both boxes
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    # Compute union area
    union_area = box1_area + box2_area - inter_area

    if union_area == 0:
        return 0.0

    return inter_area / union_area


def match_predictions_to_gt(pred_boxes, pred_scores, gt_boxes, iou_threshold=0.5):
    """
    Match predicted boxes to ground truth boxes using greedy matching.

    Args:
        pred_boxes: List of predicted bounding boxes [[x1, y1, x2, y2], ...]
        pred_scores: List of prediction scores (confidence)
        gt_boxes: List of ground truth bounding boxes [[x1, y1, x2, y2], ...]
        iou_threshold: IoU threshold for matching

    Returns:
        tp: Number of true positives
        fp: Number of false positives
        fn: Number of false negatives
        matched_ious: List of IoUs for matched predictions
    """
    if len(pred_boxes) == 0 and len(gt_boxes) == 0:
        return 0, 0, 0, []

    if len(pred_boxes) == 0:
        return 0, 0, len(gt_boxes), []

    if len(gt_boxes) == 0:
        return 0, len(pred_boxes), 0, []

    # Sort predictions by score (descending)
    sorted_indices = np.argsort(pred_scores)[::-1]
    pred_boxes = [pred_boxes[i] for i in sorted_indices]
    pred_scores = [pred_scores[i] for i in sorted_indices]

    # Compute IoU matrix
    iou_matrix = np.zeros((len(pred_boxes), len(gt_boxes)))
    for i, pred_box in enumerate(pred_boxes):
        for j, gt_box in enumerate(gt_boxes):
            iou_matrix[i, j] = compute_box_iou(pred_box, gt_box)

    # Greedy matching (sort by IoU)
    matched_preds = set()
    matched_gts = set()
    matched_ious = []

    # Match predictions to GTs in order of IoU
    for pred_idx in range(len(pred_boxes)):
        best_gt_idx = -1
        best_iou = iou_threshold

        for gt_idx in range(len(gt_boxes)):
            if gt_idx in matched_gts:
                continue

            if iou_matrix[pred_idx, gt_idx] > best_iou:
                best_iou = iou_matrix[pred_idx, gt_idx]
                best_gt_idx = gt_idx

        if best_gt_idx != -1:
            matched_preds.add(pred_idx)
            matched_gts.add(best_gt_idx)
            matched_ious.append(best_iou)

    tp = len(matched_preds)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - len(matched_gts)

    return tp, fp, fn, matched_ious


class CellSegmentationMetrics:
    """
    Meter for computing instance segmentation metrics for cell segmentation.

    Compatible with SAM3 trainer's meter interface.

    Supports two modes for predicted boxes:
    - use_boxes_from_masks=False (default): Use model-predicted boxes directly
    - use_boxes_from_masks=True: Extract boxes from predicted masks (recommended
      if mask predictions are better calibrated than box predictions)
    """

    def __init__(
        self,
        iou_thresholds: Optional[List[float]] = None,
        confidence_threshold: float = 0.5,
        use_boxes_from_masks: bool = False,
    ):
        """
        Initialize metrics meter.

        Args:
            iou_thresholds: IoU thresholds for mAP computation (default: 0.5:0.95:0.05)
            confidence_threshold: Confidence threshold for predictions
            use_boxes_from_masks: If True, extract boxes from pred_masks instead of
                using pred_boxes. This can give more accurate metrics if the mask
                predictions are better calibrated than box predictions.
        """
        if iou_thresholds is None:
            # COCO standard: 0.5, 0.55, 0.6, ..., 0.95
            self.iou_thresholds = np.arange(0.5, 1.0, 0.05)
        else:
            self.iou_thresholds = np.array(iou_thresholds)

        self.confidence_threshold = confidence_threshold
        self.use_boxes_from_masks = use_boxes_from_masks
        self.reset()

    def reset(self):
        """Reset accumulated predictions and ground truth."""
        self.predictions = []
        self.ground_truths = []
        logging.info("CellSegmentationMetrics: Reset")

    def update(
        self,
        find_stages=None,
        find_metadatas=None,
        model=None,
        batch=None,
        key=None,
    ):
        """
        Update metrics with batch predictions.

        Args:
            find_stages: Model output stages
            find_metadatas: Metadata for each sample
            model: The model instance
            batch: Input batch data
            key: Dataset key
        """
        # Extract predictions from model output
        # SAM3 output is a list of stage outputs; we use the last stage
        last_stage = find_stages[-1] if isinstance(find_stages, list) else find_stages

        # Get predicted boxes and scores from SAM3 output
        if 'pred_logits' not in last_stage or 'pred_boxes' not in last_stage:
            logging.warning(f"Missing required keys in SAM3 output. Available keys: {last_stage.keys()}")
            return

        pred_logits = last_stage['pred_logits']  # (B, N_pred, num_classes)
        pred_boxes = last_stage['pred_boxes']  # (B, N_pred, 4) in format [cx, cy, w, h]

        # Get masks if using boxes from masks
        pred_masks = None
        if self.use_boxes_from_masks:
            if 'pred_masks' in last_stage and last_stage['pred_masks'] is not None:
                pred_masks = last_stage['pred_masks']  # (B, N_pred, H, W)
            else:
                logging.warning("use_boxes_from_masks=True but pred_masks not found, falling back to pred_boxes")

        # Compute scores from logits (SAM3 uses sigmoid for binary classification)
        pred_scores = pred_logits.sigmoid().max(dim=-1)[0]  # (B, N_pred)

        # Get ground truth boxes from batch
        gt_boxes_list = []

        if hasattr(batch, 'find_targets'):
            for target in batch.find_targets:
                if isinstance(target, dict) and 'boxes' in target:
                    gt_boxes_list.append(target['boxes'])
                elif hasattr(target, 'boxes'):
                    # SAM3 uses 'boxes' attribute for ground truth boxes
                    gt_boxes_list.append(target.boxes)

        # Convert to numpy and accumulate per-image
        batch_size = pred_boxes.shape[0] if torch.is_tensor(pred_boxes) else len(pred_boxes)

        for i in range(batch_size):
            # Get predictions for this image
            img_pred_scores = pred_scores[i] if torch.is_tensor(pred_scores) else pred_scores

            # Convert scores to numpy (handle BFloat16 by converting to float32 first)
            if torch.is_tensor(img_pred_scores):
                img_pred_scores = img_pred_scores.detach().float().cpu().numpy()

            # Filter by confidence threshold
            valid_idx = img_pred_scores >= self.confidence_threshold

            # Get boxes - either from masks or from model predictions
            if pred_masks is not None:
                # Extract boxes from masks
                img_pred_masks = pred_masks[i] if pred_masks.dim() == 4 else pred_masks
                if torch.is_tensor(img_pred_masks):
                    # Apply sigmoid and threshold to get binary masks
                    img_pred_masks = (img_pred_masks.sigmoid() > 0.5).detach().cpu().numpy()

                # Filter masks by confidence
                img_pred_masks = img_pred_masks[valid_idx]

                # Extract boxes from masks (already in [x1, y1, x2, y2] normalized format)
                img_pred_boxes = extract_boxes_from_masks(img_pred_masks, normalized=True)
            else:
                # Use model-predicted boxes
                img_pred_boxes = pred_boxes[i] if torch.is_tensor(pred_boxes) else pred_boxes
                if torch.is_tensor(img_pred_boxes):
                    img_pred_boxes = img_pred_boxes.detach().float().cpu().numpy()

                # Filter by confidence
                img_pred_boxes = img_pred_boxes[valid_idx]

                # Convert boxes from [cx, cy, w, h] to [x1, y1, x2, y2]
                if len(img_pred_boxes) > 0:
                    cx, cy, w, h = img_pred_boxes[:, 0], img_pred_boxes[:, 1], img_pred_boxes[:, 2], img_pred_boxes[:, 3]
                    x1 = cx - w / 2
                    y1 = cy - h / 2
                    x2 = cx + w / 2
                    y2 = cy + h / 2
                    img_pred_boxes = np.stack([x1, y1, x2, y2], axis=1)

            # Filter scores
            img_pred_scores = img_pred_scores[valid_idx]

            # Get GT boxes for this image
            if i < len(gt_boxes_list):
                img_gt_boxes = gt_boxes_list[i]
                if torch.is_tensor(img_gt_boxes):
                    img_gt_boxes = img_gt_boxes.detach().float().cpu().numpy()

                # Convert GT boxes from [cx, cy, w, h] to [x1, y1, x2, y2]
                if img_gt_boxes is not None and len(img_gt_boxes) > 0:
                    cx, cy, w, h = img_gt_boxes[:, 0], img_gt_boxes[:, 1], img_gt_boxes[:, 2], img_gt_boxes[:, 3]
                    x1 = cx - w / 2
                    y1 = cy - h / 2
                    x2 = cx + w / 2
                    y2 = cy + h / 2
                    img_gt_boxes = np.stack([x1, y1, x2, y2], axis=1)
            else:
                img_gt_boxes = None

            # Store
            self.predictions.append({
                'boxes': [img_pred_boxes[j] for j in range(len(img_pred_boxes))],
                'scores': img_pred_scores.tolist() if hasattr(img_pred_scores, 'tolist') else img_pred_scores,
            })

            self.ground_truths.append({
                'boxes': [img_gt_boxes[j] for j in range(len(img_gt_boxes))] if img_gt_boxes is not None and len(img_gt_boxes) > 0 else [],
            })

    def compute_synced(self):
        """
        Compute metrics with distributed synchronization.

        Returns:
            Dictionary of metrics
        """
        # Gather predictions and ground truth from all processes
        all_predictions = all_gather(self.predictions, force_cpu=True)
        all_ground_truths = all_gather(self.ground_truths, force_cpu=True)

        # Flatten lists
        all_predictions = [item for sublist in all_predictions for item in sublist]
        all_ground_truths = [item for sublist in all_ground_truths for item in sublist]

        if not is_main_process():
            return {}

        logging.info(f"CellSegmentationMetrics: Computing metrics on {len(all_predictions)} images")

        # Compute metrics
        metrics = self._compute_metrics(all_predictions, all_ground_truths)

        return metrics

    def compute(self):
        """Compute metrics without synchronization (for single process)."""
        if not is_main_process():
            return {"": 0.0}

        return self._compute_metrics(self.predictions, self.ground_truths)

    def _compute_metrics(self, predictions, ground_truths):
        """
        Compute all metrics from accumulated predictions and ground truth.

        Args:
            predictions: List of prediction dicts
            ground_truths: List of ground truth dicts

        Returns:
            Dictionary of metrics
        """
        if len(predictions) == 0 or len(ground_truths) == 0:
            logging.warning("No predictions or ground truths to evaluate")
            return {"mAP": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

        # Log dataset statistics
        total_pred_boxes = sum(len(p['boxes']) for p in predictions)
        total_gt_boxes = sum(len(g['boxes']) for g in ground_truths)
        logging.info(f"Computing metrics: {len(predictions)} images, {total_pred_boxes} total predictions, {total_gt_boxes} total GT boxes")

        # Compute precision-recall for each IoU threshold
        ap_per_threshold = []

        for iou_thresh in self.iou_thresholds:
            tp_total = 0
            fp_total = 0
            fn_total = 0

            for pred, gt in zip(predictions, ground_truths):
                tp, fp, fn, _ = match_predictions_to_gt(
                    pred['boxes'],
                    pred['scores'],
                    gt['boxes'],
                    iou_threshold=iou_thresh,
                )
                tp_total += tp
                fp_total += fp
                fn_total += fn

            # Compute precision and recall
            precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
            recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0

            # AP is precision (simplified, assuming single threshold)
            ap_per_threshold.append(precision)

        # mAP is average over all IoU thresholds
        mAP = np.mean(ap_per_threshold)

        # Compute precision, recall, F1 at IoU 0.5
        tp_total_05 = 0
        fp_total_05 = 0
        fn_total_05 = 0

        for pred, gt in zip(predictions, ground_truths):
            tp, fp, fn, _ = match_predictions_to_gt(
                pred['boxes'],
                pred['scores'],
                gt['boxes'],
                iou_threshold=0.5,
            )
            tp_total_05 += tp
            fp_total_05 += fp
            fn_total_05 += fn

        precision_05 = tp_total_05 / (tp_total_05 + fp_total_05) if (tp_total_05 + fp_total_05) > 0 else 0.0
        recall_05 = tp_total_05 / (tp_total_05 + fn_total_05) if (tp_total_05 + fn_total_05) > 0 else 0.0
        f1_05 = 2 * (precision_05 * recall_05) / (precision_05 + recall_05) if (precision_05 + recall_05) > 0 else 0.0

        metrics = {
            "mAP": mAP,
            "mAP_50": ap_per_threshold[0],  # AP @ IoU 0.5
            "mAP_75": ap_per_threshold[5] if len(ap_per_threshold) > 5 else 0.0,  # AP @ IoU 0.75
            "precision_05": precision_05,
            "recall_05": recall_05,
            "f1_05": f1_05,
        }

        logging.info(f"CellSegmentationMetrics results: mAP={mAP:.4f}, P@0.5={precision_05:.4f}, R@0.5={recall_05:.4f}, F1@0.5={f1_05:.4f}")

        return metrics

    @property
    def is_better(self):
        """Define how to compare metrics for checkpointing (higher mAP is better)."""
        return lambda new, old: new > old
