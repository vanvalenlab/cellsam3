"""
CellSAM3 Operations - Core box and mask operations.

This module provides the canonical implementations of geometric operations
used across metrics, postprocessing, and inference.

Box Operations:
    get_bbox_from_mask - Extract bounding box from binary mask
    compute_box_overlap - Check if two boxes overlap (boolean)
    compute_box_iou - Compute IoU between two boxes
    compute_box_iou_matrix - Compute pairwise IoU matrix (vectorized)
    extract_boxes_from_masks - Extract boxes from list of masks

Mask Operations:
    compute_mask_iou - Compute IoU between two binary masks
    compute_mask_dice - Compute Dice score between two binary masks
    compute_mask_iou_matrix - Compute pairwise mask IoU matrix
    labeled_mask_iou_matrix - Compute IoU using confusion matrix (for labeled masks)
    fill_mask_holes - Fill holes in binary mask
"""

from .box_ops import (
    get_bbox_from_mask,
    compute_box_overlap,
    compute_box_iou,
    compute_box_iou_matrix,
    boxes_overlap_matrix,
    extract_boxes_from_masks,
)

from .mask_ops import (
    compute_mask_iou,
    compute_mask_dice,
    compute_mask_iou_matrix,
    labeled_mask_iou_matrix,
    fill_mask_holes,
    masks_to_labeled,
    labeled_to_masks,
)

__all__ = [
    # Box operations
    "get_bbox_from_mask",
    "compute_box_overlap",
    "compute_box_iou",
    "compute_box_iou_matrix",
    "boxes_overlap_matrix",
    "extract_boxes_from_masks",
    # Mask operations
    "compute_mask_iou",
    "compute_mask_dice",
    "compute_mask_iou_matrix",
    "labeled_mask_iou_matrix",
    "fill_mask_holes",
    "masks_to_labeled",
    "labeled_to_masks",
]
