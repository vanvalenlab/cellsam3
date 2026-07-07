"""
Mask operations for CellSAM3.

Provides functions for mask IoU/Dice computation, hole filling, and
efficient labeled mask matching using confusion matrices.
"""

import numpy as np
from scipy.ndimage import binary_fill_holes
from typing import List, Tuple, Optional

from .box_ops import get_bbox_from_mask, boxes_overlap_matrix


def compute_mask_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """
    Compute IoU between two binary masks.

    Args:
        mask1: First binary mask (H, W)
        mask2: Second binary mask (H, W)

    Returns:
        IoU value in [0, 1]
    """
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def compute_mask_dice(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """
    Compute Dice score between two binary masks.

    Dice = 2 * intersection / (area1 + area2)

    Args:
        mask1: First binary mask (H, W)
        mask2: Second binary mask (H, W)

    Returns:
        Dice score in [0, 1]
    """
    intersection = np.logical_and(mask1, mask2).sum()
    total = mask1.sum() + mask2.sum()
    if total == 0:
        return 0.0
    return float(2 * intersection / total)


def compute_mask_iou_matrix(
    masks1: List[np.ndarray],
    masks2: List[np.ndarray],
    boxes1: Optional[np.ndarray] = None,
    boxes2: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute pairwise mask IoU matrix.

    If boxes are provided, only computes mask IoU for pairs where boxes overlap.
    This provides significant speedup when most box pairs don't overlap.

    Args:
        masks1: List of N binary masks
        masks2: List of M binary masks
        boxes1: Optional (N, 4) boxes for masks1 (will be computed if None)
        boxes2: Optional (M, 4) boxes for masks2 (will be computed if None)

    Returns:
        (N, M) IoU matrix
    """
    n, m = len(masks1), len(masks2)

    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float32)

    # Compute boxes if not provided
    if boxes1 is None:
        boxes1 = np.array([get_bbox_from_mask(mask) for mask in masks1], dtype=np.float32)
    if boxes2 is None:
        boxes2 = np.array([get_bbox_from_mask(mask) for mask in masks2], dtype=np.float32)

    # Get overlap matrix to skip non-overlapping pairs
    overlap = boxes_overlap_matrix(boxes1, boxes2)

    # Compute mask IoU only for overlapping pairs
    iou_matrix = np.zeros((n, m), dtype=np.float32)
    for i in range(n):
        for j in range(m):
            if overlap[i, j]:
                iou_matrix[i, j] = compute_mask_iou(masks1[i], masks2[j])

    return iou_matrix


def labeled_mask_iou_matrix(
    labeled1: np.ndarray,
    labeled2: np.ndarray,
    exclude_background: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute IoU matrix between two labeled masks using confusion matrix.

    This is efficient for computing IoU between all objects in two labeled
    images, especially useful for tile stitching where we have overlap regions.

    From CellSAM wsi.py - uses sklearn confusion matrix for efficiency.

    Args:
        labeled1: (H, W) labeled mask with instance IDs (0=background)
        labeled2: (H, W) labeled mask with instance IDs (0=background)
        exclude_background: If True, exclude background (label 0) from results

    Returns:
        iou_matrix: (N1, N2) IoU values between labels
        labels1: (N1,) unique label IDs from labeled1
        labels2: (N2,) unique label IDs from labeled2

    Example:
        >>> iou_matrix, labels1, labels2 = labeled_mask_iou_matrix(tile_a_labels, tile_b_labels)
        >>> # Find matching pairs with IoU > 0.5
        >>> matches = np.where(iou_matrix > 0.5)
        >>> for i, j in zip(matches[0], matches[1]):
        ...     print(f"Label {labels1[i]} matches {labels2[j]} with IoU {iou_matrix[i,j]:.2f}")
    """
    from sklearn.metrics import confusion_matrix

    # Get unique labels
    labels1_unique = np.unique(labeled1)
    labels2_unique = np.unique(labeled2)

    if exclude_background:
        labels1_unique = labels1_unique[labels1_unique > 0]
        labels2_unique = labels2_unique[labels2_unique > 0]

    if len(labels1_unique) == 0 or len(labels2_unique) == 0:
        return (
            np.zeros((len(labels1_unique), len(labels2_unique)), dtype=np.float32),
            labels1_unique,
            labels2_unique,
        )

    # Compute confusion matrix (intersection counts)
    # Note: confusion_matrix expects flattened arrays
    all_labels = np.union1d(labels1_unique, labels2_unique)
    if exclude_background:
        all_labels = all_labels[all_labels > 0]

    conf_mat = confusion_matrix(
        labeled1.ravel(),
        labeled2.ravel(),
        labels=all_labels,
    )

    # Convert confusion matrix indices to original label indices
    label_to_idx1 = {label: i for i, label in enumerate(all_labels) if label in labels1_unique}
    label_to_idx2 = {label: i for i, label in enumerate(all_labels) if label in labels2_unique}

    # Extract relevant submatrix
    idx1 = [label_to_idx1.get(l) for l in labels1_unique if l in label_to_idx1]
    idx2 = [label_to_idx2.get(l) for l in labels2_unique if l in label_to_idx2]

    if not idx1 or not idx2:
        return (
            np.zeros((len(labels1_unique), len(labels2_unique)), dtype=np.float32),
            labels1_unique,
            labels2_unique,
        )

    intersection = conf_mat[np.ix_(idx1, idx2)].astype(np.float32)

    # Compute areas (sum of rows/cols in full confusion matrix)
    area1 = conf_mat[idx1, :].sum(axis=1, keepdims=True).astype(np.float32)
    area2 = conf_mat[:, idx2].sum(axis=0, keepdims=True).astype(np.float32)

    # Compute union
    union = area1 + area2 - intersection

    # Compute IoU (avoid division by zero)
    iou_matrix = np.where(union > 0, intersection / union, 0.0)

    return iou_matrix, labels1_unique, labels2_unique


def fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """
    Fill holes in a binary mask.

    Uses scipy's binary_fill_holes which fills holes that are completely
    surrounded by foreground pixels.

    Args:
        mask: Binary mask (H, W), dtype uint8 or bool

    Returns:
        Mask with holes filled, same dtype as input
    """
    input_dtype = mask.dtype
    filled = binary_fill_holes(mask.astype(bool))
    return filled.astype(input_dtype)


def masks_to_labeled(
    masks: List[np.ndarray],
    image_shape: Tuple[int, int],
) -> np.ndarray:
    """
    Convert list of binary masks to a labeled image.

    Args:
        masks: List of binary masks, each (H, W)
        image_shape: (height, width) of output image

    Returns:
        (H, W) labeled array where each mask gets a unique ID (1, 2, 3, ...)
    """
    labeled = np.zeros(image_shape, dtype=np.int32)

    for i, mask in enumerate(masks, start=1):
        labeled[mask > 0] = i

    return labeled


def labeled_to_masks(labeled: np.ndarray) -> List[np.ndarray]:
    """
    Convert a labeled image to a list of binary masks.

    Args:
        labeled: (H, W) labeled array where 0=background, 1,2,3...=instance IDs

    Returns:
        List of binary masks, one per instance
    """
    instance_ids = np.unique(labeled)
    instance_ids = instance_ids[instance_ids > 0]  # Exclude background

    masks = []
    for inst_id in instance_ids:
        mask = (labeled == inst_id).astype(np.uint8)
        masks.append(mask)

    return masks
