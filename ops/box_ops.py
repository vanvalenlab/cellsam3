"""
Box operations for CellSAM3.

Provides functions for bounding box manipulation, IoU computation, and
extraction from masks. All boxes use [x1, y1, x2, y2] format.
"""

import numpy as np
from typing import Tuple, List, Union


def get_bbox_from_mask(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """
    Get bounding box [x1, y1, x2, y2] from binary mask.

    Args:
        mask: Binary mask (H, W), any dtype that can be cast to bool

    Returns:
        Tuple (x1, y1, x2, y2) with exclusive upper bounds.
        Returns (0, 0, 0, 0) for empty masks.
    """
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not np.any(rows) or not np.any(cols):
        return (0, 0, 0, 0)
    y1, y2 = np.where(rows)[0][[0, -1]]
    x1, x2 = np.where(cols)[0][[0, -1]]
    return (int(x1), int(y1), int(x2 + 1), int(y2 + 1))


def compute_box_overlap(
    box1: Tuple[int, int, int, int],
    box2: Tuple[int, int, int, int],
) -> bool:
    """
    Check if two boxes overlap.

    Args:
        box1: First box as (x1, y1, x2, y2)
        box2: Second box as (x1, y1, x2, y2)

    Returns:
        True if boxes overlap, False otherwise
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    return not (x2_1 <= x1_2 or x2_2 <= x1_1 or y2_1 <= y1_2 or y2_2 <= y1_1)


def compute_box_iou(
    box1: Union[np.ndarray, Tuple],
    box2: Union[np.ndarray, Tuple],
) -> float:
    """
    Compute IoU between two boxes in [x1, y1, x2, y2] format.

    Args:
        box1: First box as array or tuple (x1, y1, x2, y2)
        box2: Second box as array or tuple (x1, y1, x2, y2)

    Returns:
        IoU value in [0, 1]
    """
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


def compute_box_iou_matrix(
    boxes1: np.ndarray,
    boxes2: np.ndarray,
) -> np.ndarray:
    """
    Compute pairwise box IoU matrix using vectorized operations.

    This is ~10x faster than nested loops for N, M > 100.

    Args:
        boxes1: (N, 4) array of boxes in [x1, y1, x2, y2] format
        boxes2: (M, 4) array of boxes in [x1, y1, x2, y2] format

    Returns:
        (N, M) IoU matrix where iou[i, j] = IoU(boxes1[i], boxes2[j])
    """
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)

    boxes1 = np.asarray(boxes1, dtype=np.float32)
    boxes2 = np.asarray(boxes2, dtype=np.float32)

    # Compute intersection coordinates
    # boxes1[:, None, :] broadcasts to (N, 1, 4)
    # boxes2[None, :, :] broadcasts to (1, M, 4)
    x1_inter = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])  # (N, M)
    y1_inter = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2_inter = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2_inter = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])

    # Compute intersection area (clamp to 0 for non-overlapping)
    inter_width = np.maximum(0, x2_inter - x1_inter)
    inter_height = np.maximum(0, y2_inter - y1_inter)
    inter_area = inter_width * inter_height  # (N, M)

    # Compute areas
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])  # (N,)
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])  # (M,)

    # Compute union
    union_area = area1[:, None] + area2[None, :] - inter_area  # (N, M)

    # Compute IoU (avoid division by zero)
    iou = np.where(union_area > 0, inter_area / union_area, 0.0)

    return iou.astype(np.float32)


def extract_boxes_from_masks(
    masks: List[np.ndarray],
    image_size: Tuple[int, int],
    normalized: bool = True,
) -> np.ndarray:
    """
    Extract bounding boxes from a list of binary masks.

    Args:
        masks: List of binary masks, each (H, W)
        image_size: (height, width) of the image
        normalized: If True, normalize boxes to [0, 1] range

    Returns:
        (N, 4) array of boxes in [x1, y1, x2, y2] format
    """
    if not masks:
        return np.array([], dtype=np.float32).reshape(0, 4)

    h, w = image_size
    boxes = []

    for mask in masks:
        bbox = get_bbox_from_mask(mask)
        x1, y1, x2, y2 = bbox

        if normalized:
            boxes.append([x1 / w, y1 / h, x2 / w, y2 / h])
        else:
            boxes.append([x1, y1, x2, y2])

    return np.array(boxes, dtype=np.float32)


def boxes_overlap_matrix(
    boxes1: np.ndarray,
    boxes2: np.ndarray,
) -> np.ndarray:
    """
    Compute boolean overlap matrix between two sets of boxes.

    Faster than computing full IoU when you only need to know if boxes overlap.

    Args:
        boxes1: (N, 4) array of boxes in [x1, y1, x2, y2] format
        boxes2: (M, 4) array of boxes in [x1, y1, x2, y2] format

    Returns:
        (N, M) boolean matrix where overlap[i, j] = True if boxes overlap
    """
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=bool)

    boxes1 = np.asarray(boxes1, dtype=np.float32)
    boxes2 = np.asarray(boxes2, dtype=np.float32)

    # Check for non-overlap conditions
    # boxes don't overlap if:
    # - box1's right edge is left of box2's left edge (x2_1 <= x1_2)
    # - box2's right edge is left of box1's left edge (x2_2 <= x1_1)
    # - same for y axis

    no_overlap = (
        (boxes1[:, None, 2] <= boxes2[None, :, 0]) |  # box1 left of box2
        (boxes2[None, :, 2] <= boxes1[:, None, 0]) |  # box2 left of box1
        (boxes1[:, None, 3] <= boxes2[None, :, 1]) |  # box1 above box2
        (boxes2[None, :, 3] <= boxes1[:, None, 1])    # box2 above box1
    )

    return ~no_overlap
