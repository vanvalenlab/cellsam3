"""
CellSAM3 Postprocessing - Mask postprocessing for inference outputs.

Operations:
1. Fill holes in individual masks
2. Remove overlapping masks (IoU > threshold) - keep higher confidence
3. Remove small fragments (area < min_area)
4. Remove large outliers (area > max_area)
5. Filter by solidity (remove irregular shapes)
6. Filter by intensity (remove low-signal detections)
7. Smooth boundaries (morphological operations)

Usage:
    from postprocessing import postprocess_predictions

    # After model inference - basic postprocessing
    masks, scores = postprocess_predictions(
        masks=pred_masks,      # List of binary (H, W) arrays
        scores=pred_scores,    # (N,) confidence scores
        fill_holes=True,
        iou_threshold=0.5
    )

    # Advanced postprocessing with size filtering
    masks, scores = postprocess_predictions_advanced(
        masks=pred_masks,
        scores=pred_scores,
        image=input_image,     # For intensity filtering
        min_area=100,
        max_area=50000,
        min_solidity=0.7,
    )
"""

import numpy as np
from scipy.ndimage import binary_fill_holes, binary_opening, binary_closing
from scipy.ndimage import binary_erosion, binary_dilation, distance_transform_edt
from skimage.measure import regionprops, label
from skimage.morphology import disk, remove_small_objects
from skimage.segmentation import watershed
from typing import List, Tuple, Optional
import cv2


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


def compute_mask_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """Compute IoU between two binary masks."""
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """
    Fill holes in a binary mask.

    Args:
        mask: Binary mask (H, W), dtype uint8 or bool

    Returns:
        Mask with holes filled, same dtype as input
    """
    input_dtype = mask.dtype
    filled = binary_fill_holes(mask.astype(bool))
    return filled.astype(input_dtype)


def remove_overlapping_masks(
    masks: List[np.ndarray],
    scores: np.ndarray,
    iou_threshold: float = 0.5
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Remove overlapping masks, keeping higher confidence predictions.

    Uses greedy algorithm: sort by score, keep mask if it doesn't overlap
    significantly with any already-kept mask.

    Args:
        masks: List of binary masks (H, W)
        scores: Confidence scores (N,)
        iou_threshold: IoU threshold above which masks are considered overlapping

    Returns:
        kept_masks: List of non-overlapping masks
        kept_scores: Corresponding scores
    """
    if len(masks) == 0:
        return [], np.array([])

    if len(masks) == 1:
        return masks, scores

    # Sort by score (descending)
    sorted_idx = np.argsort(scores)[::-1]

    # Pre-compute bounding boxes for efficient filtering
    boxes = [get_bbox_from_mask(m) for m in masks]

    kept_indices = []

    for idx in sorted_idx:
        mask = masks[idx]
        box = boxes[idx]

        # Check against all kept masks
        should_keep = True
        for kept_idx in kept_indices:
            kept_box = boxes[kept_idx]

            # Skip expensive IoU if boxes don't overlap
            if not compute_box_overlap(box, kept_box):
                continue

            # Compute mask IoU
            iou = compute_mask_iou(mask, masks[kept_idx])
            if iou > iou_threshold:
                should_keep = False
                break

        if should_keep:
            kept_indices.append(idx)

    kept_masks = [masks[i] for i in kept_indices]
    kept_scores = scores[kept_indices]

    return kept_masks, kept_scores


def postprocess_predictions(
    masks: List[np.ndarray],
    scores: np.ndarray,
    fill_holes: bool = True,
    remove_overlaps: bool = True,
    iou_threshold: float = 0.5
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Postprocess model predictions.

    Args:
        masks: List of binary masks (H, W)
        scores: Confidence scores (N,)
        fill_holes: Whether to fill holes in masks
        remove_overlaps: Whether to remove overlapping masks
        iou_threshold: IoU threshold for overlap removal

    Returns:
        processed_masks: List of processed masks
        processed_scores: Corresponding scores
    """
    if len(masks) == 0:
        return [], np.array([])

    # Ensure scores is numpy array
    scores = np.asarray(scores)

    # Step 1: Fill holes
    if fill_holes:
        masks = [fill_mask_holes(m) for m in masks]

    # Step 2: Remove overlaps
    if remove_overlaps:
        masks, scores = remove_overlapping_masks(masks, scores, iou_threshold)

    return masks, scores


# =============================================================================
# NEW POSTPROCESSING FUNCTIONS - Address specific failure modes
# =============================================================================

def get_mask_properties(mask: np.ndarray) -> dict:
    """
    Compute morphological properties of a binary mask.

    Args:
        mask: Binary mask (H, W)

    Returns:
        Dictionary with area, solidity, circularity, eccentricity, etc.
    """
    props = {
        'area': 0,
        'solidity': 0.0,
        'circularity': 0.0,
        'eccentricity': 0.0,
        'perimeter': 0.0,
        'equivalent_diameter': 0.0,
    }

    # Label the mask (should be single connected component)
    labeled = label(mask.astype(bool))
    regions = regionprops(labeled)

    if len(regions) == 0:
        return props

    # Take largest region if multiple
    region = max(regions, key=lambda r: r.area)

    props['area'] = region.area
    props['solidity'] = region.solidity if region.area > 0 else 0.0
    props['eccentricity'] = region.eccentricity if hasattr(region, 'eccentricity') else 0.0
    props['perimeter'] = region.perimeter if hasattr(region, 'perimeter') else 0.0
    props['equivalent_diameter'] = region.equivalent_diameter if hasattr(region, 'equivalent_diameter') else 0.0

    # Circularity = 4*pi*area / perimeter^2 (1.0 = perfect circle)
    if props['perimeter'] > 0:
        props['circularity'] = 4 * np.pi * props['area'] / (props['perimeter'] ** 2)

    return props


def remove_small_masks(
    masks: List[np.ndarray],
    scores: np.ndarray,
    min_area: int = 100
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Remove masks smaller than minimum area.

    Fixes: Small fragment false positives

    Args:
        masks: List of binary masks (H, W)
        scores: Confidence scores (N,)
        min_area: Minimum area in pixels

    Returns:
        Filtered masks and scores
    """
    if len(masks) == 0:
        return [], np.array([])

    kept_masks = []
    kept_indices = []

    for i, mask in enumerate(masks):
        area = np.sum(mask > 0)
        if area >= min_area:
            kept_masks.append(mask)
            kept_indices.append(i)

    kept_scores = scores[kept_indices] if kept_indices else np.array([])
    return kept_masks, kept_scores


def remove_large_masks(
    masks: List[np.ndarray],
    scores: np.ndarray,
    max_area: int = 50000
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Remove masks larger than maximum area.

    Fixes: Merged cells / abnormally large predictions

    Args:
        masks: List of binary masks (H, W)
        scores: Confidence scores (N,)
        max_area: Maximum area in pixels

    Returns:
        Filtered masks and scores
    """
    if len(masks) == 0:
        return [], np.array([])

    kept_masks = []
    kept_indices = []

    for i, mask in enumerate(masks):
        area = np.sum(mask > 0)
        if area <= max_area:
            kept_masks.append(mask)
            kept_indices.append(i)

    kept_scores = scores[kept_indices] if kept_indices else np.array([])
    return kept_masks, kept_scores


def filter_by_solidity(
    masks: List[np.ndarray],
    scores: np.ndarray,
    min_solidity: float = 0.7
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Remove masks with low solidity (irregular shapes).

    Solidity = area / convex_hull_area. Low solidity indicates fragmented
    or highly irregular shapes that are likely false positives.

    Fixes: Irregular/fragmented masks, non-cellular structures

    Args:
        masks: List of binary masks (H, W)
        scores: Confidence scores (N,)
        min_solidity: Minimum solidity (0-1), higher = more regular

    Returns:
        Filtered masks and scores
    """
    if len(masks) == 0:
        return [], np.array([])

    kept_masks = []
    kept_indices = []

    for i, mask in enumerate(masks):
        props = get_mask_properties(mask)
        if props['solidity'] >= min_solidity:
            kept_masks.append(mask)
            kept_indices.append(i)

    kept_scores = scores[kept_indices] if kept_indices else np.array([])
    return kept_masks, kept_scores


def filter_by_circularity(
    masks: List[np.ndarray],
    scores: np.ndarray,
    min_circularity: float = 0.3
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Remove highly elongated or irregular masks.

    Circularity = 4*pi*area / perimeter^2. Low circularity indicates
    elongated or complex shapes.

    Fixes: Elongated fragments, fibrous structure false positives

    Args:
        masks: List of binary masks (H, W)
        scores: Confidence scores (N,)
        min_circularity: Minimum circularity (0-1)

    Returns:
        Filtered masks and scores
    """
    if len(masks) == 0:
        return [], np.array([])

    kept_masks = []
    kept_indices = []

    for i, mask in enumerate(masks):
        props = get_mask_properties(mask)
        if props['circularity'] >= min_circularity:
            kept_masks.append(mask)
            kept_indices.append(i)

    kept_scores = scores[kept_indices] if kept_indices else np.array([])
    return kept_masks, kept_scores


def filter_by_intensity(
    masks: List[np.ndarray],
    scores: np.ndarray,
    image: np.ndarray,
    min_mean_intensity: float = 0.1,
    channel: Optional[int] = None
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Remove masks in low-signal regions.

    Computes mean intensity within each mask and removes those below threshold.

    Fixes: False positives in dark/background regions

    Args:
        masks: List of binary masks (H, W)
        scores: Confidence scores (N,)
        image: Input image (H, W, C) or (C, H, W) or (H, W)
        min_mean_intensity: Minimum mean intensity (0-1 range)
        channel: Specific channel to use, or None for average

    Returns:
        Filtered masks and scores
    """
    if len(masks) == 0:
        return [], np.array([])

    # Normalize image format
    img = image.copy()
    if img.ndim == 3:
        if img.shape[0] <= 4:  # (C, H, W)
            img = np.transpose(img, (1, 2, 0))
        if channel is not None:
            img = img[:, :, channel]
        else:
            img = np.mean(img, axis=-1)

    # Normalize intensity to [0, 1]
    img_min, img_max = img.min(), img.max()
    if img_max > img_min:
        img = (img - img_min) / (img_max - img_min)

    kept_masks = []
    kept_indices = []

    for i, mask in enumerate(masks):
        mask_pixels = img[mask > 0]
        if len(mask_pixels) > 0:
            mean_intensity = np.mean(mask_pixels)
            if mean_intensity >= min_mean_intensity:
                kept_masks.append(mask)
                kept_indices.append(i)

    kept_scores = scores[kept_indices] if kept_indices else np.array([])
    return kept_masks, kept_scores


def smooth_mask_boundaries(
    mask: np.ndarray,
    kernel_size: int = 3,
    iterations: int = 1
) -> np.ndarray:
    """
    Smooth mask boundaries using morphological operations.

    Applies opening (remove small protrusions) then closing (fill small gaps).
    Uses padding to prevent edge artifacts.

    Fixes: Jagged/irregular boundaries

    Args:
        mask: Binary mask (H, W)
        kernel_size: Size of morphological kernel
        iterations: Number of iterations

    Returns:
        Smoothed mask
    """
    input_dtype = mask.dtype
    mask_bool = mask.astype(bool)

    # Create disk structuring element
    selem = disk(kernel_size)

    # Pad mask to prevent edge artifacts from morphological operations
    # Pad with the edge values (reflect) to preserve edge mask regions
    pad_size = kernel_size + iterations
    mask_padded = np.pad(mask_bool, pad_size, mode='edge')

    # Opening removes small protrusions
    smoothed = binary_opening(mask_padded, structure=selem, iterations=iterations)

    # Closing fills small gaps
    smoothed = binary_closing(smoothed, structure=selem, iterations=iterations)

    # Remove padding
    smoothed = smoothed[pad_size:-pad_size, pad_size:-pad_size]

    return smoothed.astype(input_dtype)


def smooth_masks(
    masks: List[np.ndarray],
    kernel_size: int = 3
) -> List[np.ndarray]:
    """
    Smooth boundaries of all masks.

    Args:
        masks: List of binary masks (H, W)
        kernel_size: Size of morphological kernel

    Returns:
        List of smoothed masks
    """
    return [smooth_mask_boundaries(m, kernel_size) for m in masks]


def erode_mask_boundaries(
    mask: np.ndarray,
    erosion_pixels: int = 2
) -> np.ndarray:
    """
    Erode mask boundaries to reduce boundary bleeding.

    Shrinks masks slightly to pull boundaries away from neighboring cells.

    Fixes: Boundary bleeding / over-extension

    Args:
        mask: Binary mask (H, W)
        erosion_pixels: Number of pixels to erode

    Returns:
        Eroded mask
    """
    if erosion_pixels <= 0:
        return mask

    input_dtype = mask.dtype
    mask_bool = mask.astype(bool)

    selem = disk(erosion_pixels)
    eroded = binary_erosion(mask_bool, structure=selem)

    return eroded.astype(input_dtype)


def erode_masks(
    masks: List[np.ndarray],
    erosion_pixels: int = 2
) -> List[np.ndarray]:
    """
    Erode boundaries of all masks.

    Args:
        masks: List of binary masks (H, W)
        erosion_pixels: Number of pixels to erode

    Returns:
        List of eroded masks (empty masks removed)
    """
    eroded = []
    for m in masks:
        e = erode_mask_boundaries(m, erosion_pixels)
        if np.sum(e) > 0:  # Keep non-empty masks
            eroded.append(e)
    return eroded


def split_merged_cells(
    mask: np.ndarray,
    min_distance: int = 10,
    threshold_ratio: float = 0.5
) -> List[np.ndarray]:
    """
    Split merged cells using watershed on distance transform.

    Useful when multiple cells are predicted as a single mask.

    Fixes: Merged cells / under-segmentation

    Args:
        mask: Binary mask (H, W) potentially containing multiple cells
        min_distance: Minimum distance between cell centers
        threshold_ratio: Threshold for seed detection (0-1)

    Returns:
        List of individual cell masks
    """
    from scipy.ndimage import maximum_filter, generate_binary_structure

    if np.sum(mask) == 0:
        return []

    mask_bool = mask.astype(bool)

    # Compute distance transform
    distance = distance_transform_edt(mask_bool)

    # Local maxima detection
    neighborhood = generate_binary_structure(2, 2)
    local_max = maximum_filter(distance, footprint=neighborhood) == distance

    # Threshold to get seed regions
    threshold = threshold_ratio * distance.max()
    seeds = local_max & (distance > threshold)

    # Label seeds
    seed_labels, num_seeds = label(seeds, return_num=True)

    if num_seeds <= 1:
        # Single cell or couldn't split
        return [mask]

    # Watershed
    watershed_labels = watershed(-distance, seed_labels, mask=mask_bool)

    # Extract individual masks
    individual_masks = []
    for i in range(1, num_seeds + 1):
        cell_mask = (watershed_labels == i).astype(mask.dtype)
        if np.sum(cell_mask) > 0:
            individual_masks.append(cell_mask)

    return individual_masks


def remove_border_masks(
    masks: List[np.ndarray],
    scores: np.ndarray,
    border_width: int = 5,
    min_border_fraction: float = 0.3
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Remove masks that are mostly on the image border.

    Cells touching borders are often partial/incomplete.

    Args:
        masks: List of binary masks (H, W)
        scores: Confidence scores (N,)
        border_width: Width of border region in pixels
        min_border_fraction: Fraction of mask on border to trigger removal

    Returns:
        Filtered masks and scores
    """
    if len(masks) == 0:
        return [], np.array([])

    h, w = masks[0].shape
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:border_width, :] = True
    border_mask[-border_width:, :] = True
    border_mask[:, :border_width] = True
    border_mask[:, -border_width:] = True

    kept_masks = []
    kept_indices = []

    for i, mask in enumerate(masks):
        mask_bool = mask > 0
        total_area = np.sum(mask_bool)
        border_area = np.sum(mask_bool & border_mask)

        if total_area > 0:
            border_fraction = border_area / total_area
            if border_fraction < min_border_fraction:
                kept_masks.append(mask)
                kept_indices.append(i)

    kept_scores = scores[kept_indices] if kept_indices else np.array([])
    return kept_masks, kept_scores


# =============================================================================
# ADVANCED POSTPROCESSING PIPELINE
# =============================================================================

def postprocess_predictions_advanced(
    masks: List[np.ndarray],
    scores: np.ndarray,
    image: Optional[np.ndarray] = None,
    # Hole filling
    fill_holes: bool = True,
    # Boundary smoothing
    smooth_boundaries: bool = True,
    smooth_kernel_size: int = 3,
    # Size filtering
    min_area: int = 100,
    max_area: Optional[int] = None,  # None = disabled
    # Shape filtering
    min_solidity: float = 0.7,
    min_circularity: Optional[float] = None,  # None = disabled
    # Intensity filtering (requires image)
    min_mean_intensity: Optional[float] = None,  # None = disabled
    intensity_channel: Optional[int] = None,
    # Boundary erosion
    erosion_pixels: int = 0,  # 0 = disabled
    # Border removal
    remove_border: bool = False,
    border_width: int = 5,
    # Overlap removal
    remove_overlaps: bool = True,
    iou_threshold: float = 0.5,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Advanced postprocessing pipeline with all operations.

    Pipeline order:
    1. Fill holes
    2. Smooth boundaries
    3. Remove small masks
    4. Remove large masks
    5. Filter by solidity
    6. Filter by circularity (optional)
    7. Filter by intensity (optional, requires image)
    8. Erode boundaries (optional)
    9. Remove border masks (optional)
    10. Remove overlaps

    Args:
        masks: List of binary masks (H, W)
        scores: Confidence scores (N,)
        image: Input image for intensity filtering (optional)
        fill_holes: Whether to fill holes
        smooth_boundaries: Whether to smooth boundaries
        smooth_kernel_size: Kernel size for smoothing
        min_area: Minimum area (pixels)
        max_area: Maximum area (pixels)
        min_solidity: Minimum solidity (0-1)
        min_circularity: Minimum circularity (0-1, None=disabled)
        min_mean_intensity: Minimum mean intensity (0-1, None=disabled)
        intensity_channel: Channel for intensity filtering
        erosion_pixels: Erosion amount (0=disabled)
        remove_border: Whether to remove border masks
        border_width: Border width for removal
        remove_overlaps: Whether to remove overlapping masks
        iou_threshold: IoU threshold for overlap removal

    Returns:
        Processed masks and scores
    """
    if len(masks) == 0:
        return [], np.array([])

    scores = np.asarray(scores)

    # 1. Fill holes
    if fill_holes:
        masks = [fill_mask_holes(m) for m in masks]

    # 2. Smooth boundaries
    if smooth_boundaries:
        masks = smooth_masks(masks, smooth_kernel_size)

    # 3. Remove small masks
    if min_area > 0:
        masks, scores = remove_small_masks(masks, scores, min_area)

    # 4. Remove large masks
    if max_area is not None:
        masks, scores = remove_large_masks(masks, scores, max_area)

    # 5. Filter by solidity
    if min_solidity > 0:
        masks, scores = filter_by_solidity(masks, scores, min_solidity)

    # 6. Filter by circularity (optional)
    if min_circularity is not None and min_circularity > 0:
        masks, scores = filter_by_circularity(masks, scores, min_circularity)

    # 7. Filter by intensity (optional)
    if min_mean_intensity is not None and image is not None:
        masks, scores = filter_by_intensity(
            masks, scores, image, min_mean_intensity, intensity_channel
        )

    # 8. Erode boundaries (optional)
    if erosion_pixels > 0:
        masks = erode_masks(masks, erosion_pixels)
        # Scores unchanged, but some masks may be removed if empty

    # 9. Remove border masks (optional)
    if remove_border:
        masks, scores = remove_border_masks(masks, scores, border_width)

    # 10. Remove overlaps
    if remove_overlaps:
        masks, scores = remove_overlapping_masks(masks, scores, iou_threshold)

    return masks, scores
