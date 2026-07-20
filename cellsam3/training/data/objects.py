"""Instance mask -> per-object bboxes, binary masks and RLE.

THIS IS WHY dataset_zarr.py WAS NOT DELETABLE.
These functions lived inside `dataset_zarr.py`, a module named after a storage format the
live path does not use. `dataset_scaleinv.py` — the loader that IS live — imported its whole
object back-end from there. Object extraction is not a property of how bytes are stored.
"""

from typing import Any, Dict, List, Optional, Tuple

import os

import cv2
import numpy as np
import pycocotools.mask as mask_utils
import torch
from scipy import ndimage



def extract_objects(
    instance_mask: np.ndarray,
    min_mask_area: int,
    max_objects_per_image: int,
) -> List[Tuple[np.ndarray, np.ndarray, int]]:
    """
    Extract bounding boxes and individual binary masks from an instance mask.

    Connected-component analysis splits disconnected regions sharing an id and
    keeps the largest component. Mirrors
    ``CellSAM3FlatDataset.extract_bboxes_and_masks`` so the two datasets behave
    identically.

    Args:
        instance_mask: (H, W) where 0=background, 1,2,3...=object IDs
        min_mask_area: Minimum mask area in pixels
        max_objects_per_image: Cap on objects returned per image

    Returns:
        List of (bbox_cxcywh_normalized, binary_mask, object_id) tuples
    """
    objects: List[Tuple[np.ndarray, np.ndarray, int]] = []
    unique_ids = np.unique(instance_mask)
    object_ids = [oid for oid in unique_ids if oid > 0]

    for obj_id in object_ids:
        binary_mask = (instance_mask == obj_id)

        if binary_mask.sum() < min_mask_area:
            continue

        labeled, num_features = ndimage.label(binary_mask)
        if num_features == 0:
            continue

        # Keep the largest connected component.
        component_sizes = [(labeled == i).sum() for i in range(1, num_features + 1)]
        largest_idx = int(np.argmax(component_sizes)) + 1
        if component_sizes[largest_idx - 1] < min_mask_area:
            continue

        binary_mask = (labeled == largest_idx)

        rows, cols = np.where(binary_mask)
        if len(rows) == 0:
            continue

        x1, y1 = cols.min(), rows.min()
        x2, y2 = cols.max() + 1, rows.max() + 1  # half-open, to match find_objects slices

        H, W = binary_mask.shape
        # SAM3 declares this field as normalized CxCyWH -- sam3/model/data_misc.py:
        # "Target boxes in normalized CxCywh format" -- and its Hungarian matcher calls
        # box_cxcywh_to_xyxy() on the target. Emitting XYXY here does not raise; it
        # silently reinterprets (x1,y1,x2,y2) as (cx,cy,w,h) and mangles every box.
        bbox = np.array([
            ((x1 + x2) / 2) / W, ((y1 + y2) / 2) / H,
            (x2 - x1) / W, (y2 - y1) / H,
        ], dtype=np.float32)

        objects.append((bbox, binary_mask, int(obj_id)))

        if len(objects) >= max_objects_per_image:
            break

    return objects


def extract_objects_rle(
    instance_mask: np.ndarray,
    min_mask_area: int,
    max_objects_per_image: int,
) -> List[Tuple[np.ndarray, dict, float, int]]:
    """
    Extract per-object COCO RLE segments + bbox + area in (near) a single pass.

    This is the compact counterpart to ``extract_objects``. Two deliberate
    differences:

      * **Keeps the WHOLE mask** for each instance id -- no connected-component
        split. Disconnected blobs of one cell stay in one RLE (this also drops
        the lossy "largest-component-only" behavior of ``extract_objects``).
      * **Returns RLE dicts** (KB) instead of dense bool masks (up to ~1 MB
        each), so segments ship cheaply across the DataLoader worker boundary.

    Cost is ~O(H*W + sum of bbox areas) instead of O(n_obj * H*W): areas come
    from a single ``bincount``, bounding boxes from a single ``find_objects``,
    and each object's binary mask is built only within its bbox using one reused
    full-frame buffer (so we never allocate H*W per object).

    Args:
        instance_mask: (H, W) int, 0=background, 1,2,3...=object IDs
        min_mask_area: Minimum instance area (pixels) to keep
        max_objects_per_image: Cap on objects returned per image

    Returns:
        List of (bbox_cxcywh_normalized float32[4], rle_dict, area_float, obj_id).
        bbox uses exclusive max coords (find_objects convention).
    """
    H, W = instance_mask.shape
    if instance_mask.dtype != np.int32:
        instance_mask = instance_mask.astype(np.int32)

    # Whole-image area per id in one pass.
    counts = np.bincount(instance_mask.reshape(-1))
    # One pass for all bounding boxes; slices[label-1] is the bbox of `label`.
    slices = ndimage.find_objects(instance_mask)

    # One reusable Fortran-ordered buffer; we only touch each object's bbox.
    buf = np.zeros((H, W), dtype=np.uint8, order="F")

    objects: List[Tuple[np.ndarray, dict, float, int]] = []
    for label_idx, sl in enumerate(slices):
        if sl is None:
            continue
        obj_id = label_idx + 1
        area = int(counts[obj_id]) if obj_id < counts.shape[0] else 0
        if area < min_mask_area:
            continue

        # Build this id's binary mask only within its bbox, encode, then reset.
        sub = (instance_mask[sl] == obj_id).astype(np.uint8)
        buf[sl] = sub
        rle = mask_utils.encode(np.asfortranarray(buf))
        buf[sl] = 0  # reset only the touched region for reuse

        # bbox straight from the find_objects slice (no extra scan). Slices are
        # half-open, so (stop - start) is the extent. Normalized CxCyWH per SAM3's
        # Object.bbox contract -- see extract_objects().
        y1, y2 = sl[0].start, sl[0].stop
        x1, x2 = sl[1].start, sl[1].stop
        bbox = np.array([
            ((x1 + x2) / 2) / W, ((y1 + y2) / 2) / H,
            (x2 - x1) / W, (y2 - y1) / H,
        ], dtype=np.float32)

        objects.append((bbox, rle, float(area), int(obj_id)))
        if len(objects) >= max_objects_per_image:
            break

    return objects


def extract_objects_meta(
    instance_mask: np.ndarray,
    min_mask_area: int,
    max_objects_per_image: int,
) -> List[Tuple[np.ndarray, float, int]]:
    """
    Extract per-object (bbox, area, **pixel id**) with no mask materialization.

    This is the lightest extractor -- the same single-pass ``bincount`` (areas) +
    ``find_objects`` (bboxes) as :func:`extract_objects_rle`, but **without the
    ``mask_utils.encode`` step**. It is used by the ``instance_map`` path, where
    the dense per-object mask is reconstructed later as a GPU one-hot
    (``instance_map == pixel_id``), so no per-object encode is needed in the
    worker at all.

    Keeps the WHOLE mask per id (no connected-component split), matching
    ``extract_objects_rle``.

    Returns:
        List of ``(bbox_cxcywh_normalized float32[4], area_float, pixel_id)``.
        ``pixel_id`` is the object's value in ``instance_mask`` (used to rebuild
        the binary mask via equality on GPU).
    """
    H, W = instance_mask.shape
    if instance_mask.dtype != np.int32:
        instance_mask = instance_mask.astype(np.int32)

    counts = np.bincount(instance_mask.reshape(-1))
    slices = ndimage.find_objects(instance_mask)

    objects: List[Tuple[np.ndarray, float, int]] = []
    for label_idx, sl in enumerate(slices):
        if sl is None:
            continue
        obj_id = label_idx + 1
        area = int(counts[obj_id]) if obj_id < counts.shape[0] else 0
        if area < min_mask_area:
            continue

        # Normalized CxCyWH per SAM3's Object.bbox contract -- see extract_objects().
        y1, y2 = sl[0].start, sl[0].stop
        x1, x2 = sl[1].start, sl[1].stop
        bbox = np.array([
            ((x1 + x2) / 2) / W, ((y1 + y2) / 2) / H,
            (x2 - x1) / W, (y2 - y1) / H,
        ], dtype=np.float32)

        objects.append((bbox, float(area), int(obj_id)))
        if len(objects) >= max_objects_per_image:
            break

    return objects


# =============================================================================
# Worker init: avoid thread oversubscription in DataLoader workers
# =============================================================================

def zarr_worker_init(worker_id: int) -> None:
    """
    DataLoader ``worker_init_fn``: pin nested thread pools to 1 thread.

    With N workers each decompressing blosc chunks, letting blosc (and OpenCV)
    spawn their own thread pools causes N x cores contention. Parallelism should
    come from the workers, so cap the nested pools at 1.
    """
    try:
        from numcodecs import blosc
        blosc.set_nthreads(1)
    except Exception:
        pass
    try:
        cv2.setNumThreads(0)
    except Exception:
        pass
    # Keep numpy/BLAS single-threaded per worker as well.
    os.environ.setdefault("OMP_NUM_THREADS", "1")


# =============================================================================
# Zarr Dataset
# =============================================================================
