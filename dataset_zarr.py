"""
CellSAM3 Zarr Dataset: Load cell segmentation data from the compiled_zarr format.

This is the zarr v3 counterpart to ``dataset.py`` (which reads memory-mapped
``.npy`` files). It targets the sharded zarr layout produced by
cellsam-data-utils at ``/data1/cellsam/compiled_zarr/``:

    combined_{split}.zarr/
        images          (N, 3, 1008, 1008) uint8     inner chunk = 1 sample, blosc-zstd
        masks           (N, 1008, 1008)    uint16    inner chunk = 1 sample, blosc-zstd
        dataset_labels  (N,)               str
        label_types     (N,)               str
        cell_counts     (N,)               uint16

Design notes (see also docs / benchmark_dataloader.py):
  * **Fork-safe lazy opening.** The zarr arrays are opened *inside* each
    DataLoader worker on first access, keyed by PID. Opening a zarr handle in
    the parent and inheriting it across ``fork`` corrupts reads / oversubscribes
    threads -- the classic HDF5/zarr fork trap.
  * **One decompress per sample.** The inner chunk is a single sample, so
    ``images[idx]`` reads exactly one blosc-zstd block: no read amplification.
    The per-sample cost is CPU decompression, which parallelizes across workers.
  * **No internal blosc threads.** Use ``worker_init_fn=zarr_worker_init`` so
    each worker pins blosc/cv2 to a single thread; parallelism comes from the
    DataLoader workers, not nested thread pools.

The output is identical to ``dataset.py``: a SAM3 ``Datapoint`` per sample, so
this class is a drop-in replacement for ``CellSAM3Dataset``.
"""

import os
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import cv2
import torch
from scipy import ndimage
import pycocotools.mask as mask_utils

# Reuse the augmentation pipeline and collate from the .npy dataset module.
from dataset import SimpleAugmentation, CellAugmentation, collate_fn  # noqa: F401

# SAM3 imports
from sam3.train.data.sam3_image_dataset import (
    Datapoint,
    FindQueryLoaded,
    Image,
    Object,
    InferenceMetadata,
)
from sam3.train.data.collator import collate_fn_api


# =============================================================================
# Object extraction (instance mask -> bboxes + binary masks)
# =============================================================================

def extract_objects(
    instance_mask: np.ndarray,
    min_mask_area: int,
    max_objects_per_image: int,
) -> List[Tuple[np.ndarray, np.ndarray, int]]:
    """
    Extract bounding boxes and individual binary masks from an instance mask.

    Connected-component analysis splits disconnected regions sharing an id and
    keeps the largest component. Mirrors
    ``CellSAM3Dataset.extract_bboxes_and_masks`` so the two datasets behave
    identically.

    Args:
        instance_mask: (H, W) where 0=background, 1,2,3...=object IDs
        min_mask_area: Minimum mask area in pixels
        max_objects_per_image: Cap on objects returned per image

    Returns:
        List of (bbox_xyxy_normalized, binary_mask, object_id) tuples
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
        x2, y2 = cols.max(), rows.max()

        H, W = binary_mask.shape
        bbox = np.array([x1 / W, y1 / H, x2 / W, y2 / H], dtype=np.float32)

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
        List of (bbox_xyxy_normalized float32[4], rle_dict, area_float, obj_id).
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

        # bbox straight from the find_objects slice (no extra scan).
        y1, y2 = sl[0].start, sl[0].stop
        x1, x2 = sl[1].start, sl[1].stop
        bbox = np.array([x1 / W, y1 / H, x2 / W, y2 / H], dtype=np.float32)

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
        List of ``(bbox_xyxy_normalized float32[4], area_float, pixel_id)``.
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

        y1, y2 = sl[0].start, sl[0].stop
        x1, x2 = sl[1].start, sl[1].stop
        bbox = np.array([x1 / W, y1 / H, x2 / W, y2 / H], dtype=np.float32)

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

class CellSAM3ZarrDataset(torch.utils.data.Dataset):
    """
    Dataset for the compiled_zarr (zarr v3, sharded) cell segmentation format.

    Drop-in replacement for ``CellSAM3Dataset`` that reads zarr instead of .npy.
    Returns SAM3 ``Datapoint`` objects.

    Args:
        data_dir: Directory containing ``{prefix}_{split}.zarr`` groups
            (e.g. ``/data1/cellsam/compiled_zarr``).
        split: "train", "val", or "test".
        prefix: Group filename prefix (default "combined" ->
            ``combined_train.zarr``).
        text_prompt: Fallback query text when ``use_label_types=False``.
        max_objects_per_image: Cap on objects per image.
        min_mask_area: Minimum instance area (pixels) to keep.
        image_size: Target (H, W). Source is 1008x1008; set equal to source to
            skip resizing.
        apply_augmentation: Enable augmentation.
        augmentation_type: "simple" (rot/flip) or "advanced" (full pipeline).
        use_label_types: Use per-sample ``label_types`` as the query text.
        segment_format: ``"dense"`` (per-object bool masks; legacy, heavy IPC)
            or ``"rle"`` (COCO RLE dicts; whole-mask, no connected-component
            split; compact IPC). With ``"rle"`` the consumer must decode the
            segments to dense before the mask loss (done trainer-side / on GPU).
        norm_mean / norm_std: SAM3 normalization (expects 0.5 / 0.5).
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        prefix: str = "combined",
        text_prompt: str = "wholecell",
        max_objects_per_image: int = 256,
        min_mask_area: int = 100,
        image_size: Tuple[int, int] = (1024, 1024),
        apply_augmentation: bool = False,
        augmentation_type: str = "simple",
        use_label_types: bool = False,
        segment_format: str = "dense",
        norm_mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        norm_std: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.prefix = prefix
        self.text_prompt = text_prompt
        self.max_objects_per_image = max_objects_per_image
        self.min_mask_area = min_mask_area
        self.image_size = tuple(image_size)
        self.use_label_types = use_label_types
        if segment_format not in ("dense", "rle", "instance_map"):
            raise ValueError(
                "segment_format must be 'dense', 'rle', or 'instance_map', "
                f"got {segment_format!r}"
            )
        # 'dense':        per-object bool masks (legacy, heavy IPC).
        # 'rle':          COCO RLE dicts, whole-mask, no CC split (compact IPC,
        #                 ~150-260 ms/sample CPU decode trainer-side).
        # 'instance_map': ship the uint16 instance map (~4 MB) + per-object pixel
        #                 ids; expand to dense one-hot on GPU (~18 ms/sample,
        #                 ~14x cheaper than RLE decode). Whole-mask, no CC split.
        self.segment_format = segment_format

        self.zarr_path = self.data_dir / f"{prefix}_{split}.zarr"
        if not self.zarr_path.exists():
            raise FileNotFoundError(f"Zarr group not found: {self.zarr_path}")

        # Augmentation
        self.augmentation = None
        if apply_augmentation:
            if augmentation_type == "advanced":
                self.augmentation = CellAugmentation()
            else:
                self.augmentation = SimpleAugmentation()

        # Normalization buffers
        self.norm_mean = torch.tensor(norm_mean, dtype=torch.float32).view(3, 1, 1)
        self.norm_std = torch.tensor(norm_std, dtype=torch.float32).view(3, 1, 1)

        # Read shapes/metadata once in the parent (cheap: only .zarr json), then
        # drop the handles so nothing is inherited across fork.
        g = self._open_group()
        images = g["images"]
        masks = g["masks"]
        assert images.shape[0] == masks.shape[0], "images/masks length mismatch"
        self.num_samples = int(images.shape[0])
        self.source_size = tuple(images.shape[2:])  # (H, W)
        self.images_dtype = images.dtype
        self.masks_dtype = masks.dtype
        if use_label_types and "label_types" not in g.array_keys():
            raise FileNotFoundError(
                f"label_types array not found in {self.zarr_path}; "
                f"set use_label_types=False to use a fixed text_prompt."
            )
        self.needs_resize = self.source_size != self.image_size

        # Per-worker handle cache (keyed by PID for fork safety).
        self._pid: Optional[int] = None
        self._arrays: Optional[Dict[str, Any]] = None

    # -- zarr handle management ------------------------------------------------

    def _open_group(self):
        import zarr
        return zarr.open_group(str(self.zarr_path), mode="r")

    def _get_arrays(self) -> Dict[str, Any]:
        """Return this worker's zarr arrays, (re)opening after a fork."""
        pid = os.getpid()
        if self._pid != pid or self._arrays is None:
            g = self._open_group()
            arrays = {
                "images": g["images"],
                "masks": g["masks"],
            }
            if self.use_label_types:
                arrays["label_types"] = g["label_types"]
            self._arrays = arrays
            self._pid = pid
        return self._arrays

    # -- dataset protocol ------------------------------------------------------

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Datapoint:
        arrays = self._get_arrays()

        # Read one sample (one inner chunk each -> one blosc decompress).
        image_np = np.asarray(arrays["images"][idx])  # (C, H, W) uint8
        mask_np = np.asarray(arrays["masks"][idx])     # (H, W) uint16

        # uint8 [0,255] -> float32 [0,1]
        if image_np.dtype == np.uint8:
            image_np = image_np.astype(np.float32) / 255.0
        elif image_np.dtype != np.float32:
            image_np = image_np.astype(np.float32)
            if image_np.max() > 1.0:
                image_np = image_np / 255.0

        # Instance ids fit in int32 for downstream ops (uint16 -> up to 65535).
        mask_np = mask_np.astype(np.int32)

        # Query text
        if self.use_label_types:
            text_prompt = str(arrays["label_types"][idx])
        else:
            text_prompt = self.text_prompt

        # Resize if requested (image: linear, mask: nearest to preserve ids)
        if self.needs_resize:
            image_hwc = np.transpose(image_np, (1, 2, 0))
            image_hwc = cv2.resize(
                image_hwc, self.image_size[::-1], interpolation=cv2.INTER_LINEAR
            )
            image_np = np.transpose(image_hwc, (2, 0, 1))
            mask_np = cv2.resize(
                mask_np, self.image_size[::-1], interpolation=cv2.INTER_NEAREST
            )

        # Augmentation (expects HWC)
        if self.augmentation is not None:
            image_hwc = np.transpose(image_np, (1, 2, 0))
            image_hwc, mask_np = self.augmentation(image_hwc, mask_np)
            image_np = np.transpose(image_hwc, (2, 0, 1))

        # To tensor + SAM3 normalization ([0,1] -> [-1,1] with 0.5/0.5)
        image_tensor = torch.from_numpy(np.ascontiguousarray(image_np))
        image_tensor = (image_tensor - self.norm_mean) / self.norm_std

        # Extract objects in the requested segment representation.
        sam3_objects = []
        instance_map_tensor = None  # only set for segment_format == "instance_map"
        if self.segment_format == "rle":
            for list_idx, (bbox, rle, area, _oid) in enumerate(
                extract_objects_rle(
                    mask_np, self.min_mask_area, self.max_objects_per_image
                )
            ):
                sam3_objects.append(
                    Object(
                        bbox=torch.from_numpy(bbox),
                        area=area,
                        segment=rle,  # COCO RLE dict (decode to dense at loss time)
                        object_id=list_idx,
                        frame_index=0,
                        is_crowd=False,
                    )
                )
        elif self.segment_format == "instance_map":
            # No per-object mask is materialized here. We keep the whole instance
            # map and each object's pixel id; the dense one-hot is rebuilt on GPU
            # trainer-side (instance_map == pixel_id). See collate_fn_api_onehot.
            for list_idx, (bbox, area, pixel_id) in enumerate(
                extract_objects_meta(
                    mask_np, self.min_mask_area, self.max_objects_per_image
                )
            ):
                obj = Object(
                    bbox=torch.from_numpy(bbox),
                    area=area,
                    segment=None,  # rebuilt on GPU from the instance map + pixel id
                    object_id=list_idx,
                    frame_index=0,
                    is_crowd=False,
                )
                # Stash the source pixel id (non-field attr; survives pickling).
                obj._pixel_id = int(pixel_id)
                sam3_objects.append(obj)
            # int32 instance map (ids up to 65535 exceed int16 range).
            instance_map_tensor = torch.from_numpy(np.ascontiguousarray(mask_np))
        else:
            for list_idx, (bbox, binary_mask, _oid) in enumerate(
                extract_objects(
                    mask_np, self.min_mask_area, self.max_objects_per_image
                )
            ):
                sam3_objects.append(
                    Object(
                        bbox=torch.from_numpy(bbox),
                        area=float(binary_mask.sum()),
                        segment=torch.from_numpy(np.ascontiguousarray(binary_mask)),
                        object_id=list_idx,
                        frame_index=0,
                        is_crowd=False,
                    )
                )

        H, W = image_tensor.shape[1:]
        sam3_image = Image(
            data=image_tensor,
            objects=sam3_objects,
            size=(H, W),
        )
        if instance_map_tensor is not None:
            # Non-field attr read by collate_fn_api_onehot in the worker (before
            # the collated batch is pickled to main); survives pickling.
            sam3_image._instance_map = instance_map_tensor

        object_ids_in_image = list(range(len(sam3_objects)))
        find_query = FindQueryLoaded(
            query_text=text_prompt,
            image_id=0,
            object_ids_output=object_ids_in_image,
            is_exhaustive=True,
            inference_metadata=InferenceMetadata(
                coco_image_id=idx,
                original_image_id=idx,
                original_category_id=1,
                original_size=(H, W),
                object_id=-1,
                frame_index=0,
            ),
        )

        return Datapoint(find_queries=[find_query], images=[sam3_image])

    def get_loader(self, epoch: Optional[int] = None):
        """For SAM3 TorchDataset compatibility."""
        return self


# =============================================================================
# Compact RLE collate (Part 3): keep segments as a list of RLE dicts through the
# worker -> main boundary instead of stacking them into a dense bool tensor.
# =============================================================================

def collate_fn_api_rle(
    batch: List[Datapoint],
    dict_key: str = "all",
    input_points_embedding_dim: int = 257,
    repeats: int = 1,
    load_image_in_fp16: bool = False,
) -> Dict[str, Any]:
    """
    Drop-in for SAM3's ``collate_fn_api(..., with_seg_masks=True)`` that keeps
    per-object segments as **COCO RLE dicts** instead of densifying them.

    Why this exists
    ---------------
    SAM3's ``collate_fn_api`` with ``with_seg_masks=True`` appends every object's
    ``.segment`` and then ``convert_my_tensors`` **stacks them into one dense bool
    tensor** of shape (N_obj, H, W). That stacked tensor is the payload pickled
    worker -> main (the IPC/fd bottleneck this pipeline is fighting). It also
    crashes outright on RLE dicts, since ``torch.as_tensor([{...}, ...])`` is not
    a tensor.

    This wrapper instead:
      1. Runs the stock collator with ``with_seg_masks=False`` -- which produces
         everything (image batch, boxes, num_boxes, metadata, ...) correctly and
         leaves ``segments``/``is_valid_segment`` as ``None`` (so
         ``convert_my_tensors`` skips them, no stacking, no crash).
      2. Re-derives the per-stage segment lists by walking the batch in the
         **exact same order** the collator appends boxes/object_ids
         (``data -> find_queries -> object_ids_output``), so the segment at packed
         index ``i`` lines up with ``boxes[i]`` / ``object_ids_packed[i]``.
      3. Attaches them as plain Python lists of RLE dicts (KB) plus a bool
         ``is_valid_segment`` tensor.

    The matching dense reconstruction happens later, past the IPC boundary, via
    :func:`decode_rle_targets` (trainer-side, on/for GPU) -- see Part 4.

    Returns the same ``{dict_key: BatchedDatapoint}`` shape as ``collate_fn_api``,
    except each ``find_targets[stage].segments`` is a ``List[dict | None]`` rather
    than a dense tensor.
    """
    collated = collate_fn_api(
        batch,
        dict_key,
        with_seg_masks=False,
        input_points_embedding_dim=input_points_embedding_dim,
        repeats=repeats,
        load_image_in_fp16=load_image_in_fp16,
    )
    bd = collated[dict_key]

    num_stages = len(bd.find_targets)
    seg_lists: List[List[Any]] = [[] for _ in range(num_stages)]
    valid_lists: List[List[int]] = [[] for _ in range(num_stages)]

    # Replicate the collator's append order exactly (collator.py:266-295).
    for data in batch:
        for q in data.find_queries:
            stage_id = q.query_processing_order
            img = data.images[q.image_id]
            for object_id in q.object_ids_output:
                seg = img.objects[object_id].segment
                if seg is not None:
                    seg_lists[stage_id].append(seg)
                    valid_lists[stage_id].append(1)
                else:
                    # Mirror the collator's dummy-mask-with-invalid-flag behavior,
                    # but defer materializing the zero mask to decode time.
                    seg_lists[stage_id].append(None)
                    valid_lists[stage_id].append(0)

    for s in range(num_stages):
        bd.find_targets[s].segments = seg_lists[s]  # List[RLE dict | None]
        bd.find_targets[s].is_valid_segment = torch.as_tensor(
            valid_lists[s], dtype=torch.bool
        )

    return collated


def collate_fn_api_onehot(
    batch: List[Datapoint],
    dict_key: str = "all",
    input_points_embedding_dim: int = 257,
    repeats: int = 1,
    load_image_in_fp16: bool = False,
) -> Dict[str, Any]:
    """
    Compact collate for ``segment_format="instance_map"`` -- the **fastest** mask
    path (the GPU one-hot from the plan, ~14x cheaper than trainer-side RLE
    decode).

    Instead of stacking per-object dense masks (heavy IPC) or shipping per-object
    RLE dicts (cheap IPC, but ~150-260 ms/sample CPU decode), this ships:
      * the per-image **instance map** (uint->int32, ~4 MB/image), stacked once
        across the batch, and
      * per packed object a ``(image_idx, pixel_id)`` pair,
    bundled into a small **dict of tensors** placed on
    ``find_targets[stage].segments`` (the field ``back_convert`` maps to
    ``"masks"``). ``copy_data_to_device`` recurses into that dict and moves the
    tensors to GPU; :func:`onehot_masks_from_instance_map` then rebuilds the dense
    ``(N_obj, H, W)`` one-hot **on GPU** via ``instance_map == pixel_id``.

    Object order matches the collator's box/object packing exactly (same
    ``data -> find_queries -> object_ids_output`` walk), so the i-th rebuilt mask
    lines up with ``boxes[i]`` / ``object_ids_packed[i]``.
    """
    collated = collate_fn_api(
        batch,
        dict_key,
        with_seg_masks=False,
        input_points_embedding_dim=input_points_embedding_dim,
        repeats=repeats,
        load_image_in_fp16=load_image_in_fp16,
    )
    bd = collated[dict_key]
    num_stages = len(bd.find_targets)

    # Stack instance maps in the collator's global image-id order: images are
    # numbered by offset_img_id, incremented per datapoint (collator.py:304).
    instance_maps: List[torch.Tensor] = []
    base_offset: List[int] = []  # global index of each datapoint's first image
    for data in batch:
        base_offset.append(len(instance_maps))
        for img in data.images:
            imap = getattr(img, "_instance_map", None)
            if imap is None:
                raise ValueError(
                    "collate_fn_api_onehot requires segment_format='instance_map' "
                    "(Image._instance_map missing)."
                )
            instance_maps.append(imap)
    instance_maps_t = torch.stack(instance_maps)  # (B_img, H, W) int

    img_idx_lists: List[List[int]] = [[] for _ in range(num_stages)]
    pixel_id_lists: List[List[int]] = [[] for _ in range(num_stages)]
    valid_lists: List[List[int]] = [[] for _ in range(num_stages)]

    for d_i, data in enumerate(batch):
        for q in data.find_queries:
            stage_id = q.query_processing_order
            global_img = base_offset[d_i] + q.image_id
            img = data.images[q.image_id]
            for object_id in q.object_ids_output:
                img_idx_lists[stage_id].append(global_img)
                pixel_id_lists[stage_id].append(
                    int(getattr(img.objects[object_id], "_pixel_id", 0))
                )
                valid_lists[stage_id].append(1)

    for s in range(num_stages):
        bd.find_targets[s].segments = {
            "instance_maps": instance_maps_t,
            "image_idx": torch.as_tensor(img_idx_lists[s], dtype=torch.long),
            "pixel_ids": torch.as_tensor(pixel_id_lists[s], dtype=torch.long),
        }
        bd.find_targets[s].is_valid_segment = torch.as_tensor(
            valid_lists[s], dtype=torch.bool
        )

    return collated


# =============================================================================
# Trainer-side mask materialization (Part 4): runs past the worker boundary, so
# the dense (N_obj, H, W) materialization never travels through IPC. Dispatches
# on the carried representation: RLE list -> CPU decode; instance-map recipe ->
# GPU one-hot; dense tensor / None -> pass-through.
# =============================================================================

def onehot_masks_from_instance_map(
    recipe: Dict[str, torch.Tensor],
    dtype: torch.dtype = torch.bool,
) -> torch.Tensor:
    """
    Rebuild dense ``(N_obj, H, W)`` masks from an instance-map recipe on-device.

    ``recipe`` = ``{"instance_maps": (B,H,W) int, "image_idx": (N,) long,
    "pixel_ids": (N,) long}``. Each object's mask is ``instance_maps[image_idx]
    == pixel_id``. Built per source image to avoid an intermediate
    ``(N, H, W)`` *integer* gather (we only allocate the ``(N, H, W)`` bool
    output). Runs wherever the recipe tensors live -- GPU after
    ``copy_data_to_device``.
    """
    maps = recipe["instance_maps"]
    image_idx = recipe["image_idx"]
    pixel_ids = recipe["pixel_ids"]
    N = int(pixel_ids.shape[0])
    H, W = maps.shape[-2:]
    out = torch.zeros((N, H, W), dtype=dtype, device=maps.device)
    if N == 0:
        return out
    for b in range(maps.shape[0]):
        sel = image_idx == b
        if bool(sel.any()):
            ids_b = pixel_ids[sel]  # (n_b,)
            out[sel] = (maps[b].unsqueeze(0) == ids_b[:, None, None]).to(dtype)
    return out


def decode_rle_masks(
    masks: Any,
    image_size: Tuple[int, int],
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.bool,
) -> Any:
    """
    Materialize dense ``(N_obj, H, W)`` masks from any carried representation.

    Dispatches on the type of ``masks``:
      * ``dict``  -> instance-map recipe -> GPU one-hot
        (:func:`onehot_masks_from_instance_map`); the fastest path.
      * ``list``  -> list of COCO RLE dicts -> single pycocotools C decode.
      * tensor / ``None`` -> pass-through (legacy dense collate / no targets).

    Safe to call unconditionally on any ``back_convert``-ed target dict.

    Args:
        masks: instance-map recipe ``dict``, ``List[RLE dict | None]``, a dense
            tensor, or ``None``.
        image_size: ``(H, W)`` used to materialize zero masks for invalid (None)
            RLE entries so the whole list can be batch-decoded in one C call.
        device: Target device for the dense tensor (e.g. the training device).
        dtype: Output dtype (``torch.bool`` mirrors the stock dense collate).

    Returns:
        Dense tensor of shape ``(N_obj, H, W)`` on ``device``, or ``masks``
        unchanged for the pass-through cases.
    """
    if masks is None or torch.is_tensor(masks):
        return masks

    # Instance-map recipe -> GPU one-hot (tensors already on-device after
    # copy_data_to_device; the optional .to(device) below is a cheap no-op).
    if isinstance(masks, dict):
        out = onehot_masks_from_instance_map(masks, dtype=dtype)
        if device is not None:
            out = out.to(device=device)
        return out

    H, W = int(image_size[0]), int(image_size[1])
    if len(masks) == 0:
        return torch.zeros((0, H, W), dtype=dtype, device=device)

    # Substitute a zero RLE for any None (invalid) entry so the entire list can be
    # decoded in a single pycocotools C call -> (H, W, N).
    zero_rle = None
    rles = []
    for m in masks:
        if m is None:
            if zero_rle is None:
                zero_rle = mask_utils.encode(
                    np.zeros((H, W), dtype=np.uint8, order="F")
                )
            rles.append(zero_rle)
        else:
            rles.append(m)

    dense = mask_utils.decode(rles)  # (H, W, N) uint8, Fortran order
    dense = np.ascontiguousarray(dense.transpose(2, 0, 1))  # (N, H, W)
    out = torch.from_numpy(dense).to(dtype=dtype)
    if device is not None:
        out = out.to(device=device)
    return out


def decode_rle_targets(
    find_targets: List[Dict[str, Any]],
    image_size: Tuple[int, int],
    device: Optional[torch.device] = None,
) -> List[Dict[str, Any]]:
    """
    In-place materialize every stage's ``"masks"`` to a dense tensor.

    Call this right after ``model.back_convert(...)`` and before the loss, where
    ``find_targets`` is the list of per-stage target dicts. Handles the
    instance-map recipe (GPU one-hot), RLE lists (CPU decode), and is a no-op for
    stages whose masks are already dense or ``None``. See :func:`decode_rle_masks`.
    """
    for t in find_targets:
        if t.get("masks", None) is not None:
            t["masks"] = decode_rle_masks(t["masks"], image_size, device=device)
    return find_targets


# =============================================================================
# DataLoader factory
# =============================================================================

def make_zarr_loader(
    dataset: CellSAM3ZarrDataset,
    batch_size: int = 1,
    num_workers: int = 8,
    shuffle: bool = True,
    pin_memory: bool = True,
    prefetch_factor: int = 4,
    persistent_workers: bool = True,
    drop_last: bool = False,
    collate_fn=collate_fn,
) -> torch.utils.data.DataLoader:
    """
    Build a torch DataLoader wired for the zarr dataset.

    Uses ``zarr_worker_init`` (fork-safe + no nested thread pools),
    ``persistent_workers`` so the per-worker zarr handles survive across epochs,
    and a prefetch buffer to keep the GPUs fed.

    ``collate_fn`` defaults to the lightweight pass-through (``{'datapoints',
    'batch_size'}``); pass :func:`collate_fn_api_rle` to measure/run the real
    training collate (stacked image batch + RLE segment list).
    """
    kwargs: Dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=collate_fn,
        worker_init_fn=zarr_worker_init,
    )
    if num_workers > 0:
        kwargs["prefetch_factor"] = prefetch_factor
        kwargs["persistent_workers"] = persistent_workers
    return torch.utils.data.DataLoader(dataset, **kwargs)


# =============================================================================
# Smoke test
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Smoke test CellSAM3ZarrDataset")
    parser.add_argument(
        "--data-dir", default="/data1/cellsam/compiled_zarr"
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--image-size", type=int, default=1008,
                        help="Target square size; 1008 == source (no resize)")
    parser.add_argument("--n", type=int, default=4, help="Samples to pull")
    args = parser.parse_args()

    ds = CellSAM3ZarrDataset(
        data_dir=args.data_dir,
        split=args.split,
        image_size=(args.image_size, args.image_size),
        apply_augmentation=False,
        use_label_types=True,
    )
    print(f"Dataset: {len(ds)} samples | source {ds.source_size} "
          f"{ds.images_dtype}/{ds.masks_dtype} | resize={ds.needs_resize}")

    for i in range(args.n):
        dp = ds[i]
        img = dp.images[0]
        n_obj = len(img.objects)
        q = dp.find_queries[0].query_text
        print(f"  [{i}] image {tuple(img.data.shape)} {img.data.dtype} "
              f"range[{img.data.min():.2f},{img.data.max():.2f}] "
              f"objects={n_obj} query={q!r}")

    print("\nSmoke test passed.")
