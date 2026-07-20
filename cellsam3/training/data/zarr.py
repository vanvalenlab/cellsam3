"""Loader: sharded zarr v3 (`combined_{split}.zarr`).

LEGACY for training (the live path is data/scaleinv.py), but this module's OBJECT and COLLATE
back-ends were the reason it could never be deleted. Those now live in data/objects.py and
data/collate.py, so this file is finally just a loader.

Fork-safe: zarr arrays are opened INSIDE each DataLoader worker, keyed by PID. Inheriting a
zarr handle across fork corrupts reads — the classic HDF5/zarr fork trap. Use
`worker_init_fn=data.objects.zarr_worker_init` so each worker pins blosc/cv2 to one thread.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from scipy import ndimage

from cellsam3.training.data.augment import CellAugmentation, SimpleAugmentation
from cellsam3.training.data.objects import extract_objects, extract_objects_meta, extract_objects_rle

from sam3.train.data.sam3_image_dataset import (
    Datapoint,
    FindQueryLoaded,
    Image,
    Object,
    InferenceMetadata,
)



class CellSAM3ZarrDataset(torch.utils.data.Dataset):
    """
    Dataset for the compiled_zarr (zarr v3, sharded) cell segmentation format.

    Drop-in replacement for ``CellSAM3FlatDataset`` that reads zarr instead of .npy.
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
