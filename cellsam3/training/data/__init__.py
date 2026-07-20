"""The data pipeline, as LAYERS — which is what it always was, hidden behind three filenames.

THE PROBLEM THIS PACKAGE FIXES
------------------------------
There used to be three modules at the repo root:

    dataset_flat_npy.py     dataset_zarr.py     dataset_scaleinv.py

They read like three interchangeable loaders — pick one with a config flag, delete the two
"legacy" ones. They were nothing of the kind. They were a DEPENDENCY STACK:

    dataset_scaleinv  (the LIVE loader)
        |-- imported its AUGMENTATION from ......... dataset_flat_npy   ("legacy")
        `-- imported its OBJECT/RLE/COLLATE back-end from  dataset_zarr ("legacy")

So the live training path ran through both files that everyone called legacy, and deleting
either one killed training. The names described a STORAGE FORMAT; the files owned SHARED
PIPELINE LAYERS. Nothing in the repo said so.

THE LAYERS (bottom-up). Each is about one thing, and none is about a file format:

    augment.py    Geometric + photometric augmentation, instance-mask safe.
                  (BORDER_CONSTANT, not REFLECT — reflecting a rotated mask mirrors instance
                  IDs into the corners and invents cells. Fixed 2026-07-12.)
    objects.py    Instance mask -> per-object bboxes, binary masks, RLE.
    collate.py    SAM3 Datapoints -> a collated batch, and the mask decode on the far side.
                  `decode_rle_targets` runs on EVERY training and validation step.
    crop.py       Scale-normalize-then-jitter crop geometry (V4_LOADER_CHANGES.md).

THE LOADERS. Now genuinely alternatives — each sits on the layers, none on another loader.
Selected by config; precedence `use_v3` > `use_zarr` > flat `.npy`:

    scaleinv.py   compiled_v4_scaleinv.  ** THE LIVE PATH. **  use_v3: true
    zarr.py       sharded combined_{split}.zarr.                use_zarr: true
    flat_npy.py   Lambda-era flat .npy.  Legacy for training, but still the read path for
                  the offline evaluator and the E3.x post-hoc arms.

Masks must be INSTANCE-LABELLED (0=bg, 1, 2, ...), never binary.
Channels: 0 empty, 1 nuclear, 2 whole-cell.
"""

from cellsam3.training.data.augment import CellAugmentation, SimpleAugmentation
from cellsam3.training.data.collate import (
    collate_fn_api_onehot,
    collate_fn_api_rle,
    decode_rle_masks,
    decode_rle_targets,
    onehot_masks_from_instance_map,
)
from cellsam3.training.data.crop import (
    GLOBAL_Z_MAX,
    GLOBAL_Z_MIN,
    MAX_CROP_RETRIES,
    MAX_EMPTY_RETRIES,
    MIN_CROP_SIDE,
    THICK_FLOOR_PX,
    apply_crop,
    choose_train_crop,
    choose_val_crop,
    count_ids_in_window,
    count_in_window,
    survivors_in_window,
)
from cellsam3.training.data.flat_npy import CellSAM3FlatDataset
from cellsam3.training.data.objects import (
    extract_objects,
    extract_objects_meta,
    extract_objects_rle,
    zarr_worker_init,
)
from cellsam3.training.data.scaleinv import (
    CellSAM3ScaleInvDataset,
    ScaleInvValImageView,
    ScaleInvValMaskView,
)
from cellsam3.training.data.zarr import CellSAM3ZarrDataset

__all__ = [
    # layers
    "SimpleAugmentation", "CellAugmentation",
    "extract_objects", "extract_objects_rle", "extract_objects_meta", "zarr_worker_init",
    "collate_fn_api_onehot", "collate_fn_api_rle",
    "decode_rle_masks", "decode_rle_targets", "onehot_masks_from_instance_map",
    "count_in_window", "count_ids_in_window", "survivors_in_window",
    "choose_train_crop", "choose_val_crop", "apply_crop",
    "GLOBAL_Z_MIN", "GLOBAL_Z_MAX", "THICK_FLOOR_PX",
    "MIN_CROP_SIDE", "MAX_CROP_RETRIES", "MAX_EMPTY_RETRIES",
    # loaders
    "CellSAM3ScaleInvDataset", "ScaleInvValMaskView", "ScaleInvValImageView",
    "CellSAM3ZarrDataset",
    "CellSAM3FlatDataset",
]
