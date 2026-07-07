"""
Step-6 gate: verify the instance-map / GPU one-hot mask path.

Checks, on a real batch built straight from the zarr (no resize / no aug):
  1. CORRECTNESS -- the one-hot rebuilt from (instance_map == pixel_id), in the
     collator's packed order, is pixel-identical to the RLE-decoded masks (the
     step-3/4 reference) for the same samples.
  2. ORDER       -- object count + alignment matches num_boxes.
  3. PAYLOAD     -- pickled size of the instance-map recipe (the IPC cost) vs the
     stock dense collate.
  4. SPEED       -- wall time of the one-hot rebuild vs the RLE CPU decode.

Run in container (CPU is fine; pass nothing special):
  apptainer exec --bind /resnick/scratch/vanvalen/data/cellsam:/data1/cellsam \
    --bind $PWD:$PWD --env PYTHONPATH=$PWD/.devdeps:$PWD \
    cellsam3_b300.sif python test_onehot_collate.py
"""
import pickle
import time

import numpy as np
import torch
import pycocotools.mask as mask_utils

from dataset_zarr import (
    CellSAM3ZarrDataset,
    collate_fn_api_rle,
    collate_fn_api_onehot,
    decode_rle_masks,
)
from sam3.train.data.collator import collate_fn_api

DATA = "/data1/cellsam/compiled_zarr"
BATCH = 3
SIZE = 1008


def build_batch(segment_format):
    ds = CellSAM3ZarrDataset(
        data_dir=DATA, split="train", image_size=(SIZE, SIZE),
        apply_augmentation=False, use_label_types=False,
        segment_format=segment_format,
    )
    return [ds[i] for i in range(BATCH)]


def main() -> None:
    # Reference dense masks via the RLE path (validated in step 3/4).
    rle_batch = build_batch("rle")
    ref_masks = []
    for dp in rle_batch:
        for obj in dp.images[0].objects:
            ref_masks.append(mask_utils.decode(obj.segment).astype(bool))
    t0 = time.perf_counter()
    rle_ft = collate_fn_api_rle(rle_batch, dict_key="all", repeats=1)["all"].find_targets[0]
    rle_dense = decode_rle_masks(rle_ft.segments, (SIZE, SIZE), device=None)
    rle_time = time.perf_counter() - t0

    # Instance-map / one-hot path.
    im_batch = build_batch("instance_map")
    collated = collate_fn_api_onehot(im_batch, dict_key="all", repeats=1)
    ft = collated["all"].find_targets[0]

    assert isinstance(ft.segments, dict), "segments must be an instance-map recipe dict"
    recipe = ft.segments
    assert set(recipe) == {"instance_maps", "image_idx", "pixel_ids"}
    n_obj = int(recipe["pixel_ids"].shape[0])
    assert n_obj == int(ft.num_boxes.sum()) == len(ref_masks), (
        f"object count mismatch: recipe={n_obj} "
        f"num_boxes={int(ft.num_boxes.sum())} ref={len(ref_masks)}"
    )
    assert bool(ft.is_valid_segment.all())

    # Rebuild dense one-hot (CPU here; on GPU in training after copy_data_to_device).
    t0 = time.perf_counter()
    dense = decode_rle_masks(recipe, (SIZE, SIZE), device=None)
    onehot_time = time.perf_counter() - t0
    assert dense.shape == (n_obj, SIZE, SIZE) and dense.dtype == torch.bool

    mism_ref = sum(
        not np.array_equal(dense[i].numpy(), ref_masks[i]) for i in range(n_obj)
    )
    mism_rle = int((dense != rle_dense).any(dim=(1, 2)).sum())

    # Payload: recipe (instance map + ids) vs stock dense collate segments.
    recipe_bytes = len(pickle.dumps(recipe, protocol=pickle.HIGHEST_PROTOCOL))
    dense_batch = build_batch("dense")
    dense_ft = collate_fn_api(dense_batch, "all", with_seg_masks=True, repeats=1)["all"].find_targets[0]
    dense_bytes = len(pickle.dumps(dense_ft.segments, protocol=pickle.HIGHEST_PROTOCOL))

    print("\n" + "=" * 64)
    print(f"OBJECTS    : {n_obj} across {BATCH} samples")
    print(f"CORRECTNESS: vs RLE-decode ref = {mism_ref} mismatches; "
          f"vs RLE collate = {mism_rle} -> "
          f"{'PASS' if mism_ref == 0 and mism_rle == 0 else 'FAIL'}")
    print(f"DENSE SHAPE: {tuple(dense.shape)} {dense.dtype}")
    print(f"PAYLOAD    : recipe={recipe_bytes/1e6:.3f} MB  "
          f"dense_segments={dense_bytes/1e6:.3f} MB  "
          f"reduction x{dense_bytes/max(recipe_bytes,1):.0f}")
    print(f"REBUILD CPU: one-hot={onehot_time*1e3:.0f} ms  "
          f"rle_decode={rle_time*1e3:.0f} ms  (batch of {BATCH}; one-hot is even "
          f"faster on GPU)")
    print("=" * 64)
    if mism_ref or mism_rle:
        raise SystemExit("instance-map one-hot round-trip FAILED")
    print("Step-6 gate passed.")


if __name__ == "__main__":
    main()
