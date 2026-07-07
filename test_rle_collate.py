"""
Step-3/4 gate: verify the compact RLE collate + trainer-side decode in
dataset_zarr.py.

Checks, on a real batch built straight from the zarr (no resize / no aug):
  1. ORDER + CORRECTNESS -- collate_fn_api_rle keeps segments as a list of RLE
     dicts in the SAME order the collator packs boxes/object_ids, and
     decode_rle_masks reconstructs each object's mask pixel-exact.
  2. IS_VALID            -- every real segment is flagged valid (bool tensor).
  3. PAYLOAD             -- pickled size of the RLE-collated batch vs the stock
     dense collate (collate_fn_api(with_seg_masks=True)); this is the IPC cost
     that crosses the DataLoader worker boundary.

Run in container:
  apptainer exec --bind /resnick/scratch/vanvalen/data/cellsam:/data1/cellsam \
    --bind $PWD:$PWD --env PYTHONPATH=$PWD/.devdeps:$PWD \
    cellsam3_b300.sif python test_rle_collate.py
"""
import pickle

import numpy as np
import torch
import pycocotools.mask as mask_utils

from dataset_zarr import (
    CellSAM3ZarrDataset,
    collate_fn_api_rle,
    decode_rle_masks,
    decode_rle_targets,
)
from sam3.train.data.collator import collate_fn_api

DATA = "/data1/cellsam/compiled_zarr"
BATCH = 3
SIZE = 1008  # source size -> no resize


def build_batch(segment_format):
    ds = CellSAM3ZarrDataset(
        data_dir=DATA,
        split="train",
        image_size=(SIZE, SIZE),
        apply_augmentation=False,
        use_label_types=False,
        segment_format=segment_format,
    )
    return [ds[i] for i in range(BATCH)]


def main() -> None:
    rle_batch = build_batch("rle")

    # Ground-truth: every object's segment, decoded directly, in dataset order.
    ref_masks = []
    for dp in rle_batch:
        for obj in dp.images[0].objects:
            ref_masks.append(mask_utils.decode(obj.segment).astype(bool))

    # --- Part 3: compact collate ---
    collated = collate_fn_api_rle(rle_batch, dict_key="all", repeats=1)
    bd = collated["all"]
    ft = bd.find_targets[0]

    assert isinstance(ft.segments, list), "segments must stay a Python list"
    assert all(isinstance(s, dict) for s in ft.segments), "segments must be RLE dicts"
    assert ft.is_valid_segment.dtype == torch.bool
    assert bool(ft.is_valid_segment.all()), "all real segments should be valid"
    n_obj = len(ft.segments)
    assert n_obj == int(ft.num_boxes.sum()) == len(ref_masks), (
        f"object count mismatch: segments={n_obj} "
        f"num_boxes={int(ft.num_boxes.sum())} ref={len(ref_masks)}"
    )

    # --- Part 4: trainer-side decode, exercised through back_convert shape ---
    dense = decode_rle_masks(ft.segments, (SIZE, SIZE), device=None)
    assert dense.shape == (n_obj, SIZE, SIZE), f"bad dense shape {tuple(dense.shape)}"
    assert dense.dtype == torch.bool

    mism = sum(
        not np.array_equal(dense[i].numpy(), ref_masks[i]) for i in range(n_obj)
    )

    # decode_rle_targets should rewrite the dict in place (the trainer call site).
    tgt = {"masks": ft.segments, "is_valid_mask": ft.is_valid_segment}
    decode_rle_targets([tgt], (SIZE, SIZE), device=None)
    assert torch.is_tensor(tgt["masks"]) and tgt["masks"].shape == (n_obj, SIZE, SIZE)

    # --- Payload: RLE-collated batch vs stock dense collate ---
    def seg_bytes(find_target_segments):
        return len(pickle.dumps(find_target_segments, protocol=pickle.HIGHEST_PROTOCOL))

    rle_seg_bytes = seg_bytes(ft.segments)

    dense_batch = build_batch("dense")
    dense_collated = collate_fn_api(dense_batch, "all", with_seg_masks=True, repeats=1)
    dense_ft = dense_collated["all"].find_targets[0]
    dense_seg_bytes = seg_bytes(dense_ft.segments)

    print("\n" + "=" * 64)
    print(f"OBJECTS    : {n_obj} across {BATCH} samples")
    print(f"CORRECTNESS: {mism} pixel mismatches -> {'PASS' if mism == 0 else 'FAIL'}")
    print(f"IS_VALID   : {int(ft.is_valid_segment.sum())}/{n_obj} valid")
    print(f"DENSE SHAPE: {tuple(dense.shape)} {dense.dtype}")
    print(f"PAYLOAD    : rle_segments={rle_seg_bytes/1e6:.3f} MB  "
          f"dense_segments={dense_seg_bytes/1e6:.3f} MB  "
          f"reduction x{dense_seg_bytes/max(rle_seg_bytes,1):.0f}")
    print("=" * 64)

    if mism != 0:
        raise SystemExit("RLE collate/decode round-trip FAILED")
    print("Step-3/4 gate passed.")


if __name__ == "__main__":
    main()
