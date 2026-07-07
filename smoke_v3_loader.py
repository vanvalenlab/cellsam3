"""
End-to-end smoke test of the v3 training data path (no model / no GPU needed):

  CellSAM3V3Dataset -> torch DataLoader (multi-worker) -> collate_fn_api_onehot
  -> decode_rle_targets (instance-map one-hot).

Exercises fork-safety, Datapoint pickling (_instance_map / _pixel_id survive the
worker boundary), the collate packing order, and the 256-cap end to end.

    apptainer exec -B $PWD:$PWD -B /resnick/scratch/vanvalen/data:/resnick/scratch/vanvalen/data \
        --env PYTHONPATH=$PWD/.devdeps:$PWD --pwd $PWD cellsam3_b300.sif \
        python3 smoke_v3_loader.py
"""

import argparse
import torch
from torch.utils.data import DataLoader

from dataset_v3 import CellSAM3V3Dataset, V3ValMaskView
from dataset_zarr import collate_fn_api_onehot, decode_rle_targets, zarr_worker_init


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir",
                    default="/resnick/scratch/vanvalen/data/cellsam/compiled_v3_scaleinv")
    ap.add_argument("--batches", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    ds = CellSAM3V3Dataset(
        data_dir=args.data_dir, split="train", use_label_types=True,
        apply_augmentation=True, augmentation_type="advanced",
        nuclear_dropout_p=0.4,
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        collate_fn=lambda b: collate_fn_api_onehot(b, dict_key="all", repeats=1),
        worker_init_fn=zarr_worker_init,
        persistent_workers=(args.workers > 0),
        prefetch_factor=4 if args.workers > 0 else None,
        drop_last=True,
    )
    print(f"v3 train: {len(ds)} samples | {args.workers} workers | bs={args.batch_size}")

    max_obj = 0
    for bi, collated in enumerate(loader):
        if bi >= args.batches:
            break
        bd = collated["all"]
        # Decode instance-map recipe -> dense (N,H,W) exactly as the trainer does.
        find_targets = [{"masks": t.segments} for t in bd.find_targets]
        decode_rle_targets(find_targets, image_size=(ds.out_size, ds.out_size), device="cpu")
        masks = find_targets[0]["masks"]
        n = int(masks.shape[0])
        max_obj = max(max_obj, n)
        assert masks.shape[1:] == (ds.out_size, ds.out_size), masks.shape
        assert masks.dtype == torch.bool
        # No source frame in this batch exceeded the cap.
        per_img = torch.bincount(bd.find_targets[0].segments["image_idx"])
        assert int(per_img.max()) <= ds.cap, f"cap exceeded: {int(per_img.max())}"
        print(f"  batch {bi}: images={bd.find_targets[0].segments['instance_maps'].shape[0]} "
              f"objects={n} max_per_img={int(per_img.max()) if per_img.numel() else 0} "
              f"masks{tuple(masks.shape)}")

    # Val view sanity (deterministic post-crop GT for metrics).
    val = CellSAM3V3Dataset(data_dir=args.data_dir, split="val", use_label_types=True)
    vm = V3ValMaskView(val)
    m0 = vm[0]
    print(f"\nval mask[0]: shape={m0.shape} n_cells={int((m0>0).any() and m0.max())} "
          f"(<= cap {val.cap})")
    print(f"\nSmoke passed. max objects/batch={max_obj}.")


if __name__ == "__main__":
    main()
