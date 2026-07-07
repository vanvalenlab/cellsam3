"""
Log a few ground-truth mask overlays straight from combined_val.zarr to wandb so
the overlay rendering can be confirmed visually (no model / inference involved).

Builds the same wandb.Image overlay the trainer uses for validation:
  wandb.Image(image_HWC_uint8, masks={"ground_truth": {mask_data, class_labels}})

Run:
  apptainer exec --bind /resnick/scratch/vanvalen/data/cellsam:/data1/cellsam \
    --bind $PWD:$PWD --env PYTHONPATH=$PWD/.devdeps:$PWD \
    --env WANDB_API_KEY=$WANDB_API_KEY --env WANDB_DIR=/tmp/wandb \
    cellsam3_b300.sif python log_gt_overlay.py --n 4
"""
import argparse

import numpy as np
import zarr
import wandb

DATA = "/data1/cellsam/compiled_zarr/combined_val.zarr"


def remap_for_wandb(m):
    """wandb mask overlays require ids in [0,255]; cell images have far more
    instances, so cycle instance ids into 1..255 (0 stays background). Adjacent
    cells get distinct colors; only cells exactly 255 apart could collide."""
    m = np.asarray(m)
    out = np.zeros(m.shape, dtype=np.uint8)
    pos = m > 0
    out[pos] = ((m[pos] - 1) % 255 + 1).astype(np.uint8)
    return out


def to_hwc_uint8(img):
    """zarr image (3,H,W) -> (H,W,3) uint8 for display."""
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8) if img.max() <= 1.0 \
            else img.astype(np.uint8)
    return np.transpose(img, (1, 2, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4, help="number of samples to log")
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()

    g = zarr.open_group(DATA, mode="r")
    images, masks = g["images"], g["masks"]
    labels = g["dataset_labels"] if "dataset_labels" in g else None
    N = images.shape[0]

    wandb.init(project="cellsam3", name="gt_overlay_check",
               tags=["overlay-check", "ground-truth"])

    panels = []
    for i in range(args.start, min(args.start + args.n, N)):
        img = to_hwc_uint8(images[i])                 # (H,W,3) uint8
        gt = np.asarray(masks[i]).astype(np.int32)    # (H,W) instance ids
        n_obj = int(len(np.unique(gt)) - 1)           # exclude background
        gt_w = remap_for_wandb(gt)                     # ids -> 1..255
        ds = str(np.asarray(labels[i]).item()) if labels is not None else "?"
        present = [int(v) for v in np.unique(gt_w) if v != 0]
        panels.append(wandb.Image(
            img,
            masks={
                "ground_truth": {
                    "mask_data": gt_w,
                    "class_labels": {v: f"cell_{v}" for v in present},
                }
            },
            caption=f"val[{i}] dataset={ds} | {n_obj} GT cells",
        ))
        print(f"  sample {i}: dataset={ds} cells={n_obj} img={img.shape} {img.dtype}")

    wandb.log({"gt_overlay_check": panels})
    url = wandb.run.get_url()
    wandb.finish()
    print(f"\nLogged {len(panels)} GT overlays. View: {url}")


if __name__ == "__main__":
    main()
