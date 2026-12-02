"""
Unit test for HaloTiledPredictor geometry / ownership.

Strategy
--------
We don't need the real SAM3 model to validate the *tiling* logic -- only a
"perfect detector". So we:

  1. Build a large image from a 2x2 mosaic of REAL dataset images (realistic
     pixel content, exercises the read/pad/tensor path).
  2. Paint CLEAN synthetic disk instances (known centres + radius) into channel
     0 as ground truth. Disks are non-overlapping, and several are deliberately
     placed straddling core boundaries to stress the ownership rule.
  3. Use a fake predict_fn that "perfectly" detects disks by thresholding
     channel 0 and running connected components on each read window.
  4. Assert the stitched output is an EXACT bijection with the ground-truth
     disks: no cell dropped, none double-counted, each mask reconstructed
     (IoU ~ 1).

Run directly:   python tests/test_halo_tiled_predictor.py
Or with pytest: pytest tests/test_halo_tiled_predictor.py
"""

import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cellsam3.tiling import HaloTiledPredictor, HaloTileGenerator

VAL_IMAGES = "/data1/cellsam/compiled/wholecell_val_images.npy"

MODEL_INPUT = 512        # small so 2048px mosaic yields a real multi-tile grid
HALO = 32                # >= disk radius (15) -> completeness guaranteed
CORE = MODEL_INPUT - 2 * HALO  # 448
DISK_RADIUS = 15
MOSAIC = 2               # 2x2 real images -> 2048x2048


def build_real_mosaic(rng):
    """2x2 mosaic -> (H, W, 3) float32 in [0,1] (synthetic when VAL_IMAGES is absent)."""
    if not os.path.exists(VAL_IMAGES):
        side = MOSAIC * 1024
        return rng.random((side, side, 3), dtype=np.float32)
    imgs = np.load(VAL_IMAGES, mmap_mode="r")
    tiles = [np.asarray(imgs[i]) for i in range(MOSAIC * MOSAIC)]  # each (3,1024,1024)
    rows = [np.concatenate(tiles[r * MOSAIC:(r + 1) * MOSAIC], axis=2) for r in range(MOSAIC)]
    mosaic = np.concatenate(rows, axis=1)              # (3, H, W)
    return np.transpose(mosaic, (1, 2, 0)).astype(np.float32)  # (H, W, 3)


def place_disks(H, W, rng):
    """Non-overlapping disks; a few forced onto core boundaries to stress test."""
    centres = []

    def fits(cx, cy):
        if not (DISK_RADIUS <= cx < W - DISK_RADIUS and DISK_RADIUS <= cy < H - DISK_RADIUS):
            return False
        for (ox, oy) in centres:
            if (cx - ox) ** 2 + (cy - oy) ** 2 < (2 * DISK_RADIUS + 4) ** 2:
                return False
        return True

    # Forced boundary-straddling centres (core grid lines at multiples of CORE).
    forced = [(CORE, 600), (2 * CORE, 700), (600, CORE), (CORE, CORE), (2 * CORE, 2 * CORE)]
    for cx, cy in forced:
        if fits(cx, cy):
            centres.append((cx, cy))

    # Random fill.
    attempts = 0
    while len(centres) < 120 and attempts < 5000:
        cx = int(rng.integers(DISK_RADIUS, W - DISK_RADIUS))
        cy = int(rng.integers(DISK_RADIUS, H - DISK_RADIUS))
        if fits(cx, cy):
            centres.append((cx, cy))
        attempts += 1

    gt = np.zeros((H, W), dtype=np.int32)
    yy, xx = np.ogrid[:H, :W]
    for label, (cx, cy) in enumerate(centres, start=1):
        gt[(yy - cy) ** 2 + (xx - cx) ** 2 <= DISK_RADIUS ** 2] = label
    return gt, centres


def make_perfect_predict_fn():
    """Detect disks by thresholding channel 0 + connected components per window."""
    def predict_fn(batch_tensor, text_prompt):
        batch = batch_tensor.cpu().numpy()            # (B, C, H, W)
        results = []
        for img in batch:
            signal = img[0] > 0.5                     # channel 0 carries the GT
            lab, n = ndimage.label(signal)
            masks = np.stack([lab == k for k in range(1, n + 1)], axis=0) \
                if n > 0 else np.zeros((0,) + signal.shape, dtype=bool)
            scores = np.ones(n, dtype=np.float32)
            results.append((masks, scores))
        return results
    return predict_fn


def run():
    rng = np.random.default_rng(0)

    image = build_real_mosaic(rng)
    H, W = image.shape[:2]
    gt, centres = place_disks(H, W, rng)
    n_gt = len(centres)

    # Channel 0 = synthetic GT signal; channels 1,2 keep real content.
    image[..., 0] = (gt > 0).astype(np.float32)

    predictor = HaloTiledPredictor(
        make_perfect_predict_fn(),
        model_input=MODEL_INPUT,
        halo=HALO,
        batch_size=4,
        device="cpu",
        score_threshold=0.5,
    )
    out = predictor.predict(image, show_progress=False)

    out_ids = np.unique(out)
    out_ids = out_ids[out_ids != 0]
    n_out = len(out_ids)

    # --- 1. count preserved (no drops, no double-count) ---
    assert n_out == n_gt, f"count mismatch: got {n_out} cells, expected {n_gt}"

    # --- 2. exact bijection GT <-> output, by overlap ---
    gt_to_out = {}
    for cx, cy in centres:
        g = gt[cy, cx]
        overlapping = np.unique(out[gt == g])
        overlapping = overlapping[overlapping != 0]
        assert len(overlapping) == 1, \
            f"GT cell {g} maps to {len(overlapping)} output labels {overlapping} (double-claim/split)"
        gt_to_out[g] = int(overlapping[0])
    assert len(set(gt_to_out.values())) == n_gt, "two GT cells share one output label (merge)"

    # --- 3. completeness: each reconstructed mask matches its disk (IoU ~ 1) ---
    worst_iou = 1.0
    for g, o in gt_to_out.items():
        gm, om = (gt == g), (out == o)
        iou = np.logical_and(gm, om).sum() / np.logical_or(gm, om).sum()
        worst_iou = min(worst_iou, iou)
    assert worst_iou > 0.98, f"worst per-cell IoU {worst_iou:.3f} -- masks clipped (halo too small?)"

    n_rows = len(range(0, H, CORE))
    print(f"PASS  image {W}x{H}  grid {n_rows}x{n_rows} ({n_rows*n_rows} tiles, "
          f"core={CORE}, halo={HALO})")
    print(f"      {n_gt} GT disks  ->  {n_out} output cells  |  bijection OK  |  worst IoU {worst_iou:.4f}")


def test_halo_tiled_predictor_bijection():
    run()


if __name__ == "__main__":
    run()
