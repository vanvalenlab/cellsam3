# Tutorial 02 — Large images & tiling

CellSAM3 runs at a fixed 1008×1008 input. Larger images are split into
overlapping tiles, segmented independently, and stitched back into one instance
map. This tutorial covers the one-call path and how the stitching avoids the two
classic tiling failures: **dropped cells** at seams and **double-counted** cells
that straddle two tiles.

## The one-call path

```python
from cellsam3 import load_model, segment_large

model = load_model("cellsam3_flagship.pt", device="cuda")
labels = segment_large(model, big_image, text_prompt="wholecell")
```

`segment_large` accepts the same arguments as `segment` plus tiling controls:

```python
labels = segment_large(
    model, big_image,
    text_prompt="wholecell",
    cell_diameter=40,   # scale-normalize as in training (recommended)
    halo=128,           # overlap ring around each tile's owned core (px)
    batch_size=4,       # tiles per forward pass — raise to fill GPU memory
)
```

## How the stitching works (halo + centroid ownership)

Each tile has a **core** (the region it owns) and a larger **read** window that
extends a `halo` of pixels into its neighbours. Cores tile the image exactly —
every pixel is owned by exactly one tile — so there is no overlap to reconcile.

A detected cell is kept by a tile **only if its interior point falls inside that
tile's core**. A cell straddling a seam is therefore claimed by exactly one tile
(the one owning its centroid) and painted using the full mask from that tile's
wider read window. The `halo` must be at least as large as a cell radius so that
whichever tile owns a boundary cell can still see the whole cell in its read
window.

- Too small a `halo` → boundary cells get clipped.
- Too large a `halo` → more compute per tile.

The default `halo=128` fits cells up to ~256 px across at the model's working
scale, which after `cell_diameter` normalization covers the normal range.

## Using the tiling utilities directly

`segment_large` is a thin wrapper over `cellsam3.tiling`. If you have your own
per-tile predictor (any callable mapping a `(B, C, H, W)` batch + prompt to
per-tile `(masks, scores)`), you can drive the same stitcher:

```python
from cellsam3.tiling import HaloTiledPredictor

predictor = HaloTiledPredictor(
    my_predict_fn, model_input=1008, halo=128,
    batch_size=4, score_threshold=0.6, device="cuda",
)
labels = predictor.predict(big_image, text_prompt="wholecell")
```

The tiling package depends only on numpy/scipy, so this geometry can be tested
and reused without a GPU or the model weights — see
[`tests/test_tiling.py`](../../tests/test_tiling.py) for a self-contained
bijection test on synthetic data.

## Memory & throughput

- Raise `batch_size` until you fill GPU memory; it batches tiles through the
  forward pass.
- Very large slides stream tile-by-tile, so peak memory scales with the tile
  batch, not the whole image.
