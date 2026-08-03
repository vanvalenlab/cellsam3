# Tutorial 02 — Large images & tiling

CellSAM3 runs at a fixed 1008×1008 input. Larger images are split into
overlapping tiles, segmented independently, and stitched back into one instance
map. This tutorial covers the one-call path and how the stitching avoids the two
classic tiling failures: **dropped cells** at seams and **double-counted** cells
that straddle two tiles.

## The one-call path

```python
from skimage.io import imread
from cellsam3 import get_model, segment_large

model = get_model()                    # weights from $CELLSAM3_WEIGHTS; best device available
big_image = imread("my_large_image.tif")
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

`segment` routes here by itself once an image (after any `cell_diameter` rescale) no longer
fits one tile, so you can keep calling `segment` and only reach for this when you want the
knobs.

### One default differs from `segment`

`segment_large` ships `nms_iou=1.01` — within-tile mask NMS **off** — where `segment` uses
`0.8`. That is deliberate: the tiled path had no within-tile NMS at all until 2026-07-28, and
every recorded tiled benchmark number was produced without it, so the default keeps those
numbers reproducible. Cross-tile duplicates are handled separately, by centroid ownership.

Pass `nms_iou=0.8` if you want the two paths to agree on an image near the tiling boundary.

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
    batch_size=4, score_threshold=0.6, device="cpu",   # only where predict_fn wants its input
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
