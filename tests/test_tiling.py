"""
Self-contained tiling / stitching tests (no model, no weights, no dataset files).

The tiling geometry is validated with a "perfect detector": synthetic disk
instances are painted into a large image, a fake ``predict_fn`` recovers them by
thresholding + connected components, and we assert the stitched output is an
exact bijection with the ground-truth disks — nothing dropped, nothing
double-counted across tile seams.

Pure-geometry tests use only numpy/scipy. The end-to-end predictor test needs
torch and is skipped automatically where torch is unavailable (e.g. CI).
"""

import numpy as np
import pytest
from scipy import ndimage

from cellsam3.tiling import (
    HaloTiledPredictor,
    HaloTileGenerator,
    interior_centroid,
    UnionFind,
)


# ----------------------------------------------------------------------------
# Synthetic scene
# ----------------------------------------------------------------------------
def make_scene(h=2400, w=2600, radius=18, spacing=140, seed=0):
    """Large 3-channel image with non-overlapping disks painted in channel 0.

    Returns (image[H,W,3] float32, centers[list of (y,x)]). Disk centers are
    laid on a jittered grid; several fall on core boundaries by construction of
    the grid vs. the tile core size, which is exactly what stresses ownership.
    """
    rng = np.random.default_rng(seed)
    image = np.zeros((h, w, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    centers = []
    for cy in range(spacing, h - spacing, spacing):
        for cx in range(spacing, w - spacing, spacing):
            jy = int(rng.integers(-12, 13))
            jx = int(rng.integers(-12, 13))
            y, x = cy + jy, cx + jx
            disk = (yy - y) ** 2 + (xx - x) ** 2 <= radius ** 2
            image[disk, 0] = 1.0
            centers.append((y, x))
    return image, centers


def perfect_predict_fn(batch_tensor, text_prompt):
    """Fake detector: threshold channel 0, connected-component into instances.

    Matches the predict_fn contract: (batch[B,C,H,W], prompt) ->
    list of (masks[N,H,W] bool, scores[N] float) per image.
    """
    batch = batch_tensor
    if hasattr(batch, "cpu"):  # torch tensor
        batch = batch.cpu().numpy()
    out = []
    for img in batch:  # (C, H, W)
        fg = img[0] > 0.5
        lbl, n = ndimage.label(fg)
        masks = np.stack([lbl == i for i in range(1, n + 1)], axis=0) if n else \
            np.zeros((0,) + fg.shape, dtype=bool)
        scores = np.ones((n,), dtype=np.float32)
        out.append((masks, scores))
    return out


# ----------------------------------------------------------------------------
# Pure-geometry tests (numpy/scipy only)
# ----------------------------------------------------------------------------
def test_halo_tiles_cover_image():
    gen = HaloTileGenerator(model_input=1008, halo=128)
    tiles = gen.get_tiles(2400, 2600)
    covered = np.zeros((2400, 2600), dtype=bool)
    for t in tiles:
        covered[t.core_y1:t.core_y2, t.core_x1:t.core_x2] = True
    assert covered.all(), "tile cores must tile the image with no gaps"


def test_core_ownership_is_a_partition():
    """Every pixel is owned by exactly one tile core (no overlap, no gap)."""
    gen = HaloTileGenerator(model_input=1008, halo=128)
    tiles = gen.get_tiles(1500, 1700)
    owner = -np.ones((1500, 1700), dtype=int)
    for idx, t in enumerate(tiles):
        region = owner[t.core_y1:t.core_y2, t.core_x1:t.core_x2]
        assert (region == -1).all(), "cores overlap"
        owner[t.core_y1:t.core_y2, t.core_x1:t.core_x2] = idx
    assert (owner >= 0).all(), "some pixel unowned"


def test_interior_centroid_inside_mask():
    m = np.zeros((50, 50), dtype=bool)
    m[10:20, 5:40] = True   # a bar; plain centroid could still land inside here
    m[10:40, 20:24] = True  # make it an L so the bbox-centroid falls outside
    x, y = interior_centroid(m)          # returns floats in (x, y) order
    assert m[int(y), int(x)], "interior_centroid must return a point inside the mask"


def test_unionfind():
    # Dict-based union-find keyed by hashable ids (here tuples, as used in the stitcher).
    uf = UnionFind()
    a, b, c, d, e, f = ((i, 0) for i in range(6))
    uf.union(a, b)
    uf.union(b, c)
    uf.union(e, f)
    assert uf.find(a) == uf.find(c)
    assert uf.find(a) != uf.find(e)
    assert uf.find(d) != uf.find(a)


# ----------------------------------------------------------------------------
# End-to-end (needs torch for the batch tensor conversion)
# ----------------------------------------------------------------------------
def test_halo_predictor_bijection():
    pytest.importorskip("torch")
    image, centers = make_scene()
    predictor = HaloTiledPredictor(
        perfect_predict_fn,
        model_input=1008,
        halo=128,
        batch_size=4,
        score_threshold=0.5,
        device="cpu",
    )
    labels = predictor.predict(image, text_prompt="wholecell")

    n_found = int(labels.max())
    assert n_found == len(centers), (
        f"expected {len(centers)} instances, stitched {n_found} "
        "(dropped or double-counted across seams)"
    )
    # Each GT center sits in exactly one unique label.
    hit = {labels[y, x] for (y, x) in centers}
    hit.discard(0)
    assert len(hit) == len(centers), "two ground-truth cells merged into one label"
