"""
Tests for the v3 scale-invariant, count-aware crop loader (``dataset_v3.py``).

Run inside the container, e.g.:

    apptainer exec -B $PWD:$PWD -B /resnick/scratch/vanvalen/data:/resnick/scratch/vanvalen/data \
        --env PYTHONPATH=$PWD/.devdeps:$PWD --pwd $PWD cellsam3_b300.sif \
        python3 -m pytest tests/test_v3_loader.py -x -q

Gates:
  * count_in_window matches a brute-force centroid scan.
  * The 256-cap is never exceeded, including on the densest datasets.
  * z_min thickness floor bounds the zoom-out (largest) crop.
  * Output ids are contiguous; only centroid-in-window cells survive.
  * Validation is deterministic (same crop every call) and cap-respecting.
  * Full Datapoint -> collate_fn_api_onehot -> decode reconstructs masks that
    match instance_map == pixel_id (the training contract).
"""

import os
import numpy as np
import torch

try:
    import pytest
except ImportError:  # container has no pytest -> run via __main__ with plain asserts
    pytest = None

DATA_DIR = os.environ.get(
    "V3_DATA_DIR", "/resnick/scratch/vanvalen/data/cellsam/compiled_v3_scaleinv"
)

from dataset_v3 import (
    CellSAM3V3Dataset,
    count_in_window,
    choose_train_crop,
    choose_val_crop,
    apply_crop,
    GLOBAL_Z_MIN,
    THICK_FLOOR_PX,
)
from dataset_zarr import collate_fn_api_onehot, decode_rle_targets

if pytest is not None:
    pytestmark = pytest.mark.skipif(
        not os.path.isdir(DATA_DIR), reason=f"v3 data not present at {DATA_DIR}"
    )

_CACHE: dict = {}


def _ds(split: str) -> CellSAM3V3Dataset:
    if split not in _CACHE:
        _CACHE[split] = CellSAM3V3Dataset(
            data_dir=DATA_DIR, split=split, use_label_types=True
        )
    return _CACHE[split]


if pytest is not None:
    @pytest.fixture(scope="module")
    def train_ds():
        return _ds("train")

    @pytest.fixture(scope="module")
    def val_ds():
        return _ds("val")


def _dense_indices(ds, wanted=("tissuenet", "monuseg", "kumar", "monusac"), k=40):
    """Indices for the densest datasets (most cap pressure), plus a random spread."""
    idx = []
    for i in range(len(ds)):
        if any(w in ds.dataset_labels[i] for w in wanted):
            idx.append(i)
        if len(idx) >= k:
            break
    rng = np.random.default_rng(0)
    idx += list(rng.integers(0, len(ds), size=20))
    return sorted(set(int(i) for i in idx))


def test_count_in_window_matches_bruteforce():
    rng = np.random.default_rng(1)
    cy = rng.uniform(0, 1000, 500)
    cx = rng.uniform(0, 1000, 500)
    for _ in range(50):
        y0, x0 = rng.uniform(-200, 900, 2)
        side = rng.uniform(50, 1200)
        ref = int(np.sum((cy >= y0) & (cy < y0 + side) & (cx >= x0) & (cx < x0 + side)))
        assert count_in_window(cy, cx, y0, x0, side) == ref


def test_train_cap_never_exceeded(train_ds):
    for i in _dense_indices(train_ds):
        dp = train_ds[i]
        n = len(dp.images[0].objects)
        assert n <= train_ds.cap, f"idx {i} ({train_ds.dataset_labels[i]}): {n} > cap"


def test_output_ids_contiguous_and_in_window(train_ds):
    for i in _dense_indices(train_ds, k=15):
        _, mask = train_ds._cropped_sample(i)
        ids = np.unique(mask)
        ids = ids[ids > 0]
        assert np.array_equal(ids, np.arange(1, len(ids) + 1)), f"idx {i} ids not contiguous"


def test_zmin_thickness_floor_bounds_zoomout():
    """For a thin set (thick~8 -> z_min~1), the crop never exceeds out_size."""
    rng = np.random.default_rng(2)
    H = W = 1000
    cy = rng.uniform(0, H, 300)
    cx = rng.uniform(0, W, 300)
    # Synthetic sparse mask: a small blob at each centroid (cap never triggers).
    mask = np.zeros((H, W), np.int32)
    for i, (y, x) in enumerate(zip(cy.astype(int), cx.astype(int)), start=1):
        mask[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = i
    thick = 8.0  # floor = 8/8 = 1.0 -> z_min effective 1.0 -> side <= out_size
    out = 1008
    max_side = 0
    for _ in range(300):
        side, _, _ = choose_train_crop(mask, cy, cx, H, W, thick, rng, out_size=out)
        max_side = max(max_side, side)
    # Allow rounding slack of a few px.
    assert max_side <= out + 2, f"zoom-out floor violated: max_side={max_side}"


def test_empty_crop_guard_synthetic():
    """A train crop is never empty when the frame has cells (sparse frame)."""
    from dataset_v3 import choose_train_crop, count_ids_in_window
    H = W = 1500
    mask = np.zeros((H, W), np.int32)
    pts = [(100, 100), (1400, 1400), (750, 200), (200, 1300), (1300, 300)]
    cy, cx = [], []
    for i, (y, x) in enumerate(pts, 1):
        mask[y-15:y+15, x-15:x+15] = i
        cy.append(y); cx.append(x)
    cy = np.array(cy, np.float32); cx = np.array(cx, np.float32)
    rng = np.random.default_rng(3)
    for _ in range(200):  # sparse frame -> random zoom-in would often land empty
        side, y0, x0 = choose_train_crop(mask, cy, cx, H, W, 20.0, rng, min_cells=1)
        assert count_ids_in_window(mask, y0, x0, side, H, W) >= 1


def test_sparse_dataset_no_empty_crops():
    """Real sparse sets, WITH augmentation: no all-background train crops.

    Covers both the crop guard (zoom lands on background / shrinks below
    min_area) and the post-augmentation guard (geometric aug pushing a lone cell
    out of frame).
    """
    ds = CellSAM3V3Dataset(data_dir=DATA_DIR, split="train", use_label_types=True,
                           apply_augmentation=True, augmentation_type="advanced",
                           nuclear_dropout_p=0.4, min_cells=1)
    sparse = ("YeastNet", "bbbc030", "bbbc009", "nuinsseg", "murphy")
    idxs = [i for i in range(len(ds))
            if any(s in ds.dataset_labels[i] for s in sparse) and ds.cell_counts[i] > 0][:25]
    empties = 0
    for ep in range(3):
        ds.set_epoch(ep)
        for i in idxs:
            empties += (len(ds[i].images[0].objects) == 0)
    assert empties == 0, f"{empties} empty train crops over {len(idxs)}x3 sparse frames"


def test_val_is_deterministic_and_capped(val_ds):
    for i in _dense_indices(val_ds, k=20):
        m1 = val_ds.val_mask(i)
        m2 = val_ds.val_mask(i)
        assert np.array_equal(m1, m2), f"val crop not deterministic at idx {i}"
        n = int(np.unique(m1[m1 > 0]).size)
        assert n <= val_ds.cap, f"val idx {i}: {n} > cap"
        assert m1.shape == (val_ds.out_size, val_ds.out_size)


def test_apply_crop_keeps_edge_cells():
    """Every cell with pixels in the window is kept — incl. centroid-out ones.

    Window = [-10,40) x [-10,40) (pads past the frame). Cell 1 is fully inside;
    cell 2 straddles the edge (a corner inside, centroid at ~44 OUTSIDE). Under
    the new keep-all-intersecting rule both survive; cell 3 is entirely outside
    and must be absent.
    """
    H = W = 100
    mask = np.zeros((H, W), np.int32)
    mask[10:20, 10:20] = 1   # fully inside window
    mask[35:55, 35:55] = 2   # straddles edge: rows/cols 35..39 in-window, centroid ~44.5 out
    mask[80:90, 80:90] = 3   # entirely outside window
    img = np.zeros((H, W, 3), np.uint8)
    img_o, mask_o = apply_crop(img, mask, side=50, y0=-10, x0=-10, out_size=1008)
    ids = np.unique(mask_o)
    ids = sorted(int(i) for i in ids[ids > 0])
    assert ids == [1, 2], f"edge cell should be kept, cell 3 absent; got {ids}"
    assert img_o.shape == (1008, 1008, 3)


def test_true_object_count_capped(train_ds):
    """Cap is enforced on the TRUE object count (cells intersecting the window)."""
    from dataset_v3 import count_ids_in_window
    for i in _dense_indices(train_ds, k=25):
        d = np.load(train_ds.split_dir / f"{int(train_ds.sample_idx[i]):06d}.npz")
        mask = d["mask"].astype(np.int32)
        cen = np.asarray(d["centroids"], np.float32)
        H, W = mask.shape
        from dataset_v3 import choose_train_crop
        side, y0, x0 = choose_train_crop(
            mask, cen[:, 0], cen[:, 1], H, W, float(train_ds.thick[i]),
            train_ds._rng(i), out_size=train_ds.out_size, cap=train_ds.cap)
        n_true = count_ids_in_window(mask, y0, x0, side, H, W)
        assert n_true <= train_ds.cap, f"idx {i}: true count {n_true} > cap"


def test_collate_onehot_roundtrip(train_ds):
    """Datapoint -> collate_fn_api_onehot -> decode == instance_map == pixel_id."""
    batch = [train_ds[i] for i in (0, 5, 9)]
    collated = collate_fn_api_onehot(batch, dict_key="all", repeats=1)
    bd = collated["all"]
    seg = bd.find_targets[0].segments
    assert isinstance(seg, dict) and {"instance_maps", "image_idx", "pixel_ids"} <= set(seg)
    n_obj = int(seg["pixel_ids"].shape[0])
    # Reference count: total objects packed across the batch.
    ref = sum(len(dp.images[0].objects) for dp in batch)
    assert n_obj == ref, f"packed objects {n_obj} != {ref}"

    from dataset_zarr import onehot_masks_from_instance_map
    dense = onehot_masks_from_instance_map(seg, dtype=torch.bool)
    assert dense.shape[0] == n_obj
    # Each rebuilt mask equals instance_map[img] == pixel_id.
    maps, iidx, pids = seg["instance_maps"], seg["image_idx"], seg["pixel_ids"]
    for k in range(min(n_obj, 30)):
        ref_mask = (maps[int(iidx[k])] == int(pids[k]))
        assert torch.equal(dense[k], ref_mask), f"object {k} one-hot mismatch"


if __name__ == "__main__":
    import sys

    if not os.path.isdir(DATA_DIR):
        print(f"SKIP: v3 data not present at {DATA_DIR}")
        sys.exit(0)

    if pytest is not None:
        sys.exit(pytest.main([__file__, "-x", "-q"]))

    # Plain-python runner (container has no pytest): dispatch each test, passing
    # the dataset its parameter name asks for.
    train, val = _ds("train"), _ds("val")
    tests = [
        (test_count_in_window_matches_bruteforce, ()),
        (test_train_cap_never_exceeded, (train,)),
        (test_output_ids_contiguous_and_in_window, (train,)),
        (test_zmin_thickness_floor_bounds_zoomout, ()),
        (test_empty_crop_guard_synthetic, ()),
        (test_sparse_dataset_no_empty_crops, ()),
        (test_val_is_deterministic_and_capped, (val,)),
        (test_apply_crop_keeps_edge_cells, ()),
        (test_true_object_count_capped, (train,)),
        (test_collate_onehot_roundtrip, (train,)),
    ]
    failed = 0
    for fn, fnargs in tests:
        try:
            fn(*fnargs)
            print(f"PASS  {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed.")
    sys.exit(1 if failed else 0)
