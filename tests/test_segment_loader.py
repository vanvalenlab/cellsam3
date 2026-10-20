"""Tests for cellsam3.model: preprocessing, tiling and stitching with a stub model.

The SAM 3 forward pass is replaced by a stub that "detects" bright disks in plane 2.
Tests that need the real model are skipped when sam3 or weights are absent.
"""

import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import ndimage

from cellsam3 import model as loader

Q = 64
MASK_RES = 288


def stub_run_model(model, x, text_prompt, device):
    """Detect connected bright regions in plane 2 and emit SAM 3 style logits."""
    b, _, s, _ = x.shape
    class_logits = torch.full((b, Q, 1), -20.0)
    mask_logits = torch.full((b, Q, MASK_RES, MASK_RES), -20.0)
    for i in range(b):
        fg = (x[i, 2] > -0.5).cpu().numpy()  # normalised value > -0.5 means raw > 0.25
        lab, n = ndimage.label(fg)
        for k in range(1, min(n, Q) + 1):
            m = torch.from_numpy((lab == k).astype(np.float32))[None, None]
            small = F.interpolate(
                m, size=(MASK_RES, MASK_RES), mode="bilinear", align_corners=False
            )[0, 0]
            mask_logits[i, k - 1] = (small - 0.5) * 40.0
            class_logits[i, k - 1] = 20.0
    return class_logits, mask_logits


@pytest.fixture
def stub(monkeypatch):
    monkeypatch.setattr(loader, "_run_model", stub_run_model)
    return object()


def disks(h, w, centres, radius, value=0.9):
    img = np.zeros((h, w), np.float32)
    yy, xx = np.ogrid[:h, :w]
    for cy, cx in centres:
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius**2] = value
    return img


def grid_centres(h, w, step, margin):
    return [
        (y, x)
        for y in range(margin, h - margin, step)
        for x in range(margin, w - margin, step)
    ]


# ---------------------------------------------------------------------------
# Channel layout and scaling
# ---------------------------------------------------------------------------
def test_single_channel_goes_to_plane_2():
    out = loader.to_three_channel(np.full((8, 9), 0.5, np.float32))
    assert out.shape == (8, 9, 3) and out.dtype == np.float32
    assert out[..., 0].max() == 0 and out[..., 1].max() == 0
    assert np.allclose(out[..., 2], 0.5)


def test_two_channels_go_to_planes_1_and_2():
    a = np.stack([np.full((6, 6), 0.2), np.full((6, 6), 0.7)], axis=-1).astype(
        np.float32
    )
    out = loader.to_three_channel(a)
    assert np.allclose(out[..., 1], 0.2) and np.allclose(out[..., 2], 0.7)
    assert out[..., 0].max() == 0


def test_channel_first_input_is_transposed():
    chw = np.random.default_rng(0).random((3, 20, 30)).astype(np.float32)
    out = loader.to_three_channel(chw)
    assert out.shape == (20, 30, 3)
    assert np.allclose(out[..., 1], chw[1])


def test_integer_images_scale_by_dtype_range():
    u16 = np.full((4, 4), 1000, np.uint16)
    out = loader.to_three_channel(u16)
    assert out[..., 2].max() == pytest.approx(1000 / 65535)
    u8 = np.full((4, 4), 255, np.uint8)
    assert loader.to_three_channel(u8)[..., 2].max() == pytest.approx(1.0)


def test_rejects_bad_shapes():
    with pytest.raises(ValueError):
        loader.to_three_channel(np.zeros((4, 4, 5)))
    with pytest.raises(ValueError):
        loader.to_three_channel(np.zeros(5))


def test_preprocess_minmax_without_clahe():
    img = np.zeros((16, 16, 3), np.float32)
    img[..., 2] = np.linspace(0.2, 0.6, 16)[None, :]
    out = loader.preprocess_like_training(img, apply_clahe=False)
    assert out.dtype == np.uint8
    assert out[..., 2].min() == 0 and out[..., 2].max() == 255
    assert out[..., 0].max() == 0 and out[..., 1].max() == 0


def test_preprocess_clahe_keeps_empty_channel_empty():
    rng = np.random.default_rng(1)
    img = np.zeros((128, 128, 3), np.float32)
    img[..., 2] = rng.random((128, 128))
    out = loader.preprocess_like_training(img, apply_clahe=True)
    assert out[..., 0].max() == 0 and out[..., 1].max() == 0
    assert out[..., 2].std() > 0


def test_resolve_zoom():
    assert loader.resolve_zoom(None) == 1.0
    assert loader.resolve_zoom(0) == 1.0
    assert loader.resolve_zoom(40) == pytest.approx(2.0)
    assert loader.resolve_zoom(160) == pytest.approx(0.5)
    assert loader.resolve_zoom(0.01) == 8.0
    assert loader.resolve_zoom(1e6) == 0.1


def test_extract_state_dict_and_query_count():
    t = torch.zeros(5, 4)
    sd = {"module.transformer.decoder.query_embed.weight": t}
    out = loader._extract_state_dict({"model_state_dict": sd, "step": 1})
    assert list(out) == ["transformer.decoder.query_embed.weight"]
    assert loader._query_count(out) == 5
    assert loader._query_count({}) == 200
    assert loader._extract_state_dict(out) is out


def test_unknown_patch_is_rejected():
    with pytest.raises(ValueError):
        loader.apply_patches(["nope"])
    called = []
    loader.apply_patches([lambda: called.append(1)])
    assert called == [1]


# ---------------------------------------------------------------------------
# Predict function
# ---------------------------------------------------------------------------
def test_predict_fn_clamps_and_sorts(monkeypatch):
    def fake(model, x, prompt, device):
        cl = torch.tensor([[[0.0], [float("nan")], [50.0], [-50.0], [3.0]]])
        ml = torch.zeros(1, 5, 4, 4)
        ml[0, 2] = 5.0
        ml[0, 4] = float("nan")
        return cl, ml

    monkeypatch.setattr(loader, "_run_model", fake)
    fn = loader.make_predict_fn(object(), device="cpu", score_threshold=0.5)
    ((masks, scores),) = fn(torch.zeros(1, 3, 8, 8), "wholecell")
    assert masks.shape == (3, 8, 8)
    assert list(scores) == sorted(scores, reverse=True)
    assert scores[0] == pytest.approx(
        torch.sigmoid(torch.tensor(10.0)).item()
    )  # clamped at 10
    assert masks[0].all()  # strong positive logits
    assert not masks[
        2
    ].any()  # NaN mask logits become 0 -> sigmoid 0.5, not above threshold


# ---------------------------------------------------------------------------
# End to end with the stub
# ---------------------------------------------------------------------------
def test_single_window_path(stub):
    centres = grid_centres(300, 400, 100, 50)
    img = disks(300, 400, centres, 20)
    lab = loader.segment(stub, img, preprocess=False)
    assert lab.shape == (300, 400) and lab.dtype == np.int32
    assert lab.max() == len(centres)
    truth = img > 0
    assert ((lab > 0) == truth).mean() > 0.99


def test_tiled_path_counts_every_cell_once(stub):
    centres = grid_centres(2200, 2900, 130, 60)
    img = disks(2200, 2900, centres, 25)
    lab = loader.segment(stub, img, preprocess=False, tile_batch_size=3)
    assert lab.shape == (2200, 2900)
    assert lab.max() == len(centres)
    areas = np.bincount(lab.ravel())[1:]
    expected = np.pi * 25**2
    assert np.all(np.abs(areas - expected) / expected < 0.15)


def test_cells_straddling_core_boundaries_are_not_split_or_doubled(stub):
    core = loader.MODEL_INPUT - 2 * loader.DEFAULT_HALO
    centres = [(300, core), (core, 300), (core, core), (2 * core, 500), (500, 2 * core)]
    img = disks(1700, 1700, centres, 22)
    lab = loader.segment(stub, img, preprocess=False)
    assert lab.max() == len(centres)
    for cy, cx in centres:
        assert lab[cy, cx] > 0
        ids = np.unique(lab[cy - 5 : cy + 5, cx - 5 : cx + 5])
        assert len(ids[ids > 0]) == 1


def test_cell_diameter_rescales_and_restores_shape(stub):
    centres = grid_centres(600, 700, 60, 30)
    img = disks(600, 700, centres, 8)  # diameter 16 px
    lab = loader.segment(
        stub, img, cell_diameter=16, preprocess=False
    )  # zoom 5 -> 3500 px, tiled
    assert lab.shape == (600, 700)
    assert lab.max() == len(centres)


def test_default_preprocess_runs_and_keeps_shape(stub):
    rng = np.random.default_rng(2)
    base = disks(256, 256, grid_centres(256, 256, 64, 32), 14, value=0.8)
    img = (base + 0.05 * rng.random((256, 256))).astype(np.float32)
    lab = loader.segment(stub, img)
    assert lab.shape == (256, 256) and lab.max() >= 1


def test_blank_image_gives_empty_map(stub):
    lab = loader.segment(stub, np.zeros((100, 120), np.float32))
    assert lab.shape == (100, 120) and lab.max() == 0


def test_channel_first_three_channel_input(stub):
    img = disks(200, 200, [(100, 100)], 20)
    chw = np.stack([np.zeros_like(img), np.zeros_like(img), img])
    lab = loader.segment(stub, chw, preprocess=False)
    assert lab.shape == (200, 200) and lab.max() == 1


# ---------------------------------------------------------------------------
# Real model (skipped without sam3 and weights)
# ---------------------------------------------------------------------------
def test_real_model_smoke():
    pytest.importorskip("sam3")
    ckpt = os.environ.get("CELLSAM3_TEST_CHECKPOINT")
    if not ckpt or not os.path.exists(ckpt) or not torch.cuda.is_available():
        pytest.skip("set CELLSAM3_TEST_CHECKPOINT and use a CUDA host to run this test")
    model = loader.load_model(ckpt, device="cuda")
    img = disks(512, 512, grid_centres(512, 512, 64, 32), 12)
    lab = loader.segment(model, img)
    assert lab.shape == (512, 512) and lab.dtype == np.int32


def test_predict_fn_runs_one_image_per_forward(monkeypatch):
    # SAM 3's batched forward is not independent across images, so every image gets its own
    # pass; the stub would also give the same answer batched, so check the calls themselves.
    sizes = []

    def recording(model, x, prompt, device):
        sizes.append(x.shape[0])
        return stub_run_model(model, x, prompt, device)

    monkeypatch.setattr(loader, "_run_model", recording)
    fn = loader.make_predict_fn(object(), device="cpu")
    img = torch.from_numpy(disks(64, 64, [(32, 32)], 8))
    out = fn(torch.stack([torch.stack([img] * 3)] * 3), "wholecell")
    assert sizes == [1, 1, 1] and len(out) == 3 and all(len(m) == 1 for m, _ in out)
