"""`segment(..., cell_diameter="auto")` and its still-image prober, on synthetic discs.

The model is replaced at `make_predict_fn`. The stand-in labels the connected components
of the bright pixels (> 200) of plane 2, the main image, in each model window, as
`ImageDemo` does for the video estimator. Its masks come back at model resolution, as the
real predictor's do, so the measured diameter is right only if `ImageProber` maps them back
to native pixels.
"""

import numpy as np
import pytest
import test_tracking_fakes as fk
from scipy import ndimage

from cellsam3 import model as loader
from cellsam3.video.scale import MISSING_DIAMETER_HINT, equivalent_diameters
from cellsam3.video.window import Window


def fake_make_predict_fn(
    model, device="cpu", score_threshold=0.5, mask_threshold=0.5, amp=False
):
    def predict_fn(images, text_prompt):
        out = []
        for x in images:
            lab, n = ndimage.label(np.rint(x[2].numpy() * 255) > 200)
            masks = lab[None] == np.arange(1, n + 1)[:, None, None]
            out.append((masks, np.ones(n, np.float32)))
        return out

    return predict_fn


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setattr(loader, "make_predict_fn", fake_make_predict_fn)
    return object()  # the stand-in predictor never reads the model


def disc_image(size: int, r: int, spacing: int):
    """A uint16 image of radius-`r` discs on a square grid, bright (3000) on a dim (100)
    background as in `fk.blob_frames`. Also returns the disc count and the true median
    diameter."""
    c = np.arange(spacing // 2, size - r, spacing)
    masks = np.stack([fk.disc(size, y, x, r) for y in c for x in c])
    img = np.full((size, size), 100, np.uint16)
    img[masks.any(0)] = 3000
    return img, len(masks), float(np.median(equivalent_diameters(masks)))


def test_auto_diameter_matches_known_discs(fake_model, capsys):
    img, n, d_true = disc_image(512, 12, 48)
    est = loader.estimate_image_diameter(fake_model, img, verbose=False)
    assert est["ok"] and est["converged"] and est["reason"] is None
    assert abs(est["d_native"] / d_true - 1) < 0.10
    # 24 px cells need a window much smaller than the 512 px frame: the refine phase moved
    assert est["trail"][-1]["side"] < 400

    # "auto" segments as if the estimate had been given, and says which diameter it used
    auto = loader.segment(fake_model, img, cell_diameter="auto")
    assert capsys.readouterr().out.startswith(f"scale: d={est['d_native']:.1f} px")
    given = loader.segment(fake_model, img, cell_diameter=est["d_native"])
    assert (auto == given).all() and len(np.unique(auto)) - 1 == n


def test_auto_on_small_image_runs_ladder_outward(fake_model):
    img, _, _ = disc_image(256, 6, 32)  # 12 px discs
    est = loader.estimate_image_diameter(fake_model, img, verbose=False)
    assert est["ok"]
    # the first probe is the whole 256 px image, not the 1008 px model input
    assert est["trail"][0]["phase"] == "search" and est["trail"][0]["side"] == 256


def test_auto_raises_named_error_on_blank_image(fake_model):
    with pytest.raises(ValueError) as e:
        loader.segment(
            fake_model, np.zeros((128, 128), np.uint16), cell_diameter="auto"
        )
    msg = str(e.value)
    assert msg.startswith("could not estimate the cell diameter")
    assert ">= 6" in msg and msg.endswith(MISSING_DIAMETER_HINT)


def test_none_keeps_native_scale(fake_model, monkeypatch):
    def never(*a, **k):
        raise AssertionError("cell_diameter=None must not estimate the diameter")

    monkeypatch.setattr(loader, "estimate_image_diameter", never)
    lab = loader.segment(fake_model, fk.blob_frames(1)[0], cell_diameter=None)
    assert lab.shape == (128, 128) and lab.max() == 2


def test_unknown_string_diameter_is_rejected(fake_model):
    with pytest.raises(ValueError, match="number, None or 'auto'"):
        loader.segment(fake_model, fk.blob_frames(1)[0], cell_diameter="big")


def test_image_prober_returns_masks_in_window_pixels(fake_model):
    disc = fk.disc(100, 50, 50, 10)
    frame = np.zeros((100, 100, 3), np.uint8)
    frame[disc] = 255
    prober = loader.ImageProber(fake_model, "wholecell", 0.5, 0.5, "cpu")
    # a window past the frame edge: the read is zero-padded, the masks are window-sized
    masks = prober(frame, Window(y=-20, x=-20, side=150))
    assert masks.shape == (1, 150, 150) and masks.dtype == bool and prober.calls == 1
    # the disc is where the window puts it (centre 50 + 20) and at its native size: a mask
    # left at model resolution would be 1008 / 150 = 6.7x wider
    ys, xs = np.nonzero(masks[0])
    assert abs(ys.mean() - 70) <= 1 and abs(xs.mean() - 70) <= 1
    d = equivalent_diameters(masks)[0] / equivalent_diameters(disc[None])[0]
    assert abs(d - 1) < 0.10
