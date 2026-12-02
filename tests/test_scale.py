"""The diameter estimator (`scale.py`) and tracking without a diameter, on synthetic discs with
the stand-in detector `ImageDemo`. Its masks come back in window pixels, as SAM 3's do, and the
prober reduces them to their areas, so the measured diameter is the painted one at every window
size."""

import numpy as np
import pytest
import test_tracking_fakes as fk
from test_tracking_fakes import ImageDemo

from cellsam3.video import TrackedVideo, TrackingConfig, Weights, track_video
from cellsam3.video.frames import preprocess_grays, to_gray01
from cellsam3.video.run import build_parser, config_from_args, track
from cellsam3.video.scale import (
    MISSING_DIAMETER_HINT,
    Prober,
    ScaleEstimate,
    _resize_crop,
    equivalent_diameters,
    estimate,
    estimate_diameter,
    mask_areas,
    search_ladder,
)
from cellsam3.video.window import Window

R = 6  # disc radius: a 12 px diameter
KW = {
    "text_prompt": "nuclear",
    "chunk_when_capped": 0,
    "reseed_every": 0,
    "verbose": False,
}


def grid_masks(size: int, spacing: int = 32) -> np.ndarray:
    """`(N, size, size)` masks of radius-`R` discs on a square grid."""
    c = np.arange(spacing // 2, size - R, spacing)
    return np.stack([fk.disc(size, y, x, R) for y in c for x in c])


def paint(masks: np.ndarray, n: int, with_cells=None) -> list:
    """`n` uint16 frames, bright where `masks` are on the frames in `with_cells` (default all),
    background only on the others."""
    on = masks.any(0)
    out = []
    for t in range(n):
        img = np.full(on.shape, 100, np.uint16)
        if with_cells is None or t in with_cells:
            img[on] = 3000
        out.append(img)
    return out


def true_diameter(masks: np.ndarray) -> float:
    return float(np.median(equivalent_diameters(mask_areas(masks))))


def prepare(frames) -> list:
    return preprocess_grays([to_gray01(f) for f in frames])


def test_estimate_recovers_disc_diameter():
    masks = grid_masks(384)
    est = estimate(
        Prober(ImageDemo(), "nuclear"), prepare(paint(masks, 2)), verbose=False
    )
    assert est["ok"] and est["converged"] and est["reason"] is None
    assert abs(est["d_native"] / true_diameter(masks) - 1) < 0.10
    # it started at the whole frame, which is far too wide for 12 px cells, and moved in
    refine = [t for t in est["trail"] if t["phase"] == "refine"]
    assert est["trail"][0]["side"] == 384 and refine[0]["side"] == 384
    assert refine[-1]["side"] < 200 and len(refine) >= 2


def test_prober_returns_native_areas_not_masks():
    masks = grid_masks(96)  # 9 discs
    frame = prepare(paint(masks, 1))[0]
    prober = Prober(ImageDemo(), "nuclear")
    areas = prober(frame, Window(y=0, x=0, side=96))
    # one float per instance: its pixel count in the window, which is native pixels
    assert areas.shape == (len(masks),) and areas.dtype == np.float64
    assert sorted(areas) == sorted(masks.reshape(len(masks), -1).sum(1))
    # a window past the edge reads zero padding: the clipped disc is clipped, not rescaled
    corner = prober(frame, Window(y=-16, x=-16, side=32))
    assert corner.tolist() == [masks[0][:16, :16].sum()]
    blank = prober(np.zeros_like(frame), Window(y=0, x=0, side=96))
    assert blank.shape == (0,) and prober.calls == 3
    # the debris floor is on the area: 11 px^2 is dropped, 12 px^2 is kept
    d = equivalent_diameters(np.array([11.0, 12.0, 4.0 * np.pi]))
    np.testing.assert_allclose(d, [2.0 * np.sqrt(12.0 / np.pi), 4.0])
    # a mask stack is the old contract: refuse it instead of reading pixels as areas
    with pytest.raises(ValueError, match="mask_areas"):
        equivalent_diameters(np.ones((3, 8, 8), dtype=bool))


def test_estimate_fails_on_empty_field():
    black = prepare([np.zeros((128, 128), np.uint16)] * 2)
    est = estimate(Prober(ImageDemo(), "nuclear"), black, verbose=False)
    assert est["ok"] is False and est["d_native"] is None
    assert ">= 6" in est["reason"]
    assert all(t["phase"] == "search" for t in est["trail"])


def test_estimate_diameter_retries_with_more_frames():
    # two cells in opposite corners, only on frames 20-29: the default probe frames (0 and 29)
    # pool at most 2 instances on any window side, 8 frames (21, 25 and 29 with cells) pool 6
    masks = np.stack([fk.disc(128, 10, 10, R), fk.disc(128, 117, 117, R)])
    frames = paint(masks, 30, with_cells=range(20, 30))
    est = estimate_diameter(ImageDemo(), frames, "nuclear", n_frames=2, verbose=False)
    assert est.ok and est.n_frames == 8
    assert abs(est.d_native / true_diameter(masks) - 1) < 0.10
    phases = [t["phase"] for t in est.trail]
    i = phases.index("retry")
    assert "search" in phases[:i] and "search" in phases[i + 1 :]
    assert est.trail[i]["n_frames"] == 8 and ">= 6" in est.trail[i]["reason"]
    assert est.reason.startswith("retried on 8 frames after 2")
    assert est.to_dict()["trail"] == est.trail


def test_search_ladder_goes_both_ways():
    assert search_ladder(512, 512)[:3] == [512, 320, 819]


def test_track_video_estimates_when_no_diameter(monkeypatch):
    from cellsam3.video import sequence

    # the report does not carry the config, so read the one run_sequence is given
    seen, real = [], sequence.run_sequence

    def spy(demo, frames, cfg, *a, **k):
        seen.append(cfg)
        return real(demo, frames, cfg, *a, **k)

    monkeypatch.setattr(sequence, "run_sequence", spy)
    frames = paint(grid_masks(160), 6)
    out = track_video(ImageDemo(), frames, **KW)
    assert isinstance(out, TrackedVideo) and out.report["scale"]["ok"]
    d = out.report["scale"]["d_native"]
    assert out.report["plan"]["d_native"] == d
    want = track_video(ImageDemo(), frames, cell_diameter=d, **KW)
    assert "scale" not in want.report
    assert (out.labels == want.labels).all() and (out.rows == want.rows).all()
    assert out.n_tracks == 25
    # a measured diameter is not the user's; cell_diameter= is
    assert seen[0].diameter == d and "diameter" not in seen[0].user_set
    assert seen[1].diameter == d and "diameter" in seen[1].user_set


def test_track_video_raises_named_error_without_cells():
    demo = ImageDemo()
    with pytest.raises(ValueError) as e:
        track_video(demo, np.zeros((4, 128, 128), np.uint16), **KW)
    msg = str(e.value)
    assert msg.startswith("could not estimate the cell diameter")
    assert msg.endswith(MISSING_DIAMETER_HINT)
    assert demo.propagations == []  # nothing was tracked


def test_folder_runner_estimates_when_no_diameter(tmp_path):
    seq = tmp_path / "mydata" / "01"
    fk.write_sequence(seq, paint(grid_masks(160), 6))
    cfg = TrackingConfig(prompt="nuclear", chunk_when_capped=0, reseed_every=0)
    rep = track(seq, tmp_path / "res", Weights(), cfg, demo=ImageDemo(), verbose=False)
    assert rep["scale"]["ok"] and rep["plan"]["d_native"] == rep["scale"]["d_native"]


def test_cli_diameter_auto_equals_omitted(tmp_path):
    req = [
        "--output",
        "o",
        "--weights",
        "w",
        "--backbone-ckpt",
        "b",
        "--tracker-ckpt",
        "t",
    ]

    def cfg(folder, *argv):
        return config_from_args(
            build_parser().parse_args(["--input", str(folder), *req, *argv])
        )[0]

    d = tmp_path / "mydata" / "01"
    d.mkdir(parents=True)
    assert cfg(d, "--diameter", "auto").diameter == cfg(d).diameter == 0.0
    # on a preset folder an omitted flag keeps the preset's diameter; auto asks for the estimate
    p = tmp_path / "PhC-C2DL-PSC" / "01"
    p.mkdir(parents=True)
    assert cfg(p).diameter == 12.0 and cfg(p, "--diameter", "AUTO").diameter == 0.0


def test_diameter_search_retries_smaller_crops_after_cuda_oom():
    attempted = []

    def prober(frame, window):
        attempted.append(window.side)
        prober.calls += 1
        if window.side >= 384:
            raise RuntimeError("CUDA out of memory")
        return np.full(8, np.pi * 6**2)

    prober.calls = 0
    result = estimate(prober, [np.zeros((384, 384, 3), np.uint8)], verbose=False)
    assert result["ok"] and result["d_native"] == pytest.approx(12)
    assert result["trail"][0] == {"phase": "oom", "side": 384}
    assert max(attempted[1:]) < attempted[0]


class RecordingImageDemo(ImageDemo):
    """`ImageDemo` that records the spatial shape of every image passed to `init_state`."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.init_shapes = []

    def init_state(self, resource_path, offload_video_to_cpu=False):
        st = super().init_state(resource_path, offload_video_to_cpu)
        self.init_shapes.extend(a.shape[:2] for a in self._pils)
        return st


def test_prober_downsamples_large_windows_and_scales_areas_to_native():
    c = np.arange(200, 2016 - 60, 400)
    masks = np.stack([fk.disc(2016, y, x, 60) for y in c for x in c])
    frame = prepare(paint(masks, 1))[0]

    demo = RecordingImageDemo()
    prober = Prober(demo, "nuclear")
    areas = prober(frame, Window(y=0, x=0, side=2016))

    assert demo.init_shapes == [(1008, 1008)]
    assert areas.shape == (len(masks),) and areas.dtype == np.float64
    np.testing.assert_allclose(
        np.sort(areas), np.sort(mask_areas(masks)), rtol=0.05
    )


def test_estimate_diameter_large_frame_caps_crop_and_tracks_max_per_window():
    c = np.arange(160, 1600 - 65, 320)
    masks = np.stack([fk.disc(1600, y, x, 65) for y in c for x in c])
    frames = paint(masks, 2)

    demo = RecordingImageDemo()
    est = estimate_diameter(demo, frames, "nuclear", n_frames=2, verbose=False)

    assert est.ok and est.converged
    assert abs(est.d_native / true_diameter(masks) - 1) < 0.10
    assert demo.init_shapes and all(
        h <= 1008 and w <= 1008 for h, w in demo.init_shapes
    )
    assert est.max_per_window == len(masks) > 0
    assert est.to_dict()["max_per_window"] == est.max_per_window

    # Existing positional construction without max_per_window defaults to 0
    legacy = ScaleEstimate(None, False, 0, False, 1, [], "failed", 2)
    assert legacy.max_per_window == 0


def test_resize_crop_noop_and_pillow_fallback(monkeypatch):
    import builtins

    crop = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
    assert _resize_crop(crop, 64) is crop

    real_import = builtins.__import__

    def no_cv2(name, *args, **kwargs):
        if name == "cv2":
            raise ImportError("no cv2")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_cv2)
    out = _resize_crop(crop, 32)
    assert out.shape == (32, 32, 3) and out.dtype == np.uint8
