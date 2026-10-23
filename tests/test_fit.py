"""The GPU fitter (`fit.py`) and the per-window OOM retry of `run_sequence`, with stand-in
models. No GPU: budgets are passed directly or through `max_gpu_gib`, and an out-of-memory
error is a scripted `RuntimeError`."""

import json
from dataclasses import replace

import pytest
import test_tracking_fakes as fk
from test_tracking_fakes import ImageDemo

from cellsam3.video import TrackingConfig, fit, track_video
from cellsam3.video.fit import estimate_window_gib, fit_config, user_fields
from cellsam3.video.frames import preprocess_grays, to_gray01
from cellsam3.video.sequence import _track_window_with_retry, run_sequence
from cellsam3.video.window import plan_windows

CFG = {"diameter": 12.0, "prompt": "nuclear", "chunk_when_capped": 0, "reseed_every": 0}
# the macrophage movie of the design: 64 frames, 1250 px windows, default pool 768
N, SIDE = 64, 1250
MOVIE = TrackingConfig(diameter=99.2)


@pytest.fixture(scope="module")
def frames():
    """30 frames, two cells, one division at frame 15; one 151 px window at diameter 12."""
    return preprocess_grays([to_gray01(f) for f in fk.blob_frames(30, divide_at=15)])


class PoolDemo(ImageDemo):
    """`ImageDemo` that records the object pool the model was run at."""

    def init_state(self, resource_path, offload_video_to_cpu=False):
        self.seen_pool = self.max_num_objects
        return super().init_state(resource_path, offload_video_to_cpu)


class OOMDemo(ImageDemo):
    """`ImageDemo` whose first `n_oom` propagations run out of GPU memory."""

    def __init__(self, n_oom):
        super().__init__()
        self.n_oom = n_oom

    def propagate_in_video(self, state, start_frame_idx, max_frame_num_to_track):
        if self.n_oom:
            self.n_oom -= 1
            raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 GiB")
        return super().propagate_in_video(
            state, start_frame_idx, max_frame_num_to_track
        )


def est(cfg):
    return estimate_window_gib(cfg, N, SIDE)


def levers(info):
    return [lv["field"] for lv in info["levers"]]


def window_args(cfg):
    w = plan_windows(128, 128, cfg.diameter).windows[0]
    kw = {
        "offload_video": False,
        "offload_state": False,
        "seam_iou": cfg.link_iou,
        "reseed_every": cfg.reseed_every,
        "verbose": False,
    }
    return w, kw


# ------------------------------------------------------------------ fit_config ------------
# The budgets are derived from the estimate, so the tests hold after the constants are
# calibrated. With the placeholder constants this movie is ~75.7 GiB unfitted, ~42.8 GiB at
# pool 384 and ~26.4 GiB at pool 384 in chunks of 32: a 45 GiB budget is met by lever 1 alone.
def test_fit_applies_levers_in_order():
    pool_only = est(replace(MOVIE, max_num_objects=384)) + 1
    out, info = fit_config(MOVIE, n_frames=N, side=SIDE, budget_gib=pool_only)
    assert levers(info) == ["max_num_objects"] and out.chunk_frames == 0

    budget = (
        est(replace(MOVIE, max_num_objects=384, chunk_frames=32, chunk_when_capped=0))
        + 0.5
    )
    out, info = fit_config(MOVIE, n_frames=N, side=SIDE, budget_gib=budget)
    assert levers(info) == [
        "max_num_objects",
        "offload_video",
        "offload_state",
        "chunk_frames",
        "chunk_when_capped",
    ]
    assert [(lv["old"], lv["new"]) for lv in info["levers"]] == [
        (768, 384),
        (False, True),
        (False, True),
        (0, 32),
        (441, 0),
    ]
    assert out.capped_pool == 384 and out.offload_video and out.offload_state
    assert info["estimate_gib_before"] == est(MOVIE) > budget
    assert info["estimate_gib_after"] == est(out) <= budget
    assert info["levers"][-1]["estimate_gib"] == est(out) and not info["over_budget"]
    out.validate()
    assert out.user_set == MOVIE.user_set  # a lever is not the user's choice


def test_fit_skips_user_set_fields():
    budget = est(replace(MOVIE, max_num_objects=384)) + 1  # lever 1 alone would do
    cfg = MOVIE.with_overrides(max_num_objects=768)
    out, info = fit_config(cfg, n_frames=N, side=SIDE, budget_gib=budget)
    assert out.max_num_objects == 768
    assert levers(info) == [
        "offload_video",
        "offload_state",
        "chunk_frames",
        "chunk_when_capped",
    ]
    # the largest multiple of 8 that fits
    assert out.chunk_frames % 8 == 0 and 16 <= out.chunk_frames < N
    assert est(out) <= budget < est(replace(out, chunk_frames=out.chunk_frames + 8))

    # a user-set capped re-track excludes chunk_frames: the chunk lever is skipped
    cfg = MOVIE.with_overrides(max_num_objects=768, chunk_when_capped=441)
    out, info = fit_config(cfg, n_frames=N, side=SIDE, budget_gib=budget)
    assert (out.chunk_frames, out.chunk_when_capped) == (0, 441)
    assert levers(info) == ["offload_video", "offload_state"] and info["over_budget"]

    # every lever protected: nothing changes, and the run is flagged
    cfg = MOVIE.with_overrides(
        max_num_objects=768, offload_video=False, offload_state=False, chunk_frames=0
    )
    out, info = fit_config(cfg, n_frames=N, side=SIDE, budget_gib=budget)
    assert out == cfg and info["levers"] == [] and info["over_budget"]


def test_chunk_lever_follows_the_estimate(monkeypatch):
    # the chunk is judged by estimate_window_gib itself, so a refitted formula (the calibration
    # may change the side exponent) moves the lever with it, and a budget equal to the
    # estimate is met
    def refit(c, n_frames, side):  # side**1.8 instead of side**2
        fpp = min(n_frames, c.chunk_frames) if c.chunk_frames else n_frames
        return fit.BASE_GIB + fit.PEAK_K_GIB * fpp * c.max_num_objects * side**1.8

    monkeypatch.setattr(fit, "estimate_window_gib", refit)
    cfg = MOVIE.with_overrides(
        max_num_objects=768
    )  # the pool is kept: chunks must do it
    budget = refit(replace(cfg, chunk_frames=40, chunk_when_capped=0), N, SIDE)
    out, info = fit_config(cfg, n_frames=N, side=SIDE, budget_gib=budget)
    assert out.chunk_frames == 40 and not info["over_budget"]
    assert info["estimate_gib_after"] == refit(out, N, SIDE) <= budget


def test_whole_config_counts_as_user_set():
    # a whole config is the user's through its values: 768 is the default pool, so it is free
    assert "max_num_objects" not in user_fields(
        TrackingConfig(max_num_objects=768, diameter=99.2)
    )
    mine = TrackingConfig(max_num_objects=512, diameter=99.2)
    assert {"max_num_objects", "diameter"} <= user_fields(mine)
    out, info = fit_config(mine, n_frames=N, side=SIDE, budget_gib=1.0)
    assert out.max_num_objects == 512 and "max_num_objects" not in levers(info)

    # through track_video: config= is protected by value, a keyword by name
    blobs = fk.blob_frames(30, divide_at=15)
    small = TrackingConfig(**CFG, max_gpu_gib=1.0)
    for config, kw, pool in (
        (replace(small, max_num_objects=512), {}, 512),
        (small, {"max_num_objects": 768}, 768),
        (small, {}, 384),
    ):
        demo = PoolDemo()
        out = track_video(demo, blobs, config=config, verbose=False, **kw)
        assert demo.seen_pool == pool and demo.max_num_objects == 768
        assert ("max_num_objects" in levers(out.report["fit"])) == (pool == 384)


def test_no_budget_means_no_fit():
    out, info = fit_config(MOVIE, n_frames=N, side=SIDE, budget_gib=0)
    assert out is MOVIE and info["levers"] == [] and not info["over_budget"]
    assert info["estimate_gib_before"] == info["estimate_gib_after"] == est(MOVIE)
    assert set(info) == {
        "budget_gib",
        "device",
        "estimate_gib_before",
        "estimate_gib_after",
        "levers",
        "over_budget",
        "oom_retries",
    }
    # within budget: nothing to do either
    out, info = fit_config(MOVIE, n_frames=N, side=SIDE, budget_gib=est(MOVIE))
    assert out is MOVIE and info["levers"] == []


def test_chunk_floor_and_over_budget_flag():
    out, info = fit_config(MOVIE, n_frames=N, side=SIDE, budget_gib=1.0)
    assert out.chunk_frames == 16 and info["over_budget"] is True
    assert info["estimate_gib_after"] == est(out) > 1.0
    # a movie no longer than the floor: a chunk would bound nothing, so the lever is skipped
    # (and the capped re-track stays on)
    out, info = fit_config(MOVIE, n_frames=16, side=SIDE, budget_gib=1.0)
    assert (out.chunk_frames, out.chunk_when_capped) == (0, 441)
    assert info["over_budget"] is True


# ------------------------------------------------------------------ run_sequence ----------
def test_run_sequence_reports_fit(frames, capsys):
    demo = PoolDemo()
    cfg = TrackingConfig(**CFG, max_gpu_gib=1.0)
    _, rows, rep = run_sequence(demo, frames, cfg, "nuclear", verbose=False)
    fit = rep["fit"]
    # chunk_when_capped is the user's 0 already, so the chunk lever leaves it alone
    assert levers(fit) == [
        "max_num_objects",
        "offload_video",
        "offload_state",
        "chunk_frames",
    ]
    assert fit["budget_gib"] == 1.0 and fit["over_budget"] and fit["oom_retries"] == []
    json.dumps(fit)
    # the run used the fitted config: pool 384 on the model, restored after; chunks of 16
    assert demo.seen_pool == 384 and demo.max_num_objects == 768
    assert [(p[1], p[2]) for p in demo.propagations] == [(0, 16), (16, 14)]
    assert len(rows) == 3
    out = capsys.readouterr().out
    assert "fit: max_num_objects 768 -> 384 (est " in out
    assert "fit: over budget even at chunk 16" in out


def test_auto_fit_false_refuses(frames):
    demo = ImageDemo()
    cfg = TrackingConfig(**CFG, auto_fit=False, max_gpu_gib=1.0)
    with pytest.raises(MemoryError, match="auto_fit=True"):
        run_sequence(demo, frames, cfg, "nuclear", verbose=False)
    assert demo.n_init == 0  # refused before tracking


# ------------------------------------------------------------------ OOM retry -------------
@pytest.mark.parametrize(
    "n_oom, retries, passes",
    [
        (1, [15], [(0, 15), (15, 15)]),
        (2, [15, 8], [(0, 8), (8, 8), (16, 8), (24, 6)]),
        (3, [15, 8], None),
    ],
)
def test_oom_retry_halves_then_reraises(frames, capsys, n_oom, retries, passes):
    cfg = TrackingConfig(**CFG)
    w, kw = window_args(cfg)
    demo, info = OOMDemo(n_oom), {"oom_retries": []}
    if passes is None:
        with pytest.raises(RuntimeError, match="chunk_frames") as e:
            _track_window_with_retry(demo, frames, w, "nuclear", 3, cfg, kw, info)
        assert "window 3 ran out of GPU memory at 8 frames per pass" in str(e.value)
        assert "CUDA out of memory" in str(e.value.__cause__)
    else:
        sh = _track_window_with_retry(demo, frames, w, "nuclear", 3, cfg, kw, info)
        assert [(p[1], p[2]) for p in demo.propagations] == passes
        assert sh.truncated_at is None and (sh.labels.reshape(30, -1).max(1) > 0).all()
    assert info["oom_retries"] == [{"window": 3, "frames_per_pass": f} for f in retries]
    assert (
        "win   3: CUDA OOM at 30 frames/pass -> retry at 15" in capsys.readouterr().out
    )


@pytest.mark.parametrize(
    "n_frames, chunk, retries, at",
    [
        (6, 0, [], 6),  # a 6-frame window: "retry at 8" would be a longer pass
        (30, 8, [], 8),  # a chunk at the floor: a retry would repeat the pass
        (30, 16, [8], 8),
    ],
)
def test_oom_retry_stops_at_the_floor(frames, capsys, n_frames, chunk, retries, at):
    cfg = TrackingConfig(**CFG, chunk_frames=chunk)
    w, kw = window_args(cfg)
    demo, info = OOMDemo(99), {"oom_retries": []}
    with pytest.raises(RuntimeError, match=f"window 0 ran out of GPU memory at {at} "):
        _track_window_with_retry(
            demo, frames[:n_frames], w, "nuclear", 0, cfg, kw, info
        )
    assert (
        99 - demo.n_oom == len(retries) + 1
    )  # each attempt shorter than the one before
    assert info["oom_retries"] == [{"window": 0, "frames_per_pass": f} for f in retries]
    assert ("-> retry at" in capsys.readouterr().out) == bool(retries)


def test_oom_retry_leaves_other_errors_alone(frames):
    class Broken(ImageDemo):
        def propagate_in_video(self, *a, **k):
            raise RuntimeError("device-side assert triggered")

    cfg = TrackingConfig(**CFG)
    w, kw = window_args(cfg)
    info = {"oom_retries": []}
    with pytest.raises(RuntimeError, match="device-side assert"):
        _track_window_with_retry(Broken(), frames, w, "nuclear", 0, cfg, kw, info)
    assert info["oom_retries"] == []


def test_run_sequence_recovers_from_a_window_oom(frames):
    _, rows, rep = run_sequence(
        OOMDemo(1), frames, TrackingConfig(**CFG), "nuclear", verbose=False
    )
    assert rep["fit"]["oom_retries"] == [{"window": 0, "frames_per_pass": 15}]
    assert len(rows) == 3
    # auto_fit off: the run is exactly the config, so the OOM is not caught
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        run_sequence(
            OOMDemo(1),
            frames,
            TrackingConfig(**CFG, auto_fit=False),
            "nuclear",
            verbose=False,
        )
