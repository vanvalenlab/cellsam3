"""The GPU fitter (`fit.py`) and the per-window OOM retry of `run_sequence`, with stand-in
models. No GPU: budgets are passed directly or through `max_gpu_gib`, and an out-of-memory
error is a scripted `RuntimeError`."""

import json
from dataclasses import replace

import numpy as np
import pytest
import test_tracking_fakes as fk
import tifffile
from test_tracking_fakes import ImageDemo

from cellsam3.video import TrackingConfig, fit, run, track_video
from cellsam3.video.fit import estimate_window_gib, fit_config, user_fields
from cellsam3.video.frames import preprocess_grays, to_gray01
from cellsam3.video.sequence import (
    GPUBudgetError,
    OutOfGPUMemory,
    _track_window_with_retry,
    run_sequence,
)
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
# The budgets are derived from the estimate, so the tests hold if the constants are refitted.
# With the calibrated constants this movie is ~37.2 GiB unfitted and ~36.6 GiB in chunks of
# 32: a 45 GiB budget (the 48 GB card of the design) needs no lever at all.
def test_calibrated_estimate_ignores_pool_side_and_offload():
    # the 2026-10-23 calibration: a ~36 GiB floor plus 0.019 GiB per frame of one pass
    assert est(MOVIE) == pytest.approx(fit.BASE_GIB + fit.FRAME_GIB * N)
    assert (
        35.9 <= est(MOVIE) < 45
    )  # above the measured arm-0 maximum, below the 48 GB budget
    for other in (
        replace(MOVIE, max_num_objects=384),
        replace(MOVIE, offload_video=True, offload_state=True),
    ):
        assert est(other) == est(MOVIE)
    assert estimate_window_gib(MOVIE, N, 294) == est(MOVIE)
    out, info = fit_config(MOVIE, n_frames=N, side=SIDE, budget_gib=45.0)
    assert out is MOVIE and info["levers"] == [] and not info["over_budget"]
    assert not hasattr(fit, "PEAK_K_GIB")


def test_old_estimate_name_is_the_per_window_estimate():
    from cellsam3.video.sequence import estimate_gpu_gib

    # the old signature took the window count; the peak is per window, so it is not used
    assert estimate_gpu_gib(MOVIE, 16, N, SIDE) == estimate_window_gib(MOVIE, N, SIDE)


@pytest.mark.parametrize(
    "n_frames,budget,explicit,expected",
    [
        (92, 45, None, None),
        (92, 26, None, 8),
        (92, 23, None, 4),
        (93, 23, None, 4),
        (120, 22, None, 4),
        (92, 17, None, 2),
        (92, 15, None, 1),
        (92, 23, 8, 8),
    ],
)
def test_batch_fit_envelope(n_frames, budget, explicit, expected):
    cfg = MOVIE.with_overrides(frame_batch_size=explicit)
    out, info = fit_config(
        cfg,
        n_frames=n_frames,
        side=SIDE,
        budget_gib=budget,
        can_reduce_frame_batch=True,
    )
    assert out.frame_batch_size == expected
    if explicit is not None:
        assert "frame_batch_size" not in levers(info)
    elif expected is None:
        assert out.chunk_frames == 0
        assert info["levers"] == [] and not info["over_budget"]
    else:
        assert out.chunk_frames == 0
        assert levers(info) == ["frame_batch_size"]
        assert info["estimate_gib_after"] <= budget and not info["over_budget"]


def test_combined_batch_and_chunk_fit_on_long_movie():
    out, info = fit_config(
        MOVIE,
        n_frames=500,
        side=SIDE,
        budget_gib=18.0,
        can_reduce_frame_batch=True,
    )
    assert out.frame_batch_size == 1
    assert out.chunk_frames > fit.MIN_CHUNK and out.chunk_frames % fit.CHUNK_STEP == 0
    assert levers(info) == ["frame_batch_size", "chunk_frames", "chunk_when_capped"]
    assert info["estimate_gib_after"] <= 18.0 and not info["over_budget"]


def test_multiplex_density_scaling_and_native_upsampling():
    cfg_b1 = MOVIE.with_overrides(frame_batch_size=1)
    e12 = estimate_window_gib(cfg_b1, N, 1008, objects_per_window=12)
    e50 = estimate_window_gib(cfg_b1, N, 1008, objects_per_window=50)
    e160 = estimate_window_gib(cfg_b1, N, 1008, objects_per_window=160)
    assert e12 < e50 < e160

    # side <= 1008 adds no mask-upsampling overhead; side > 1008 with objects > 0 does
    assert estimate_window_gib(
        MOVIE, N, 512, objects_per_window=50
    ) == estimate_window_gib(MOVIE, N, 1008, objects_per_window=50)
    assert estimate_window_gib(
        MOVIE, N, SIDE, objects_per_window=0
    ) == estimate_window_gib(MOVIE, N, 1008, objects_per_window=0)
    assert estimate_window_gib(
        MOVIE, N, SIDE, objects_per_window=50
    ) > estimate_window_gib(MOVIE, N, 1008, objects_per_window=50)

    # 160 objects (10 buckets): reduces frame_batch_size for detector AND chunks for tracker
    out, info = fit_config(
        MOVIE,
        n_frames=N,
        side=SIDE,
        budget_gib=36.5,
        can_reduce_frame_batch=True,
        objects_per_window=160,
    )
    assert out.frame_batch_size == 8
    assert out.chunk_frames == 24
    assert levers(info) == ["frame_batch_size", "chunk_frames", "chunk_when_capped"]
    assert info["estimate_gib_after"] <= 36.5 and not info["over_budget"]


def test_text_tracking_applies_and_restores_fitted_batch(frames):
    demo = PoolDemo()
    demo.batched_grounding_batch_size = demo.postprocess_batch_size = 16
    cfg = TrackingConfig(**CFG, max_gpu_gib=23)
    _, _, report = run_sequence(demo, frames, cfg, "nuclear", verbose=False)
    assert levers(report["fit"]) == ["frame_batch_size"]
    assert [p[2] for p in demo.propagations] == [len(frames)]
    assert (demo.batched_grounding_batch_size, demo.postprocess_batch_size) == (16, 16)


def test_detect_tracking_applies_and_restores_fitted_batch(frames):
    class BatchPointDemo(fk.PointDemo):
        def __init__(self):
            super().__init__()
            self.seen_batches = []

        def init_state(self, resource_path, offload_video_to_cpu=False):
            self.seen_batches.append(
                (self.batched_grounding_batch_size, self.postprocess_batch_size)
            )
            return super().init_state(resource_path, offload_video_to_cpu)

    demo = BatchPointDemo()
    demo.batched_grounding_batch_size = demo.postprocess_batch_size = 16
    cfg = TrackingConfig(**CFG, max_gpu_gib=22)
    points = [[1, 0, 40, 30, 1]]
    _, _, report = run_sequence(
        demo, frames, cfg, "nuclear", verbose=False, points=points, detect=True
    )
    assert levers(report["fit"]) == ["frame_batch_size"]
    assert report["fit"]["levers"][0]["new"] == 4
    assert demo.seen_batches and set(demo.seen_batches) == {(4, 4)}
    assert demo.propagations[0][2] == len(frames)
    assert (demo.batched_grounding_batch_size, demo.postprocess_batch_size) == (16, 16)


def test_fit_applies_only_the_chunk_lever():
    c32 = est(replace(MOVIE, chunk_frames=32, chunk_when_capped=0))
    c40 = est(replace(MOVIE, chunk_frames=40, chunk_when_capped=0))
    budget = (c32 + c40) / 2
    out, info = fit_config(MOVIE, n_frames=N, side=SIDE, budget_gib=budget)
    assert levers(info) == ["chunk_frames", "chunk_when_capped"]
    assert [(lv["old"], lv["new"]) for lv in info["levers"]] == [(0, 32), (441, 0)]
    # the pool and offload do not lower the peak (measured), so they are never pulled
    assert (out.max_num_objects, out.capped_pool) == (768, 384)
    assert not (out.offload_video or out.offload_state)
    assert info["estimate_gib_before"] == est(MOVIE) > budget
    assert info["estimate_gib_after"] == est(out) == c32 <= budget
    assert info["levers"][-1]["estimate_gib"] == est(out) and not info["over_budget"]
    out.validate()
    assert out.user_set == MOVIE.user_set  # a lever is not the user's choice

    # nothing fits: still only the chunk, at the floor, and the run is flagged
    out, info = fit_config(MOVIE, n_frames=N, side=SIDE, budget_gib=1.0)
    assert levers(info) == ["chunk_frames", "chunk_when_capped"] and info["over_budget"]
    assert out.max_num_objects == 768 and not out.offload_video


def test_fit_skips_user_set_fields():
    budget = est(replace(MOVIE, chunk_frames=32, chunk_when_capped=0)) + 0.01
    # a user-set pool is kept, and the chunk lever still applies
    cfg = MOVIE.with_overrides(max_num_objects=768)
    out, info = fit_config(cfg, n_frames=N, side=SIDE, budget_gib=budget)
    assert out.max_num_objects == 768
    assert levers(info) == ["chunk_frames", "chunk_when_capped"]
    # the largest multiple of 8 that fits
    assert out.chunk_frames % 8 == 0 and 16 <= out.chunk_frames < N
    assert est(out) <= budget < est(replace(out, chunk_frames=out.chunk_frames + 8))

    # a user-set capped re-track excludes chunk_frames: the chunk lever is skipped
    cfg = MOVIE.with_overrides(chunk_when_capped=441)
    out, info = fit_config(cfg, n_frames=N, side=SIDE, budget_gib=budget)
    assert (out.chunk_frames, out.chunk_when_capped) == (0, 441)
    assert info["levers"] == [] and info["over_budget"]

    # the chunk protected: nothing changes, and the run is flagged
    cfg = MOVIE.with_overrides(chunk_frames=0)
    out, info = fit_config(cfg, n_frames=N, side=SIDE, budget_gib=budget)
    assert out == cfg and info["levers"] == [] and info["over_budget"]


def test_chunk_lever_follows_the_estimate(monkeypatch):
    # the chunk is judged by estimate_window_gib itself, so a refitted formula moves the
    # lever with it, and a budget equal to the estimate is met
    def refit(c, n_frames, side):  # a steeper frame term that also grows with the side
        return fit.BASE_GIB + 0.05 * fit.frames_per_pass(c, n_frames) * side / 1000

    monkeypatch.setattr(fit, "estimate_window_gib", refit)
    budget = refit(replace(MOVIE, chunk_frames=40, chunk_when_capped=0), N, SIDE)
    out, info = fit_config(MOVIE, n_frames=N, side=SIDE, budget_gib=budget)
    assert out.chunk_frames == 40 and not info["over_budget"]
    assert info["estimate_gib_after"] == refit(out, N, SIDE) <= budget


def test_whole_config_counts_as_user_set():
    # a whole config is the user's through its values: 768 is the default pool, so it is free
    assert "max_num_objects" not in user_fields(
        TrackingConfig(max_num_objects=768, diameter=99.2)
    )
    mine = TrackingConfig(max_num_objects=512, diameter=99.2)
    assert {"max_num_objects", "diameter"} <= user_fields(mine)
    chunked = TrackingConfig(chunk_frames=48, chunk_when_capped=0, diameter=99.2)
    out, info = fit_config(chunked, n_frames=N, side=SIDE, budget_gib=1.0)
    assert out.chunk_frames == 48 and levers(info) == [] and info["over_budget"]

    # through track_video: config= is protected by value, a keyword by name
    blobs = fk.blob_frames(30, divide_at=15)
    small = TrackingConfig(**CFG, max_gpu_gib=1.0)
    for config, kw, passes in (
        (replace(small, chunk_frames=24), {}, [24, 6]),
        (small, {"chunk_frames": 0}, [30]),
        (small, {}, [16, 14]),
    ):
        demo = PoolDemo()
        out = track_video(demo, blobs, config=config, verbose=False, **kw)
        assert [p[2] for p in demo.propagations] == passes
        assert (
            demo.seen_pool == demo.max_num_objects == 768
        )  # the pool is never a lever
        assert ("chunk_frames" in levers(out.report["fit"])) == (passes == [16, 14])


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
    assert levers(fit) == ["chunk_frames"]
    assert fit["budget_gib"] == 1.0 and fit["over_budget"] and fit["oom_retries"] == []
    json.dumps(fit)
    # the run used the fitted config: chunks of 16, the pool unchanged
    assert demo.seen_pool == 768 and demo.max_num_objects == 768
    assert [(p[1], p[2]) for p in demo.propagations] == [(0, 16), (0, 14)]
    assert len(rows) == 3
    out = capsys.readouterr().out
    assert "fit: chunk_frames 0 -> 16 (est " in out
    need = estimate_window_gib(replace(cfg, chunk_frames=16), 30, 151)
    assert (
        f"fit: GPU budget 1.0 GiB is below the {need:.1f} GiB estimate even in chunks of 16 "
        "frames. The estimate is conservative for short passes (16-frame passes measured "
        "28 GiB). The run will try, and it stops at the first window that does not fit. "
        "Short passes can change the tracks across the chunk seams." in out
    )


def test_auto_fit_false_refuses(frames):
    demo = ImageDemo()
    # below the estimate even at MIN_CHUNK: the message gives that estimate and says that it
    # is conservative for short passes (16-frame passes measured 28 GiB)
    cfg = TrackingConfig(**CFG, auto_fit=False, max_gpu_gib=1.0)
    at_min = fit.BASE_GIB + fit.MIN_CHUNK * fit.FRAME_GIB
    with pytest.raises(
        GPUBudgetError, match=f"The estimate at 16 frames per pass is {at_min:.1f} GiB"
    ) as e:
        run_sequence(demo, frames, cfg, "nuclear", verbose=False)
    assert isinstance(e.value, MemoryError)  # existing callers still catch it
    assert "measured 28 GiB" in str(e.value) and "whatever the config" not in str(
        e.value
    )
    # just above the floor: the message names the chunk that fits
    budget = fit.BASE_GIB + 10.5 * fit.FRAME_GIB
    cfg = TrackingConfig(**CFG, auto_fit=False, max_gpu_gib=budget)
    with pytest.raises(MemoryError, match="auto_fit=True") as e:
        run_sequence(demo, frames, cfg, "nuclear", verbose=False)
    assert "chunk_frames=10 or less" in str(e.value)
    assert "max_num_objects" not in str(
        e.value
    )  # not a lever: it does not lower the peak
    assert demo.n_init == 0  # refused before tracking


def test_auto_fit_false_computes_fit_frames_for_frame_batch_size_4(frames):
    demo = ImageDemo()
    base4 = fit.DET_BASE_GIB + 4 * fit.DET_BATCH_GIB
    budget = base4 + 12.5 * fit.FRAME_GIB
    cfg = TrackingConfig(**CFG, auto_fit=False, frame_batch_size=4, max_gpu_gib=budget)
    with pytest.raises(GPUBudgetError) as e:
        run_sequence(demo, frames, cfg, "nuclear", verbose=False)
    assert "chunk_frames=12 or less" in str(e.value)
    assert "limit_frames=12" in str(e.value)
    assert demo.n_init == 0


@pytest.mark.parametrize("case", ["fit", "refused", "no_fit_oom", "probe_oom"])
def test_cli_ends_with_one_clear_line_when_the_gpu_is_too_small(
    tmp_path, capsys, monkeypatch, case
):
    # fit: the run says before tracking that the budget is below the estimate, tries, and
    # stops at window 0 after the OOM retries; refused: --no-auto-fit over the budget is
    # refused before tracking; no_fit_oom: --no-auto-fit within the budget, and a window runs
    # out of memory (no retry); probe_oom: no diameter, and the diameter estimate runs out of
    # memory. Every time the exit code is 1 and the last line is the message, not a bare
    # traceback.
    path = tmp_path / "movie.tif"
    tifffile.imwrite(
        path,
        np.stack(fk.blob_frames(30, divide_at=15)),
        photometric="minisblack",
        metadata={"axes": "TYX"},
    )
    argv = ["--input", str(path), "--output", str(tmp_path / "out")]
    argv += ["--weights", "w.pt", "--backbone-ckpt", "b.pt", "--tracker-ckpt", "t.pt"]
    argv += ["--chunk-when-capped", "0"]
    argv += {
        "fit": ["--diameter", "12", "--max-gpu-gib", "1"],
        "refused": ["--diameter", "12", "--max-gpu-gib", "1", "--no-auto-fit"],
        "no_fit_oom": ["--diameter", "12", "--max-gpu-gib", "500", "--no-auto-fit"],
        "probe_oom": ["--max-gpu-gib", "500"],
    }[case]
    if case == "probe_oom":

        def probe_oom(*a, **k):
            raise RuntimeError("CUDA out of memory. Tried to allocate 9.00 GiB")

        monkeypatch.setattr("cellsam3.video.scale.estimate_diameter", probe_oom)
    demo = OOMDemo(99)
    rc = run.main_movie(argv, prog="cellsam3 track-movie", demo=demo)
    cap = capsys.readouterr()
    last = cap.err.strip().splitlines()[-1]
    assert rc == 1 and not (tmp_path / "out").exists()
    if case == "fit":
        assert "GPU budget 1.0 GiB is below the" in cap.out
        assert "win   0: CUDA OOM at 16 frames/pass -> retry at 8" in cap.out
        at8 = fit.BASE_GIB + 8 * fit.FRAME_GIB
        assert last.startswith(
            "cellsam3 track-movie: stopped: window 0 ran out of GPU memory at 8 frames "
            f"per pass. The estimate for 8 frames per pass is {at8:.1f} GiB; measured "
            "peaks: 28 GiB at 16 frames, 35 GiB at 32-92 frames, spikes to 44 GiB on "
            "re-detection."
        )
        assert "chunk_frames" not in last  # 8 frames per pass: shorter is not advice
        assert "Traceback" in cap.err  # the CUDA detail stays above the message
    elif case == "refused":
        assert demo.n_init == 0
        assert last.startswith(
            "cellsam3 track-movie: stopped: predicted per-window GPU peak ~37 GiB exceeds "
            "the budget 1 GiB"
        )
        assert "Traceback" not in cap.err
    elif case == "no_fit_oom":
        assert (
            "-> retry at" not in cap.out
        )  # --no-auto-fit: the run is exactly the config
        assert last.startswith(
            "cellsam3 track-movie: stopped: CUDA out of memory outside the per-window retry"
        )
        assert "--diameter" not in last  # the user gave one; this is not the probe
        assert "Traceback" in cap.err and "CUDA out of memory. Tried" in cap.err
    else:
        assert demo.n_init == 0  # stopped in the diameter estimate, before tracking
        assert last == (
            "cellsam3 track-movie: stopped: the diameter estimate ran out of GPU memory on "
            "a 128x128 frame; give --diameter (CLI) or cell_diameter= (API)"
        )
        assert "Traceback" in cap.err


def test_cli_lets_a_host_memory_error_through(tmp_path, monkeypatch):
    # only the GPU refusal (GPUBudgetError) ends with a `stopped:` line; a host-RAM
    # MemoryError (e.g. numpy "Unable to allocate") keeps its traceback and its type
    def host_oom(*a, **k):
        raise MemoryError("Unable to allocate 40.0 GiB for an array")

    monkeypatch.setattr("cellsam3.video.run.track_movie", host_oom)
    argv = ["--input", "m.tif", "--output", str(tmp_path / "o")]
    argv += ["--weights", "w.pt", "--backbone-ckpt", "b.pt", "--tracker-ckpt", "t.pt"]
    with pytest.raises(MemoryError, match="Unable to allocate"):
        run.main_movie(argv, prog="cellsam3 track-movie")


# ------------------------------------------------------------------ OOM retry -------------
@pytest.mark.parametrize(
    "n_oom, retries, passes",
    [
        (1, [15], [(0, 15), (0, 15)]),
        (2, [15, 8], [(0, 8), (0, 8), (0, 8), (0, 6)]),
        (3, [15, 8], None),
    ],
)
def test_oom_retry_halves_then_reraises(frames, capsys, n_oom, retries, passes):
    cfg = TrackingConfig(**CFG)
    w, kw = window_args(cfg)
    demo, info = OOMDemo(n_oom), {"oom_retries": []}
    if passes is None:
        with pytest.raises(RuntimeError, match="ran out of GPU memory") as e:
            _track_window_with_retry(demo, frames, w, "nuclear", 3, cfg, kw, info)
        assert isinstance(e.value, OutOfGPUMemory)  # still a RuntimeError for callers
        msg = str(e.value)
        assert "window 3 ran out of GPU memory at 8 frames per pass" in msg
        assert "or offload does not lower the peak" in msg
        assert "chunk_frames" not in msg  # already at the floor: no "set it lower"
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


def test_oom_message_cites_the_estimate_for_the_failed_pass(frames, capsys):
    # 90 frames: 90 -> 45 -> 22, then the halvings are spent; at 22 frames per pass (above
    # MIN_CHUNK) the message keeps the "set chunk_frames lower" advice
    cfg = TrackingConfig(**CFG)
    w, kw = window_args(cfg)
    demo, info = OOMDemo(99), {"oom_retries": []}
    with pytest.raises(OutOfGPUMemory) as e:
        _track_window_with_retry(demo, list(frames) * 3, w, "nuclear", 0, cfg, kw, info)
    msg = str(e.value)
    at22 = fit.BASE_GIB + 22 * fit.FRAME_GIB
    assert msg.startswith(
        "window 0 ran out of GPU memory at 22 frames per pass. The estimate for 22 frames "
        f"per pass is {at22:.1f} GiB; measured peaks: 28 GiB at 16 frames"
    )
    assert msg.endswith("or set chunk_frames lower for a long movie.")
    assert info["oom_retries"] == [
        {"window": 0, "frames_per_pass": 45},
        {"window": 0, "frames_per_pass": 22},
    ]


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


def test_oom_retry_steps_down_frame_batch_before_chunking_and_restores(frames, capsys):
    class BatchOOMDemo(OOMDemo):
        def __init__(self, n_oom):
            super().__init__(n_oom)
            self.batched_grounding_batch_size = 16
            self.postprocess_batch_size = 16
            self.attempts = []

        def propagate_in_video(self, state, start_frame_idx, max_frame_num_to_track):
            self.attempts.append(
                (
                    self.batched_grounding_batch_size,
                    self.postprocess_batch_size,
                    max_frame_num_to_track,
                )
            )
            return super().propagate_in_video(
                state, start_frame_idx, max_frame_num_to_track
            )

    cfg = TrackingConfig(**CFG)
    w, kw = window_args(cfg)

    # 2 OOMs: batch 16 -> 4 -> 1 at full 30 frames (zero chunk seams), then restores (16, 16)
    demo, info = BatchOOMDemo(2), {"oom_retries": []}
    sh = _track_window_with_retry(demo, frames, w, "nuclear", 3, cfg, kw, info)
    assert sh.truncated_at is None and (sh.labels.reshape(30, -1).max(1) > 0).all()
    assert [(p[1], p[2]) for p in demo.propagations] == [(0, 30)]
    assert [a[:2] for a in demo.attempts] == [(16, 16), (4, 4), (1, 1)]
    assert info["oom_retries"] == [
        {"window": 3, "frames_per_pass": 30, "frame_batch_size": 4},
        {"window": 3, "frames_per_pass": 30, "frame_batch_size": 1},
    ]
    assert (demo.batched_grounding_batch_size, demo.postprocess_batch_size) == (16, 16)
    out = capsys.readouterr().out
    assert "win   3: CUDA OOM at 30 frames/pass, batch 16 -> retry at batch 4" in out
    assert "win   3: CUDA OOM at 30 frames/pass, batch 4 -> retry at batch 1" in out

    # 3 OOMs: after reaching batch=1, halves frames_per_pass to 15 and still restores (16, 16)
    demo3, info3 = BatchOOMDemo(3), {"oom_retries": []}
    sh3 = _track_window_with_retry(demo3, frames, w, "nuclear", 3, cfg, kw, info3)
    assert sh3.truncated_at is None
    assert [(p[1], p[2]) for p in demo3.propagations] == [(0, 15), (0, 15)]
    assert info3["oom_retries"] == [
        {"window": 3, "frames_per_pass": 30, "frame_batch_size": 4},
        {"window": 3, "frames_per_pass": 30, "frame_batch_size": 1},
        {"window": 3, "frames_per_pass": 15},
    ]
    assert (demo3.batched_grounding_batch_size, demo3.postprocess_batch_size) == (
        16,
        16,
    )

    # All retries fail: restores (16, 16) and cites the failed pass's batch=1 estimate
    demo_fail, info_fail = BatchOOMDemo(99), {"oom_retries": []}
    with pytest.raises(OutOfGPUMemory) as e:
        _track_window_with_retry(
            demo_fail, frames, w, "nuclear", 3, cfg, kw, info_fail
        )
    assert (
        demo_fail.batched_grounding_batch_size,
        demo_fail.postprocess_batch_size,
    ) == (16, 16)
    need_b1 = estimate_window_gib(
        replace(cfg, chunk_frames=8, frame_batch_size=1), 8, w.side
    )
    assert f"The estimate for 8 frames per pass is {need_b1:.1f} GiB" in str(e.value)

    # User-locked frame_batch_size skips batch reduction and only halves frames_per_pass
    locked_cfg = TrackingConfig(**CFG).with_overrides(frame_batch_size=8)
    demo_locked, info_locked = BatchOOMDemo(1), {"oom_retries": []}
    demo_locked.batched_grounding_batch_size = demo_locked.postprocess_batch_size = 8
    _track_window_with_retry(
        demo_locked, frames, w, "nuclear", 3, locked_cfg, kw, info_locked
    )
    assert info_locked["oom_retries"] == [{"window": 3, "frames_per_pass": 15}]
    assert [(p[1], p[2]) for p in demo_locked.propagations] == [(0, 15), (0, 15)]
    assert (
        demo_locked.batched_grounding_batch_size,
        demo_locked.postprocess_batch_size,
    ) == (8, 8)

    # run_sequence end-to-end: batch-first OOM retry preserves full pass and restores (16, 16)
    demo_seq = BatchOOMDemo(1)
    _, rows, rep = run_sequence(
        demo_seq, frames, TrackingConfig(**CFG), "nuclear", verbose=False
    )
    assert rep["fit"]["oom_retries"] == [
        {"window": 0, "frames_per_pass": 30, "frame_batch_size": 4}
    ]
    assert [p[2] for p in demo_seq.propagations] == [30]
    assert (demo_seq.batched_grounding_batch_size, demo_seq.postprocess_batch_size) == (
        16,
        16,
    )
    assert len(rows) == 3


def test_shared_gpu_budget_includes_own_reserved_memory(monkeypatch):
    import torch

    gib = 2**30
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)

    def mem_info(device):
        assert device == 1
        return 8 * gib, 24 * gib

    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_info)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 4 * gib)
    assert fit.gpu_budget_gib(TrackingConfig()) == pytest.approx(12 * 0.95)


def test_capped_run_reports_setup_failure(tmp_path, monkeypatch):
    from scripts.run_capped import main

    report_path = tmp_path / "peak.json"
    monkeypatch.setenv("CAP_GIB", "invalid")
    monkeypatch.setenv("PEAK_REPORT", str(report_path))
    with pytest.raises(ValueError):
        main([])
    report = json.loads(report_path.read_text())
    assert report["exit_code"] == 1
    assert "ValueError" in report["error"]
    assert report["elapsed_s"] >= 0
