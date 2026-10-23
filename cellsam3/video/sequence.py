"""Track one sequence: windows -> per-window SAM 3.1 videos -> stitch -> label volume."""

from __future__ import annotations

import gc
import time
from dataclasses import replace

import numpy as np

from cellsam3.video.assemble import assemble, assemble_labels
from cellsam3.video.config import TrackingConfig
from cellsam3.video.fit import (
    BASE_GIB,
    FRAME_GIB,
    MIN_CHUNK,
    estimate_window_gib,
    fit_config,
    frames_per_pass,
    gpu_budget_gib,  # also re-exported: it lived here before fit.py
)
from cellsam3.video.scale import MISSING_DIAMETER_HINT
from cellsam3.video.stitch import stitch
from cellsam3.video.window import plan_windows
from cellsam3.video.windowtrack import (
    Shard,
    drain_cap_counter,
    install_cap_counter,
    install_chunk_bound_fix,
    track_window,
)


# kept for external importers of deploy-latest-model; the old name took `n_windows` too
def estimate_gpu_gib(
    cfg: TrackingConfig, n_windows: int, n_frames: int, side: int
) -> float:
    """`estimate_window_gib(cfg, n_frames, side)`. `n_windows` is not used: the peak is per
    window, because the run tracks the windows one at a time."""
    return estimate_window_gib(cfg, n_frames, side)


#: A window that runs out of GPU memory is retried with half the frames per pass, at most this
#: many times ...
OOM_MAX_HALVINGS = 2
#: ... and never below this many frames per pass.
OOM_MIN_FRAMES = 8

# What the H200 calibration and the capped-GPU check measured (2026-10-23), for the messages:
# the estimate (fit.py) is a floor for passes of 32 to 92 frames and conservative below that.
_SHORT_PASSES = (
    "The estimate is conservative for short passes (16-frame passes measured 28 GiB)."
)
_MEASURED_PEAKS = (
    "measured peaks: 28 GiB at 16 frames, 35 GiB at 32-92 frames, spikes to 44 GiB on "
    "re-detection"
)


class OutOfGPUMemory(RuntimeError):
    """The run ran out of GPU memory where no retry can help.

    Raised for a window that still runs out of memory after the retries with fewer frames per
    pass (`_track_window_with_retry`), and for the diameter estimate, which runs before the
    GPU fit (`api._fill_diameter`). The message says which and what to do. A `RuntimeError`,
    as before this class existed; the CLI catches it to end the run with one clear line instead
    of a bare traceback.
    """


class GPUBudgetError(MemoryError):
    """A run refused before tracking because its estimate exceeds the GPU budget
    (`auto_fit=False`). A `MemoryError`, as before this class existed, so existing callers
    still catch it; the CLI catches only this class, not a host-memory `MemoryError`."""


def prepare_model(demo, cfg: TrackingConfig) -> list[str]:
    """Install the wrappers the chunked modes need on a built model.

    The chunk bound fix goes on every model, whatever `cfg` asks for: a window that runs out of
    GPU memory is retried in chunks (`_track_window_with_retry`), and that retry needs it. For
    a pass that runs to the end of the video the widened bound is clipped back to the video
    length (`windowtrack.install_chunk_bound_fix`). The pool-cap counter is needed only for the
    capped re-track.
    """
    notes = [install_chunk_bound_fix(demo)]
    if cfg.chunk_when_capped > 0:
        notes.append(install_cap_counter())
    return notes


def _is_oom(e: BaseException) -> bool:
    """True for a CUDA out-of-memory error, as torch's own type or as a plain RuntimeError."""
    try:
        import torch

        if isinstance(e, torch.cuda.OutOfMemoryError):
            return True
    except (ImportError, AttributeError):
        pass
    return isinstance(e, RuntimeError) and "out of memory" in str(e)


def _track_window_with_retry(
    demo, frames, w, prompt, i, cfg, kw, fit_info, *, chunk_frames=None
) -> Shard:
    """`track_window`, retried with half the frames per pass when it runs out of GPU memory.

    The fitter's estimate is a model, and one window can need more than predicted (a dense
    region, allocator fragmentation). The tracker's memory grows with the frames of one
    propagation pass, so a shorter pass always needs less, and it changes only this window:
    its seams cost identity switches here and nowhere else. `chunk_frames` is the pass the run
    asked for (default `cfg.chunk_frames`; the capped re-track passes `cfg.chunk_when_capped`).
    Each retry is printed and appended to `fit_info["oom_retries"]`. After
    `OOM_MAX_HALVINGS` halvings, or at once when the pass is already at the floor
    `OOM_MIN_FRAMES` (half of it would not be shorter), `OutOfGPUMemory` is raised with what
    the run needs.
    """
    chunk = cfg.chunk_frames if chunk_frames is None else int(chunk_frames)
    halvings = 0
    while True:
        n_pass = min(chunk, len(frames)) if chunk else len(frames)
        try:
            return track_window(demo, frames, w, prompt, i, chunk_frames=chunk, **kw)
        except Exception as e:
            if not _is_oom(e):
                raise
            shorter = max(OOM_MIN_FRAMES, n_pass // 2)
            # a retry that is not shorter repeats the pass that ran out of memory
            if halvings >= OOM_MAX_HALVINGS or shorter >= n_pass:
                need = estimate_window_gib(
                    replace(cfg, chunk_frames=n_pass), n_pass, w.side
                )
                shorten = (
                    ", or set chunk_frames lower for a long movie"
                    if n_pass > MIN_CHUNK
                    else ""
                )
                raise OutOfGPUMemory(
                    f"window {i} ran out of GPU memory at {n_pass} frames per pass. The "
                    f"estimate for {n_pass} frames per pass is {need:.1f} GiB; "
                    f"{_MEASURED_PEAKS}. A smaller max_num_objects or offload does not "
                    f"lower the peak. Use a GPU with more free memory{shorten}."
                ) from e
        # Outside the handler the traceback is gone, and with it the frames that hold the
        # failed pass's tensors; collect them before the cache can give their memory back.
        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        drain_cap_counter()  # pool refusals of the failed pass are not this window's
        chunk = shorter
        halvings += 1
        fit_info["oom_retries"].append({"window": i, "frames_per_pass": chunk})
        print(
            f"    win {i:3d}: CUDA OOM at {n_pass} frames/pass -> retry at {chunk}",
            flush=True,
        )


def _print_fit(fit_info: dict, cfg: TrackingConfig, n_frames: int) -> None:
    """One line per lever the fitter applied, and one clear line when the run is still over
    budget: the estimate is conservative for short passes, so the run tries; the OOM retry
    stops it at the first window that does not fit, and the chunk seams can change tracks."""
    est, budget = fit_info["estimate_gib_before"], fit_info["budget_gib"]
    for lv in fit_info["levers"]:
        print(
            f"  fit: {lv['field']} {lv['old']} -> {lv['new']} (est {est:.0f} -> "
            f"{lv['estimate_gib']:.0f} GiB, budget {budget:.0f} GiB)",
            flush=True,
        )
        est = lv["estimate_gib"]
    if fit_info["over_budget"]:
        n_pass = frames_per_pass(cfg, n_frames)
        at = (
            f"even in chunks of {n_pass} frames"
            if n_pass < n_frames
            else f"at {n_pass} frames per pass"
        )
        print(
            f"  fit: GPU budget {budget:.1f} GiB is below the "
            f"{fit_info['estimate_gib_after']:.1f} GiB estimate {at}. {_SHORT_PASSES} The "
            "run will try, and it stops at the first window that does not fit. Short "
            "passes can change the tracks across the chunk seams.",
            flush=True,
        )


def run_sequence(
    demo,
    frames: list,
    cfg: TrackingConfig,
    prompt: str,
    verbose: bool = True,
):
    """Track preprocessed frames with a built model -> `(labels, rows, report)`.

    `frames` are the `(H, W, 3)` uint8 frames of `preprocess_grays`, `prompt` is the text
    prompt ("wholecell" or "nuclear"). `labels` is `(T, H, W)` int32 and `rows` the `(N, 4)`
    track table `(label, first, last, parent)` with parent 0 (see `assemble_labels`). Raises on
    an empty sequence or when a guard refuses the run.

    With `cfg.auto_fit` (the default) the config is first fitted to the GPU budget
    (`fit.fit_config`: chunks, never a field the user set), each lever is printed, the record
    is stored in `report["fit"]`, and a window that still runs out of GPU memory is retried
    with fewer frames per pass (`OutOfGPUMemory` when that fails too). With `auto_fit=False`
    a run whose estimate exceeds the budget raises `GPUBudgetError` (a `MemoryError`) before
    tracking, and an out-of-memory error is not caught: the run is exactly the config.

    The model's object pool is set to `cfg.max_num_objects` for the run and restored after:
    the pool is read at run time, so a preset's (or the fitter's) pool applies to a model built
    with another.
    """
    cfg.validate()
    if cfg.diameter <= 0:
        # a config may carry 0 ("estimate"), but only the callers estimate; tracking at a
        # made-up scale would produce masks that look like a result
        raise ValueError(
            "run_sequence needs the cell diameter (config.diameter is 0; track_video "
            f"estimates it from the frames); {MISSING_DIAMETER_HINT}"
        )
    t_start = time.time()
    if not len(frames):
        raise ValueError("no frames to track")
    H, W = frames[0].shape[:2]
    print(f"  prompt={prompt!r}  {H}x{W}  {len(frames)} frames", flush=True)

    d_native = float(cfg.diameter)
    plan = plan_windows(H, W, d_native, target=cfg.target, overlap=cfg.overlap)
    store_gib = plan.n_windows * len(frames) * plan.side**2 * 2 / 2**30
    print(
        f"  d_native={d_native:.1f}  side={plan.side}  windows={plan.n_windows}  "
        f"apparent={plan.apparent_diam:.1f}  label store {store_gib:.2f} GiB",
        flush=True,
    )
    if store_gib > cfg.max_store_gib:
        raise MemoryError(
            f"label store {store_gib:.1f} GiB exceeds max_store_gib {cfg.max_store_gib}"
        )

    budget = gpu_budget_gib(cfg)
    fit_info = None
    if cfg.auto_fit:
        cfg, fit_info = fit_config(
            cfg, n_frames=len(frames), side=plan.side, budget_gib=budget
        )
        cfg.validate()
        est_gib = fit_info["estimate_gib_before"]
    else:
        est_gib = estimate_window_gib(cfg, len(frames), plan.side)
    print(
        f"  predicted per-window GPU peak ~{est_gib:.0f} GiB (budget {budget:.0f} GiB)",
        flush=True,
    )
    if fit_info is not None:
        _print_fit(fit_info, cfg, len(frames))
    elif budget > 0 and est_gib > budget:
        head = (
            f"predicted per-window GPU peak ~{est_gib:.0f} GiB exceeds the budget "
            f"{budget:.0f} GiB."
        )
        fit_frames = int((budget - BASE_GIB) / FRAME_GIB)
        if fit_frames < 1:
            at_min = estimate_window_gib(
                replace(cfg, chunk_frames=MIN_CHUNK, chunk_when_capped=0),
                len(frames),
                plan.side,
            )
            raise GPUBudgetError(
                f"{head} The estimate at {MIN_CHUNK} frames per pass is {at_min:.1f} GiB. "
                f"{_SHORT_PASSES} A smaller max_num_objects or offload does not lower the "
                "peak. Options: auto_fit=True (it chunks the passes and tries), a GPU with "
                "more free memory, or max_gpu_gib to override this guard."
            )
        raise GPUBudgetError(
            f"{head} Options: auto_fit=True to choose the chunks, chunk_frames={fit_frames} "
            f"or less to bound the frames per pass, limit_frames={fit_frames} (tracks a "
            "prefix), or max_gpu_gib to override this guard."
        )

    built_pool = getattr(demo, "max_num_objects", None)
    demo.max_num_objects = int(cfg.max_num_objects)
    # pool-cap warnings logged before window 0 (e.g. by a diameter probe in this process) must
    # not be charged to window 0, where they would force a needless capped re-track
    drain_cap_counter()
    try:
        shards, capped_windows = _track_windows(
            demo, frames, plan, prompt, cfg, fit_info, verbose
        )
    finally:
        demo.max_num_objects = built_pool
    t_track = time.time()

    labels_map, audit = stitch(
        shards, iou_thresh=cfg.stitch_iou, min_coobs=cfg.min_coobs, verbose=verbose
    )
    labels, rows, stats = assemble_labels(
        assemble(
            shards,
            labels_map,
            plan,
            len(frames),
            min_area=cfg.min_area,
            owner_hysteresis=cfg.owner_hysteresis,
            min_area_canvas=cfg.min_area_canvas,
        ),
        (len(frames), H, W),
        bridge_max_gap=cfg.bridge_max_gap,
        bridge_max_move=cfg.bridge_max_move * d_native,
        verbose=verbose,
    )

    report = {
        "native": [H, W],
        "frames": len(frames),
        "prompt": prompt,
        "plan": plan.to_dict(),
        "stitch": audit,
        "write": stats,
        "windows_truncated": [
            {"index": s.index, "after_frame": s.truncated_at}
            for s in shards
            if s.truncated_at is not None
        ],
        "windows_late_init": [
            {"index": s.index, "init_frame": s.init_frame, "trail": s.init_trail}
            for s in shards
            if s.init_frame not in (0, None)
        ],
        "windows_empty": [
            {"index": s.index, "trail": s.init_trail}
            for s in shards
            if s.init_frame is None
        ],
        "capped_windows": capped_windows,
        "restarts_total": int(sum(s.restarts for s in shards)),
        "objects_per_frame_median": float(
            np.median([np.median(s.n_objects_per_frame) for s in shards])
        ),
        "seconds": {
            "track": round(t_track - t_start, 1),
            "assemble": round(time.time() - t_track, 1),
        },
    }
    if fit_info is not None:
        report["fit"] = fit_info
    return labels, rows, report


def _retrack_repeats_the_pass(cfg: TrackingConfig, pool: int, n_frames: int) -> bool:
    """True when the capped re-track of a window would repeat its first pass exactly.

    That is when it runs at the same pool as the first pass (`pool`) and its chunk
    (`chunk_when_capped`) is no shorter than the movie, so it is one pass over all frames. A
    larger `capped_pool` can hold more objects and a smaller one changes the result, so both
    still re-track.
    """
    return int(cfg.capped_pool) == int(pool) and (
        cfg.chunk_when_capped == 0 or cfg.chunk_when_capped >= n_frames
    )


def _track_windows(demo, frames, plan, prompt, cfg, fit_info, verbose):
    """Track every window of `plan` -> `(shards, capped window indices)`.

    `fit_info` None (auto_fit off) tracks each window once as configured; otherwise every pass
    goes through `_track_window_with_retry`, which records its retries in `fit_info`. A capped
    window whose re-track would repeat its first pass (`_retrack_repeats_the_pass`) is warned
    about and listed as capped, but not tracked again.
    """
    kw = dict(
        offload_video=cfg.offload_video,
        offload_state=cfg.offload_state,
        seam_iou=cfg.link_iou,
        reseed_every=cfg.reseed_every,
        verbose=verbose,
    )

    def track(w, i, chunk_frames):
        if fit_info is None:
            return track_window(
                demo, frames, w, prompt, i, chunk_frames=chunk_frames, **kw
            )
        return _track_window_with_retry(
            demo, frames, w, prompt, i, cfg, kw, fit_info, chunk_frames=chunk_frames
        )

    shards, capped_windows = [], []
    for i, w in enumerate(plan.windows):
        sh = track(w, i, cfg.chunk_frames)
        if cfg.chunk_when_capped > 0:
            # The pool bounds the cumulative masklets per window. A window that minted as many
            # local ids as the pool holds (or logged a refusal) is re-tracked in chunks at a
            # larger-pool setting; windows that never filled the pool keep the single pass.
            n_refused = drain_cap_counter()
            minted = len(sh.local_to_obj)
            old_pool = int(demo.max_num_objects)
            capped = minted >= old_pool or n_refused > 0
            if capped and _retrack_repeats_the_pass(cfg, old_pool, len(frames)):
                # e.g. a pool of 384 (== the default capped_pool) on a movie shorter than
                # one 441-frame chunk: the re-track would be this pass again
                print(
                    f"    win {i:3d}: pool capped -- minted {minted} local ids at pool "
                    f"{old_pool} ({n_refused} logged refusals); not re-tracked: chunks of "
                    f"{cfg.chunk_when_capped} at pool {cfg.capped_pool} repeat this "
                    f"{len(frames)}-frame pass",
                    flush=True,
                )
                capped_windows.append(i)
            elif capped:
                print(
                    f"    win {i:3d}: pool capped -- minted {minted} local ids at pool "
                    f"{old_pool} ({n_refused} logged refusals); re-tracking in chunks of "
                    f"{cfg.chunk_when_capped} at pool {cfg.capped_pool}",
                    flush=True,
                )
                demo.max_num_objects = int(cfg.capped_pool)
                try:
                    sh = track(w, i, cfg.chunk_when_capped)
                finally:
                    demo.max_num_objects = old_pool
                drain_cap_counter()
                per_seg = {}
                for seg, _oid in sh.obj_to_local:
                    per_seg[seg] = per_seg.get(seg, 0) + 1
                busiest = max(per_seg.values()) if per_seg else 0
                print(
                    f"    win {i:3d}: re-tracked -> {len(sh.local_to_obj)} local ids over "
                    f"{len(per_seg) or 1} segment(s), busiest segment {busiest}"
                    + (
                        f" (at the pool cap {cfg.capped_pool})"
                        if busiest >= cfg.capped_pool
                        else ""
                    ),
                    flush=True,
                )
                capped_windows.append(i)
        shards.append(sh)
    return shards, capped_windows
