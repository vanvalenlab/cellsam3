"""Track one sequence: windows -> per-window SAM 3.1 videos -> stitch -> label volume."""

from __future__ import annotations

import gc
import time
from dataclasses import replace

import numpy as np

from cellsam3.video.assemble import assemble, assemble_labels
from cellsam3.video.conditioning import preserve_conditioning
from cellsam3.video.config import TrackingConfig
from cellsam3.video.fit import (
    BASE_GIB,
    DEFAULT_FRAME_BATCH,
    FRAME_GIB,
    MIN_CHUNK,
    estimate_window_gib,
    fit_config,
    frames_per_pass,
    gpu_budget_gib,  # also re-exported: it lived here before fit.py
    user_fields,
)
from cellsam3.video.merge import NOT_ADOPTED_NO_MATCH, merge_click_volume
from cellsam3.video.prompts import route, validate_points
from cellsam3.video.scale import MISSING_DIAMETER_HINT
from cellsam3.video.stitch import stitch
from cellsam3.video.window import (
    plan_windows,
    resize_frame,
    resolve_work_scale,
    upsample_labels,
)
from cellsam3.video.windowtrack import (
    Shard,
    drain_cap_counter,
    install_cap_counter,
    install_chunk_bound_fix,
    track_window,
    track_window_points,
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


def _model_frame_batch(demo) -> int | None:
    """Smallest positive batch size across `demo`'s grounding and postprocess settings, or None."""
    vals = [
        getattr(demo, name, None)
        for name in ("batched_grounding_batch_size", "postprocess_batch_size")
    ]
    if all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in vals):
        return int(min(vals))
    return None


def _set_model_frame_batch(demo, size: int) -> dict[str, int]:
    """Set `demo`'s grounding and postprocess batch sizes to `size`, returning previous values."""
    prev = {}
    for attr in ("batched_grounding_batch_size", "postprocess_batch_size"):
        prev[attr] = getattr(demo, attr)
        setattr(demo, attr, int(size))
    return prev


def _restore_model_frame_batch(demo, prev: dict[str, int]) -> None:
    for attr, val in prev.items():
        setattr(demo, attr, val)


def _track_window_with_retry(
    demo,
    frames,
    w,
    prompt,
    i,
    cfg,
    kw,
    fit_info,
    *,
    chunk_frames=None,
    track_fn=track_window,
    objects_per_window: float | None = None,
) -> Shard:
    """`track_fn`, retried on CUDA OOM by lowering detector microbatch first, then halving frames.

    The fitter's estimate is a model, and one window can need more than predicted (a dense
    region, re-detection, allocator fragmentation). On text tracking windows where
    `frame_batch_size` was not locked by the user and the model exposes detector batch settings,
    the retry first steps the window's microbatch down (`>4 -> 4 -> 1`) to preserve full-pass
    track continuity without chunk seams. If memory still runs out, it halves the frames of one
    propagation pass at most `OOM_MAX_HALVINGS` times down to `OOM_MIN_FRAMES`, which adds seams
    only in this window. Each retry is printed and appended to `fit_info["oom_retries"]`. When
    no retry remains, `OutOfGPUMemory` is raised with what the run needs.

    `track_fn` is `track_window` (`prompt` is the text prompt) or `track_window_points`
    (`prompt` is the window's clicks): both take the same positional arguments, and a click
    pass also grows with its frames.
    """
    chunk = cfg.chunk_frames if chunk_frames is None else int(chunk_frames)
    allow_batch_retry = (
        track_fn is track_window
        and "frame_batch_size" not in user_fields(cfg)
        and _model_frame_batch(demo) is not None
    )
    saved_batch: dict[str, int] = {}
    halvings = 0
    try:
        while True:
            n_pass = min(chunk, len(frames)) if chunk else len(frames)
            cur_batch = _model_frame_batch(demo)
            try:
                return track_fn(demo, frames, w, prompt, i, chunk_frames=chunk, **kw)
            except Exception as e:
                if not _is_oom(e):
                    raise
                next_batch = None
                if allow_batch_retry and cur_batch is not None and cur_batch > 1:
                    next_batch = 4 if cur_batch > 4 else 1
                shorter = max(OOM_MIN_FRAMES, n_pass // 2)
                # a retry that neither lowers batch nor shortens the pass would repeat the OOM
                if next_batch is None and (
                    halvings >= OOM_MAX_HALVINGS or shorter >= n_pass
                ):
                    eff_cfg = replace(cfg, chunk_frames=n_pass)
                    if saved_batch and cur_batch is not None:
                        eff_cfg = replace(eff_cfg, frame_batch_size=cur_batch)
                    need = (
                        estimate_window_gib(eff_cfg, n_pass, w.side)
                        if objects_per_window is None
                        else estimate_window_gib(
                            eff_cfg,
                            n_pass,
                            w.side,
                            objects_per_window=objects_per_window,
                        )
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
            if next_batch is not None:
                prev = _set_model_frame_batch(demo, next_batch)
                if not saved_batch:
                    saved_batch = prev
                fit_info["oom_retries"].append(
                    {
                        "window": i,
                        "frames_per_pass": n_pass,
                        "frame_batch_size": next_batch,
                    }
                )
                print(
                    f"    win {i:3d}: CUDA OOM at {n_pass} frames/pass, batch {cur_batch} "
                    f"-> retry at batch {next_batch}",
                    flush=True,
                )
            else:
                chunk = shorter
                halvings += 1
                fit_info["oom_retries"].append({"window": i, "frames_per_pass": chunk})
                print(
                    f"    win {i:3d}: CUDA OOM at {n_pass} frames/pass -> retry at {chunk}",
                    flush=True,
                )
    finally:
        if saved_batch:
            _restore_model_frame_batch(demo, saved_batch)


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


def _upsample_shards_to_native(shards: list[Shard], native_plan) -> list[Shard]:
    """Resample working-resolution shards onto `native_plan` windows when `keep_shards` is set."""
    out = []
    for sh, nw in zip(shards, native_plan.windows):
        out.append(
            replace(
                sh,
                window=nw,
                labels=upsample_labels(sh.labels, (nw.side, nw.side)),
                dets=(
                    upsample_labels(sh.dets, (nw.side, nw.side))
                    if sh.dets is not None
                    else None
                ),
            )
        )
    return out


def run_sequence(
    demo,
    frames: list,
    cfg: TrackingConfig,
    prompt: str | None,
    verbose: bool = True,
    points=None,
    detect: bool = False,
    capture: dict | None = None,
    *,
    objects_per_window: float | None = None,
    inplace_frames: bool = False,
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

    `points` (clicks `(cell, frame, y, x[, label])` in native pixels, checked by
    `prompts.validate_points`) without `detect` makes the run click-only: the clicks are
    routed to the windows (`prompts.route`), only the windows that got a click are tracked
    (`windowtrack.track_window_points`), and only the clicked cells come out
    (`_assemble_points`). `prompt` is not used then and can be None. The guards, the GPU fit
    and the out-of-memory retry are those of the text path. `report["prompts"]` says where
    each cell went and which labels it got (`_prompts_report`).

    `detect=True` (with `points` and the text `prompt`) keeps the text path's result and adds
    the clicked cells to it. The text path runs to its final labels first, exactly as without
    points (`_text_labels`: its own bridging and fill). The click path then runs its forward
    sweep only, so the frames before a cell's first click come from the text labels
    (`_track_point_windows` says why). `_assemble_detect` merges the clicked cells onto the
    text labels and makes the final labels with no bridging. A text track that no clicked
    mask touches thus keeps its masks (the click runs skip the object and lineage stages of
    `api._track`). The merge gets the text labels' runs and the positive clicks (in cell
    numbers): a clicked cell takes the text label under its click point on a click frame.
    The label store guard counts the three `(T, H, W)` int32 volumes of the merge too (the
    text labels, the click labels and the output). `report["write"]` is the final assembly, `report["prompts"]["text_write"]` the text
    path's (what `report["write"]` holds without points), `report["prompts"]["sweeps"]` is
    "forward", `report["prompts"]["merge"]` holds the merge's counters in the user's cell ids
    (`_merge_report`), `per_cell[cell]["adopted_text_track"]` the `[first, last]` frames that
    the cell adopted from a text label (None when it adopted none, and
    `per_cell[cell]["why_not_adopted"]` says why), `per_cell[cell]["clipped"]` the number of
    clips of the cell's mask (one for each frame and text label),
    `report["seconds"]["text_assemble"]` the text path's stitch and assembly (not in
    `track`), and each `report["fit"]["oom_retries"]` entry has `path`: "text" or "click".

    `cfg.save_detections` (the default) records the detector's kept detections of every text
    window (`detections.DetRecorder`, in `Shard.dets`); the click windows record none. The
    tracks are the same with and without it; the label store guard counts the detections as a
    second store. `capture`, a dict given by the caller, receives the side outputs that the
    return values do not carry: `capture["plan"]` (the `SeqPlan`), `capture["shards"]` (the
    text windows' `Shard`s in window order, for `detections.write_shard_npz`) and
    `capture["detections"]` (`[(Window, dets)]` in the same order, for
    `detections.detection_maps`; None when detections were not recorded). The shards hold
    every window's label store, so `capture["shards"]` is filled only when the caller sets
    `capture["keep_shards"] = True`; otherwise it is an empty list. Without points
    `capture["shards"]` and `capture["detections"]` are those of the run; in click-only mode
    both are empty lists.
    """
    if detect and points is None:
        raise ValueError(
            "detect=True needs points: it adds the clicked cells to the text-prompt result"
        )
    if detect and prompt is None:
        raise ValueError(
            "detect=True needs the text prompt ('wholecell' or 'nuclear'): it finds the "
            "cells that the clicks add to"
        )
    cfg.validate()
    if cfg.preserve_conditioning and points is not None and not detect:
        raise ValueError("preserve_conditioning requires a text tracking pass")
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
    if points is None:
        print(f"  prompt={prompt!r}  {H}x{W}  {len(frames)} frames", flush=True)
    else:
        points = validate_points(points, len(frames), (H, W))
        print(
            (f"  prompt={prompt!r} + " if detect else "  ")
            + f"points: {len(points)} clicks on {len(np.unique(points[:, 0]))} cells  "
            f"{H}x{W}  {len(frames)} frames",
            flush=True,
        )

    d_native = float(cfg.diameter)
    native_plan = plan_windows(H, W, d_native, target=cfg.target, overlap=cfg.overlap)
    plan, (work_h, work_w), d_work, work_zoom = resolve_work_scale(
        H,
        W,
        d_native,
        target=cfg.target,
        overlap=cfg.overlap,
        max_window_side=cfg.max_window_side,
    )
    if (work_h, work_w) != (H, W):
        if inplace_frames and isinstance(frames, list):
            for t in range(len(frames)):
                frames[t] = resize_frame(frames[t], (work_h, work_w))
            work_frames = frames
        else:
            work_frames = [resize_frame(f, (work_h, work_w)) for f in frames]
        if points is not None:
            work_points = points.copy()
            work_points[:, 2] = np.clip(
                points[:, 2] * (work_h / H), 0.0, np.nextafter(float(work_h), 0.0)
            )
            work_points[:, 3] = np.clip(
                points[:, 3] * (work_w / W), 0.0, np.nextafter(float(work_w), 0.0)
            )
        else:
            work_points = None
    else:
        work_frames = frames
        work_points = points

    routing = None if work_points is None else route(work_points, plan, d_work)
    # The click path tracks the cells as 1..N in id order (number k + 1 is `cell_ids[k]`), and
    # the report maps them back: a user's id can be any size, and the canvases are int32 arrays
    # indexed by id (2**32 + 5 would wrap onto cell 5). `route` sees the user's ids, so its
    # errors name them.
    cell_ids = None if points is None else sorted({int(c) for c in points[:, 0]})
    if routing is not None and routing.per_window:
        # the GPU fitter never changes the pool, so fail before any window is tracked
        w_full, cells = max(
            ((w, d) for w, d in routing.per_window.items()), key=lambda kv: len(kv[1])
        )
        if len(cells) > cfg.max_num_objects:
            raise ValueError(
                f"window {w_full} gets {len(cells)} clicked cells, more than the object "
                f"pool max_num_objects={cfg.max_num_objects}; raise max_num_objects or "
                "click fewer cells"
            )
    # click-only mode tracks, and so stores, only the windows that got a click; detect mode
    # stores all windows (its click windows come after the text windows are freed) and also
    # holds three label volumes on the host at the merge: the text labels, the click labels
    # and the output
    n_store = plan.n_windows if routing is None or detect else len(routing.per_window)
    store_gib = n_store * len(work_frames) * plan.side**2 * 2 / 2**30
    # the detections are a second [T, side, side] uint16 volume per text window; click runs (routing is not None, including detect=True) skip the
    # object step and never read detections.
    record = bool(cfg.save_detections) and routing is None
    if record:
        store_gib *= 2
    store_kind = "label store (with detections)" if record else "label store"
    volumes_gib = 3 * len(work_frames) * work_h * work_w * 4 / 2**30 if detect else 0.0
    print(
        f"  d_native={d_native:.1f}"
        + (
            ""
            if (work_h, work_w) == (H, W)
            else f"  work={work_h}x{work_w} ({work_zoom:.3f}x)"
        )
        + f"  side={plan.side}  windows={plan.n_windows}"
        + ("" if routing is None else f" ({len(routing.per_window)} with clicks)")
        + f"  apparent={plan.apparent_diam:.1f}  {store_kind} {store_gib:.2f} GiB"
        + (f" + {volumes_gib:.2f} GiB for the three merge volumes" if detect else ""),
        flush=True,
    )
    if store_gib + volumes_gib > cfg.max_store_gib:
        what = (
            f"{store_gib:.1f} GiB"
            if not detect
            else f"{store_gib + volumes_gib:.1f} GiB ({store_gib:.1f} GiB of windows + "
            f"{volumes_gib:.1f} GiB for the text, click and output label volumes of "
            "detect=True)"
        )
        raise MemoryError(
            f"{store_kind} {what} exceeds max_store_gib {cfg.max_store_gib}"
        )

    eff_objects = objects_per_window
    if eff_objects is None and routing is not None and not detect and routing.per_window:
        eff_objects = float(max(len(d) for d in routing.per_window.values()))
    model_batch = _model_frame_batch(demo)
    budget = gpu_budget_gib(cfg)
    fit_info = None
    if cfg.auto_fit:
        cfg, fit_info = fit_config(
            cfg,
            n_frames=len(work_frames),
            side=plan.side,
            budget_gib=budget,
            can_reduce_frame_batch=(points is None or detect)
            and (model_batch is not None and model_batch >= 2),
            model_frame_batch=model_batch or DEFAULT_FRAME_BATCH,
            objects_per_window=eff_objects,
        )
        cfg.validate()
        est_gib = fit_info["estimate_gib_before"]
    else:
        est_gib = (
            estimate_window_gib(cfg, len(work_frames), plan.side)
            if eff_objects is None
            else estimate_window_gib(
                cfg, len(work_frames), plan.side, objects_per_window=eff_objects
            )
        )
    print(
        f"  predicted per-window GPU peak ~{est_gib:.0f} GiB (budget {budget:.0f} GiB)",
        flush=True,
    )
    if fit_info is not None:
        _print_fit(fit_info, cfg, len(work_frames))
    elif budget > 0 and est_gib > budget:
        head = (
            f"predicted per-window GPU peak ~{est_gib:.0f} GiB exceeds the budget "
            f"{budget:.0f} GiB."
        )
        at_one = (
            estimate_window_gib(
                replace(cfg, chunk_frames=1, chunk_when_capped=0),
                len(work_frames),
                plan.side,
            )
            if eff_objects is None
            else estimate_window_gib(
                replace(cfg, chunk_frames=1, chunk_when_capped=0),
                len(work_frames),
                plan.side,
                objects_per_window=eff_objects,
            )
        )
        if at_one > budget:
            at_min_cfg = replace(cfg, chunk_frames=MIN_CHUNK, chunk_when_capped=0)
            at_min = (
                estimate_window_gib(at_min_cfg, len(work_frames), plan.side)
                if eff_objects is None
                else estimate_window_gib(
                    at_min_cfg,
                    len(work_frames),
                    plan.side,
                    objects_per_window=eff_objects,
                )
            )
            raise GPUBudgetError(
                f"{head} The estimate at {MIN_CHUNK} frames per pass is {at_min:.1f} GiB. "
                f"{_SHORT_PASSES} A smaller max_num_objects or offload does not lower the "
                "peak. Options: auto_fit=True (it chunks the passes and tries), a GPU with "
                "more free memory, or max_gpu_gib to override this guard."
            )
        fit_frames = int((budget - BASE_GIB) / FRAME_GIB)
        if cfg.frame_batch_size is not None or eff_objects is not None:
            # Find the longest pass whose estimate fits under non-default batch/density.
            lo, hi = 1, len(work_frames)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                cand_cfg = replace(cfg, chunk_frames=mid, chunk_when_capped=0)
                cand_est = (
                    estimate_window_gib(cand_cfg, len(work_frames), plan.side)
                    if eff_objects is None
                    else estimate_window_gib(
                        cand_cfg,
                        len(work_frames),
                        plan.side,
                        objects_per_window=eff_objects,
                    )
                )
                if cand_est <= budget:
                    lo = mid
                else:
                    hi = mid - 1
            fit_frames = lo
        raise GPUBudgetError(
            f"{head} Options: auto_fit=True to choose the chunks, chunk_frames={fit_frames} "
            f"or less to bound the frames per pass, limit_frames={fit_frames} (tracks a "
            "prefix), or max_gpu_gib to override this guard."
        )

    built_pool = getattr(demo, "max_num_objects", None)
    # pool-cap warnings logged before window 0 (e.g. by a diameter probe in this process) must
    # not be charged to window 0, where they would force a needless capped re-track
    drain_cap_counter()
    shape = (len(work_frames), work_h, work_w)
    if (work_h, work_w) != (H, W):
        area_scale = (work_h * work_w) / (H * W)
        asm_cfg = replace(
            cfg,
            min_area=max(1, round(cfg.min_area * area_scale)) if cfg.min_area > 0 else 0,
            min_area_canvas=(
                max(1, round(cfg.min_area_canvas * area_scale))
                if cfg.min_area_canvas > 0
                else 0
            ),
        )
    else:
        asm_cfg = cfg
    t_text = 0.0  # detect: the text path's stitch and assembly, between the two tracking steps
    if capture is not None:
        capture.update(
            plan=plan,
            shards=[],
            detections=[],
            work_shape=(work_h, work_w),
            native_shape=(H, W),
            work_zoom=work_zoom,
        )
    if record:
        from cellsam3.video.detections import install as install_recorder

        install_recorder(demo)
        print(
            "  detection recorder on: the kept detections of every frame are kept per window",
            flush=True,
        )
    conditioning = [] if cfg.preserve_conditioning else None
    batch_sizes = {}
    try:
        demo.max_num_objects = int(cfg.max_num_objects)
        if cfg.frame_batch_size is not None:
            batch_sizes = _set_model_frame_batch(demo, cfg.frame_batch_size)
        if routing is None or detect:
            shards, capped_windows = _track_windows(
                demo,
                work_frames,
                plan,
                prompt,
                cfg,
                fit_info,
                verbose,
                record,
                conditioning,
                objects_per_window=eff_objects,
            )
            if capture is not None:
                # the shards hold every window's label store: kept only on request
                if capture.get("keep_shards"):
                    kept_shards = list(shards)
                    if (work_h, work_w) != (H, W) and not capture.get("defer_upsample"):
                        kept_shards = _upsample_shards_to_native(
                            kept_shards, native_plan
                        )
                        capture["plan"] = native_plan
                    capture["shards"] = kept_shards
                else:
                    capture["shards"] = []
                capture["detections"] = (
                    [(s.window, s.dets) for s in shards] if record else None
                )
        if detect:
            _tag_retries(fit_info, "text")
            # the text path runs to its final labels, and its windows' stores are freed,
            # before the click windows are tracked
            t_text = time.time()
            text_labels, text_rows, text_stats, audit = _text_labels(
                shards, plan, shape, asm_cfg, d_work, verbose
            )
            windows = _windows_report(shards, capped_windows)
            del shards
            t_text = time.time() - t_text
        if routing is not None:
            shards = _track_point_windows(
                demo,
                work_frames,
                plan,
                routing,
                cell_ids,
                cfg,
                fit_info,
                verbose,
                detect,
                objects_per_window=eff_objects,
            )
        if detect:
            _tag_retries(fit_info, "click")
    finally:
        _restore_model_frame_batch(demo, batch_sizes)
        demo.max_num_objects = built_pool
    t_track = time.time()

    if routing is None:
        labels, rows, stats, audit = _text_labels(
            shards, plan, shape, asm_cfg, d_work, verbose
        )
        windows = _windows_report(shards, capped_windows)
    elif detect:
        clicks, click_conflicts = _volume(
            _point_canvases(shards, plan, len(work_frames), asm_cfg), shape
        )
        # the merge reads the clicks in cell numbers, as the click volume holds them
        number = {c: k for k, c in enumerate(cell_ids, start=1)}
        cell_points = work_points.copy()
        cell_points[:, 0] = [number[int(c)] for c in work_points[:, 0]]
        labels, rows, stats, merge_stats = _assemble_detect(
            text_labels,
            clicks,
            click_conflicts,
            len(cell_ids),
            asm_cfg,
            verbose,
            runs={lab: (b, e) for lab, b, e, _ in text_rows.tolist()},
            points=cell_points,
        )
        del text_labels, clicks
    else:
        labels, rows, stats = _assemble_points(
            shards, plan, len(work_frames), asm_cfg, verbose
        )

    if (work_h, work_w) != (H, W) and not (
        capture is not None and capture.get("defer_upsample")
    ):
        labels = upsample_labels(labels, (H, W))

    if routing is not None:
        prompts = _prompts_report(
            work_points, routing, shards, rows, stats.pop("labels_of_id"), cell_ids
        )
        if detect:
            prompts["sweeps"] = "forward"
            prompts["text_write"] = text_stats
            prompts["merge"] = _merge_report(merge_stats, cell_ids)
            for k, c in enumerate(cell_ids, start=1):
                adopted = merge_stats["adopted"].get(k)
                prompts["per_cell"][c]["adopted_text_track"] = adopted
                prompts["per_cell"][c]["why_not_adopted"] = (
                    None
                    if adopted is not None
                    else merge_stats["not_adopted"].get(k, NOT_ADOPTED_NO_MATCH)
                )
                prompts["per_cell"][c]["clipped"] = merge_stats["clipped_per_cell"].get(
                    k, 0
                )
        missing = [c for c, v in prompts["per_cell"].items() if not v["labels"]]
        if missing:
            print(
                f"  warning: clicked cell(s) {', '.join(map(str, missing))} have no mask on "
                "any frame (report['prompts']['per_cell'])",
                flush=True,
            )

    plan_dict = plan.to_dict()
    if (work_h, work_w) != (H, W):
        plan_dict["work_zoom"] = round(work_zoom, 6)
        plan_dict["native_side"] = int(native_plan.side)
    report = {
        "native": [H, W],
        "frames": len(work_frames),
        # click-only: no text prompt reaches the tracker
        "prompt": None if routing is not None and not detect else prompt,
        "plan": plan_dict,
    }
    if routing is None or detect:
        report["stitch"] = audit
    if conditioning is not None:
        report["conditioning"] = conditioning
    report["write"] = stats
    if routing is None or detect:
        report.update(windows)
    if routing is not None:
        report["prompts"] = prompts
    report["seconds"] = {"track": round(t_track - t_start - t_text, 1)}
    if detect:
        report["seconds"]["text_assemble"] = round(t_text, 1)
    report["seconds"]["assemble"] = round(time.time() - t_track, 1)
    if fit_info is not None:
        report["fit"] = fit_info
    return labels, rows, report


def _text_labels(shards, plan, shape, cfg, d_native, verbose):
    """The text path's windows to its final labels -> `(labels, rows, stats, stitch audit)`.

    Stitch and `assemble` (`_text_canvases`), then `_assemble_text`. A run without points
    returns this result (the object and lineage stages come after, in `api._track`);
    `detect=True` merges the
    clicked cells onto these labels (`_assemble_detect`).
    """
    canvases, audit = _text_canvases(shards, plan, shape[0], cfg, verbose)
    return (*_assemble_text(canvases, shape, cfg, d_native, verbose), audit)


def _assemble_text(canvases, shape, cfg, d_native, verbose):
    """The text path's `assemble_labels` -> `(labels, rows, stats)`: tracks that end and
    start within `bridge_max_gap` frames and `bridge_max_move` cell diameters per frame of gap
    are bridged, and every gap inside one id is filled."""
    return assemble_labels(
        canvases,
        shape,
        bridge_max_gap=cfg.bridge_max_gap,
        bridge_max_move=cfg.bridge_max_move * d_native,
        verbose=verbose,
    )


def _assemble_detect(
    text_labels,
    clicks,
    click_conflicts,
    n_cells,
    cfg,
    verbose,
    *,
    runs=None,
    points=None,
):
    """The clicked cells merged onto the text path's final labels -> `(labels, rows, stats,
    merge stats)` of `detect=True`.

    `text_labels` is the label volume of `_text_labels`, so the text path's bridges and fills
    are made before any click: a cell's history that the text path joined is one text label.
    `clicks` is the click volume (cell numbers 1..`n_cells`) and `click_conflicts` its seam
    conflicts per frame (`_volume`). `merge.merge_click_volume` merges the clicks onto the
    text labels; `runs` (`{text label: (first, last)}`, from the text path's rows) and
    `points` (the clicks in cell numbers) go to it. `assemble_labels` then makes the final
    labels with no bridging: a bridge after the merge could join a piece that the merge cut
    off (the part of a text label before a cell took it, a text label that got a new id, a
    lost cell) to another cell. The only joins are the merge's adoptions (`join_ids`). A gap inside a clicked cell is filled only up
    to `bridge_max_gap` frames, as in click-only mode. The text ids keep the fill of every
    gap; a text label is one run of frames, so it has a gap only where a clicked mask covered
    all of it without a match. The fill holds the label's last mask only on pixels that no
    clicked mask holds, so it usually writes nothing (that mask is under the clicked mask
    too), and the text label splits into two labels.
    """
    merged, merge_stats = merge_click_volume(
        text_labels,
        clicks,
        iou_thresh=cfg.stitch_iou,
        n_cells=n_cells,
        runs=runs,
        points=points,
    )
    labels, rows, stats = assemble_labels(
        _seam_conflicts(merged, click_conflicts, merge_stats),
        text_labels.shape,
        bridge_max_gap=0,
        bridge_max_move=0.0,
        verbose=verbose,
        fill_max_gap=cfg.bridge_max_gap,
        fill_max_gap_ids=set(range(1, n_cells + 1)),
        join_ids=merge_stats["join_ids"],
        trace_ids=True,
    )
    return labels, rows, stats, merge_stats


def _text_canvases(shards, plan, n_frames, cfg, verbose):
    """The text path's windows stitched and assembled -> `(canvases, stitch audit)`.

    `canvases` is the `assemble` generator over the global ids of `stitch`, with the area
    floors and the owner hysteresis of `cfg`.
    """
    labels_map, audit = stitch(
        shards, iou_thresh=cfg.stitch_iou, min_coobs=cfg.min_coobs, verbose=verbose
    )
    canvases = assemble(
        shards,
        labels_map,
        plan,
        n_frames,
        min_area=cfg.min_area,
        owner_hysteresis=cfg.owner_hysteresis,
        min_area_canvas=cfg.min_area_canvas,
    )
    return canvases, audit


def _windows_report(shards, capped_windows) -> dict:
    """The per-window fields of a text-path report: windows cut short, started late, empty or
    capped, the restarts and the median objects per frame."""
    return {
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
    }


def _volume(canvases, shape) -> tuple[np.ndarray, np.ndarray]:
    """`(t, canvas, conflicts)` canvases -> `(volume, conflicts per frame)`: the `(T, H, W)`
    int32 volume that `merge.merge_click_volume` reads, and the seam conflicts of `assemble`,
    which the volume cannot hold."""
    vol = np.zeros(shape, "int32")
    conflicts = np.zeros(shape[0], "int64")
    for t, canvas, n in canvases:
        vol[t] = canvas
        conflicts[t] = n
    return vol, conflicts


def _seam_conflicts(merged, seam, stats):
    """The merged canvases with each frame's conflicts set to `seam[t]`, the seam conflicts of
    the click assembly.

    So `report["write"]["total_conflict_px"]` counts seam conflicts, as on the text path: those
    of the click windows (the text windows' are in `report["prompts"]["text_write"]`). The
    merge's own conflicts (kept text pixels that a clicked cell took) are summed into
    `stats["conflict_px"]`, complete after the last frame.
    """
    stats["conflict_px"] = 0
    for t, canvas, conflicts in merged:
        stats["conflict_px"] += int(conflicts)
        yield t, canvas, int(seam[t])


def _tag_retries(fit_info, path: str) -> None:
    """Mark the out-of-memory retries recorded so far with `"path": path` ("text" or
    "click"): with `detect=True` a text window and a click window can have the same index."""
    if fit_info is not None:
        for r in fit_info["oom_retries"]:
            r.setdefault("path", path)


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


def _track_windows(
    demo,
    frames,
    plan,
    prompt,
    cfg,
    fit_info,
    verbose,
    record=False,
    conditioning=None,
    *,
    objects_per_window: float | None = None,
):
    """Track every window of `plan` -> `(shards, capped window indices)`.

    `record` records each window's kept detections (`track_window(record_detections=True)`).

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
    if record:
        kw["record_detections"] = True

    def track(w, i, chunk_frames):
        with preserve_conditioning(demo, conditioning, i):
            if fit_info is None:
                return track_window(
                    demo, frames, w, prompt, i, chunk_frames=chunk_frames, **kw
                )
            return _track_window_with_retry(
                demo,
                frames,
                w,
                prompt,
                i,
                cfg,
                kw,
                fit_info,
                chunk_frames=chunk_frames,
                objects_per_window=objects_per_window,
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
        if record and verbose:
            ds = demo._det_recorder.window_stats()
            print(
                f"    win {i:3d} detections: {ds['calls']} detector calls, "
                f"{ds['frames']} of {len(frames)} frames recorded, "
                f"{ds['kept_in']} kept detections painted into {ds['painted']} labels"
                + (
                    f", {ds['out_of_range']} calls outside the frame range"
                    if ds["out_of_range"]
                    else ""
                ),
                flush=True,
            )
        shards.append(sh)
    return shards, capped_windows


def _track_point_windows(
    demo,
    frames,
    plan,
    routing,
    cell_ids,
    cfg,
    fit_info,
    verbose,
    detect=False,
    *,
    objects_per_window: float | None = None,
):
    """Track the windows of `plan` that got a click -> shards, in window order.

    The windows track cell `cell_ids[k]` as cell `k + 1`, so their ids, `local_to_obj` and
    trails hold these numbers (`_prompts_report` maps them back). The fit is the text path's:
    `fit_info` None (auto_fit off) tracks each window once as configured; otherwise a window
    that runs out of GPU memory is retried with shorter passes. There is no capped re-track: a
    window's pool holds only its clicked cells, and `track_window_points` refuses a window with
    more of them than the pool. `detect=True` runs the forward sweep only: the text path has
    the frames before a cell's first click, and in that mode a clicked cell is mostly one that
    the detector misses, often just born, so a backward sweep would follow it into its mother
    and the merge would give the mother's text track the cell's id.
    """
    number = {c: k for k, c in enumerate(cell_ids, start=1)}
    kw = dict(
        offload_video=cfg.offload_video,
        offload_state=cfg.offload_state,
        verbose=verbose,
        user_ids=dict(enumerate(cell_ids, start=1)),
    )
    if detect:
        kw["reverse"] = False
    shards = []
    for i in sorted(routing.per_window):
        w = plan.windows[i]
        clicks = {number[c]: rows for c, rows in routing.per_window[i].items()}
        if fit_info is None:
            sh = track_window_points(
                demo, frames, w, clicks, i, chunk_frames=cfg.chunk_frames, **kw
            )
        else:
            sh = _track_window_with_retry(
                demo,
                frames,
                w,
                clicks,
                i,
                cfg,
                kw,
                fit_info,
                track_fn=track_window_points,
                objects_per_window=objects_per_window,
            )
        shards.append(sh)
    return shards


def _point_canvases(shards, plan, n_frames, cfg):
    """The click windows assembled -> the `assemble` generator of canvases of cell numbers.

    There is no stitch: local id `k + 1` of every window is the cell number `local_to_obj[k]`
    (1..N, see `run_sequence`), so a cell that two windows track is one global id, and
    `assemble` takes it from the window where it is most interior, as on the text path. No
    clicked cell is dropped for its size (both area floors 0): the user asked for that cell.
    """
    labels_map = {
        (s.index, k + 1): cell for s in shards for k, cell in enumerate(s.local_to_obj)
    }
    return assemble(
        shards,
        labels_map,
        plan,
        n_frames,
        min_area=0,
        owner_hysteresis=cfg.owner_hysteresis,
        min_area_canvas=0,
    )


def _assemble_points(shards, plan, n_frames, cfg, verbose):
    """The label volume of a click-only run -> `(labels, rows, stats)` of `assemble_labels`.

    The canvases are `_point_canvases`. `assemble_labels` never joins two ids, and it holds a
    gap inside one cell open only up to `bridge_max_gap` frames; a longer gap splits the cell
    into two labels, because the last mask of a lost cell is not a track.
    `stats["labels_of_id"]` maps each cell number to its labels.
    """
    return assemble_labels(
        _point_canvases(shards, plan, n_frames, cfg),
        (n_frames, plan.native_h, plan.native_w),
        bridge_max_gap=0,
        bridge_max_move=0.0,
        verbose=verbose,
        fill_max_gap=cfg.bridge_max_gap,
        trace_ids=True,
    )


def _prompts_report(points, routing, shards, rows, labels_of_id, cell_ids) -> dict:
    """`report["prompts"]` of a run with clicks, in the user's cell ids (`run_sequence` adds
    `merge` with `detect=True`).

    `cells` and `clicks` count the input; `windows` maps each tracked window to its cells and
    `routing_fallback` lists the click groups that no window held half a cell from every seam
    (`prompts.Routing`). `per_cell[cell]` has `first_click` (frame), `frames` (frames with a
    mask in the output), `lost` (one `{window, sweep, frame}` per pass that lost the cell: the
    first frame of that pass with no mask; the tracker can find the cell again later in the
    pass, so this is not where the track ends) and `labels` (its CTC labels in time order; `[]`
    when the cell has no mask on any frame). `passes` maps each tracked window to its
    `Shard.init_trail`.

    The shards and `labels_of_id` hold cell numbers: number `k + 1` is `cell_ids[k]`.
    """
    user = dict(enumerate(cell_ids, start=1))
    n_frames_of = {int(lab): int(e) - int(b) + 1 for lab, b, e, _ in rows.tolist()}
    first = {}
    for c, t in points[:, :2].astype(int).tolist():
        first[c] = min(first.get(c, t), t)
    lost = {c: [] for c in first}
    passes = {}
    for s in shards:
        passes[s.index] = []
        for p in s.init_trail:
            passes[s.index].append(
                {
                    **p,
                    "cells": [user[c] for c in p["cells"]],
                    "lost": {user[c]: f for c, f in p["lost"].items()},
                }
            )
            for c, f in p["lost"].items():
                lost[user[c]].append(
                    {"window": s.index, "sweep": p["sweep"], "frame": int(f)}
                )
    per_cell = {}
    for k, c in enumerate(cell_ids, start=1):
        labs = list(labels_of_id.get(k, []))
        per_cell[c] = {
            "first_click": first[c],
            # a cell's labels are runs of one id, so their frames never overlap
            "frames": sum(n_frames_of[lab] for lab in labs),
            "lost": sorted(lost[c], key=lambda d: (d["frame"], d["window"])),
            "labels": labs,
        }
    return {
        "cells": len(first),
        "clicks": int(len(points)),
        "windows": {
            i: sorted(cells) for i, cells in sorted(routing.per_window.items())
        },
        "routing_fallback": list(routing.fallback),
        "per_cell": per_cell,
        "passes": passes,
    }


def _merge_report(stats, cell_ids) -> dict:
    """`report["prompts"]["merge"]`: the counters of `merge.merge_click_volume` in the user's
    cell ids.

    The merge holds cell numbers (number `k + 1` is `cell_ids[k]`): `handed_over` (the cells
    that a text track continued after a loss) and `cells_added` list user ids; the other
    entries are counts. The merge's internal ids (`offset`, the text ids of `handed_over` and
    `join_ids`) are left out: no output shows them, as the output labels are renumbered.
    `adopted` and `not_adopted` go to `per_cell[cell]["adopted_text_track"]` and
    `per_cell[cell]["why_not_adopted"]` (`run_sequence`).
    """
    user = dict(enumerate(cell_ids, start=1))
    out = {k: stats[k] for k in ("auto_dropped", "auto_split", "clipped", "hand_overs")}
    out["handed_over"] = sorted(user[c] for c in stats["handed_over"])
    out["cells_added"] = [user[c] for c in stats["cells_added"]]
    out["conflict_px"] = stats["conflict_px"]
    return out
