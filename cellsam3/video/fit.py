"""Fit a tracking run to the GPU it runs on using detector batching and temporal chunks.

Windows are tracked one at a time and the CUDA cache is emptied between them, so the GPU peak
of a run is the peak of ONE window. Per-window memory is the maximum of two regimes:

1. Detector grounding and mask postprocessing microbatches (`_detector_gib`): a fixed model
   and workspace base (`DET_BASE_GIB`), a linear per-frame microbatch term (`DET_BATCH_GIB *
   batch`), an optional high-resolution mask upsampling term when `side > MODEL_INPUT` and
   `objects_per_window` is provided, and per-pass frame state (`FRAME_GIB * frames`). At the
   default 16-frame microbatch with `objects_per_window=None`, this equals
   `BASE_GIB + FRAME_GIB * frames` (calibrated 2026-10-23 on H200 and BF-C2DL-HSC/02; see
   `docs/DEPLOYMENT.md#which-gpu-do-i-need`).
2. Multiplex tracker propagation (`_tracker_gib`): a tracker base (`TRK_BASE_GIB`), active
   16-object multiplex buckets (`BUCKET_GIB * buckets`), and per-frame memory that grows with
   both pass length and additional multiplex buckets.

For eligible text runs, `fit_config` first reduces `frame_batch_size` across `(8, 4, 2, 1)` to
preserve full-pass track continuity without chunk seams whenever possible, or to bring the
detector peak within budget before chunking. When the pass still exceeds the budget,
`fit_config` shortens the pass with chunked propagation (`chunk_frames`) to the longest
multiple of `CHUNK_STEP` down to `MIN_CHUNK` that fits. The two other candidate levers were
measured and are not applied automatically, because they do not lower the peak:

- a smaller object pool (`max_num_objects` 768 -> 384): peak ratio 1.000 in 40 of 40 windows;
- offloading the video and the tracker state to the host (`offload_video`, `offload_state`):
  peak ratio 0.986 to 0.990.

Both stay config fields and CLI flags for a user who wants them. When even the shortest chunk
(`MIN_CHUNK`) is over budget, the run goes ahead flagged `over_budget`, and the per-window
out-of-memory retry of `run_sequence` stops it at the first window that does not fit.

A field the user set is final: the fitter never changes it (`user_fields`).
`sequence.run_sequence` calls the fitter, prints each lever and stores the record in
`report["fit"]`.
"""

from __future__ import annotations

import math
from dataclasses import fields, replace

from cellsam3.video.config import MODEL_INPUT, TrackingConfig

# calibrated 2026-10-23; see docs/DEPLOYMENT.md#which-gpu-do-i-need
#: GiB that one window needs at the default 16-frame detector batch: the per-window peak of
#: 120 windows measured 33.9 to 36.9 GiB (medians 35.1 to 36.4), plus the 0.9 GiB that chunked
#: runs added. Not the 43.9 GiB of the rare re-detection windows: the per-window OOM retry
#: exists for those.
BASE_GIB = 36.0
#: GiB per frame of one propagation pass: (68.4 - 35) / 1764, from the
#: long-pass measurement (BF-C2DL-HSC/02, 1764 frames per pass, side 243 -> 68.4 GiB).
FRAME_GIB = 0.019

#: Default reduced pool used for capped-window re-tracks (`TrackingConfig.capped_pool`).
#: Not a fitter lever: the pool does not change the per-window peak (calibration of 2026-10-23).
SMALL_POOL = 384
#: The chunk lever picks a multiple of this many frames per pass ...
CHUNK_STEP = 8
#: ... and never fewer than this: shorter chunks put a seam every few frames.
MIN_CHUNK = 16

#: Default frame microbatch for detector grounding and mask postprocessing.
DEFAULT_FRAME_BATCH = 16
#: Candidate microbatch sizes tried from largest to smallest before temporal chunking.
FRAME_BATCH_CANDIDATES = (8, 4, 2, 1)
#: Objects tracked per SAM 3.1 multiplex bucket.
MULTIPLEX_COUNT = 16

#: Detector/postprocessing base memory (GiB) independent of microbatch size.
DET_BASE_GIB = 11.5
#: GiB per frame in the detector/postprocess microbatch (1.53125 GiB; equals BASE_GIB at 16,
#: 23.75 at 8, 17.625 at 4, 14.5625 at 2, and 13.03125 at 1).
DET_BATCH_GIB = (BASE_GIB - DET_BASE_GIB) / DEFAULT_FRAME_BATCH

#: Multiplex tracker base memory (GiB) before bucket allocations.
TRK_BASE_GIB = 10.6
#: GiB per active 16-object multiplex bucket (13.0 GiB at 1 bucket; ~22.4 GiB at 4 buckets
#: and 64 frames, matching the 22.12 GiB L40S dense macrophage measurement).
BUCKET_GIB = 2.4
#: Extra per-frame memory (GiB) per additional multiplex bucket beyond the first.
BUCKET_FRAME_GIB = 0.005


def frames_per_pass(cfg: TrackingConfig, n_frames: int) -> int:
    """The frames of one propagation pass: the movie, or `chunk_frames` when that is shorter."""
    return min(n_frames, cfg.chunk_frames) if cfg.chunk_frames else n_frames


def _detector_gib(
    batch: int,
    frames: int,
    side: int,
    objects_per_window: float | None = None,
) -> float:
    """Predicted detector and mask-postprocessing peak (GiB) for one propagation pass."""
    upsample_gib = 0.0
    if (
        objects_per_window is not None
        and objects_per_window > 0
        and side > MODEL_INPUT
    ):
        upsample_gib = (
            batch * float(objects_per_window) * (side**2 - MODEL_INPUT**2) * 8 / 2**30
        )
    return DET_BASE_GIB + DET_BATCH_GIB * batch + upsample_gib + FRAME_GIB * frames


def _tracker_gib(
    frames: int,
    objects_per_window: float | None = None,
) -> float:
    """Predicted multiplex tracker propagation peak (GiB) for one propagation pass."""
    buckets = (
        max(1, math.ceil(float(objects_per_window) / MULTIPLEX_COUNT))
        if (objects_per_window is not None and objects_per_window > 0)
        else 1
    )
    return (
        TRK_BASE_GIB
        + BUCKET_GIB * buckets
        + (FRAME_GIB + BUCKET_FRAME_GIB * (buckets - 1)) * frames
    )


def estimate_window_gib(
    cfg: TrackingConfig,
    n_frames: int,
    side: int,
    *,
    objects_per_window: float | None = None,
) -> float:
    """Predicted GPU peak (GiB) of tracking one `side` x `side` window over `n_frames`.

    Returns the larger of the detector microbatch regime (`_detector_gib`) and the multiplex
    tracker bucket regime (`_tracker_gib`) over `frames_per_pass(cfg, n_frames)`. When
    `cfg.frame_batch_size` is `None` and `objects_per_window` is `None`, the detector regime
    dominates at `BASE_GIB + FRAME_GIB * frames`. Passing `objects_per_window` accounts for
    active 16-object multiplex buckets and native-window mask upsampling above `MODEL_INPUT`.
    """
    frames = frames_per_pass(cfg, n_frames)
    batch = (
        DEFAULT_FRAME_BATCH
        if cfg.frame_batch_size is None
        else int(cfg.frame_batch_size)
    )
    return max(
        _detector_gib(batch, frames, side, objects_per_window),
        _tracker_gib(frames, objects_per_window),
    )


def gpu_budget_gib(cfg: TrackingConfig) -> float:
    """The GPU budget: `max_gpu_gib` if set, otherwise 95% of the available capacity, otherwise 0 (no check)."""
    if cfg.max_gpu_gib > 0:
        return cfg.max_gpu_gib
    try:
        import torch

        if torch.cuda.is_available():
            device = torch.cuda.current_device()
            free, total = torch.cuda.mem_get_info(device)
            # The peak estimate includes this process's model and reusable allocator cache.
            available = min(total, free + torch.cuda.memory_reserved(device))
            return available / 2**30 * 0.95
    except Exception:
        pass
    return 0.0


def _device_name() -> str | None:
    """Name of the current CUDA device for the fit record, or None without one."""
    try:
        import torch

        return torch.cuda.get_device_name() if torch.cuda.is_available() else None
    except (ImportError, RuntimeError):
        return None


def user_fields(cfg: TrackingConfig) -> frozenset[str]:
    """The fields the fitter must not change: `cfg.user_set`, plus every field whose value
    differs from `TrackingConfig()`'s default.

    `with_overrides` records what a keyword or CLI flag set, even a value equal to the default
    (`track_video(..., max_num_objects=768)` keeps the pool at 768). A config built directly,
    e.g. `track_video(config=TrackingConfig(...))` or a CTC preset, records nothing, so a whole
    config counts as the user's through its values: a field at a value other than the default
    was chosen and is kept; a field at its default is free. For that reason
    `TrackingConfig(max_num_objects=768)` leaves the pool free (768 is the default), while
    `TrackingConfig(max_num_objects=512)` protects it.
    """
    default = TrackingConfig()
    changed = {
        f.name
        for f in fields(cfg)
        if f.name != "user_set" and getattr(cfg, f.name) != getattr(default, f.name)
    }
    return frozenset(cfg.user_set | changed)


def fit_config(
    cfg: TrackingConfig,
    *,
    n_frames: int,
    side: int,
    budget_gib: float,
    can_reduce_frame_batch: bool = False,
    model_frame_batch: int = DEFAULT_FRAME_BATCH,
    objects_per_window: float | None = None,
) -> tuple[TrackingConfig, dict]:
    """`(config, record)`: `cfg` with the levers applied that bring the per-window estimate
    within `budget_gib`, and the record of what was done.

    Eligible text runs first try reducing `frame_batch_size` across `(8, 4, 2, 1)` below
    `model_frame_batch`, picking the largest microbatch that fits the full pass without chunk
    seams, or bringing the detector term within `budget_gib` when tracker memory still requires
    chunking. If the estimate remains over budget, `chunk_frames` becomes the largest multiple
    of `CHUNK_STEP` whose estimate fits, down to `MIN_CHUNK`, and `chunk_when_capped` becomes 0
    (the two are exclusive). The chunk lever is skipped when `chunk_frames` is one of
    `user_fields(cfg)`, when the user set a nonzero `chunk_when_capped` (the lever would have
    to change it), and when the pass is no longer than the chunk (a chunk would bound
    nothing). The pool and the offload flags are never changed: the calibration measured that
    they do not lower the peak. When even `MIN_CHUNK` does not fit, the run goes ahead with
    `over_budget=True` and relies on the per-window OOM retry of `run_sequence`.

    The record has `budget_gib`, `device`, `estimate_gib_before`, `estimate_gib_after`,
    `levers` (one `{field, old, new, estimate_gib}` per changed field, `estimate_gib` being
    the estimate after its lever), `over_budget` and `oom_retries` (filled by `run_sequence`).
    `budget_gib <= 0` (no CUDA device and no `max_gpu_gib`) returns `cfg` untouched.
    """

    def estimate(c: TrackingConfig) -> float:
        if objects_per_window is None:
            return estimate_window_gib(c, n_frames, side)
        return estimate_window_gib(
            c, n_frames, side, objects_per_window=objects_per_window
        )

    est = estimate(cfg)
    info = {
        "budget_gib": float(budget_gib),
        "device": _device_name(),
        "estimate_gib_before": est,
        "estimate_gib_after": est,
        "levers": [],
        "over_budget": False,
        "oom_retries": [],
    }
    if budget_gib <= 0:
        return cfg, info
    keep = user_fields(cfg)

    def over(c: TrackingConfig) -> bool:
        return estimate(c) > budget_gib

    def pull(c: TrackingConfig, **changes) -> TrackingConfig:
        """`c` with the free `changes` that alter a value applied, each one recorded."""
        new = {k: v for k, v in changes.items() if k not in keep and getattr(c, k) != v}
        if not new:
            return c
        out = replace(c, **new)  # not with_overrides: a lever is not the user's choice
        after = estimate(out)
        for k, v in new.items():
            info["levers"].append(
                {"field": k, "old": getattr(c, k), "new": v, "estimate_gib": after}
            )
        return out

    if can_reduce_frame_batch and "frame_batch_size" not in keep and over(cfg):
        cur_batch = int(
            cfg.frame_batch_size or model_frame_batch or DEFAULT_FRAME_BATCH
        )
        cands = [b for b in FRAME_BATCH_CANDIDATES if b < cur_batch]
        if cands:
            chosen = next(
                (b for b in cands if not over(replace(cfg, frame_batch_size=b))),
                None,
            )
            if chosen is None:
                pass_frames = frames_per_pass(cfg, n_frames)
                if (
                    _detector_gib(cur_batch, pass_frames, side, objects_per_window)
                    > budget_gib
                    or estimate(replace(cfg, frame_batch_size=cands[-1])) < estimate(cfg)
                ):
                    chosen = next(
                        (
                            b
                            for b in cands
                            if _detector_gib(b, pass_frames, side, objects_per_window)
                            <= budget_gib
                        ),
                        cands[-1],
                    )
            if chosen is not None:
                cfg = pull(cfg, frame_batch_size=chosen)

    if (
        over(cfg)
        and "chunk_frames" not in keep
        and ("chunk_when_capped" not in keep or cfg.chunk_when_capped == 0)
    ):
        pass_now = frames_per_pass(cfg, n_frames)
        # step down from the longest multiple of CHUNK_STEP that is shorter than the pass,
        # judged by the estimate itself, so the lever follows any change to the formula
        chunk = (pass_now - 1) // CHUNK_STEP * CHUNK_STEP
        while chunk > MIN_CHUNK and over(
            replace(cfg, chunk_frames=chunk, chunk_when_capped=0)
        ):
            chunk -= CHUNK_STEP
        chunk = max(MIN_CHUNK, chunk)
        if chunk < pass_now:  # a longer chunk would bound nothing
            cfg = pull(cfg, chunk_frames=chunk, chunk_when_capped=0)
    info["estimate_gib_after"] = estimate(cfg)
    info["over_budget"] = info["estimate_gib_after"] > budget_gib
    return cfg, info
