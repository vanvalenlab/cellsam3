"""Fit a tracking run to the GPU it runs on: a per-window memory estimate and one lever.

Windows are tracked one at a time and the CUDA cache is emptied between them, so the GPU peak
of a run is the peak of ONE window. The calibration of 2026-10-23 (eight runs on one H200,
see `docs/DEPLOYMENT.md#which-gpu-do-i-need`) measured that peak as a fixed floor of
~35 GiB, the same for window sides 294 to 1250 px, 32 to 92 frames per pass, 16 to 169 objects
per window and pools of 384 and 768. Only a long pass adds to it: the training repo measured
68.4 GiB for 1764 frames per pass. The estimate is therefore

    GiB = BASE_GIB + FRAME_GIB * frames_per_pass

When it exceeds the budget, `fit_config` shortens the pass with chunked propagation
(`chunk_frames`). A chunk seam is where identities can switch, so the chunk is the longest
that fits. The two other levers of the design were measured and are not applied
automatically, because they do not lower the peak:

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

from dataclasses import fields, replace

from cellsam3.video.config import TrackingConfig

# calibrated 2026-10-23; see docs/DEPLOYMENT.md#which-gpu-do-i-need
#: GiB that one window needs whatever its size: the per-window peak of 120 windows measured
#: 33.9 to 36.9 GiB (medians 35.1 to 36.4), plus the 0.9 GiB the chunked arms added. Not the
#: 43.9 GiB of the rare re-detection windows: the per-window OOM retry exists for those.
BASE_GIB = 36.0
#: GiB per frame of one propagation pass: (68.4 - 35) / 1764, from the training repo's
#: long-pass anchor (BF-C2DL-HSC/02, 1764 frames per pass, side 243 -> 68.4 GiB).
FRAME_GIB = 0.019

#: Default reduced pool used for capped-window re-tracks (`TrackingConfig.capped_pool`).
#: Not a fitter lever: the pool does not change the per-window peak (calibration of 2026-10-23).
SMALL_POOL = 384
#: The chunk lever picks a multiple of this many frames per pass ...
CHUNK_STEP = 8
#: ... and never fewer than this: shorter chunks put a seam every few frames.
MIN_CHUNK = 16


def frames_per_pass(cfg: TrackingConfig, n_frames: int) -> int:
    """The frames of one propagation pass: the movie, or `chunk_frames` when that is shorter."""
    return min(n_frames, cfg.chunk_frames) if cfg.chunk_frames else n_frames


def estimate_window_gib(cfg: TrackingConfig, n_frames: int, side: int) -> float:
    """Predicted GPU peak (GiB) of tracking one `side` x `side` window over `n_frames`.

    Only the frames of one propagation pass are held at a time, so `chunk_frames` caps them.
    `side` is not in the formula: every window is resized to the model input before the
    tracker sees it, and the measured peak did not change from 294 to 1250 px. The pool and
    the offload flags are not in it either: neither changed the measured peak (see the module
    docstring). `side` stays a parameter so that the callers do not change if a later
    calibration needs it.
    """
    return BASE_GIB + FRAME_GIB * frames_per_pass(cfg, n_frames)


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
    cfg: TrackingConfig, *, n_frames: int, side: int, budget_gib: float
) -> tuple[TrackingConfig, dict]:
    """`(config, record)`: `cfg` with the lever applied that brings the per-window estimate
    within `budget_gib`, and the record of what was done.

    The one lever is chunked propagation: `chunk_frames` becomes the largest multiple of
    `CHUNK_STEP` whose estimate fits, but not less than `MIN_CHUNK`, and `chunk_when_capped`
    becomes 0 (the two are exclusive). The lever is skipped when `chunk_frames` is one of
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
    est = estimate_window_gib(cfg, n_frames, side)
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
        return estimate_window_gib(c, n_frames, side) > budget_gib

    def pull(c: TrackingConfig, **changes) -> TrackingConfig:
        """`c` with the free `changes` that alter a value applied, each one recorded."""
        new = {k: v for k, v in changes.items() if k not in keep and getattr(c, k) != v}
        if not new:
            return c
        out = replace(c, **new)  # not with_overrides: a lever is not the user's choice
        after = estimate_window_gib(out, n_frames, side)
        for k, v in new.items():
            info["levers"].append(
                {"field": k, "old": getattr(c, k), "new": v, "estimate_gib": after}
            )
        return out

    # the one lever: chunks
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
    info["estimate_gib_after"] = estimate_window_gib(cfg, n_frames, side)
    info["over_budget"] = info["estimate_gib_after"] > budget_gib
    return cfg, info
