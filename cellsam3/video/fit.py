"""Fit a tracking run to the GPU it runs on: a per-window memory estimate and three levers.

Windows are tracked one at a time and the CUDA cache is emptied between them, so the GPU peak
of a run is the peak of ONE window: the tracker holds memory per object of its pool, per frame
of one propagation pass, at the window's native side. The estimate is

    GiB = BASE_GIB + PEAK_K_GIB * frames_per_pass * max_num_objects * side**2

When it exceeds the budget, `fit_config` changes the config with these levers, in an order
that protects the result:

1. A smaller object pool (`max_num_objects` 768 -> 384). The pool bounds the tracklets one
   window can hold; the capped re-track (`chunk_when_capped`) stays the safety net for a
   window that fills it.
2. Video frames and tracker state offloaded to the host (`offload_video`, `offload_state`).
   Same output, slower.
3. Chunked propagation (`chunk_frames`). A chunk seam is where identities can switch, so this
   is the last lever.

A field the user set is final: the fitter never changes it (`user_fields`).
`sequence.run_sequence` calls the fitter, prints each lever and stores the record in
`report["fit"]`.
"""

from __future__ import annotations

from dataclasses import fields, replace

from cellsam3.video.config import TrackingConfig

# calibrated in Task 6; see docs/superpowers/specs/2026-10-22-gpu-calibration.md
#: GiB per (frame of one pass x pool object x native window pixel). Placeholder until then:
#: the training repo's per-window anchor, 68.4 GiB for 1764 frames, pool 768, 243 px window.
PEAK_K_GIB = 68.4 / (1764 * 768 * 243**2)
#: GiB that do not scale with the window: model weights + detector (measured in Task 6;
#: placeholder until then).
BASE_GIB = 10.0

#: Object pool of lever 1 (the pool the two brightfield CTC presets run at).
SMALL_POOL = 384
#: Lever 3 picks a multiple of this many frames per pass ...
CHUNK_STEP = 8
#: ... and never fewer than this: shorter chunks put a seam every few frames.
MIN_CHUNK = 16


def estimate_window_gib(cfg: TrackingConfig, n_frames: int, side: int) -> float:
    """Predicted GPU peak (GiB) of tracking one `side` x `side` window over `n_frames`.

    Only the frames of one propagation pass are held at a time, so `chunk_frames` caps them.
    The offload flags are not in the formula: their saving is not calibrated, so the estimate
    stays on the safe side.
    """
    frames_per_pass = min(n_frames, cfg.chunk_frames) if cfg.chunk_frames else n_frames
    return BASE_GIB + PEAK_K_GIB * frames_per_pass * cfg.max_num_objects * side**2


def gpu_budget_gib(cfg: TrackingConfig) -> float:
    """The GPU budget: `max_gpu_gib` if set, otherwise 95% of device 0, otherwise 0 (no check)."""
    if cfg.max_gpu_gib > 0:
        return cfg.max_gpu_gib
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / 2**30 * 0.95
    except Exception:
        pass
    return 0.0


def _device_name() -> str | None:
    """Name of CUDA device 0 for the fit record, or None without one."""
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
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
    """`(config, record)`: `cfg` with the levers applied that bring the per-window estimate
    within `budget_gib`, and the record of what was done.

    The levers are tried in the order of the module docstring and stop as soon as the
    estimate fits. A lever is skipped when its field is one of `user_fields(cfg)`; the chunk
    lever is also skipped when the user set a nonzero `chunk_when_capped` (the two are
    exclusive, and the lever would have to change it). The chunk is the largest multiple of
    `CHUNK_STEP` that fits, but not below `MIN_CHUNK`; when even that does not fit, the run
    goes ahead with `over_budget=True` and relies on the per-window OOM retry of
    `run_sequence`.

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

    # 1. the pool; capped_pool follows so the capped re-track never runs at a larger one
    if over(cfg) and "max_num_objects" not in keep and cfg.max_num_objects > SMALL_POOL:
        cfg = pull(
            cfg,
            max_num_objects=SMALL_POOL,
            capped_pool=min(cfg.capped_pool, SMALL_POOL),
        )
    # 2. offload
    if over(cfg):
        cfg = pull(cfg, offload_video=True, offload_state=True)
    # 3. chunks
    if (
        over(cfg)
        and "chunk_frames" not in keep
        and ("chunk_when_capped" not in keep or cfg.chunk_when_capped == 0)
    ):
        pass_now = min(n_frames, cfg.chunk_frames) if cfg.chunk_frames else n_frames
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
