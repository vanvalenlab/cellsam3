"""Track one sequence: windows -> per-window SAM 3.1 videos -> stitch -> label volume."""

from __future__ import annotations

import time

import numpy as np

from cellsam3.video.assemble import assemble, assemble_labels
from cellsam3.video.config import TrackingConfig
from cellsam3.video.scale import MISSING_DIAMETER_HINT
from cellsam3.video.stitch import stitch
from cellsam3.video.window import plan_windows
from cellsam3.video.windowtrack import (
    drain_cap_counter,
    install_cap_counter,
    install_chunk_bound_fix,
    track_window,
)

#: Calibration for the GPU peak estimate `GiB = K * windows * frames * pool * side^2`, anchored
#: on one whole-run measurement (36 windows, 1764 frames, pool 768, side 243 -> 260 GiB). It is
#: an order-of-magnitude guard that catches "this cannot fit" before hours of tracking.
_PEAK_K = 260.0 / (36 * 1764 * 768 * 243**2)


def prepare_model(demo, cfg: TrackingConfig) -> list[str]:
    """Install the wrappers the chunked modes need on a built model."""
    notes = []
    if cfg.chunk_frames > 0 or cfg.chunk_when_capped > 0:
        notes.append(install_chunk_bound_fix(demo))
    if cfg.chunk_when_capped > 0:
        notes.append(install_cap_counter())
    return notes


def estimate_gpu_gib(
    cfg: TrackingConfig, n_windows: int, n_frames: int, side: int
) -> float:
    """Predicted per-window GPU peak for one propagation pass."""
    pass_frames = min(n_frames, cfg.chunk_frames) if cfg.chunk_frames else n_frames
    return _PEAK_K * n_windows * pass_frames * cfg.max_num_objects * side**2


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

    est_gib = estimate_gpu_gib(cfg, plan.n_windows, len(frames), plan.side)
    budget = gpu_budget_gib(cfg)
    print(
        f"  predicted per-window GPU peak ~{est_gib:.0f} GiB (budget {budget:.0f} GiB)",
        flush=True,
    )
    if budget > 0 and est_gib > budget:
        pass_frames = (
            min(len(frames), cfg.chunk_frames) if cfg.chunk_frames else len(frames)
        )
        fit_frames = int(budget / max(est_gib / max(pass_frames, 1), 1e-12))
        raise MemoryError(
            f"predicted per-window GPU peak ~{est_gib:.0f} GiB exceeds the budget "
            f"{budget:.0f} GiB. Options: chunk_frames to bound the frames per pass, "
            f"limit_frames={max(fit_frames, 1)} (tracks a prefix), a smaller max_num_objects, "
            f"or max_gpu_gib to override this guard."
        )

    kw = dict(
        offload_video=cfg.offload_video,
        offload_state=cfg.offload_state,
        seam_iou=cfg.link_iou,
        reseed_every=cfg.reseed_every,
        verbose=verbose,
    )
    shards, capped_windows = [], []
    for i, w in enumerate(plan.windows):
        sh = track_window(
            demo, frames, w, prompt, i, chunk_frames=cfg.chunk_frames, **kw
        )
        if cfg.chunk_when_capped > 0:
            # The pool bounds the cumulative masklets per window. A window that minted as many
            # local ids as the pool holds (or logged a refusal) is re-tracked in chunks at a
            # larger-pool setting; windows that never filled the pool keep the single pass.
            n_refused = drain_cap_counter()
            minted = len(sh.local_to_obj)
            old_pool = int(demo.max_num_objects)
            if minted >= old_pool or n_refused:
                print(
                    f"    win {i:3d}: pool capped -- minted {minted} local ids at pool "
                    f"{old_pool} ({n_refused} logged refusals); re-tracking in chunks of "
                    f"{cfg.chunk_when_capped} at pool {cfg.capped_pool}",
                    flush=True,
                )
                demo.max_num_objects = int(cfg.capped_pool)
                try:
                    sh = track_window(
                        demo,
                        frames,
                        w,
                        prompt,
                        i,
                        chunk_frames=cfg.chunk_when_capped,
                        **kw,
                    )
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
    return labels, rows, report
