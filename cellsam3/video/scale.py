"""Estimate a sequence's cell diameter FROM THE DETECTOR, so a user need not know it.

The window plan (`window.plan_windows`) needs the median cell diameter in native pixels: it sets
the window side that puts cells at the size the detector was trained at. This module recovers
that number from a handful of coarse detector passes on a few frames, with the same detector
weights that will track. It has to work on exactly the sequences where the detector's first
look at the whole frame returns NOTHING, which is the reason a scale is needed at all: cells
far below the trained size are not detected.

THE ESTIMATOR IS A FIXED POINT, AND ITS UPDATE IS ONE LINE
    Read a square window of side `s`; the prober hands back each instance's area in NATIVE
    pixels^2 (one window pixel is one native pixel), so the measured median diameter IS
    `d_native`: no inverse transform. The window that would have put those cells at `target` is
    `s' = MODEL_INPUT * d_native / target`, and since `apparent = d_native * MODEL_INPUT / s`,

        s' = s * (apparent / target)

    i.e. shrink the window by exactly the factor the cells were too small by. A fixed point of
    that map is a window where the cells look like the training band. It converges in 2-3 steps
    because the map is a contraction wherever the detector's diameter estimate is not itself
    badly scale-biased, and where it is, that bias points the same way as the error, so the
    step is conservative rather than divergent.

THE FAILURE THAT MATTERS IS "NO DETECTIONS", AND IT IS AMBIGUOUS
    Zero detections in a window means either the cells here are too small to see, or there are
    no cells here (a sparse field: ~8 cells in a 832x992 frame). Shrinking the window is the
    right answer to the first and exactly the wrong answer to the second: it makes an empty
    window emptier. Two things separate them:
      * probe several LOCATIONS per step and pool. A sparse frame's cells are somewhere; an
        under-scaled frame's cells are nowhere.
      * probe several FRAMES. Cells move; empty regions do not stay empty.
    Only if every location on every probed frame comes up short do we treat it as "too small".

WE START WIDE AND WALK OUT IN BOTH DIRECTIONS
    The first probe is the whole frame (`s = max(H, W)`), the one regime where we know what
    happens: large-cell sequences are already near the band there and converge in one step,
    small-cell sequences return nothing and the ladder walks to find them. Starting narrow
    would invert the risk: a narrow first window on a sparse sequence is empty for the
    uninformative reason.

NO SILENT FALLBACK, NO PRIOR
    If the ladder never finds enough cells, `estimate` returns `d_native=None` and says why.
    A guessed scale is worse than a declared failure: it produces masks, and masks look like a
    result. `estimate_diameter` adds one DECLARED retry on more frames (sparse fields need more
    cells pooled to reach `MIN_INSTANCES`) and records it in `trail` and `reason`. There is no
    default diameter and no dataset prior; the caller raises and asks for `cell_diameter`.

NO DENSITY POLISH
    An earlier version added a third phase that re-picked the window with the highest
    detection density. Validated on 84 sequences from six sources (diameters 10 to 135 px), it
    moved most estimates and raised the count more than 1.5x off from 3 to 7: density rewards
    a window that FRAGMENTS cells. The refine phase's best iterate is the answer.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from cellsam3.video.config import MODEL_INPUT, TARGET_DIAM
from cellsam3.video.window import MIN_SIDE, Window, read

#: A probe accepts a window only if it finds at least this many instances. Below it the median
#: diameter is noise: one lucky detection would set the scale for the whole sequence.
MIN_INSTANCES = 6
#: Instances smaller than this area (native px^2, i.e. window px^2) are debris, not cells;
#: including them drags the median down and the ladder overshoots into ever-smaller windows.
MIN_AREA = 12
LADDER_STEP = 1.6  # geometric spacing of the search ladder
LADDER_RUNGS = 5  # rungs tried in EACH direction before giving up
#: Largest window relative to the frame; beyond this the frame is a speck in a field of
#: padding and there is nothing left to detect.
MAX_GROWTH = 6.0
MAX_ITERS = 8
TOL = 0.10  # stop when the window moves by less than 10%
#: Frames pooled by the one retry after a failed first attempt (or every frame, if fewer).
RETRY_FRAMES = 8

#: The end of every "no diameter" error: the one thing the user can do about it.
MISSING_DIAMETER_HINT = "pass cell_diameter=<median cell diameter in pixels>"


def mask_areas(masks) -> np.ndarray:
    """Pixel count of each mask of an `(N, ...)` stack, as the `(N,)` float64 a prober returns.

    Counts the non-zero pixels without a bool copy of the stack, and accepts SAM 3's
    `(N, 1, h, w)` layout as well as `(N, h, w)`. An empty stack gives an empty array.
    """
    if masks is None or len(masks) == 0:
        return np.zeros(0)
    m = np.asarray(masks)
    return np.count_nonzero(m.reshape(len(m), -1), axis=1).astype(np.float64)


def equivalent_diameters(areas: np.ndarray, rel_floor: float = 0.0) -> np.ndarray:
    """Equivalent-circle diameters of the `(N,)` instance areas, in the areas' own pixels.

    It takes AREAS, NOT MASKS, so a probe never holds N full-size masks: the first probe is
    the whole frame, and N bool masks of a 4000 px image are ~16 MB each (~6.4 GB for 400
    instances). A prober reduces its masks to areas before it returns (`mask_areas`).

    SPECKS CONTAMINATE THE MEDIAN, AND THE MEDIAN IS `d_native`. On the CTC validation
    sequences about a quarter of this detector's instances covered no real cell, with a median
    area of ~12 px against hundreds for real cells. A quarter of tiny outliers drags the median
    from the 50th percentile of real cells to about the 30th, roughly 0.8-0.9x the true value.

    The absolute `MIN_AREA` floor cannot fix that alone: it is a fixed pixel count, while true
    cell area spans ~150 px to ~12000 px, so any constant is either useless at one end or
    destructive at the other. `rel_floor` instead drops instances below a FRACTION of the
    provisional median area, computed from the instances themselves in one pass: scale-free by
    construction.

    Default 0.0 (off): the 84-sequence validation of this estimator ran with it off, and
    turning it on changes every estimate.
    """
    if areas is None or len(areas) == 0:
        return np.zeros(0)
    areas = np.asarray(areas, dtype=np.float64)
    if (
        areas.ndim != 1
    ):  # a mask stack here would read as N*h*w pixel values, all below MIN_AREA
        raise ValueError(
            "equivalent_diameters takes per-instance areas (N,); reduce masks with mask_areas"
        )
    areas = areas[areas >= MIN_AREA]
    if rel_floor and areas.size >= 4:
        # one pass: provisional median -> relative floor -> re-measure. Not iterated: a second
        # pass would start chasing the tail of a distribution this only de-contaminates.
        keep = areas >= rel_floor * float(np.median(areas))
        if keep.sum() >= 3:  # never let the floor empty the measurement
            areas = areas[keep]
    return 2.0 * np.sqrt(areas / math.pi)


def probe_offsets(h: int, w: int, side: int, n: int = 3) -> list:
    """Up to `n` window origins spread across the frame: centre first, then two diagonally
    offset. Distinct only when the window is smaller than the frame; otherwise one window
    already sees everything and repeating it would only cost GPU time."""
    cy, cx = (h - side) // 2, (w - side) // 2
    outs = [(cy, cx)]
    if side < h or side < w:
        qy, qx = max(0, h - side), max(0, w - side)
        for fy, fx in ((0.15, 0.15), (0.85, 0.85))[: max(0, n - 1)]:
            outs.append((round(qy * fy), round(qx * fx)))
    return outs


def _resize_crop(crop: np.ndarray, side: int) -> np.ndarray:
    """Area-downsample `crop` to `(side, side)`, returning `crop` when already that size."""
    side = int(side)
    if crop.shape[:2] == (side, side):
        return crop
    try:
        import cv2

        return cv2.resize(crop, (side, side), interpolation=cv2.INTER_AREA)
    except ImportError:
        from PIL import Image

        return np.asarray(
            Image.fromarray(crop).resize((side, side), Image.Resampling.BOX)
        )


class Prober:
    """Runs the detector on ONE square crop and returns its instance areas.

    A single-image `resource_path` list is an image, not a video, for the model, so this
    exercises the detector, never the memory bank. That is deliberate: the scale must be
    decided before any tracking state exists, and a tracker's opinion about a still frame
    would only add its own association noise to the measurement.

    `frame` is one `(H, W, 3)` uint8 frame as `frames.preprocess_grays` returns it, i.e. what
    `run_sequence` will see. The call returns the `(N,)` float64 area of each instance in
    native pixels^2 (empty when nothing is detected). Crops wider than `max_side` (when
    `max_side > 0`) are area-downsampled to `max_side x max_side` before calling the
    predictor, and the returned mask pixel counts are scaled by `(w.side / max_side) ** 2` so
    areas remain in native pixels^2 without allocating full-crop masks. Only the areas outlive
    the call: the estimator needs nothing else. Any object with this call signature and a
    `calls` counter is a prober to `estimate`.
    """

    def __init__(self, demo, prompt: str, max_side: int = MODEL_INPUT):
        self.demo = demo
        self.prompt = prompt
        self.max_side = int(max_side)
        self.calls = 0

    def __call__(self, frame: np.ndarray, w: Window) -> np.ndarray:
        from PIL import Image

        from cellsam3.video.windowtrack import _empty_cache

        crop = read(frame, w)
        area_scale = 1.0
        if self.max_side > 0 and w.side > self.max_side:
            crop = _resize_crop(crop, self.max_side)
            area_scale = (w.side / self.max_side) ** 2
        pil = Image.fromarray(crop)  # already 3-channel uint8
        state = self.demo.init_state(resource_path=[pil])
        try:
            _, out = self.demo.add_prompt(state, frame_idx=0, text_str=self.prompt)
            areas = mask_areas(out["out_binary_masks"])
            if area_scale != 1.0:
                areas = areas * area_scale
            del out  # the crop-size masks; drop them before the cache is emptied
        finally:
            del state
            _empty_cache()
        self.calls += 1
        return areas


def search_ladder(
    start: int, frame_max: int, step: float = LADDER_STEP, rungs: int = LADDER_RUNGS
) -> list:
    """Window sides to try, spiralling OUTWARD from `start`: s, s/k, s*k, s/k^2, s*k^2, ...

    THE LADDER MUST GO BOTH WAYS. Zero detections is ambiguous in both directions: small cells
    are invisible in a large window, and large cells (134 px cells on a 512 px frame want a
    1683 px window) are over-zoomed in the whole frame, where every shrink makes it worse. A
    ladder that only shrank walked six rungs in the wrong direction on such a sequence.
    Alternating outward costs a few probes and removes the failure mode.
    """
    out, seen = [], set()
    for i in range(rungs + 1):
        for s in (start,) if i == 0 else (start / step**i, start * step**i):
            s = round(s)
            if s < MIN_SIDE or s > frame_max * MAX_GROWTH or s in seen:
                continue
            seen.add(s)
            out.append(s)
    return out


def estimate(
    prober,
    frames: list[np.ndarray],
    target: float = TARGET_DIAM,
    model_input: int = MODEL_INPUT,
    min_instances: int = MIN_INSTANCES,
    max_iters: int = MAX_ITERS,
    verbose: bool = True,
    rel_floor: float = 0.0,
) -> dict:
    """Recover `d_native` for a sequence from a few of its frames (`(H, W, 3)` uint8).

    Two phases. SEARCH walks the outward ladder until some window sees enough cells to
    measure; that window need not be right, only informative. REFINE then iterates
    `s' = s * (apparent / target)` from there, which converges in 2-3 steps.

    `prober(frame, Window)` returns the `(N,)` instance areas in native pixels^2 (see
    `Prober`). On success the dict has `ok=True`, `d_native`, `side` (the next window side),
    `apparent`, `n_instances`, `max_per_window`, `converged`, `converged_at_iter`, `residual`,
    `trail`, `probe_calls` and `reason=None`; on failure only `ok=False`, `d_native=None`,
    `trail`, `probe_calls` and `reason`. It carries the full trajectory because the trajectory
    is the evidence: a scale that converged in one step from the whole frame and one found four
    rungs out deserve different trust, and the report should say which.
    """
    h, w = frames[0].shape[:2]
    frame_max = max(h, w)
    trail = []

    def probe(side):
        diams, n_seen = [], 0
        for y, x in probe_offsets(h, w, side):
            for fr in frames:
                d = equivalent_diameters(
                    prober(fr, Window(y=y, x=x, side=side)), rel_floor=rel_floor
                )
                n_seen += len(d)
                diams.append(d)
        max_win = max((len(d) for d in diams), default=0)
        return (np.concatenate(diams) if diams else np.zeros(0)), n_seen, max_win

    # Exclude larger crops after a CUDA OOM. Leave the handler before retrying so
    # its traceback cannot keep the failed detector state alive.
    from cellsam3.video.sequence import _is_oom
    from cellsam3.video.windowtrack import _empty_cache

    oom_side = None

    def bounded_probe(side):
        nonlocal oom_side
        try:
            return probe(side)
        except RuntimeError as exc:
            if not _is_oom(exc):
                raise
            if side == MIN_SIDE:
                raise
        oom_side = side
        trail.append({"phase": "oom", "side": int(side)})
        _empty_cache()
        return None

    # --- phase 1: find ANY window that sees enough cells to measure --------------------
    side = None
    most = 0  # the most measurable instances any side saw, for the failure message
    ladder = search_ladder(frame_max, frame_max)
    for cand in ladder:
        if oom_side is not None and cand >= oom_side:
            continue
        measured = bounded_probe(cand)
        if measured is None:
            if MIN_SIDE not in ladder:
                ladder.append(MIN_SIDE)
            continue
        diams, n_seen, max_win = measured
        most = max(most, len(diams))
        trail.append({"phase": "search", "side": int(cand), "n_instances": int(n_seen)})
        if verbose:
            print(
                f"    search side={cand:5d}  n={n_seen:5d}"
                f"{'' if len(diams) >= min_instances else '  -- too few'}",
                flush=True,
            )
        if len(diams) >= min_instances:
            side = cand
            break
    if side is None:
        if trail:
            sides = [t["side"] for t in trail]
            reason = (
                f"no window on the ladder saw >= {min_instances} cells (searched "
                f"{len(sides)} window sides from {min(sides)} to {max(sides)} px on "
                f"{len(frames)} frame(s); the most any side saw was {most})"
            )
        else:
            reason = (
                f"the {h}x{w} frame is too small to probe (no window side between "
                f"{MIN_SIDE} and {int(frame_max * MAX_GROWTH)} px)"
            )
        return {
            "ok": False,
            "d_native": None,
            "trail": trail,
            "probe_calls": prober.calls,
            "reason": reason,
        }

    # --- phase 2: refine to the fixed point ----------------------------------------------
    # Two guards, both no-ops when the map converges:
    #   * keep the iterate with the smallest residual |log(next_side / side)|, not the last
    #     one. When the detector's diameter FALLS as the window shrinks, the map has negative
    #     feedback and oscillates; returning the last iterate would make the answer depend on
    #     the parity of `max_iters`. On a converging run the final iterate IS the minimum.
    #   * on detecting non-contraction (the residual failed to improve), damp later updates to
    #     the geometric mean of side and next side. Gated on the failure, so a healthy sequence
    #     follows exactly its undamped trajectory.
    best = None
    best_resid = None
    prev_resid = None
    damping = False
    for it in range(max_iters):
        if oom_side is not None and side >= oom_side:
            break
        measured = bounded_probe(side)
        if measured is None:
            break
        diams, n_seen, max_win = measured
        if len(diams) < min_instances:
            trail.append(
                {
                    "phase": "refine",
                    "iter": it,
                    "side": int(side),
                    "n_instances": int(n_seen),
                    "action": "lost detections, stop",
                }
            )
            break
        d_native = float(np.median(diams))
        apparent = d_native * model_input / side
        new_side = max(MIN_SIDE, round(model_input * d_native / target))
        resid = abs(math.log(new_side / max(side, 1)))
        trail.append(
            {
                "phase": "refine",
                "iter": it,
                "side": int(side),
                "n_instances": int(n_seen),
                "d_native": round(d_native, 2),
                "apparent": round(apparent, 2),
                "next_side": int(new_side),
                "residual": round(resid, 4),
                "damped": damping,
            }
        )
        if verbose:
            print(
                f"    refine side={side:5d}  n={n_seen:5d}  d_native={d_native:6.1f}  "
                f"apparent={apparent:6.1f}  resid={resid:5.3f}"
                f"{' (damped)' if damping else ''}  -> side {new_side}",
                flush=True,
            )
        cand = {
            "d_native": d_native,
            "side": int(new_side),
            "apparent": apparent,
            "n_instances": int(n_seen),
            "max_per_window": int(max_win),
            "converged_at_iter": it,
            "residual": resid,
        }
        if best is None or resid < best_resid:
            best, best_resid = cand, resid
        if resid < math.log(1.0 + TOL):
            best = dict(cand, converged=True)
            break
        # non-contraction: the step did not bring us closer than the previous one did
        if prev_resid is not None and resid >= prev_resid:
            damping = True
        prev_resid = resid
        side = max(MIN_SIDE, round(math.sqrt(side * new_side))) if damping else new_side

    if best is None:
        return {
            "ok": False,
            "d_native": None,
            "trail": trail,
            "probe_calls": prober.calls,
            "reason": "search found a window but refinement lost its detections",
        }
    best.setdefault("converged", False)
    best.update(ok=True, trail=trail, probe_calls=prober.calls, reason=None)
    return best


def pick_frames(frames, n: int) -> list:
    """`n` frames spread evenly over the sequence, first and last included.

    Spread, not the first `n`: a movie whose cells arrive late, or whose first frames are
    blank, would otherwise be probed only where there is nothing to see.
    """
    idx = np.unique(np.linspace(0, len(frames) - 1, n).round().astype(int))
    return [frames[i] for i in idx]


@dataclass(frozen=True)
class ScaleEstimate:
    """The result of `estimate_diameter`.

    `d_native` is the median cell diameter in native pixels (None when not `ok`);
    `n_instances` the instances the accepted window saw, pooled over the probed frames and
    window offsets; `converged` whether the refine phase reached its fixed point (False = its
    best iterate); `probe_calls` the detector calls spent; `trail` the search/refine
    trajectory of every attempt; `reason` why it failed, or which fallback fired; `n_frames`
    the frames the last attempt pooled; `max_per_window` the peak instance count seen in any
    single window/frame probe of the accepted iterate.
    """

    d_native: float | None
    ok: bool
    n_instances: int
    converged: bool
    probe_calls: int
    trail: list
    reason: str | None
    n_frames: int
    max_per_window: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_diameter(
    demo,
    frames,
    text_prompt: str,
    n_frames: int = 2,
    verbose: bool = True,
    *,
    prepared: bool = False,
) -> ScaleEstimate:
    """Median cell diameter (native pixels) of a movie, measured by the tracking detector.

    `frames` are the raw `(T, H, W)` frames (an array or a sequence of 2D arrays of any dtype),
    or, with `prepared=True`, the `(H, W, 3)` uint8 frames of `frames.preprocess_grays`.
    `estimate` runs on `n_frames` frames spread over the movie. If it fails, it runs once more
    on `min(8, T)` frames: a sparse field can hold fewer than `MIN_INSTANCES` cells on two
    frames however right the scale is, and pooling more frames raises the count without
    lowering the threshold. The retry is declared in `trail` (a `"retry"` entry between the two
    attempts) and in `reason`.

    Raw frames are normalised over the picked frames only, not over the whole movie as
    `track_video` does. For a scale probe that is acceptable: the detector needs cells visible,
    not the tracker's exact intensities. Pass the prepared frames when you have them.
    """
    from cellsam3.video.frames import preprocess_grays, to_gray01

    if n_frames < 1:
        raise ValueError("n_frames must be >= 1")
    if not isinstance(frames, np.ndarray):
        frames = list(frames)
    if not len(frames):
        raise ValueError("no frames to estimate the cell diameter from")
    prober = Prober(demo, text_prompt)

    def attempt(n):
        sel = pick_frames(frames, n)
        if not prepared:
            sel = preprocess_grays([to_gray01(f) for f in sel])
        return estimate(prober, sel, verbose=verbose), len(sel)

    est, used = attempt(n_frames)
    trail, reason = list(est["trail"]), est["reason"]
    n_more = min(RETRY_FRAMES, len(frames))
    if not est["ok"] and n_more > used:
        first_used, first_reason = used, est["reason"]
        if verbose:
            print(
                f"    {first_used} frame(s) saw too few cells; retrying on {n_more} frames",
                flush=True,
            )
        trail.append({"phase": "retry", "n_frames": n_more, "reason": first_reason})
        est, used = attempt(n_more)
        trail += est["trail"]
        if est["ok"]:
            reason = f"retried on {used} frames after {first_used}: {first_reason}"
        else:
            reason = f"{est['reason']}; the first attempt on {first_used} frame(s) also failed"
    return ScaleEstimate(
        d_native=float(est["d_native"]) if est["ok"] else None,
        ok=bool(est["ok"]),
        n_instances=int(est.get("n_instances", 0)),
        converged=bool(est.get("converged", False)),
        probe_calls=int(prober.calls),
        trail=trail,
        reason=reason,
        n_frames=int(used),
        max_per_window=int(est.get("max_per_window", 0)) if est["ok"] else 0,
    )


__all__ = [
    "MISSING_DIAMETER_HINT",
    "Prober",
    "ScaleEstimate",
    "equivalent_diameters",
    "estimate",
    "estimate_diameter",
    "mask_areas",
    "pick_frames",
    "probe_offsets",
    "search_ladder",
]
