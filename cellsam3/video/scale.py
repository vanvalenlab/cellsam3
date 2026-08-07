"""Estimating a sequence's cell diameter from the model itself, with no ground truth.

``video.windows`` needs one number -- the native cell diameter -- and it must come from the
data. Pass it explicitly if you know it; otherwise this recovers it from a handful of coarse
detector passes.

**The estimator is a fixed point with a one-line update.** Read a square window of side ``s``;
the predictor hands masks back at ``s x s``, i.e. in native pixels, so the measured median
diameter IS the native diameter -- no unit conversion and no inverse transform to get wrong.
The window that would have put those cells at ``target`` is ``s' = 1008 * d / target``, and
since ``apparent = d * 1008 / s``,

    s' = s * (apparent / target)

i.e. shrink the window by exactly the factor the cells were too small by.

⚠️ **THE SEARCH MUST GO BOTH WAYS.** Zero detections is ambiguous: the cells may be too small
to see (a 576x720 frame of 14 px cells arrives at 19 px apparent) or too LARGE (134 px cells on
a 512 px frame want a 1683 px window, so the whole-frame probe is over-zoomed). A ladder that
only shrinks walks the second case further from the answer with every rung. This spirals
outward from the whole frame.

⚠️ **AND THE FIXED POINT NEEDS A DENSITY CHECK.** It is self-consistent but not
self-correcting: it converges on whatever diameter the detector reports at the window it
happens to reach, so if the detector is only finding the largest few cells there, that
diameter is biased high and the fixed point locks it in. A final probe at 0.7x/1.0x/1.4x picks
by DETECTION DENSITY (n / side², comparable across scales, unlike raw count) -- at the right
scale the detector sees the most cells per unit area.

**No silent fallback.** If nothing on the ladder sees enough cells, this returns ``None`` and
says so. A guessed scale is worse than a declared failure: it produces masks, and masks look
like answers.
"""

from __future__ import annotations

import math

import numpy as np

from cellsam3.video.windows import MIN_SIDE, MODEL_INPUT, TARGET_DIAMETER, Window, read

#: A probe is only trusted with at least this many instances -- below it the median diameter
#: is noise and one lucky detection would set the scale for the whole sequence.
MIN_INSTANCES = 6
#: Instances smaller than this (native px) are debris, not cells, and drag the median down.
MIN_AREA = 12
LADDER_STEP = 1.6
LADDER_RUNGS = 5
#: Largest window relative to the frame. Beyond this the frame is a speck in a field of
#: padding and there is nothing left to detect.
MAX_GROWTH = 6.0
MAX_ITERS = 8
TOL = 0.10


def equivalent_diameters(masks) -> np.ndarray:
    """Equivalent-circle diameters of an (N, h, w) bool stack, in the stack's own pixels."""
    masks = np.asarray(masks)
    if masks.size == 0 or len(masks) == 0:
        return np.zeros(0)
    areas = masks.reshape(len(masks), -1).sum(1).astype("float64")
    areas = areas[areas >= MIN_AREA]
    return 2.0 * np.sqrt(areas / math.pi)


def probe_offsets(h: int, w: int, side: int, n: int = 3) -> list:
    """Window origins spread across the frame: centre first, then two diagonally offset.

    Several LOCATIONS, because zero detections in one window is ambiguous between "the cells
    here are too small to see" and "there are no cells here" -- a sparse frame's cells are
    somewhere, an under-scaled frame's cells are nowhere.
    """
    cy, cx = (h - side) // 2, (w - side) // 2
    outs = [(cy, cx)]
    if side < h or side < w:
        qy, qx = max(0, h - side), max(0, w - side)
        for fy, fx in ((0.15, 0.15), (0.85, 0.85))[: max(0, n - 1)]:
            outs.append((int(round(qy * fy)), int(round(qx * fx))))
    return outs


def search_ladder(start: int, frame_max: int, step: float = LADDER_STEP,
                  rungs: int = LADDER_RUNGS) -> list:
    """Window sides to try, spiralling outward from the whole frame."""
    out, seen = [], set()
    for i in range(rungs + 1):
        for s in ((start,) if i == 0 else (start / step ** i, start * step ** i)):
            s = int(round(s))
            if s < MIN_SIDE or s > frame_max * MAX_GROWTH or s in seen:
                continue
            seen.add(s)
            out.append(s)
    return out


def estimate_diameter(detect_window, frames, target: float = TARGET_DIAMETER,
                      model_input: int = MODEL_INPUT, min_instances: int = MIN_INSTANCES,
                      verbose: bool = False) -> dict:
    """Recover the native cell diameter for a sequence.

    ``detect_window(frame, window) -> (N, side, side) bool masks`` is supplied by the caller
    (``video.tracker`` wires it to the video model's detector on a one-frame video, which
    exercises the detector and never the memory bank -- scale has to be decided before any
    tracking state exists).

    Returns ``{"ok", "diameter", "side", "n_instances", "converged", "trail"}``. The trail is
    part of the result, not debug output: a scale that converged in one step from the whole
    frame and one found four rungs out deserve different amounts of trust.
    """
    h, w = np.asarray(frames[0]).shape[:2]
    frame_max = max(h, w)
    trail = []

    def probe(side):
        diams, n = [], 0
        for (y, x) in probe_offsets(h, w, side):
            for fr in frames:
                d = equivalent_diameters(detect_window(fr, Window(y=y, x=x, side=side)))
                n += len(d)
                diams.append(d)
        return (np.concatenate(diams) if diams else np.zeros(0)), n

    side = None
    for cand in search_ladder(frame_max, frame_max):
        diams, n = probe(cand)
        trail.append({"phase": "search", "side": int(cand), "n": int(n)})
        if verbose:
            print(f"    search side={cand:5d}  n={n:5d}")
        if len(diams) >= min_instances:
            side = cand
            break
    if side is None:
        return {"ok": False, "diameter": None, "trail": trail,
                "reason": f"no window on the ladder saw >= {min_instances} instances"}

    best = None
    for it in range(MAX_ITERS):
        diams, n = probe(side)
        if len(diams) < min_instances:
            break
        d = float(np.median(diams))
        new_side = max(MIN_SIDE, int(round(model_input * d / target)))
        trail.append({"phase": "refine", "side": int(side), "n": int(n),
                      "diameter": round(d, 2), "next_side": int(new_side)})
        if verbose:
            print(f"    refine side={side:5d}  n={n:5d}  d={d:6.1f}")
        best = {"diameter": d, "side": new_side, "n_instances": int(n), "converged": False}
        if abs(math.log(new_side / max(side, 1))) < math.log(1.0 + TOL):
            best["converged"] = True
            break
        side = new_side
    if best is None:
        return {"ok": False, "diameter": None, "trail": trail,
                "reason": "search found a window but refinement lost its detections"}

    polish = []
    for cand in sorted({max(MIN_SIDE, int(round(best["side"] * f))) for f in (0.7, 1.0, 1.4)}):
        diams, n = probe(cand)
        polish.append({"side": int(cand), "n": int(n), "density": n / float(cand) ** 2,
                       "diameter": float(np.median(diams)) if len(diams) else None})
    usable = [p for p in polish if p["diameter"] and p["n"] >= min_instances]
    if usable:
        win = max(usable, key=lambda p: p["density"])
        best = {**best, "diameter": win["diameter"], "n_instances": win["n"],
                "side": max(MIN_SIDE, int(round(model_input * win["diameter"] / target)))}
    trail.append({"phase": "polish", "candidates": polish})

    best.update(ok=True, trail=trail)
    return best
