"""Point prompts ("clicks") for `track_video`: check them, then route them to the windows.

A click is `(cell, frame, y, x, label)` in native pixels; label 1 marks the cell, label 0 marks
background. SAM 3.1 sees one window at a time, so each click goes to the windows where the cell
is whole around it. A click near a window seam is a bad prompt there: the cell is cut off, and
the cut mask would be tracked as the whole cell.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cellsam3.video.window import SeqPlan, Window


def _is_int(v: float) -> bool:
    return bool(np.isfinite(v) and v == np.floor(v))


def validate_points(points, n_frames: int, shape: tuple[int, int]) -> np.ndarray:
    """`(N, 5)` float64 array `(cell, t, y, x, label)` from `(N, 4)` or `(N, 5)` clicks.

    A 4-column input gets label 1. Raises `ValueError` for the first bad row, and for a cell
    with clicks on a frame but no positive click there: SAM 3.1 cannot start an object from
    background points, and a window whose first frame for the cell held only those would get
    no seed. A negative click refines a positive one on the same frame.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        raise ValueError("points is empty")
    if pts.ndim != 2 or pts.shape[1] not in (4, 5):
        raise ValueError(
            "points must have 4 or 5 columns (cell, frame, y, x[, label]), "
            f"got shape {pts.shape}"
        )
    if pts.shape[1] == 4:
        pts = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    h, w = shape
    for i, (c, t, y, x, lab) in enumerate(pts):
        if not (_is_int(c) and c >= 1):
            raise ValueError(f"row {i}: cell id {c:g} must be an integer >= 1")
        if not (_is_int(t) and 0 <= t < n_frames):
            raise ValueError(
                f"row {i}: frame {t:g} must be an integer in 0..{n_frames - 1}"
            )
        if not (0 <= y < h and 0 <= x < w):
            raise ValueError(
                f"row {i}: (y, x) = ({y:g}, {x:g}) is outside the {h}x{w} frame"
            )
        if lab not in (0.0, 1.0):
            raise ValueError(f"row {i}: label {lab:g} must be 0 or 1")
    positive = {(int(c), int(t)) for c, t in pts[pts[:, 4] == 1, :2]}
    for c, t in sorted({(int(c), int(t)) for c, t in pts[:, :2]}):
        if (c, t) not in positive:
            raise ValueError(
                f"cell {c}, frame {t} has no positive click (label 1); a negative click "
                "refines a positive one on the same frame"
            )
    return pts


def seam_distance(y: float, x: float, w: Window, native_h: int, native_w: int) -> float:
    """Native-pixel distance from `(y, x)` to the nearest seam edge of window `w`.

    A window edge on the frame border is not a seam (as in `window.interiority`), so it counts
    as infinitely far. A point outside the window gives `-inf`.
    """
    if not (w.y <= y < w.y + w.side and w.x <= x < w.x + w.side):
        return float("-inf")
    inf = float("inf")
    d_top = y - w.y if w.y > 0 else inf
    d_left = x - w.x if w.x > 0 else inf
    d_bottom = (w.y + w.side - y) if (w.y + w.side) < native_h else inf
    d_right = (w.x + w.side - x) if (w.x + w.side) < native_w else inf
    return float(min(d_top, d_left, d_bottom, d_right))


@dataclass(frozen=True)
class Routing:
    """Where each click goes.

    `per_window`: window index -> {cell: [(t, wy, wx, label)]} in window pixels, rows sorted by
    `t` and in input order on one frame. A window holds only the frames on which the cell was
    routed to it, so it can hold some of a cell's click frames and not others. `fallback`: one
    `{"cell", "frame", "window", "seam_distance"}` entry per (cell, frame) with no window that
    holds all its clicks at least half a cell from every seam; it went to the window where they
    are farthest from a seam.
    """

    per_window: dict[int, dict[int, list[tuple[int, float, float, int]]]]
    fallback: list[dict]


def route(points: np.ndarray, plan: SeqPlan, d_native: float) -> Routing:
    """Assign each (cell, frame) group of clicks to the windows that hold it well.

    A group is eligible in a window when every click is at least `d_native / 2` from that
    window's seams. The cell is prompted in every eligible window, so that the tracker can
    pick the whole cell where windows overlap. With none eligible, the window with the largest
    worst-case seam distance takes the group, and a `fallback` entry records it. A group that
    no window contains whole (the clicks are too far apart to be one cell) raises `ValueError`.
    """
    groups: dict[tuple[int, int], list[tuple[float, float, int]]] = {}
    for c, t, y, x, lab in points:
        groups.setdefault((int(c), int(t)), []).append((float(y), float(x), int(lab)))
    per_window: dict[int, dict[int, list[tuple[int, float, float, int]]]] = {}
    fallback: list[dict] = []
    half = d_native / 2.0
    for (cell, t), rows in sorted(groups.items()):
        worst = [
            min(
                seam_distance(y, x, w, plan.native_h, plan.native_w) for y, x, _ in rows
            )
            for w in plan.windows
        ]
        chosen = [i for i, d in enumerate(worst) if d >= half]
        if not chosen:
            if max(worst) == float("-inf"):
                yx = np.array([(y, x) for y, x, _ in rows])
                span = max(float(np.hypot(*(a - b))) for a in yx for b in yx)
                raise ValueError(
                    f"cell {cell}, frame {t}: no window holds all {len(rows)} clicks "
                    f"(they span {span:.0f} px; a window is {plan.side} px); "
                    "are they one cell?"
                )
            best = int(np.argmax(worst))
            chosen = [best]
            fallback.append(
                {
                    "cell": cell,
                    "frame": t,
                    "window": best,
                    "seam_distance": float(worst[best]),
                }
            )
        for i in chosen:
            w = plan.windows[i]
            out = per_window.setdefault(i, {}).setdefault(cell, [])
            out.extend((t, y - w.y, x - w.x, lab) for y, x, lab in rows)
    return Routing(per_window=per_window, fallback=fallback)
