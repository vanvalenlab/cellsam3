"""Window plan: square native-pixel read windows that put cells at the trained size.

`side = MODEL_INPUT * d_native / TARGET_DIAM` is the one number that sets the apparent cell
size. A frame no larger than the window is read as a single zero-padded window centred on the
frame; a larger frame is tiled with overlapping windows. Windows are only ever cropped and
pasted, never resampled.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from cellsam3.video.config import MODEL_INPUT, TARGET_DIAM

MIN_SIDE = 64  # below this a window holds less than one cell
MIN_OVERLAP = TARGET_DIAM / MODEL_INPUT  # overlap must exceed one cell diameter
SNAP = 1.15  # a frame at most this much larger than the ideal window is covered by one window


@dataclass(frozen=True)
class Window:
    """A square native-pixel read window. `y`/`x` may be negative and the window may extend past
    the frame; reads are zero-padded."""

    y: int
    x: int
    side: int

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class SeqPlan:
    """The per-sequence geometry, frozen for the whole sequence."""

    native_h: int
    native_w: int
    d_native: float
    target: float
    model_input: int
    side: int
    overlap: float
    windows: tuple

    @property
    def n_windows(self) -> int:
        return len(self.windows)

    @property
    def scale(self) -> float:
        return self.model_input / self.side

    @property
    def apparent_diam(self) -> float:
        return self.d_native * self.scale

    def to_dict(self):
        d = asdict(self)
        d["windows"] = [
            w.to_dict() if isinstance(w, Window) else dict(w) for w in self.windows
        ]
        d.update(
            n_windows=self.n_windows, scale=self.scale, apparent_diam=self.apparent_diam
        )
        return d


def side_for_target(
    d_native: float, target: float = TARGET_DIAM, model_input: int = MODEL_INPUT
) -> int:
    """Native window side that puts a `d_native` cell at `target` pixels in model space."""
    return max(MIN_SIDE, int(round(model_input * max(d_native, 1e-6) / target)))


def _starts(extent: int, side: int, step: int) -> list[int]:
    """Window origins along one axis. A window at least as large as the axis is centred."""
    if side >= extent:
        return [(extent - side) // 2]
    last = extent - side
    ss = list(range(0, last, max(1, step)))
    if not ss or ss[-1] != last:
        ss.append(last)
    return ss


def plan_windows(
    native_h: int,
    native_w: int,
    d_native: float,
    target: float = TARGET_DIAM,
    model_input: int = MODEL_INPUT,
    overlap: float = 0.25,
) -> SeqPlan:
    """Window plan for a sequence."""
    side = side_for_target(d_native, target, model_input)
    longest = max(native_h, native_w)
    if side < longest <= side * SNAP:
        side = longest
    if side < longest:
        assert overlap > MIN_OVERLAP, (
            f"overlap={overlap} <= one cell diameter ({MIN_OVERLAP:.4f} of the window); "
            f"cells on a seam would never be fully visible in both windows"
        )
    step = max(1, int(round(side * (1.0 - overlap))))
    windows = tuple(
        Window(y=y, x=x, side=side)
        for y in _starts(native_h, side, step)
        for x in _starts(native_w, side, step)
    )
    plan = SeqPlan(
        native_h=int(native_h),
        native_w=int(native_w),
        d_native=float(d_native),
        target=float(target),
        model_input=int(model_input),
        side=int(side),
        overlap=float(overlap),
        windows=windows,
    )
    assert coverage_gaps(plan) == 0, "window plan leaves native pixels unread"
    return plan


def coverage_gaps(plan: SeqPlan) -> int:
    """Number of native pixels covered by no window. Must be 0."""
    seen = np.zeros((plan.native_h, plan.native_w), dtype=bool)
    for w in plan.windows:
        y0, x0 = max(0, w.y), max(0, w.x)
        y1 = min(plan.native_h, w.y + w.side)
        x1 = min(plan.native_w, w.x + w.side)
        if y1 > y0 and x1 > x0:
            seen[y0:y1, x0:x1] = True
    return int((~seen).sum())


def read(img: np.ndarray, w: Window, fill=0) -> np.ndarray:
    """Native image or label array -> the window's `side x side` array, zero-padded outside."""
    out = np.full((w.side, w.side) + img.shape[2:], fill, dtype=img.dtype)
    y0, x0 = max(0, w.y), max(0, w.x)
    y1, x1 = min(img.shape[0], w.y + w.side), min(img.shape[1], w.x + w.side)
    if y1 > y0 and x1 > x0:
        out[y0 - w.y : y1 - w.y, x0 - w.x : x1 - w.x] = img[y0:y1, x0:x1]
    return out


def overlap_rect(a: Window, b: Window) -> tuple | None:
    """Native rectangle (y0, x0, y1, x1) shared by two windows, or None."""
    y0, x0 = max(a.y, b.y), max(a.x, b.x)
    y1 = min(a.y + a.side, b.y + b.side)
    x1 = min(a.x + a.side, b.x + b.side)
    return (y0, x0, y1, x1) if (y1 > y0 and x1 > x0) else None


def interiority(bbox: tuple, w: Window, native_h: int, native_w: int) -> float:
    """Distance of a window-space bbox (y0, x0, y1, x1) from the window's seams, in [0, 1].

    Used to pick the better of two windows that both saw a cell: the cell in the window where
    it sits farther from a seam is whole. A window edge on the frame border is not a seam.
    """
    y0, x0, y1, x1 = bbox
    big = float(w.side)
    d_top = y0 if w.y > 0 else big
    d_left = x0 if w.x > 0 else big
    d_bottom = (w.side - y1) if (w.y + w.side) < native_h else big
    d_right = (w.side - x1) if (w.x + w.side) < native_w else big
    return float(min(d_top, d_left, d_bottom, d_right)) / w.side
