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
    max_side: int | None = None,
) -> SeqPlan:
    """Window plan for a sequence."""
    side = side_for_target(d_native, target, model_input)
    longest = max(native_h, native_w)
    if max_side is not None and max_side > 0:
        cap = int(max_side)
        side = min(side, cap)
        if side < longest <= min(side * SNAP, cap):
            side = longest
    else:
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


def resolve_work_scale(
    native_h: int,
    native_w: int,
    d_native: float,
    *,
    target: float = TARGET_DIAM,
    model_input: int = MODEL_INPUT,
    overlap: float = 0.25,
    max_window_side: int = MODEL_INPUT,
) -> tuple[SeqPlan, tuple[int, int], float, float]:
    """Resolve the working frame scale so no tracking window exceeds `max_window_side`.

    Returns `(work_plan, (work_h, work_w), d_work, zoom)`. When `max_window_side <= 0` or the
    native window plan already fits within `max_window_side`, `zoom` is `1.0` and the native
    plan and dimensions are returned unchanged. Otherwise the frame is downscaled by
    `zoom = max_window_side / native_plan.side` so cells sit near `target` inside windows of
    at most `max_window_side` pixels.
    """
    native_plan = plan_windows(
        native_h,
        native_w,
        d_native,
        target=target,
        model_input=model_input,
        overlap=overlap,
    )
    if max_window_side <= 0 or native_plan.side <= max_window_side:
        return native_plan, (int(native_h), int(native_w)), float(d_native), 1.0
    zoom = max_window_side / native_plan.side
    work_h = max(1, int(round(native_h * zoom)))
    work_w = max(1, int(round(native_w * zoom)))
    d_work = float(d_native) * zoom
    work_plan = plan_windows(
        work_h,
        work_w,
        d_work,
        target=target,
        model_input=model_input,
        overlap=overlap,
        max_side=max_window_side,
    )
    return work_plan, (work_h, work_w), d_work, float(zoom)


def resize_frame(frame: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    """Resize a 2D `(H, W)` or 3D `(H, W, C)` array to `(h, w) = size_hw`.

    Uses area interpolation when shrinking and bilinear interpolation when growing. Returns
    `frame` unchanged when `frame.shape[:2] == (h, w)`.
    """
    if frame.ndim not in (2, 3):
        raise ValueError(f"expected a 2D or 3D frame, got shape {frame.shape}")
    h, w = int(size_hw[0]), int(size_hw[1])
    if h < 1 or w < 1:
        raise ValueError(f"size_hw must be positive, got {size_hw!r}")
    if frame.shape[:2] == (h, w):
        return frame
    shrinking = h * w < frame.shape[0] * frame.shape[1]
    try:
        import cv2

        interp = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
        out = cv2.resize(frame, (w, h), interpolation=interp)
        if frame.ndim == 3 and out.ndim == 2:
            out = out[..., None]
        return out
    except ImportError:
        pass
    try:
        from PIL import Image

        resample = Image.Resampling.BOX if shrinking else Image.Resampling.BILINEAR
        if frame.dtype == np.uint8 and (frame.ndim == 2 or frame.shape[2] in (3, 4)):
            return np.asarray(Image.fromarray(frame).resize((w, h), resample))
        if frame.ndim == 2:
            res = np.asarray(
                Image.fromarray(frame.astype(np.float32), mode="F").resize(
                    (w, h), resample
                )
            )
        else:
            res = np.stack(
                [
                    np.asarray(
                        Image.fromarray(
                            frame[..., c].astype(np.float32), mode="F"
                        ).resize((w, h), resample)
                    )
                    for c in range(frame.shape[2])
                ],
                axis=-1,
            )
    except ImportError:
        from scipy import ndimage

        zoom = (h / frame.shape[0], w / frame.shape[1]) + (
            (1.0,) if frame.ndim == 3 else ()
        )
        res = ndimage.zoom(frame.astype(np.float32), zoom, order=1)
    if np.issubdtype(frame.dtype, np.integer):
        info = np.iinfo(frame.dtype)
        return np.clip(np.rint(res), info.min, info.max).astype(frame.dtype)
    return res.astype(frame.dtype)


def upsample_labels(labels: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resample a 2D `(H_w, W_w)` or 3D `(T, H_w, W_w)` integer label array.

    Preserves `labels.dtype` and returns `labels` unchanged when its spatial shape already
    equals `(H, W) = size_hw`. Uses exact integer index mapping `ys = (np.arange(H) * h0) // H`
    and `xs = (np.arange(W) * w0) // W` (matching `detections.paint`), slicing frame-by-frame
    into a single preallocated `(T, H, W)` output for 3D arrays so peak temporary host memory
    is one 2D frame and every source pixel is hit at least once whenever `H >= h0` and
    `W >= w0`.
    """
    if labels.ndim not in (2, 3):
        raise ValueError(f"expected a 2D or 3D label array, got shape {labels.shape}")
    H, W = int(size_hw[0]), int(size_hw[1])
    if H < 1 or W < 1:
        raise ValueError(f"size_hw must be positive, got {size_hw!r}")
    h0, w0 = labels.shape[-2], labels.shape[-1]
    if (h0, w0) == (H, W):
        return labels
    if labels.ndim == 3 and labels.shape[0] == 0:
        return np.empty((0, H, W), dtype=labels.dtype)
    if h0 < 1 or w0 < 1:
        raise ValueError(f"label spatial shape must be non-empty, got {labels.shape}")
    ys = (np.arange(H, dtype=np.intp) * h0) // H
    xs = (np.arange(W, dtype=np.intp) * w0) // W
    if labels.ndim == 2:
        return labels[ys][:, xs]
    T = labels.shape[0]
    out = np.empty((T, H, W), dtype=labels.dtype)
    for t in range(T):
        out[t] = labels[t][ys][:, xs]
    return out


__all__ = [
    "MIN_OVERLAP",
    "MIN_SIDE",
    "SNAP",
    "SeqPlan",
    "Window",
    "coverage_gaps",
    "interiority",
    "overlap_rect",
    "plan_windows",
    "read",
    "resize_frame",
    "resolve_work_scale",
    "side_for_target",
    "upsample_labels",
]
