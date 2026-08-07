"""Where to read each square window from. Numpy only -- no torch, no GPU, no weights.

SAM 3's video path resizes every frame to 1008x1008 and exposes no diameter argument, so the
apparent size of a cell in the model input is fixed by the FRAME's dimensions. That is not a
tunable: for a whole-frame read the scale cancels algebraically,

    s = min(out / (H*z), out / (W*z)) * z  =  min(out / H, out / W)

and no zoom factor can move it. On a 576x720 frame of 14 px cells they arrive at 19 px against
the ~80 px band the model was fine-tuned on, and the detector finds nothing at all.

**Apparent cell size can only be changed by reading a smaller WINDOW into the same input.**
That is what this module plans:

    side = 1008 * d_native / target        # one number

    side >= max(H, W)  ->  ONE window, centred on the frame, zero-padded outside
    side <  max(H, W)  ->  tile with overlapping windows of that side

Both cases are the same operation. The first is what you would otherwise write as "scale the
whole frame down and pad it to a square" -- expressed as an oversized window it needs no
separate code path, and the class of bug where a window larger than the frame reads out of
bounds disappears with it.

**Nothing here resamples a label map.** Reading is a crop plus zero padding; the predictor
returns masks at the size of the images it was handed, i.e. window pixels 1:1; pasting back is
a write. Verified as an exact identity (IoU 1.0000, zero uncovered pixels, all instances
retained) on ground-truth label maps from 20 Cell Tracking Challenge sequences.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

#: Apparent cell diameter, in model-input pixels, that CellSAM3 was fine-tuned at.
TARGET_DIAMETER = 80.0
#: SAM 3's fixed input resolution.
MODEL_INPUT = 1008
#: Below this a window holds less than one trained-size cell.
MIN_SIDE = 64
#: One cell diameter as a fraction of the window: 80/1008. See `plan_windows`.
MIN_OVERLAP = TARGET_DIAMETER / MODEL_INPUT
#: When the frame is at most this many times the ideal window, widen the window to cover the
#: whole axis rather than adding a near-duplicate tile. Capped so the worst-case apparent
#: diameter is 80/1.15 = 70 px, comfortably inside the trained band.
SNAP = 1.15


@dataclass(frozen=True)
class Window:
    """A square read window in native frame pixels.

    ``y``/``x`` may be negative and ``y + side`` may exceed the frame: the read is zero-padded.
    That is what lets the single-window case be a special case of the tiled one instead of a
    second code path.
    """
    y: int
    x: int
    side: int

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class WindowPlan:
    """The frozen per-sequence geometry.

    Frozen is the point. Re-estimating scale per frame moves every mask between frames for
    reasons that have nothing to do with the cells, and the tracker is then asked to associate
    objects that changed size arbitrarily. Estimate once, use everywhere.
    """
    frame_h: int
    frame_w: int
    diameter: float
    target: float
    model_input: int
    side: int
    overlap: float
    windows: tuple

    @property
    def n_windows(self) -> int:
        return len(self.windows)

    @property
    def apparent_diameter(self) -> float:
        """What a cell of ``diameter`` native px looks like to the model under this plan."""
        return self.diameter * self.model_input / self.side

    @property
    def tiled(self) -> bool:
        return len(self.windows) > 1

    def to_dict(self):
        d = asdict(self)
        d["windows"] = [w.to_dict() if isinstance(w, Window) else dict(w) for w in self.windows]
        d.update(n_windows=self.n_windows, apparent_diameter=self.apparent_diameter,
                 tiled=self.tiled)
        return d


def side_for_target(diameter: float, target: float = TARGET_DIAMETER,
                    model_input: int = MODEL_INPUT) -> int:
    """Window side that puts a ``diameter`` px cell at ``target`` px in the model input."""
    return max(MIN_SIDE, int(round(model_input * max(diameter, 1e-6) / target)))


def _starts(extent: int, side: int, step: int) -> list:
    """Window origins along one axis, always inside ``[0, extent - side]`` when non-empty.

    When ``side > extent`` the axis takes a single centred window whose origin is negative --
    the frame sits inside the window with zero padding around it.
    """
    if side >= extent:
        return [(extent - side) // 2]
    last = extent - side
    ss = list(range(0, last, max(1, step)))
    if not ss or ss[-1] != last:
        ss.append(last)               # clamp the final window INSIDE the frame
    return ss


def plan_windows(frame_h: int, frame_w: int, diameter: float,
                 target: float = TARGET_DIAMETER, model_input: int = MODEL_INPUT,
                 overlap: float = 0.25) -> WindowPlan:
    """Plan the windows for one sequence. See the module docstring for the rule.

    ⚠️ **OVERLAP IS NOT A FREE PARAMETER WHEN TILING.** Each window is tracked as its own
    video with its own memory bank, so a cell crossing a seam gets two identities and they can
    only be reconciled if the cell is FULLY VISIBLE in both windows on the frames where they
    are compared. That requires ``overlap * side > diameter``, and since
    ``side = 1008 * diameter / target`` it reduces to ``overlap > target / 1008`` — about
    0.079 at the default target. This is asserted rather than left to the caller.
    """
    side = side_for_target(diameter, target, model_input)
    longest = max(frame_h, frame_w)
    if side < longest <= side * SNAP:
        # Tiling here would add a window that sees almost the same pixels: at side 1141 on a
        # 1200 px axis the second window covers 59 new columns for a full extra pass. Widening
        # to cover the axis in one window costs a proportionally smaller apparent diameter.
        side = longest
    if side < longest:
        assert overlap > MIN_OVERLAP, (
            f"overlap={overlap} is at most one cell diameter ({MIN_OVERLAP:.4f} of the "
            f"window); a cell on a seam would never be fully visible in both windows and "
            f"cross-window identity could not be recovered")
    step = max(1, int(round(side * (1.0 - overlap))))
    windows = tuple(Window(y=y, x=x, side=side)
                    for y in _starts(frame_h, side, step)
                    for x in _starts(frame_w, side, step))
    plan = WindowPlan(frame_h=int(frame_h), frame_w=int(frame_w), diameter=float(diameter),
                      target=float(target), model_input=int(model_input), side=int(side),
                      overlap=float(overlap), windows=windows)
    assert uncovered_pixels(plan) == 0, "window plan leaves frame pixels unread"
    return plan


def uncovered_pixels(plan: WindowPlan) -> int:
    """Frame pixels covered by NO window. Must be 0 -- an unread pixel is a cell that could
    never be detected, and it would read as a model failure rather than a planning one."""
    seen = np.zeros((plan.frame_h, plan.frame_w), bool)
    for w in plan.windows:
        y0, x0 = max(0, w.y), max(0, w.x)
        y1, x1 = min(plan.frame_h, w.y + w.side), min(plan.frame_w, w.x + w.side)
        if y1 > y0 and x1 > x0:
            seen[y0:y1, x0:x1] = True
    return int((~seen).sum())


def read(img: np.ndarray, w: Window, fill=0) -> np.ndarray:
    """Frame -> that window's own ``side x side`` array, zero-padded outside the frame.

    Zero is right for both uses: in an image it reads as empty background, and in a label map
    0 IS the background id.
    """
    out = np.full((w.side, w.side) + img.shape[2:], fill, dtype=img.dtype)
    y0, x0 = max(0, w.y), max(0, w.x)
    y1, x1 = min(img.shape[0], w.y + w.side), min(img.shape[1], w.x + w.side)
    if y1 > y0 and x1 > x0:
        out[y0 - w.y:y1 - w.y, x0 - w.x:x1 - w.x] = img[y0:y1, x0:x1]
    return out


def paste(canvas: np.ndarray, tile: np.ndarray, w: Window, mask=None) -> None:
    """Window-space array -> frame canvas, in place. The exact inverse of ``read``.

    ``mask`` (window-space bool) restricts what is written, which is how the stitcher lets the
    window that sees a cell most interior win the pixels it shares with a neighbour.
    """
    y0, x0 = max(0, w.y), max(0, w.x)
    y1, x1 = min(canvas.shape[0], w.y + w.side), min(canvas.shape[1], w.x + w.side)
    if y1 <= y0 or x1 <= x0:
        return
    sub = tile[y0 - w.y:y1 - w.y, x0 - w.x:x1 - w.x]
    if mask is None:
        canvas[y0:y1, x0:x1] = sub
    else:
        m = mask[y0 - w.y:y1 - w.y, x0 - w.x:x1 - w.x]
        canvas[y0:y1, x0:x1][m] = sub[m]


def overlap_rect(a: Window, b: Window):
    """Frame rect ``(y0, x0, y1, x1)`` shared by two windows, or None.

    Tracklets are compared ONLY here. Outside it the two windows are looking at different
    parts of the frame and any apparent agreement is an artefact of the crop.
    """
    y0, x0 = max(a.y, b.y), max(a.x, b.x)
    y1 = min(a.y + a.side, b.y + b.side)
    x1 = min(a.x + a.side, b.x + b.side)
    return (y0, x0, y1, x1) if (y1 > y0 and x1 > x0) else None


def interiority(bbox, w: Window, frame_h: int, frame_w: int) -> float:
    """How far a window-space bbox sits from this window's SEAMS, in [0, 1].

    The tie-break when two windows both saw a cell: the one that saw it more interior is the
    one whose mask is whole, because a cell against a seam is truncated by the crop and is
    additionally liable to boundary suppression.

    ⚠️ **A WINDOW EDGE LYING ON THE FRAME BORDER IS NOT A SEAM.** Scoring distance to all four
    edges alike gives every border-touching cell exactly 0.0 in every window that sees it, so
    the tie falls to whichever window is checked first -- routinely one holding a truncated
    sliver. Measured on a perfect-tracker test that cost 33 ground-truth cells. Nothing
    truncates a cell at the image border; the image simply ends there, so those edges score as
    fully interior and the comparison is decided by the seams that can actually cut a cell.
    """
    y0, x0, y1, x1 = bbox
    big = float(w.side)
    d_top = y0 if w.y > 0 else big
    d_left = x0 if w.x > 0 else big
    d_bottom = (w.side - y1) if (w.y + w.side) < frame_h else big
    d_right = (w.side - x1) if (w.x + w.side) < frame_w else big
    return float(min(d_top, d_left, d_bottom, d_right)) / w.side
