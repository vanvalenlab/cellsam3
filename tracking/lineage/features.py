"""Per-object geometric and intensity features from a label frame."""

from __future__ import annotations

import numpy as np

#: fixed feature order
FEATURE_NAMES = (
    "area",  # normalised by S^2, S = longer frame side
    "cy",
    "cx",  # centroid, normalised by S
    "eq_diam",  # 2*sqrt(area/pi), normalised by S
    "i_yy",
    "i_xx",
    "i_yx",  # 2x2 second moments, normalised by S^2
    "int_min",
    "int_max",
    "int_mean",
    "int_std",  # intensity over the object's pixels
    "border_dist",  # distance from the centroid to the nearest frame edge, normalised by S
)
N_FEATURES = len(FEATURE_NAMES)


def node_features(
    labels: np.ndarray, image: np.ndarray | None = None, n_rows: int | None = None
) -> np.ndarray:
    """`labels (H, W)` (0 = background, value = row + 1) -> `[R, N_FEATURES]` float32.

    Rows absent from the frame are all zero, so the array stays positionally aligned with the
    label values. All statistics are computed in one grouped pass over the non-zero pixels.
    """
    if labels.ndim != 2:
        raise ValueError(f"expected a 2D label frame, got shape {labels.shape}")
    H, W = labels.shape
    S = float(max(H, W))
    R = int(n_rows if n_rows is not None else (labels.max() if labels.size else 0))
    out = np.zeros((R, N_FEATURES), np.float32)
    if R == 0:
        return out

    flat = np.ascontiguousarray(labels).ravel()
    idx = np.flatnonzero(flat)
    if idx.size == 0:
        return out
    vals = flat[idx]
    order = np.argsort(vals, kind="stable")
    idx, vals = idx[order], vals[order]
    starts = np.concatenate(([0], np.flatnonzero(np.diff(vals)) + 1))
    ends = np.concatenate((starts[1:], [vals.size]))
    ys, xs = np.divmod(idx, W)

    gray = None
    if image is not None:
        g = np.asarray(image)
        gray = (g.mean(-1) if g.ndim == 3 else g).astype(np.float32).ravel() / 255.0

    for s, e in zip(starts, ends):
        r = int(vals[s]) - 1  # label value is row + 1
        if not (0 <= r < R):
            continue
        y, x = ys[s:e].astype(np.float64), xs[s:e].astype(np.float64)
        a = float(e - s)
        cy, cx = y.mean(), x.mean()
        dy, dx = y - cy, x - cx
        f = [
            a / (S * S),
            cy / S,
            cx / S,
            2.0 * np.sqrt(a / np.pi) / S,
            float((dy * dy).mean()) / (S * S),
            float((dx * dx).mean()) / (S * S),
            float((dy * dx).mean()) / (S * S),
        ]
        if gray is not None:
            v = gray[idx[s:e]]
            f += [float(v.min()), float(v.max()), float(v.mean()), float(v.std())]
        else:
            f += [0.0, 0.0, 0.0, 0.0]
        f.append(float(min(cy, cx, H - 1 - cy, W - 1 - cx)) / S)
        out[r] = f
    return out
