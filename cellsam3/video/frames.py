"""Read a CTC image sequence and convert it to the model's 3-channel uint8 layout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (64, 64)  # a grid count, not a tile size
NORM_SAMPLE = 12  # frames sampled to derive the sequence-wide intensity range
CHANNEL = 2  # single-channel images go into plane 2 of the 3-plane input


def read_gray01(path) -> np.ndarray:
    """(H, W) float32 in [0, 1] from one frame, scaled by the range of its dtype.

    Read through PIL so that LZW-compressed TIFFs open without extra codecs.
    """
    a = np.asarray(Image.open(str(path)))
    if a.ndim == 3:
        a = a[..., 0]
    if np.issubdtype(a.dtype, np.integer):
        return a.astype(np.float32) / float(np.iinfo(a.dtype).max)
    a = a.astype(np.float32)
    if a.max() > 1.5:  # float images already in [0, 1] are left alone
        a = a / 65535.0 if a.max() > 255 else a / 255.0
    return a


def _clahe_hwc(img_f32: np.ndarray) -> np.ndarray:
    """CLAHE on each non-empty channel of an (H, W, 3) float32 [0, 1] image."""
    import cv2

    out = img_f32.copy()
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    for c in range(out.shape[-1]):
        ch = out[..., c]
        if np.any(ch > 0):
            out[..., c] = (
                clahe.apply((ch * 255).astype(np.uint8)).astype(np.float32) / 255.0
            )
    return out


def preprocess_grays(grays, channel: int = CHANNEL) -> list:
    """[0, 1] gray frames -> list of (H, W, 3) uint8 frames.

    One (min, max) is taken over `NORM_SAMPLE` evenly spaced frames and applied to every
    frame, so the sequence does not flicker. The frame goes into plane `channel`, then CLAHE.
    """
    idx = np.unique(
        np.linspace(0, len(grays) - 1, min(NORM_SAMPLE, len(grays))).round().astype(int)
    )
    pool = np.concatenate([grays[i].ravel() for i in idx])
    lo, hi = float(pool.min()), float(pool.max())
    out = []
    for g in grays:
        v = (g - lo) / (hi - lo) if hi > lo else g
        img = np.zeros(g.shape + (3,), np.float32)
        img[..., channel] = np.clip(v, 0.0, 1.0)
        img = _clahe_hwc(img)
        out.append((img * 255).astype(np.uint8))
    return out


def load_frames(seq_dir, limit: int | None = None):
    """CTC tif sequence -> (list of (H, W, 3) uint8 frames, list of file stems).

    Frames keep their native resolution. Returns two empty lists when the folder has no tifs.
    """
    seq_dir = Path(seq_dir)
    files = sorted(seq_dir.glob("t*.tif")) or sorted(seq_dir.glob("*.tif"))
    if limit:
        files = files[:limit]
    if not files:
        return [], []
    frames = preprocess_grays([read_gray01(f) for f in files])
    return frames, [f.stem for f in files]
