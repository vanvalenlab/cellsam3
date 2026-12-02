"""Read a CTC image sequence and convert it to the model's 3-channel uint8 layout."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image

CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (64, 64)  # a grid count, not a tile size
NORM_SAMPLE = 12  # frames sampled to derive the sequence-wide intensity range
CHANNEL = 2  # single-channel images go into plane 2 of the 3-plane input


def to_gray01(a) -> np.ndarray:
    """(H, W) float32 in [0, 1] from one 2D frame of any dtype.

    Integer frames are divided by the maximum of their dtype. Float frames whose maximum is at
    most 1.5 are left alone; otherwise they are divided by 255, or by 65535 when the maximum
    is above 255. Raises `ValueError` when the frame is not 2D.
    """
    a = np.asarray(a)
    if a.ndim != 2:
        raise ValueError(f"expected a 2D (H, W) frame, got shape {a.shape}")
    if np.issubdtype(a.dtype, np.integer):
        return a.astype(np.float32) / float(np.iinfo(a.dtype).max)
    a = a.astype(np.float32)
    if a.max() > 1.5:  # float images already in [0, 1] are left alone
        a = a / 65535.0 if a.max() > 255 else a / 255.0
    return a


def read_gray01(path) -> np.ndarray:
    """`to_gray01` of one frame file; a multi-channel file gives its first channel.

    Read through PIL so that LZW-compressed TIFFs open without extra codecs.
    """
    a = np.asarray(Image.open(str(path)))
    if a.ndim == 3:
        a = a[..., 0]
    return to_gray01(a)


def read_raw(path) -> np.ndarray:
    """One frame file as stored (all channels)."""
    import tifffile

    try:
        return tifffile.imread(str(path))
    except Exception:  # e.g. LZW-compressed input without the imagecodecs package
        return np.asarray(Image.open(str(path)))


def _collapse_3d_gray(g: np.ndarray) -> np.ndarray:
    """Average a 3-D multi-channel image over its channel axis (channel-last or planar)."""
    if g.ndim != 3:
        return g
    if g.shape[0] in (1, 2, 3, 4) and g.shape[0] < min(g.shape[1], g.shape[2]) and g.shape[-1] > 4:
        return g.mean(0)
    return g.mean(-1)


def read_gray_raw(path) -> np.ndarray:
    """One frame file as the raw intensity that the object and lineage steps read: float32,
    no normalisation; a 3-D image is averaged over its channel axis.

    The reference's `read_gray`: `tifffile.imread`, and Pillow's decoder only when tifffile
    needs `imagecodecs` for the file (e.g. LZW without it). Raises `ValueError` for an image
    that is not 2-D after that.
    """
    import tifffile

    try:
        g = np.asarray(tifffile.imread(str(path)))
    except ValueError as e:
        if "imagecodecs" not in str(e):
            raise
        with Image.open(str(path)) as im:
            if getattr(im, "n_frames", 1) != 1:
                raise ValueError(f"{path}: {im.n_frames} pages") from None
            g = np.asarray(im)
    g = _collapse_3d_gray(g)
    if g.ndim != 2:
        raise ValueError(f"{path}: image of shape {g.shape}")
    return g.astype(np.float32)


def gray_raw(frame) -> np.ndarray:
    """`read_gray_raw` for an in-memory frame: a 3-D frame averaged over its channel axis, float32."""
    g = _collapse_3d_gray(np.asarray(frame))
    if g.ndim != 2:
        raise ValueError(f"frame of shape {g.shape}")
    return g.astype(np.float32, copy=False)


def frame_number(path) -> int:
    """Integer in the file name (t012.tif -> 12), so 't10' sorts after 't9'."""
    matches = re.findall(r"\d+", Path(path).name)
    if not matches:
        raise ValueError(f"{path}: filename contains no frame number")
    return int(matches[-1])


def frame_digits(path) -> int:
    """Zero-padding width of the frame number in `path` (minimum 3)."""
    matches = re.findall(r"\d+", Path(path).stem)
    return max(3, len(matches[-1]) if matches else 0)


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


def list_frames(seq_dir) -> list[Path]:
    """The frame files of a CTC sequence folder: `t*.tif`, else any `*.tif`, sorted by name."""
    seq_dir = Path(seq_dir)
    return sorted(seq_dir.glob("t*.tif")) or sorted(seq_dir.glob("*.tif"))
