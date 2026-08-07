"""Preparing a sequence of frames for the video model. Numpy only.

Same preprocessing as ``cellsam3.model`` -- three-channel corpus layout, per-channel min-max,
CLAHE -- with **one deliberate difference: the contrast stretch is computed ONCE over the
sequence and applied to every frame.**

The image path stretches each image against its own extremes, which is right for independent
images. For a time series it rescales every frame differently and injects a synthetic
intensity flicker, and appearance change between consecutive frames is precisely the signal a
memory tracker keys on -- so per-frame normalisation manufactures the signal the tracker is
then judged on. The same argument that freezes the window scale for a sequence
(``video.windows``) freezes the contrast for it.

``stretch`` exposes the percentile pair used for the stretch. ``(0, 100)`` is true min-max and
reproduces the image path exactly; it is the default because on the Cell Tracking Challenge
sets it measured best end to end, including on a sequence whose hot pixels make it render
nearly black (a percentile stretch there looked far better to the eye and scored 0.013 OP_CTB
*worse* -- contrast is not the objective).
"""

from __future__ import annotations

import numpy as np

#: Frames sampled to derive the sequence-wide contrast range. Sampling rather than reading
#: every frame keeps this O(1) in sequence length; the range is a percentile, not a max, so a
#: sample is sufficient.
STRETCH_SAMPLE = 12


def to_corpus_layout(gray: np.ndarray, channel: int) -> np.ndarray:
    """(H, W) in [0, 1] -> (H, W, 3) float32 with the frame in ``channel``.

    The corpus layout is ``[0]`` empty, ``[1]`` nuclear, ``[2]`` whole-cell, and it is not
    cosmetic: the model never saw a frame replicated across all three channels, and feeding it
    one is off-distribution. ``channel`` should match the prompt -- 1 with ``"nuclear"``,
    2 with ``"wholecell"``.
    """
    out = np.zeros(gray.shape + (3,), np.float32)
    out[..., channel] = np.clip(gray, 0.0, 1.0)
    return out


def _stretch_range(grays, stretch):
    idx = np.unique(np.linspace(0, len(grays) - 1, min(STRETCH_SAMPLE, len(grays)))
                    .round().astype(int))
    pool = np.concatenate([np.asarray(grays[i]).ravel() for i in idx])
    if tuple(stretch) == (0.0, 100.0):
        return float(pool.min()), float(pool.max())
    return tuple(float(v) for v in np.percentile(pool, stretch))


def prepare_sequence(frames, channel: int = 2, apply_clahe: bool = True,
                     stretch=(0.0, 100.0)) -> list:
    """Sequence of raw frames -> list of (H, W, 3) uint8 ready for the video model.

    ``frames`` may be (H, W) grayscale or (H, W, 3) already in corpus layout; integer dtypes
    are scaled by their dtype range, not by the frame's own max, so frames stay comparable to
    each other before the sequence-wide stretch is applied.
    """
    from cellsam3.model import _clahe_channels_hwc

    grays = []
    for f in frames:
        a = np.asarray(f)
        if a.ndim == 3:
            a = a[..., channel] if a.shape[-1] == 3 else a[..., 0]
        a = a.astype(np.float32)
        if a.max() > 1.5:
            a = a / (65535.0 if a.max() > 255 else 255.0)
        grays.append(a)
    if not grays:
        return []

    lo, hi = _stretch_range(grays, stretch)
    out = []
    for g in grays:
        v = (g - lo) / (hi - lo) if hi > lo else g
        img = to_corpus_layout(v, channel)
        if apply_clahe:
            img = _clahe_channels_hwc(img)
        out.append((img * 255).astype(np.uint8))
    return out


def read_tiff_sequence(paths) -> list:
    """Read a list of TIFF paths as (H, W) float32 in [0, 1], scaled by DTYPE range.

    Read through PIL rather than tifffile on purpose: LZW-compressed TIFFs are common in
    microscopy and tifffile needs ``imagecodecs`` for them, which pulls in a numpy floor that
    conflicts with SAM 3's pin. PIL decodes LZW natively with no new dependency.
    """
    from PIL import Image

    out = []
    for p in paths:
        a = np.asarray(Image.open(str(p)))
        if a.ndim == 3:
            a = a[..., 0]
        a = a.astype(np.float32)
        if a.max() > 1.5:
            a = a / (65535.0 if a.max() > 255 else 255.0)
        out.append(a)
    return out
