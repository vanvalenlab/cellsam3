"""Pictures of a tracking result: an overlay movie to look at and a label stack to measure.

    from cellsam3.video.overlay import write_labels_tif, write_overlay

    write_overlay(frames, result, "overlay.mp4")    # outlines + track ids on the frames
    write_labels_tif(result, "labels.tif")          # (T, H, W) int32, one TIFF

A CTC RES folder is the format for scoring, not for looking: checking a run means watching each
track keep its id. The overlay draws every track's outline and id in a colour that depends only
on the id, so a track keeps its colour through the movie and an id switch shows as a colour
switch. `.mp4` needs `imageio[ffmpeg]` (the `overlay` extra); without it a `.gif` is written
with Pillow, which every install has, so the overlay never fails for a missing codec.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# matplotlib's tab20, its two grays replaced by yellow and magenta: a gray outline would vanish
# on a gray frame
PALETTE = np.array(
    [
        (31, 119, 180),
        (174, 199, 232),
        (255, 127, 14),
        (255, 187, 120),
        (44, 160, 44),
        (152, 223, 138),
        (214, 39, 40),
        (255, 152, 150),
        (148, 103, 189),
        (197, 176, 213),
        (140, 86, 75),
        (196, 156, 148),
        (227, 119, 194),
        (247, 182, 210),
        (255, 255, 51),
        (255, 0, 255),
        (188, 189, 34),
        (219, 219, 141),
        (23, 190, 207),
        (158, 218, 229),
    ],
    np.uint8,
)
#: Knuth's multiplicative hash: neighbouring ids land on unrelated palette entries.
_HASH = 2654435761
#: Longest side of a GIF frame. GIF is the fallback preview; at full size a 64-frame movie of
#: 2867 x 2867 frames would be hundreds of MB.
GIF_MAX_SIDE = 1024
#: Frames sampled for the overlay's contrast range (as `frames.NORM_SAMPLE`).
_CONTRAST_SAMPLE = 12


def id_colours(max_id: int) -> np.ndarray:
    """`(max_id + 1, 3)` uint8: the outline colour of every id, row 0 (background) included.

    The colour is `PALETTE[(id * 2654435761 % 2**32) % 20]`, a function of the id alone, so it is
    the same on every frame and in every run.
    """
    ids = np.arange(max_id + 1, dtype=np.uint64)
    h = ids * np.uint64(_HASH) % np.uint64(2**32)
    return PALETTE[(h % np.uint64(len(PALETTE))).astype(np.intp)]


def _gray_u8(frames, n: int):
    """A function giving frame `t` as uint8 gray, with ONE contrast range for the whole movie.

    `to_gray01` scales by the dtype's maximum, which leaves a typical 16-bit fluorescence movie
    near black; the 1st..99.7th percentile of a few evenly spaced frames is stretched to 0..255
    instead, the same for every frame so the movie does not flicker.
    """
    from cellsam3.video.frames import to_gray01

    idx = np.unique(np.linspace(0, n - 1, min(_CONTRAST_SAMPLE, n)).round().astype(int))
    h, w = np.shape(frames[0])
    step = max(1, max(h, w) // 512)  # a pixel subsample bounds the cost on large frames
    pool = np.concatenate([to_gray01(frames[i])[::step, ::step].ravel() for i in idx])
    lo, hi = (float(v) for v in np.percentile(pool, [1.0, 99.7]))
    span = hi - lo if hi > lo else 1.0

    def gray(t: int) -> np.ndarray:
        g = (to_gray01(frames[t]) - lo) / span
        return (np.clip(g, 0.0, 1.0) * 255).astype(np.uint8)

    return gray


def _font(side: int):
    """Pillow's default font, scaled with the frame when this Pillow can scale it."""
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=max(10, round(side / 80)))
    except TypeError:  # Pillow < 10.1: the fixed bitmap font
        return ImageFont.load_default()


def _render(gray: np.ndarray, lab: np.ndarray, colours, width: int, font, ids: bool):
    """One overlay frame as a PIL RGB image: outlines `width` px thick, ids at centroids."""
    from PIL import Image, ImageDraw
    from scipy import ndimage

    rgb = np.repeat(gray[..., None], 3, axis=2)
    if lab.any():
        # a pixel whose neighbourhood holds a lower label (background or a neighbour) is edge
        eroded = ndimage.grey_erosion(lab, size=(2 * width + 1, 2 * width + 1))
        edge = (lab != eroded) & (lab > 0)
        rgb[edge] = colours[lab[edge]]
    img = Image.fromarray(rgb)
    if ids and lab.any():
        draw = ImageDraw.Draw(img)
        ys, xs = np.nonzero(lab)
        v = lab[ys, xs]
        n = np.bincount(v)
        cy, cx = np.bincount(v, weights=ys), np.bincount(v, weights=xs)
        # a black rim keeps a light id readable on a bright cell (scalable fonts only)
        rim = max(1, round(font.size / 10)) if hasattr(font, "size") else 0
        for i in np.nonzero(n)[0]:
            text = str(int(i))
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
            xy = (cx[i] / n[i] - (left + right) / 2, cy[i] / n[i] - (top + bottom) / 2)
            fill = tuple(int(c) for c in colours[i])
            draw.text(
                xy, text, fill=fill, font=font, stroke_width=rim, stroke_fill="black"
            )
    return img


def _mp4_writer(path: Path, fps: int):
    """An imageio ffmpeg writer for `path`, or None when imageio or its ffmpeg plugin is
    missing."""
    try:
        import imageio.v2 as iio
        import imageio_ffmpeg  # noqa: F401  (the ffmpeg binary the plugin runs)
    except ImportError:
        return None
    return iio.get_writer(str(path), fps=fps)


def write_overlay(frames, result, path, fps: int = 8, ids: bool = True) -> Path:
    """Write the frames with `result`'s outlines and track ids as a movie; return its path.

    `frames` are the `(T, H, W)` frames that were tracked (any dtype; a longer stack is cut to
    `result.n_frames`), `result` a `TrackedVideo`. Each track's outline and id are drawn in the
    colour `id_colours` gives it. `.mp4` (or another suffix ffmpeg writes) when `imageio` and
    its ffmpeg plugin import, else `.gif` through Pillow, frames scaled to at most
    `GIF_MAX_SIDE` px; a `.gif` path always gives a GIF. Prints which was written. The returned
    path is the one actually written: its suffix is `.gif` after the fallback.
    """
    path = Path(path)
    labels = result.labels
    t_n = len(labels)
    if t_n == 0:
        raise ValueError("the result has no frames to draw")
    if len(frames) < t_n:
        raise ValueError(f"{len(frames)} frames for a result of {t_n} frames")
    if np.shape(frames[0]) != labels.shape[1:]:
        raise ValueError(
            f"frame shape {np.shape(frames[0])} does not match the labels' {labels.shape[1:]}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    side = int(max(labels.shape[1:]))
    colours = id_colours(int(labels.max()) if labels.size else 0)
    # outlines and ids grow with the frame, so they stay visible when a large frame is shown
    # small (and after the GIF scaling)
    width = max(1, round(side / 600))
    font = _font(side)
    gray = _gray_u8(frames, t_n)

    def rendered():
        for t in range(t_n):
            yield _render(gray(t), labels[t], colours, width, font, ids)

    writer = None if path.suffix.lower() == ".gif" else _mp4_writer(path, fps)
    if writer is not None:
        with writer:
            for img in rendered():
                writer.append_data(np.asarray(img))
        print(f"overlay -> {path} ({t_n} frames, {fps} fps)", flush=True)
        return path

    from PIL import Image

    asked_gif = path.suffix.lower() == ".gif"
    path = path.with_suffix(".gif")
    scale = min(1.0, GIF_MAX_SIDE / side)
    images = []
    for img in rendered():
        if scale < 1.0:
            size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
            img = img.resize(size, resample=Image.Resampling.LANCZOS)
        images.append(img.quantize(256))  # one byte per pixel while all frames are held
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=max(20, round(1000 / fps)),
        loop=0,
    )
    why = "" if asked_gif else "; imageio[ffmpeg] is not installed, install it for .mp4"
    shrunk = f", scaled to {images[0].width}x{images[0].height}" if scale < 1.0 else ""
    print(f"overlay -> {path} (GIF, {t_n} frames{shrunk}{why})", flush=True)
    return path


def write_labels_tif(result, path) -> Path:
    """Write `result.labels` as ONE `(T, H, W)` int32 TIFF (zlib, axes `TYX`); return the path.

    The whole label volume in one file, for analysis tools that read a stack; the CTC folder
    (`write_ctc`) stays the scoring format. int32 holds any id, where a CTC mask is uint16.
    """
    import tifffile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        path,
        np.asarray(result.labels, dtype=np.int32),
        compression="zlib",
        photometric="minisblack",
        metadata={"axes": "TYX"},
    )
    return path
