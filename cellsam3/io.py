"""Read a movie file into the `(T, H, W)` frame stack that `track_video` takes.

    import cellsam3

    frames = cellsam3.read_movie("fov1.tiff", channel=0)  # (T, H, W), the file's dtype

Microscopy movies arrive as multi-page TIFFs with their axes in any order (`TCYX`, `TZYX`, an
RGB page stack that tifffile reports as `QYXS`, ...) or as `.npy` arrays. The tracker needs one
2D image per time point, so this module finds the time axis, picks ONE channel and drops the
rest. It never guesses the channel: a wrong channel tracks the wrong structure and still gives
masks that look like a result, so a movie with several channels and no `channel` is an error.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

#: Axis labels (tifffile's codes) read as time, in order of preference. tifffile reports a
#: plain page stack as `Q` and a generic image sequence as `I`.
TIME_AXES = "TQI"
#: Axis labels read as channel: `C` (separate planes) or `S` (interleaved samples, e.g. RGB).
CHANNEL_AXES = "CS"
#: Added to the channel error of a 3-axis `SYX` TIFF. tifffile stores an unlabelled `(3, H, W)`
#: or `(4, H, W)` stack as planar RGB, so a short test movie reads as 3 or 4 channels, and
#: `channel=0` would give a movie of one frame.
SYX_HINT = (
    "a 3- or 4-frame stack without axis labels is reported as SYX; "
    "pass time_axis='S' if the first axis is time (CLI: --time-axis S)"
)


def read_movie(
    path,
    channel: int | None = None,
    time_axis: str | None = None,
    verbose: bool = True,
) -> np.ndarray:
    """`(T, H, W)` frames of the movie at `path` (`.npy`, `.tif` or `.tiff`), in its dtype.

    TIFF: the first series of `tifffile.TiffFile` and its `axes` string decide. Time is the
    axis labelled `T`, else `Q`, else `I` (`time_axis` names another one); the channel axis is
    `C` or `S`; a `Z` axis gives plane 0 (with a printed note); other axes of length 1 are
    dropped. A stack with no time label and one axis besides `YX` (e.g. `ZYX`) is read as
    `(T, H, W)`, because a movie saved as a z-stack is still a movie. The file is mapped
    (`asarray(out="memmap")`), else opened through zarr, else read whole, so only the chosen
    channel and plane are copied into memory.

    `.npy`: a 3D array is `(T, H, W)`; a 4D array carries its channel on the last axis when that
    axis has at most 4 entries (`(T, H, W, C)`), else on axis 1 (`(T, C, H, W)`). `time_axis`
    does not apply.

    A channel axis longer than 1 with `channel=None` raises `ValueError`: there is no default
    channel. For a TIFF reported as `SYX` (an unlabelled 3- or 4-frame stack) the message also
    names `time_axis='S'`. A movie without a channel axis counts as one channel, so `channel=0`
    is accepted.
    Prints one line saying how the file was read, e.g.
    `movie: axes QYXS shape (64, 2867, 2867, 3) -> 64 frames of 2867x2867, channel 0`.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        if time_axis is not None:
            raise ValueError(
                "time_axis applies to TIFF axes; a .npy movie is (T, H, W) or 4D with a channel"
            )
        out, axes, shape, ch = _read_npy(path, channel)
    elif suffix in (".tif", ".tiff"):
        out, axes, shape, ch = _read_tiff(path, channel, time_axis, verbose)
    else:
        raise ValueError(
            f"cannot read {path.name}: expected a .tif, .tiff or .npy movie"
        )
    if verbose:
        t, h, w = out.shape
        tail = f", channel {ch}" if ch is not None else ""
        print(
            f"movie: axes {axes} shape {tuple(shape)} -> {t} frames of {h}x{w}{tail}",
            flush=True,
        )
    return out


def read_points(path) -> np.ndarray:
    """`(N, 5)` float64 clicks `(cell, frame, y, x, label)` from a CSV file with a header.

    Columns are read by name, in any order: `cell`, `frame`, `y`, `x` are required, `label` is
    optional (default 1). Any other column, or a missing required one, raises `ValueError`, and
    so does a row with more or fewer fields than the header: a short row would get label 1
    and an extra field would be dropped, both without a word. The values are not range-checked
    here; `track_video` does that against the movie.
    """
    cols = ("cell", "frame", "y", "x", "label")
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader, [])]
        for h in header:
            if header.count(h) > 1:
                raise ValueError(f"{Path(path).name}: duplicate column {h!r}")
        unknown = [h for h in header if h not in cols]
        if unknown:
            raise ValueError(
                f"{Path(path).name}: unknown column {unknown[0]!r}; "
                f"expected {', '.join(cols)}"
            )
        missing = [c for c in cols[:4] if c not in header]
        if missing:
            raise ValueError(f"{Path(path).name}: missing column {missing[0]!r}")
        rows = []
        for line in reader:
            if not any(cell.strip() for cell in line):
                continue
            if len(line) != len(header):
                raise ValueError(
                    f"{Path(path).name}, line {reader.line_num}: {len(line)} fields, the "
                    f"header has {len(header)} ({','.join(header)})"
                )
            rec = dict(zip(header, line))
            try:
                rows.append(
                    [float(rec[c]) for c in cols[:4]]
                    + [float(rec["label"]) if "label" in rec else 1.0]
                )
            except ValueError:
                raise ValueError(
                    f"{Path(path).name}, line {reader.line_num}: cannot read {line} as numbers"
                ) from None
    return np.array(rows, dtype=np.float64).reshape(-1, 5)


def _in_memory(a) -> np.ndarray:
    """A C-contiguous, writable, native-byte-order in-memory copy of `a` where `a` is a file
    mapping or is stored in the other byte order.

    A mapped selection that is already contiguous would otherwise come back as the read-only
    mapping itself, tied to the file. The byte order is made native because a mapping keeps
    the file's: an ImageJ TIFF is big-endian by default and would come back `>u2`, which
    torch cannot take (`torch.from_numpy` rejects a non-native dtype) and which every later
    copy would carry along. The swap rides on the copy that is made anyway.
    """
    native = a.dtype.newbyteorder("=")
    if isinstance(a, np.memmap):
        return np.array(a, dtype=native, order="C")
    return np.ascontiguousarray(a, dtype=native)


def _check_channel(n: int, channel: int | None, hint: str = "") -> None:
    """Refuse a missing or out-of-range channel for an axis of `n` channels. `hint` is added
    to the missing-channel message."""
    if channel is None:
        raise ValueError(f"the movie has {n} channels; pass channel=<index>{hint}")
    if not 0 <= channel < n:
        raise ValueError(
            f"channel={channel} is out of range: the movie has {n} channels"
        )


def _read_npy(path: Path, channel: int | None):
    """`(frames, axes, shape, channel used)` of a `.npy` movie, mapped rather than loaded."""
    a = np.load(path, mmap_mode="r")
    shape = a.shape
    if a.ndim == 3:
        if channel:  # 0 is the only channel of a single-channel movie
            _check_channel(1, channel)
        return _in_memory(a), "TYX", shape, None
    if a.ndim != 4:
        raise ValueError(
            f"expected a (T, H, W) or 4D (T, H, W, C) / (T, C, H, W) array, got shape {shape}"
        )
    last = shape[-1] <= 4
    n = shape[-1] if last else shape[1]
    _check_channel(n, channel)
    out = a[..., channel] if last else a[:, channel]
    return _in_memory(out), "TYXC" if last else "TCYX", shape, channel


def _open_series(series):
    """The series as an array-like that reads lazily where the file allows it."""
    try:
        return series.asarray(out="memmap")
    except (OSError, ValueError):  # data that cannot be mapped: zarr, else read whole
        try:
            import zarr

            return zarr.open(series.aszarr(), mode="r")
        except (ImportError, TypeError, ValueError):
            return series.asarray()


def _read_tiff(path: Path, channel: int | None, time_axis: str | None, verbose: bool):
    """`(frames, axes, shape, channel used)` of the first series of a TIFF."""
    import tifffile

    with tifffile.TiffFile(path) as tf:
        series = tf.series[0]
        axes, shape = series.axes.upper(), tuple(series.shape)
        if "Y" not in axes or "X" not in axes:
            raise ValueError(f"the movie's axes {axes} have no Y and X image axes")
        size = dict(zip(axes, shape))
        if time_axis is not None:
            t_ax = time_axis.upper()
            if len(t_ax) != 1 or t_ax not in axes or t_ax in "YX":
                raise ValueError(
                    f"time_axis={time_axis!r} is not one of the axes {axes}"
                )
        else:
            t_ax = next((a for a in TIME_AXES if a in axes), None)
        c_ax = next((a for a in CHANNEL_AXES if a in axes and a != t_ax), None)
        ch = None
        if c_ax is not None and size[c_ax] > 1:
            syx = axes == "SYX" and t_ax is None
            _check_channel(size[c_ax], channel, f"; {SYX_HINT}" if syx else "")
            ch = channel
        elif channel:
            _check_channel(1, channel)

        # every axis other than time, Y and X is reduced to one index
        rest = [a for a in axes if a not in (t_ax, "Y", "X")]
        if t_ax is None:
            long = [a for a in rest if a != c_ax and size[a] > 1]
            if len(long) == 1:  # a stack with no time label: its one extra axis is time
                t_ax = long[0]
                rest.remove(t_ax)
                if verbose:
                    print(
                        f"movie: no time axis in {axes}; reading {t_ax} as time",
                        flush=True,
                    )
        index = {}
        for a in rest:
            if a == c_ax:
                index[a] = channel if ch is not None else 0
            elif a == "Z":
                if size[a] > 1 and verbose:
                    print(
                        f"movie: axis Z has {size[a]} planes; using plane 0", flush=True
                    )
                index[a] = 0
            elif size[a] == 1:
                index[a] = 0
            else:
                raise ValueError(
                    f"axis {a} of {axes} {shape} is not time, channel or Z; "
                    "pass time_axis=<letter> if it is the time axis"
                )
        arr = _open_series(series)
        # copy the selection while the file is open: a zarr view reads through it
        out = _in_memory(arr[tuple(index.get(a, slice(None)) for a in axes)])
    kept = [a for a in axes if a not in index]  # time (if any), Y and X, in file order
    if t_ax is None:  # one image: a movie of one frame
        out, kept = out[None], ["T", *kept]
        t_ax = "T"
    out = np.transpose(out, [kept.index(a) for a in (t_ax, "Y", "X")])
    return np.ascontiguousarray(out), axes, shape, ch
