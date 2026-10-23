"""read_movie: TIFF axis orders and .npy layouts -> (T, H, W) frames, and the channel guard."""

import numpy as np
import pytest
import tifffile

import cellsam3
from cellsam3.io import read_movie

T, H, W = 5, 12, 16


def stack(*shape):
    return np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)


def tif(axes=None, **kw):
    """A writer of TIFF `a`; `axes` None = no axes metadata at all."""

    def write(path, a):
        meta = None if axes is None else {"axes": axes}
        tifffile.imwrite(path, a, metadata=meta, **kw)

    return write


def npy(path, a):
    np.save(path, a)


GRAY = {"photometric": "minisblack"}
# (case, file suffix, writer, stored array, channel, expected (T, H, W) frames)
CASES = [
    # an RGB page stack, reported by tifffile as QYXS like the real movies
    ("QYXS", ".tif", tif(photometric="rgb"), stack(T, H, W, 3), 1, lambda a: a[..., 1]),
    ("TYX", ".tif", tif("TYX", **GRAY), stack(T, H, W), None, lambda a: a),
    ("TCYX", ".tif", tif("TCYX", **GRAY), stack(T, 2, H, W), 1, lambda a: a[:, 1]),
    ("TZYX", ".tif", tif("TZYX", **GRAY), stack(T, 3, H, W), None, lambda a: a[:, 0]),
    ("3D unlabeled", ".tiff", tif(None, **GRAY), stack(T, H, W), None, lambda a: a),
    ("ZYX, no time", ".tif", tif("ZYX", **GRAY), stack(T, H, W), None, lambda a: a),
    ("npy 3D", ".npy", npy, stack(T, H, W), None, lambda a: a),
    ("npy TYXC", ".npy", npy, stack(T, H, W, 2), 1, lambda a: a[..., 1]),
    ("npy TCYX", ".npy", npy, stack(T, 6, H, W), 2, lambda a: a[:, 2]),
]


@pytest.mark.parametrize(
    "suffix, write, a, channel, want", [c[1:] for c in CASES], ids=[c[0] for c in CASES]
)
def test_read_movie_axes(tmp_path, suffix, write, a, channel, want):
    path = tmp_path / f"movie{suffix}"
    write(path, a)
    out = read_movie(path, channel=channel, verbose=False)
    assert out.shape == (T, H, W) and out.dtype == np.uint16
    assert out.flags.c_contiguous and out.flags.writeable
    np.testing.assert_array_equal(out, want(a))


def test_read_movie_prints_how_it_read_the_file(tmp_path, capsys):
    path = tmp_path / "movie.tif"
    tifffile.imwrite(path, stack(T, H, W, 3), photometric="rgb")
    cellsam3.read_movie(path, channel=0)
    assert capsys.readouterr().out == (
        "movie: axes QYXS shape (5, 12, 16, 3) -> 5 frames of 12x16, channel 0\n"
    )
    tifffile.imwrite(path, stack(T, 3, H, W), metadata={"axes": "TZYX"}, **GRAY)
    read_movie(path)
    assert "axis Z has 3 planes; using plane 0" in capsys.readouterr().out


def test_read_movie_requires_channel(tmp_path):
    path = tmp_path / "movie.tif"
    tifffile.imwrite(path, stack(T, 2, H, W), metadata={"axes": "TCYX"}, **GRAY)
    with pytest.raises(
        ValueError, match=r"the movie has 2 channels; pass channel=<index>"
    ):
        read_movie(path, verbose=False)
    with pytest.raises(ValueError, match="out of range"):
        read_movie(path, channel=2, verbose=False)
    np.save(tmp_path / "movie.npy", stack(T, H, W, 3))
    with pytest.raises(ValueError, match=r"3 channels; pass channel="):
        read_movie(tmp_path / "movie.npy", verbose=False)


def test_read_movie_single_channel_accepts_channel_zero_only(tmp_path):
    path = tmp_path / "movie.tif"
    tifffile.imwrite(path, stack(T, H, W), metadata={"axes": "TYX"}, **GRAY)
    assert read_movie(path, channel=0, verbose=False).shape == (T, H, W)
    with pytest.raises(ValueError, match="out of range"):
        read_movie(path, channel=1, verbose=False)


def test_read_movie_returns_native_byte_order(tmp_path):
    a = stack(T, H, W)
    path = tmp_path / "big.tif"
    # big-endian, as ImageJ writes by default
    tifffile.imwrite(path, a, byteorder=">", metadata={"axes": "TYX"}, **GRAY)
    with tifffile.TiffFile(path) as tf:
        assert tf.byteorder == ">"  # the file really is big-endian
    np.save(tmp_path / "big.npy", a.astype(">u2"))
    for p in (path, tmp_path / "big.npy"):
        out = read_movie(p, verbose=False)
        assert out.dtype.isnative and out.dtype == np.uint16, p.name
        np.testing.assert_array_equal(out, a)


def test_read_movie_time_axis_override(tmp_path):
    path = tmp_path / "movie.tif"
    a = stack(T, H, W)
    # time mislabelled as channels: read as such it needs a channel, named as time it is a movie
    tifffile.imwrite(path, a, metadata={"axes": "CYX"}, **GRAY)
    with pytest.raises(ValueError, match="5 channels"):
        read_movie(path, verbose=False)
    np.testing.assert_array_equal(read_movie(path, time_axis="c", verbose=False), a)
    with pytest.raises(ValueError, match="time_axis"):
        read_movie(path, time_axis="Q", verbose=False)


def test_read_movie_syx_error_names_time_axis(tmp_path):
    path = tmp_path / "short.tif"
    a = stack(3, H, W)
    # what a plain imwrite of (3, H, W) gives: planar RGB, no axes labels (explicit here,
    # because tifffile plans to change that default)
    tifffile.imwrite(path, a, photometric="rgb", planarconfig="separate")
    with tifffile.TiffFile(path) as tf:
        assert tf.series[0].axes == "SYX"
    with pytest.raises(ValueError, match=r"3 channels; pass channel=.*time_axis='S'"):
        read_movie(path, verbose=False)
    np.testing.assert_array_equal(read_movie(path, time_axis="S", verbose=False), a)
    # a labelled channel axis gets the plain message only
    tifffile.imwrite(path, stack(T, 2, H, W), metadata={"axes": "TCYX"}, **GRAY)
    with pytest.raises(ValueError) as e:
        read_movie(path, verbose=False)
    assert "time_axis" not in str(e.value)
    # an interleaved RGB image (YXS) has three channels but is not a short stack: no hint
    tifffile.imwrite(path, stack(H, W, 3), photometric="rgb", planarconfig="contig")
    with tifffile.TiffFile(path) as tf:
        assert tf.series[0].axes == "YXS"
    with pytest.raises(ValueError, match="3 channels") as e:
        read_movie(path, verbose=False)
    assert "time_axis" not in str(e.value)
