"""write_overlay / write_labels_tif on a hand-made TrackedVideo (no model needed)."""

import sys

import numpy as np
import pytest
import test_tracking_fakes as fk
import tifffile
from PIL import Image
from scipy import ndimage

from cellsam3.io import read_movie
from cellsam3.video import TrackedVideo, write_labels_tif, write_overlay
from cellsam3.video.overlay import PALETTE, id_colours


def tracked(n=4):
    """`(frames, result)`: blob frames and their discs labelled 1 (left) and 2 (right)."""
    frames = np.stack(fk.blob_frames(n))
    labels = np.stack([ndimage.label(f > 1000)[0] for f in frames]).astype(np.int32)
    rows = np.array([[1, 0, n - 1, 0], [2, 0, n - 1, 0]], np.int64)
    return frames, TrackedVideo(labels=labels, rows=rows)


@pytest.fixture
def no_imageio(monkeypatch):
    """Make `import imageio` fail, as on an install without the `overlay` extra."""
    for name in ("imageio", "imageio.v2", "imageio_ffmpeg"):
        monkeypatch.setitem(sys.modules, name, None)


def test_id_colours_depend_on_the_id_only():
    c = id_colours(40)
    assert c.shape == (41, 3) and c.dtype == np.uint8
    for i in (1, 2, 17, 40):
        assert (c[i] == PALETTE[i * 2654435761 % 2**32 % 20]).all()
    # the same id gets the same colour whatever the largest id of the volume
    assert (id_colours(2)[1:] == c[1:3]).all()


def test_write_overlay_writes_a_file(tmp_path, no_imageio, capsys):
    frames, res = tracked()
    out = write_overlay(frames, res, tmp_path / "ov.mp4", fps=4, ids=False)
    assert out == tmp_path / "ov.gif" and out.exists()
    assert not (tmp_path / "ov.mp4").exists()
    assert "GIF" in capsys.readouterr().out
    im = Image.open(out)
    assert im.n_frames == 4 and im.size == (128, 128)
    rgb = np.asarray(im.convert("RGB")).astype(int)
    edge = res.labels[0] != ndimage.grey_erosion(res.labels[0], size=(3, 3))
    edge &= res.labels[0] == 1
    want = id_colours(2)[1].astype(int)
    assert np.abs(rgb[edge] - want).max() <= 8  # outline in id 1's colour
    assert rgb[64, 5].tolist() == [0, 0, 0]  # background stays gray (dark here)
    # with ids, the id is drawn on the cell
    with_ids = write_overlay(frames, res, tmp_path / "ids.gif", fps=4)
    a = np.asarray(Image.open(with_ids).convert("RGB")).astype(int)
    assert (a[30:50, 20:40] != rgb[30:50, 20:40]).any()


def test_write_overlay_checks_the_frames(tmp_path):
    frames, res = tracked()
    with pytest.raises(ValueError, match="frames for a result of 4"):
        write_overlay(frames[:2], res, tmp_path / "ov.gif")
    with pytest.raises(ValueError, match="does not match"):
        write_overlay(frames[:, :64], res, tmp_path / "ov.gif")


def test_write_overlay_mp4(tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    frames, res = tracked()
    out = write_overlay(frames, res, tmp_path / "ov.mp4")
    assert out == tmp_path / "ov.mp4" and out.stat().st_size > 0


def test_write_labels_tif_roundtrip(tmp_path):
    _, res = tracked(3)  # 3 frames: must not be taken for one RGB image
    path = write_labels_tif(res, tmp_path / "sub" / "labels.tif")
    back = tifffile.imread(path)
    assert back.dtype == np.int32 and back.shape == (3, 128, 128)
    assert (back == res.labels).all()
    assert (read_movie(path, verbose=False) == res.labels).all()
