"""`cellsam3 track-movie` end to end on a tiny movie with the stand-in predictor."""

import json
import sys

import numpy as np
import pytest
import test_tracking_fakes as fk
import tifffile
from test_tracking_fakes import ImageDemo

from cellsam3 import cli
from cellsam3.video import TrackingConfig, Weights, run, track_video

REQ = ["--weights", "w.pt", "--backbone-ckpt", "b.pt", "--tracker-ckpt", "t.pt"]


@pytest.fixture
def movie(tmp_path):
    path = tmp_path / "movie.tif"
    frames = np.stack(fk.blob_frames(10))
    tifffile.imwrite(path, frames, photometric="minisblack", metadata={"axes": "TYX"})
    return path, frames


def test_track_movie_cli_end_to_end(tmp_path, movie, monkeypatch):
    for name in ("imageio", "imageio.v2", "imageio_ffmpeg"):  # force the GIF overlay
        monkeypatch.setitem(sys.modules, name, None)
    path, frames = movie
    out = tmp_path / "out"
    argv = ["--input", str(path), "--output", str(out), *REQ, "--diameter", "12"]
    argv += [
        "--chunk-when-capped",
        "0",
        "--overlay",
        "--report",
        str(tmp_path / "r.json"),
    ]
    rc = run.main_movie(argv, prog="cellsam3 track-movie", demo=ImageDemo())
    assert rc == 0
    for name in ("RES/res_track.txt", "labels.tif", "report.json", "overlay.gif"):
        assert (out / name).exists(), name
    assert len(list((out / "RES").glob("mask*.tif"))) == 10

    # the CLI tracks exactly what the Python API tracks on the same frames
    result = track_video(
        ImageDemo(),
        frames,
        text_prompt="wholecell",
        cell_diameter=12.0,
        chunk_when_capped=0,
        verbose=False,
    )
    labels = tifffile.imread(out / "labels.tif")
    assert labels.dtype == np.int32 and (labels == result.labels).all()
    assert result.n_tracks == 2
    rows = (out / "RES" / "res_track.txt").read_text().split("\n")[:-1]
    assert rows == [" ".join(map(str, r)) for r in result.rows.tolist()]

    rep = json.loads((out / "report.json").read_text())
    assert rep["movie"]["shape"] == [10, 128, 128] and rep["movie"]["channel"] is None
    assert rep["output"]["overlay"] == str(out / "overlay.gif")
    saved = json.loads((tmp_path / "r.json").read_text())
    assert (
        saved["config"]["prompt"] == "wholecell" and saved["config"]["diameter"] == 12.0
    )


def test_track_movie_cli_time_axis_reads_a_short_stack_as_frames(tmp_path):
    path = tmp_path / "short.tif"
    # a plain imwrite of (3, H, W) today: planar RGB with no axes labels, reported as SYX
    frames = np.stack(fk.blob_frames(3))
    tifffile.imwrite(path, frames, photometric="rgb", planarconfig="separate")
    with tifffile.TiffFile(path) as tf:
        assert tf.series[0].axes == "SYX"
    out = tmp_path / "out"
    argv = ["--input", str(path), "--output", str(out), *REQ, "--diameter", "12"]
    argv += ["--chunk-when-capped", "0", "--time-axis", "S"]
    assert run.main_movie(argv, prog="cellsam3 track-movie", demo=ImageDemo()) == 0
    assert len(list((out / "RES").glob("mask*.tif"))) == 3
    assert tifffile.imread(out / "labels.tif").shape == (3, 128, 128)
    rep = json.loads((out / "report.json").read_text())
    assert rep["movie"]["shape"] == [3, 128, 128] and rep["movie"]["time_axis"] == "S"


def test_cli_dispatches_track_movie_with_positional_paths(tmp_path, monkeypatch):
    seen = {}

    def fake_track_movie(movie, out, weights, cfg, lineage, **kw):
        seen.update(movie=movie, out=out, weights=weights, cfg=cfg, kw=kw)
        return {"ok": True}

    monkeypatch.setattr("cellsam3.video.run.track_movie", fake_track_movie)
    argv = ["track-movie", "fov1.tiff", str(tmp_path / "o"), *REQ, "--channel", "0"]
    assert cli.main([*argv, "--max-gpu-gib", "45", "--diameter", "auto"]) == 0
    assert (seen["movie"], seen["out"]) == ("fov1.tiff", str(tmp_path / "o"))
    assert seen["weights"] == Weights("w.pt", "b.pt", "t.pt", None)
    cfg = seen["cfg"]
    assert cfg.prompt == "wholecell" and cfg.diameter == 0.0 and cfg.max_gpu_gib == 45.0
    assert seen["kw"]["channel"] == 0 and seen["kw"]["overlay"] is False
    assert seen["kw"]["fps"] == 8


FIT_FLAGS = {"auto_fit", "offload_video", "offload_state"}


def config_of(command, tmp_path, *flags) -> TrackingConfig:
    """The config that `main` (`track`) or `main_movie` (`track-movie`) builds from `flags`."""
    if command == "track":
        seq = tmp_path / "mydata" / "01"
        seq.mkdir(parents=True, exist_ok=True)
        argv = ["--input", str(seq), "--output", "o", *REQ, *flags]
        cfg, _ = run.config_from_args(run.build_parser().parse_args(argv))
        return cfg
    argv = ["--input", "movie.tif", "--output", "o", *REQ, *flags]
    return run.movie_config_from_args(run.build_movie_parser().parse_args(argv))


@pytest.mark.parametrize("command", ["track", "track-movie"])
def test_no_auto_fit_and_offload_flags_are_the_users(tmp_path, command):
    plain = config_of(command, tmp_path)
    assert plain.auto_fit and not (plain.offload_video or plain.offload_state)
    assert not FIT_FLAGS & plain.user_set  # omitted flags leave the fitter free
    cfg = config_of(command, tmp_path, "--no-auto-fit", "--offload")
    assert cfg.auto_fit is False and cfg.offload_video and cfg.offload_state
    # given flags are the user's: the fitter must not undo them
    assert FIT_FLAGS <= cfg.user_set
    only = config_of(command, tmp_path, "--offload")
    assert only.auto_fit and only.offload_video and only.offload_state
    assert FIT_FLAGS & only.user_set == {"offload_video", "offload_state"}


def test_track_movie_rejects_fps_before_reading_the_movie(tmp_path):
    demo = ImageDemo()
    with pytest.raises(ValueError, match="fps must be > 0"):
        run.track_movie(
            tmp_path / "missing.tif",  # never opened: the check comes first
            tmp_path / "o",
            Weights(),
            TrackingConfig(prompt="nuclear"),
            fps=0,
            demo=demo,
            verbose=False,
        )
    assert demo.n_init == 0 and not (tmp_path / "o").exists()


def test_track_movie_writes_the_report_before_the_overlay(tmp_path, movie, monkeypatch):
    def broken_overlay(*a, **k):
        raise RuntimeError("no encoder")

    monkeypatch.setattr("cellsam3.video.overlay.write_overlay", broken_overlay)
    path, _ = movie
    out = tmp_path / "out"
    cfg = TrackingConfig(prompt="wholecell", diameter=12.0, chunk_when_capped=0)
    with pytest.raises(RuntimeError, match="no encoder"):
        run.track_movie(
            path, out, Weights(), cfg, overlay=True, demo=ImageDemo(), verbose=False
        )
    rep = json.loads((out / "report.json").read_text())
    assert rep["output"]["masks"] == 10 and "overlay" not in rep["output"]
    assert rep["movie"]["shape"] == [10, 128, 128]


def test_track_movie_needs_the_channel_before_building_a_model(tmp_path):
    path = tmp_path / "rgb.tif"
    tifffile.imwrite(path, np.zeros((4, 16, 16, 3), np.uint16), photometric="rgb")
    demo = ImageDemo()
    with pytest.raises(ValueError, match="3 channels; pass channel="):
        run.track_movie(
            path,
            tmp_path / "o",
            Weights(),
            TrackingConfig(prompt="nuclear"),
            demo=demo,
            verbose=False,
        )
    assert demo.n_init == 0 and not (tmp_path / "o").exists()


def test_track_movie_cli_points(tmp_path, movie):
    path, _ = movie
    csv = tmp_path / "clicks.csv"
    # cell A of blob_frames; B is not clicked
    csv.write_text("cell,frame,y,x\n4,0,40,30\n")
    out = tmp_path / "out"
    argv = ["--input", str(path), "--output", str(out), *REQ, "--diameter", "12"]
    argv += ["--points", str(csv), "--report", str(tmp_path / "r.json")]
    rc = run.main_movie(argv, prog="cellsam3 track-movie", demo=fk.PointDemo())
    assert rc == 0
    rep = json.loads((out / "report.json").read_text())
    assert (
        rep["prompts"]["cells"] == 1 and rep["prompts"]["per_cell"]["4"]["frames"] == 10
    )
    labels = tifffile.imread(out / "labels.tif")
    assert set(np.unique(labels).tolist()) == {0, 1} and labels[0, 40, 30] == 1
    assert labels[0, 90, 90] == 0  # cell B
    saved = json.loads((tmp_path / "r.json").read_text())
    assert saved["report"]["prompts"]["per_cell"]["4"]["labels"] == [1]


@pytest.mark.parametrize("command", ["track", "track-movie"])
def test_points_flag_reaches_the_runner_as_an_array_or_none(
    tmp_path, monkeypatch, command
):
    seen = {}

    def fake(inp, out, weights, cfg, lineage, **kw):
        seen.update(kw)
        return {"ok": True}

    csv = tmp_path / "clicks.csv"
    csv.write_text("cell,frame,y,x,label\n2,3,10.5,20,1\n2,3,12,22,0\n")
    if command == "track":
        monkeypatch.setattr("cellsam3.video.run.track", fake)
        seq = tmp_path / "mydata" / "01"
        seq.mkdir(parents=True)
        argv = ["--input", str(seq), "--output", "o", *REQ, "--diameter", "12"]
        main = run.main
    else:
        monkeypatch.setattr("cellsam3.video.run.track_movie", fake)
        argv = ["--input", "m.tif", "--output", "o", *REQ]
        main = run.main_movie
    assert main([*argv, "--points", str(csv)]) == 0
    assert seen["points"].tolist() == [[2, 3, 10.5, 20, 1], [2, 3, 12, 22, 0]]
    assert main(argv) == 0 and seen["points"] is None
    with pytest.raises(FileNotFoundError):
        main([*argv, "--points", str(tmp_path / "missing.csv")])


@pytest.mark.parametrize("target", [".", "result", ".."])
def test_track_rejects_overlapping_directories_before_read(tmp_path, target):
    source = tmp_path / "frames"
    source.mkdir()
    with pytest.raises(ValueError, match="must be separate"):
        run.track(source, source / target, Weights(), TrackingConfig(), objects=False)


def test_movie_protects_input_in_output_directory(tmp_path):
    movie_path = tmp_path / "labels.tif"
    movie_path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        run.track_movie(movie_path, tmp_path, Weights(), TrackingConfig(prompt="nuclear"))
    assert movie_path.read_bytes() == b"original"
