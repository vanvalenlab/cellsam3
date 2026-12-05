"""Imports, configuration, presets, CLI parsing, and source hygiene for the tracking package."""

import importlib
import json
import pkgutil
import re
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import test_tracking_fakes as fk

import cellsam3.video as tracking
from cellsam3.video import PRESETS, TrackingConfig, Weights, preset
from cellsam3.video.config import prompt_for
from cellsam3.video.run import build_parser, config_from_args, main

PKG_DIR = Path(tracking.__file__).parent


def all_modules():
    return sorted(
        m.name for m in pkgutil.walk_packages([str(PKG_DIR)], "cellsam3.video.")
    )


def test_the_package_imports_without_torch():
    code = "import sys, cellsam3.video; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=fk.ROOT)


def test_every_module_imports_without_the_model_stack():
    names = all_modules()
    assert len(names) >= 15
    code = (
        "import importlib, sys\n"
        f"for name in {names!r}:\n"
        "    importlib.import_module(name)\n"
        "assert 'sam3' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=fk.ROOT)


def test_package_exports():
    assert (fk.ROOT / "cellsam3" / "video").is_dir()
    assert callable(tracking.track) and callable(tracking.track_video)
    assert set(tracking.__all__) >= {
        "load_video_model",
        "track_video",
        "write_ctc",
        "TrackedVideo",
        "track",
        "TrackingConfig",
        "Weights",
        "objects_and_lineage",
    }


# ------------------------------------------------------------------ config ----------------
def test_defaults_match_the_standard_ctc_command_line():
    c = TrackingConfig(diameter=1.0)
    assert (c.target, c.overlap, c.reseed_every) == (80.0, 0.4, 10)
    assert (c.stitch_iou, c.min_coobs, c.link_iou, c.owner_hysteresis) == (
        0.5,
        8,
        0.1,
        0.05,
    )
    assert (c.min_area, c.min_area_canvas) == (40, 40)
    assert (c.bridge_max_gap, c.bridge_max_move) == (8, 0.5)
    assert (c.max_num_objects, c.chunk_when_capped, c.capped_pool, c.chunk_frames) == (
        768,
        441,
        384,
        0,
    )
    # the lineage config ships with the package: greedy decode
    from cellsam3.video.lineage.candidates import load_config, params_key

    lc = load_config()
    assert params_key(lc["cand"]) == "a33373fa51cb"
    assert lc["decode"]["solver"] == "greedy" and lc["decode"]["event_bias"] == 0.0


def test_validation():
    TrackingConfig(diameter=5.0).validate()
    TrackingConfig().validate()  # diameter 0 = estimate from the frames
    with pytest.raises(ValueError, match="diameter"):
        TrackingConfig(diameter=-1.0).validate()
    with pytest.raises(ValueError, match="exclusive"):
        TrackingConfig(diameter=5.0, chunk_frames=10, chunk_when_capped=10).validate()
    with pytest.raises(ValueError, match="reseed"):
        TrackingConfig(diameter=5.0, reseed_every=-1).validate()
    with pytest.raises(ValueError, match="prompt"):
        TrackingConfig(diameter=5.0, prompt="cell").validate()


def test_presets_cover_the_nine_ctc_sets():
    assert len(PRESETS) == 9
    hsc = preset("BF-C2DL-HSC")
    assert (
        hsc.diameter,
        hsc.max_num_objects,
        hsc.chunk_frames,
        hsc.chunk_when_capped,
        hsc.offload_video,
        hsc.offload_state,
    ) == (18.3, 768, 294, 0, True, True)
    musc = preset("BF-C2DL-MuSC")
    assert (
        musc.diameter,
        musc.max_num_objects,
        musc.chunk_frames,
        musc.chunk_when_capped,
        musc.offload_video,
        musc.offload_state,
    ) == (32.0, 768, 100, 0, True, True)
    hela = preset("Fluo-N2DL-HeLa")
    assert (
        hela.diameter,
        hela.max_num_objects,
        hela.chunk_frames,
        hela.chunk_when_capped,
        hela.capped_pool,
    ) == (23.3, 768, 0, 441, 384)
    for name in PRESETS:
        preset(name).validate()
    with pytest.raises(KeyError):
        preset("nope")


def test_prompt_for_dataset_names():
    assert prompt_for("Fluo-N2DL-HeLa") == "nuclear"
    assert prompt_for("Fluo-C2DL-MSC") == "wholecell"
    assert prompt_for("DIC-C2DH-HeLa") == "wholecell"
    with pytest.raises(ValueError):
        prompt_for("mydata")
    with pytest.raises(ValueError):
        prompt_for("a-b-c")


def test_with_overrides_ignores_none():
    c = TrackingConfig(diameter=5.0).with_overrides(
        diameter=None, overlap=0.3, prompt=None
    )
    assert c.diameter == 5.0 and c.overlap == 0.3
    # only the applied keys count as the user's; user_set itself cannot be passed
    assert c.user_set == {"overlap"}
    assert c.with_overrides(max_num_objects=768).user_set == {
        "overlap",
        "max_num_objects",
    }
    with pytest.raises(TypeError, match="user_set"):
        c.with_overrides(user_set=frozenset({"diameter"}))


# ------------------------------------------------------------------ CLI -------------------
REQ = ["--output", "o", "--weights", "w", "--tracker-ckpt", "t"]


def parse(*argv):
    return build_parser().parse_args(list(argv))


def test_cli_requires_the_paths():
    with pytest.raises(SystemExit):
        parse("--input", "x")
    with pytest.raises(SystemExit):
        parse("--output", "o")
    # --tracker-ckpt is optional when --weights is an assembled checkpoint; --weights defaults to 'video'
    minimal = parse("--input", "x", "--output", "o")
    assert minimal.weights == "video" and minimal.tracker_ckpt is None
    a = parse("--input", "x", *REQ)
    assert (
        a.lineage_ckpt is None and a.backbone_ckpt is None and a.lineage_config is None
    )
    # None = not given: the dataset's setting (config.df_no_det_for)
    assert a.objects is True and a.df_no_det is None and a.strict_objects is False
    a = parse("--input", "x", *REQ, "--no-objects", "--df-no-det", "--strict-objects")
    assert a.objects is False and a.df_no_det is True and a.strict_objects is True
    assert parse("--input", "x", *REQ, "--no-df-no-det").df_no_det is False


def test_df_no_det_presets_are_the_two_brightfield_sets():
    from cellsam3.video.config import DF_NO_DET_PRESETS, df_no_det_for

    assert DF_NO_DET_PRESETS == {"BF-C2DL-HSC", "BF-C2DL-MuSC"} <= set(PRESETS)
    assert df_no_det_for("BF-C2DL-HSC") and df_no_det_for("BF-C2DL-MuSC")
    assert not df_no_det_for("Fluo-N2DL-HeLa")
    # without a preset (None, or a folder name that is not a preset) it is on
    assert df_no_det_for(None) and df_no_det_for("macrophages")
    assert df_no_det_for(None, False) is False and df_no_det_for("macrophages", False) is False
    assert df_no_det_for("BF-C2DL-HSC", False) is False  # the user's value wins
    assert df_no_det_for("Fluo-N2DL-HeLa", True) is True


def test_main_warns_but_exits_0_when_the_object_step_failed(
    tmp_path, monkeypatch, capsys
):
    failed = {"objects": {"mode": "failed", "stage": "lineage", "error": "E: x"}}
    monkeypatch.setattr("cellsam3.video.run.track", lambda *a, **k: failed)
    rep = tmp_path / "report.json"
    d = tmp_path / "mydata" / "01"
    d.mkdir(parents=True)
    rc = main(["--input", str(d), *REQ, "--diameter", "12", "--report", str(rep)])
    assert rc == 0
    err = capsys.readouterr().err
    assert "the object step failed at stage 'lineage' (E: x)" in err
    assert json.loads(rep.read_text())["report"]["objects"]["mode"] == "failed"


def test_cli_picks_a_preset_from_the_folder_layout(tmp_path):
    d = tmp_path / "BF-C2DL-HSC" / "02"
    d.mkdir(parents=True)
    cfg, ds = config_from_args(parse("--input", str(d), *REQ))
    assert (
        ds == "BF-C2DL-HSC"
        and cfg.diameter == 18.3
        and cfg.chunk_frames == 294
        and cfg.offload_video is True
        and cfg.offload_state is True
    )
    cfg, ds = config_from_args(
        parse("--input", str(d), "--dataset", "Fluo-N2DL-HeLa", *REQ)
    )
    assert ds == "Fluo-N2DL-HeLa" and cfg.diameter == 23.3


def test_cli_overrides_and_chunk_modes_replace_each_other(tmp_path):
    d = tmp_path / "Fluo-N2DL-HeLa" / "01"
    d.mkdir(parents=True)
    cfg, _ = config_from_args(parse("--input", str(d), "--diameter", "30", *REQ))
    assert cfg.diameter == 30.0 and cfg.chunk_when_capped == 441
    cfg, _ = config_from_args(parse("--input", str(d), "--chunk-frames", "200", *REQ))
    assert cfg.chunk_frames == 200 and cfg.chunk_when_capped == 0
    cfg, _ = config_from_args(
        parse(
            "--input",
            str(d.parent.parent / "BF-C2DL-MuSC" / "01"),
            "--chunk-when-capped",
            "100",
            *REQ,
        )
    )
    assert cfg.chunk_when_capped == 100 and cfg.chunk_frames == 0


def test_cli_unknown_dataset_takes_or_estimates_the_diameter(tmp_path):
    d = tmp_path / "mydata" / "01"
    d.mkdir(parents=True)
    cfg, _ = config_from_args(parse("--input", str(d), *REQ))
    assert cfg.diameter == 0.0  # estimated from the frames at run time
    with pytest.raises(ValueError, match="diameter"):
        config_from_args(parse("--input", str(d), "--diameter", "-3", *REQ))
    with pytest.raises(SystemExit):
        parse("--input", str(d), "--diameter", "big", *REQ)
    cfg, ds = config_from_args(
        parse("--input", str(d), "--diameter", "20", "--prompt", "nuclear", *REQ)
    )
    assert ds == "mydata" and cfg.prompt == "nuclear" and cfg.diameter == 20.0


def test_main_wires_arguments_into_track(tmp_path, monkeypatch):
    captured = {}

    def fake_track(inp, out, weights, cfg, lineage, **kw):
        captured.update(
            inp=inp, out=out, weights=weights, cfg=cfg, lineage=lineage, kw=kw
        )
        return {"ok": True}

    monkeypatch.setattr("cellsam3.video.run.track", fake_track)
    d = tmp_path / "PhC-C2DL-PSC" / "01"
    d.mkdir(parents=True)
    rep = tmp_path / "r" / "report.json"
    rc = main(
        [
            "--input",
            str(d),
            "--output",
            str(tmp_path / "RES"),
            "--weights",
            "det.pt",
            "--backbone-ckpt",
            "bb.pt",
            "--tracker-ckpt",
            "tr.pt",
            "--lineage-ckpt",
            "ln.pt",
            "--lineage-config",
            "cfg.json",
            "--df-no-det",
            "--work-dir",
            str(tmp_path / "w"),
            "--report",
            str(rep),
            "--max-num-objects",
            "512",
        ]
    )
    assert rc == 0
    assert captured["weights"] == Weights("det.pt", "bb.pt", "tr.pt", "ln.pt")
    assert captured["lineage"] == "cfg.json"
    assert captured["kw"]["objects"] is True and captured["kw"]["df_no_det"] is True
    assert captured["kw"]["strict_objects"] is False
    assert (
        captured["cfg"].diameter == 12.0 and captured["kw"]["dataset"] == "PhC-C2DL-PSC"
    )
    assert "work_dir" not in captured["kw"]  # accepted, but nothing uses it any more
    saved = json.loads(rep.read_text())
    cfg = captured["cfg"]
    assert saved["report"] == {"ok": True}
    assert saved["config"] == {**asdict(cfg), "user_set": sorted(cfg.user_set)}
    assert saved["config"]["user_set"] == ["max_num_objects"]  # flags the user gave


def test_help_runs_without_a_gpu_stack(capsys):
    with pytest.raises(SystemExit) as e:
        build_parser().parse_args(["--help"])
    assert e.value.code == 0
    assert "--lineage-ckpt" in capsys.readouterr().out


# ------------------------------------------------------------------ hygiene ---------------
def _hygiene_files():
    """The package sources, plus the README, the docs, the scripts and the tests."""
    repo = PKG_DIR.parent.parent
    pkg = [p for ext in ("*.py", "*.json") for p in sorted(PKG_DIR.parent.rglob(ext))]
    other = [
        repo / "README.md",
        *sorted((repo / "docs").rglob("*.md")),
        *sorted((repo / "scripts").glob("*.py")),
        *sorted((repo / "tests").glob("*.py")),
    ]
    return pkg, [p for p in other if p.is_file()]


def test_sources_are_free_of_internal_references():
    emoji = re.compile("[←-⇿☀-➿\U0001f000-\U0001faff⬀-⯿]")
    home_path = re.compile(r"/(?:home|Users)/[A-Za-z0-9_.-]+/")
    pkg, other = _hygiene_files()
    assert len(pkg) > 20 and len(other) > 20, (len(pkg), len(other))
    for p in [*pkg, *other]:
        text = p.read_text()
        assert not home_path.search(text), f"{p}: contains an absolute user home path"
        assert str(Path.home()) + "/" not in text, f"{p}: contains the local home path"
        if p in pkg:
            assert not emoji.search(text), f"{p}: contains an emoji or warning symbol"


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "4"])
def test_frame_batch_size_requires_positive_integer(value):
    with pytest.raises(ValueError, match="frame_batch_size"):
        TrackingConfig(frame_batch_size=value).validate()


@pytest.mark.parametrize("value", [0, 64, 1008])
def test_max_window_side_accepts_zero_or_at_least_64(value):
    cfg = TrackingConfig(max_window_side=value)
    cfg.validate()
    assert cfg.max_window_side == value


@pytest.mark.parametrize("value", [-1, 1, 63, 1008.0, True, "1008"])
def test_max_window_side_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="max_window_side"):
        TrackingConfig(max_window_side=value).validate()


@pytest.mark.parametrize("side", [512, 0])
def test_both_tracking_commands_accept_max_window_side(side):
    from cellsam3.video.run import build_movie_parser, movie_config_from_args

    argv = ["--input", "x", "--output", "o", "--max-window-side", str(side)]
    folder, _ = config_from_args(parse(*argv))
    movie = movie_config_from_args(build_movie_parser().parse_args(argv))
    for cfg in (folder, movie):
        assert cfg.max_window_side == side
        assert "max_window_side" in cfg.user_set


def test_both_tracking_commands_accept_frame_batch_size():
    from cellsam3.video.run import build_movie_parser, movie_config_from_args

    argv = ["--input", "x", "--output", "o", "--frame-batch-size", "4"]
    folder, _ = config_from_args(parse(*argv))
    movie = movie_config_from_args(build_movie_parser().parse_args(argv))
    for cfg in (folder, movie):
        assert cfg.frame_batch_size == 4
        assert "frame_batch_size" in cfg.user_set


@pytest.mark.parametrize("batch_size, fail", [(None, False), (4, False), (4, True)])
def test_frame_batch_size_inside_window_and_after_run(monkeypatch, batch_size, fail):
    import numpy as np

    from cellsam3.video import sequence

    demo = fk.FakeDemo(lambda f: [])
    demo.batched_grounding_batch_size, demo.postprocess_batch_size = 16, 8
    seen = []
    track_window = sequence.track_window

    def check_window(demo, *args, **kwargs):
        seen.append((demo.batched_grounding_batch_size, demo.postprocess_batch_size))
        if fail:
            raise RuntimeError("window failed")
        return track_window(demo, *args, **kwargs)

    monkeypatch.setattr(sequence, "track_window", check_window)
    monkeypatch.setattr(sequence, "gpu_budget_gib", lambda cfg: 0)
    cfg = TrackingConfig(diameter=2, auto_fit=False, frame_batch_size=batch_size)
    frames = [np.zeros((16, 16, 3), dtype="uint8")]
    if fail:
        with pytest.raises(RuntimeError, match="window failed"):
            sequence.run_sequence(demo, frames, cfg, "nuclear", verbose=False)
    else:
        sequence.run_sequence(demo, frames, cfg, "nuclear", verbose=False)
    assert seen == ([(batch_size, batch_size)] if batch_size else [(16, 8)])
    assert (demo.batched_grounding_batch_size, demo.postprocess_batch_size) == (16, 8)


def test_preserve_conditioning_cli_opt_in_and_default():
    from cellsam3.video.run import build_movie_parser, movie_config_from_args

    for args, expected in (([], False), (["--preserve-conditioning"], True)):
        argv = ["--input", "x", "--output", "o", *args]
        folder, _ = config_from_args(parse(*argv))
        movie = movie_config_from_args(build_movie_parser().parse_args(argv))
        for cfg in (folder, movie):
            assert cfg.preserve_conditioning is expected
            assert ("preserve_conditioning" in cfg.user_set) is expected


@pytest.mark.parametrize("movie", [False, True], ids=["track", "track-movie"])
def test_help_puts_the_everyday_flags_before_the_advanced_groups(movie):
    from cellsam3.video.run import build_movie_parser

    ap = build_movie_parser() if movie else build_parser()
    groups = {
        g.title: {o for a in g._group_actions for o in a.option_strings}
        for g in ap._action_groups
    }
    titles = list(groups)
    gpu = next(t for t in titles if t.startswith("advanced: GPU memory"))
    obj = next(t for t in titles if t.startswith("advanced: object step"))
    for flag in ("--weights", "--lineage-ckpt"):
        assert flag in groups["weights"]
    assert {"--diameter", "--prompt"} <= groups["tracking"]
    assert {"--max-num-objects", "--frame-batch-size", "--max-window-side",
            "--chunk-frames", "--chunk-when-capped", "--capped-pool"} <= groups[gpu]  # fmt: skip
    assert {"--no-objects", "--df-no-det", "--strict-objects", "--lineage-config"} <= groups[obj]
    assert ("--dataset" in groups[obj]) is (not movie)
    # the advanced groups come after the everyday ones in --help
    assert titles.index("tracking") < titles.index(gpu) < titles.index(obj)
