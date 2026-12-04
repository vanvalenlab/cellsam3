"""run_sequence / track_video / the folder runner end to end on synthetic sequences with a
stand-in predictor."""

import json
import logging
from dataclasses import replace

import numpy as np
import pytest
import test_tracking_fakes as fk
import tifffile
from test_tracking_fakes import ImageDemo

from cellsam3.video import TrackingConfig, Weights, fit, track_video
from cellsam3.video.frames import preprocess_grays, to_gray01
from cellsam3.video.run import track
from cellsam3.video.sequence import (
    gpu_budget_gib,
    prepare_model,
    run_sequence,
)
from cellsam3.video.window import plan_windows
from cellsam3.video.windowtrack import install_chunk_bound_fix

CFG = dict(diameter=12.0, prompt="nuclear", chunk_when_capped=0, reseed_every=0)


@pytest.fixture
def seq(tmp_path):
    d = tmp_path / "DS" / "01"
    fk.write_sequence(d, fk.blob_frames(30, divide_at=15))
    return d


@pytest.fixture(scope="module")
def frames():
    """The `seq` frames as the model sees them."""
    return preprocess_grays([to_gray01(f) for f in fk.blob_frames(30, divide_at=15)])


def parse(res):
    rows = [
        tuple(int(v) for v in ln.split())
        for ln in (res / "res_track.txt").read_text().splitlines()
    ]
    masks = [tifffile.imread(p) for p in sorted(res.glob("mask*.tif"))]
    return rows, masks


def test_run_sequence_returns_a_valid_volume(frames):
    masks, rows, rep = run_sequence(
        ImageDemo(), frames, TrackingConfig(**CFG), "nuclear", verbose=False
    )
    rows = [tuple(r) for r in rows.tolist()]
    assert len(masks) == 30 and rep["frames"] == 30 and rep["native"] == [128, 128]
    assert rep["plan"]["n_windows"] == 1 and rep["plan"]["side"] == 151
    # cell A all 30 frames, cell B all 30 frames (its tracker id continues into one daughter),
    # the other daughter is born at frame 15; parent column is 0 everywhere
    assert sorted((b, e) for _, b, e, _ in rows) == [(0, 29), (0, 29), (15, 29)]
    assert all(p == 0 for *_, p in rows)
    assert masks.shape == (30, 128, 128) and masks.dtype == np.int32
    assert rep["restarts_total"] == 0 and not rep["windows_empty"]
    assert rep["write"]["tracks_written"] == 3
    # masks land where the discs are
    assert masks[0][40, 30] != 0 and masks[0][90, 90] != 0 and masks[0][5, 5] == 0
    assert masks[29][90, 98] != 0 and masks[29][90, 98] != masks[29][90, 82]


def test_track_function_writes_to_an_empty_res(seq, tmp_path):
    out = tmp_path / "DS" / "01_RES"
    out.mkdir()
    rep = track(
        seq, out, Weights(), TrackingConfig(**CFG), demo=ImageDemo(), verbose=False
    )
    assert rep["output"] == {"dir": str(out), "masks": 30} and rep["digits"] == 3
    assert "total" in rep["seconds"] and "lineage" not in rep
    assert (out / "res_track.txt").exists()
    assert len(list(out.glob("mask*.tif"))) == 30


def test_track_pads_the_mask_numbers_like_the_input_names(tmp_path):
    d = tmp_path / "DS" / "01"
    d.mkdir(parents=True)
    for i, f in enumerate(fk.blob_frames(3)):
        tifffile.imwrite(d / f"t{i:04d}.tif", f)
    out = tmp_path / "res"
    rep = track(
        d, out, Weights(), TrackingConfig(**CFG), demo=ImageDemo(), verbose=False
    )
    assert rep["digits"] == 4
    assert sorted(p.name for p in out.glob("mask*.tif"))[0] == "mask0000.tif"


def test_prompt_comes_from_the_ctc_dataset_name(tmp_path):
    d = tmp_path / "Fluo-N2DL-HeLa" / "01"
    fk.write_sequence(d, fk.blob_frames(12))
    demo = ImageDemo()
    cfg = TrackingConfig(diameter=12.0, chunk_when_capped=0, reseed_every=0)
    rep = track(d, tmp_path / "a", Weights(), cfg, demo=demo, verbose=False)
    assert rep["prompt"] == "nuclear"  # N2D -> nuclei
    with pytest.raises(ValueError, match="prompt"):
        track(
            seq_with_name(tmp_path, "mydata"),
            tmp_path / "b",
            Weights(),
            cfg,
            demo=demo,
            verbose=False,
        )


def seq_with_name(tmp_path, name):
    d = tmp_path / name / "01"
    fk.write_sequence(d, fk.blob_frames(12))
    return d


def test_guards_refuse_before_tracking(frames, tmp_path):
    demo = ImageDemo()
    with pytest.raises(ValueError, match="diameter"):
        run_sequence(demo, frames, TrackingConfig(prompt="nuclear"), "nuclear")
    with pytest.raises(MemoryError, match="label store"):
        run_sequence(demo, frames, TrackingConfig(**CFG, max_store_gib=1e-6), "nuclear")
    # over the GPU budget: refused only with auto_fit off (on, the run is fitted; test_fit.py)
    with pytest.raises(MemoryError, match="GPU"):
        run_sequence(
            demo,
            frames,
            TrackingConfig(**CFG, max_gpu_gib=1e-9, auto_fit=False),
            "nuclear",
        )
    with pytest.raises(ValueError, match="no frames"):
        run_sequence(demo, [], TrackingConfig(**CFG), "nuclear")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        track(empty, tmp_path / "o", Weights(), TrackingConfig(**CFG), demo=demo)
    assert demo.n_init == 0  # nothing reached the model


def test_gpu_estimate_and_budget():
    cfg = TrackingConfig(diameter=10.0, max_gpu_gib=7.5)
    assert gpu_budget_gib(cfg) == fit.gpu_budget_gib(cfg) == 7.5
    # the calibrated estimate (2026-10-23): a floor plus a term per frame of one pass; it
    # reproduces a measured long-pass anchor (68.4 GiB at 1764 frames) within 2%,
    # and chunking caps the frames per pass
    big = TrackingConfig(diameter=10.0, max_num_objects=768)
    assert fit.estimate_window_gib(big, 1764, 243) == pytest.approx(
        fit.BASE_GIB + fit.FRAME_GIB * 1764
    )
    assert fit.estimate_window_gib(big, 1764, 243) == pytest.approx(68.4, rel=0.02)
    chunked = TrackingConfig(
        diameter=10.0, max_num_objects=768, chunk_frames=441, chunk_when_capped=0
    )
    assert fit.estimate_window_gib(chunked, 1764, 243) == pytest.approx(
        fit.BASE_GIB + fit.FRAME_GIB * 441
    )
    assert fit.estimate_window_gib(chunked, 100, 243) == pytest.approx(
        fit.BASE_GIB + fit.FRAME_GIB * 100
    )


def test_capped_window_is_retracked_in_chunks_and_the_pool_restored(frames):
    demo = ImageDemo()  # built with the default pool of 768
    # run_sequence runs at the config's pool: the window mints 3 local ids -> pool 2 "full"
    cfg = TrackingConfig(
        **{**CFG, "chunk_when_capped": 10}, capped_pool=5, max_num_objects=2
    )
    _, rows, rep = run_sequence(demo, frames, cfg, "nuclear", verbose=False)
    assert rep["capped_windows"] == [0]
    assert demo.max_num_objects == 768
    # first pass is one 30-frame propagation, the re-track uses 10-frame chunks
    assert (1, 0, 30) in demo.propagations
    assert [p[2] for p in demo.propagations if p[0] > 1] == [10, 10, 10]
    assert len(rows) >= 3


def test_uncapped_window_keeps_the_single_pass(frames):
    demo = ImageDemo()
    cfg = TrackingConfig(**{**CFG, "chunk_when_capped": 10}, capped_pool=5)
    _, _, rep = run_sequence(demo, frames, cfg, "nuclear", verbose=False)
    assert rep["capped_windows"] == [] and demo.propagations == [(1, 0, 30)]


class RefusingDemo(ImageDemo):
    """`ImageDemo` whose tracker logs one pool refusal per propagation, as SAM 3 does when its
    object pool is full. `pools` is the model's pool at each propagation."""

    def __init__(self):
        super().__init__()
        self.pools = []

    def propagate_in_video(self, state, start_frame_idx, max_frame_num_to_track):
        self.pools.append(self.max_num_objects)
        logging.getLogger("sam3.model.sam3_multiplex_tracking").warning(
            "cannot add a new object: the object pool is full"
        )
        return super().propagate_in_video(
            state, start_frame_idx, max_frame_num_to_track
        )


def test_capped_retrack_is_skipped_at_a_pool_of_384(frames, capsys):
    # a pool of 384 equals the default capped_pool; a window that logs a refusal would be
    # re-tracked in one 441-frame chunk at pool 384 -- the 30-frame pass again
    side = plan_windows(128, 128, 12.0).side
    base = TrackingConfig(diameter=12.0, prompt="nuclear", reseed_every=0)
    cfg = replace(
        base,
        max_num_objects=384,
        max_gpu_gib=fit.estimate_window_gib(base, 30, side),  # fits: no lever
    )
    demo = RefusingDemo()
    prepare_model(demo, cfg)  # installs the pool-cap counter
    _, rows, rep = run_sequence(demo, frames, cfg, "nuclear", verbose=False)
    assert rep["fit"]["levers"] == []
    assert demo.pools == [384] and demo.max_num_objects == 768  # restored after
    assert demo.n_init == 1 and demo.propagations == [(1, 0, 30)]  # tracked once
    assert rep["capped_windows"] == [0] and len(rows) == 3
    out = capsys.readouterr().out
    assert "win   0: pool capped -- minted 3 local ids at pool 384" in out
    assert "not re-tracked: chunks of 441 at pool 384 repeat this 30-frame pass" in out


@pytest.mark.parametrize("pool, capped_pool, n_init", [(3, 3, 1), (2, 5, 2)])
def test_capped_retrack_runs_only_when_it_changes_the_pass(
    frames, capsys, pool, capped_pool, n_init
):
    # one 441-frame chunk covers the 30-frame movie: at the same pool the re-track repeats the
    # first pass and is skipped; a larger pool can hold more objects, so that re-track runs
    demo = ImageDemo()
    cfg = TrackingConfig(
        **{**CFG, "chunk_when_capped": 441},
        max_num_objects=pool,
        capped_pool=capped_pool,
    )
    _, _, rep = run_sequence(demo, frames, cfg, "nuclear", verbose=False)
    assert rep["capped_windows"] == [0]  # 3 local ids fill a pool of 2 or 3
    assert demo.n_init == n_init and [p[2] for p in demo.propagations] == [30] * n_init
    assert ("not re-tracked" in capsys.readouterr().out) == (n_init == 1)
    assert demo.max_num_objects == 768


def test_refusals_logged_before_the_run_are_not_charged_to_window_0(frames):
    import logging

    from cellsam3.video.windowtrack import install_cap_counter

    # a pool refusal logged before run_sequence (e.g. during a diameter probe) must not
    # count as window 0's and force a capped re-track of a window that never filled its pool
    install_cap_counter()
    logging.getLogger("sam3.model.sam3_multiplex_tracking").warning(
        "cannot add a new object: the object pool is full"
    )
    demo = ImageDemo()
    cfg = TrackingConfig(**{**CFG, "chunk_when_capped": 10}, capped_pool=5)
    _, _, rep = run_sequence(demo, frames, cfg, "nuclear", verbose=False)
    assert rep["capped_windows"] == [] and demo.propagations == [(1, 0, 30)]


def test_chunk_frames_mode(frames):
    demo = ImageDemo()
    cfg = TrackingConfig(**CFG, chunk_frames=12)
    _, rows, _ = run_sequence(demo, frames, cfg, "nuclear", verbose=False)
    assert [(p[1], p[2]) for p in demo.propagations] == [(0, 12), (0, 12), (0, 6)]
    rows = [tuple(r) for r in rows.tolist()]
    # identities survive the seams, so still three tracks
    assert sorted((b, e) for _, b, e, _ in rows) == [(0, 29), (0, 29), (15, 29)]


def test_prepare_model_always_installs_the_chunk_fix():
    class Det:
        def run_backbone_and_detection(self, **k):
            return k

    # the chunk fix goes on every model (an OOM retry chunks any window); the cap counter
    # only when the capped re-track is on
    d = Det()
    orig = d.run_backbone_and_detection
    notes = prepare_model(d, TrackingConfig(diameter=1, chunk_when_capped=0))
    assert notes == ["chunk bound fix on"] and d.run_backbone_and_detection != orig
    d = Det()
    notes = prepare_model(d, TrackingConfig(diameter=1, chunk_when_capped=10))
    assert notes == ["chunk bound fix on", "pool-cap counter on"]


def test_chunk_bound_fix_widens_by_one_and_clips_to_the_video():
    seen = []

    class Det:
        def run_backbone_and_detection(self, **k):
            seen.append(dict(k["feature_cache"]["tracking_bounds"]))

    d = Det()
    install_chunk_bound_fix(d)
    tb = {"max_frame_num_to_track": 10, "propagate_in_video_start_frame_idx": 20}
    d.run_backbone_and_detection(feature_cache={"tracking_bounds": tb}, num_frames=100)
    assert seen[-1]["max_frame_num_to_track"] == 11
    tb = {"max_frame_num_to_track": 10, "propagate_in_video_start_frame_idx": 20}
    d.run_backbone_and_detection(feature_cache={"tracking_bounds": tb}, num_frames=30)
    assert seen[-1]["max_frame_num_to_track"] == 10  # 30 - 20: clipped, not 11
    # widened once per propagation call
    d.run_backbone_and_detection(feature_cache={"tracking_bounds": tb}, num_frames=100)
    assert seen[-1]["max_frame_num_to_track"] == 10


def test_report_is_json_serialisable(frames):
    _, _, rep = run_sequence(
        ImageDemo(), frames, TrackingConfig(**CFG), "nuclear", verbose=False
    )
    json.dumps(rep, default=str)


# ------------------------------------------------------------------ array API -------------
def test_to_gray01_dtype_rules():
    assert to_gray01(np.full((2, 2), 255, np.uint8)).max() == 1.0
    assert to_gray01(np.full((2, 2), 65535, np.uint16)).max() == 1.0
    assert to_gray01(np.full((2, 2), 32767, np.int16)).max() == 1.0
    g = to_gray01(np.full((2, 2), 0.5, np.float64))  # float in [0, 1]: left alone
    assert g.dtype == np.float32 and g.max() == 0.5
    assert to_gray01(np.full((2, 2), 127.5, np.float32)).max() == 0.5  # /255
    assert to_gray01(np.full((2, 2), 6553.5, np.float32)).max() == pytest.approx(0.1)
    with pytest.raises(ValueError, match="2D"):
        to_gray01(np.zeros((2, 2, 3), np.uint8))


def test_read_gray01_keeps_the_first_channel_of_a_file(tmp_path):
    from PIL import Image

    from cellsam3.video.frames import read_gray01

    rgb = np.zeros((4, 4, 3), np.uint8)
    rgb[..., 0] = 51
    Image.fromarray(rgb).save(tmp_path / "t000.tif")
    assert read_gray01(tmp_path / "t000.tif").max() == pytest.approx(0.2)


def test_track_video_matches_the_folder_runner(seq, tmp_path):
    blobs = fk.blob_frames(30, divide_at=15)
    res = tmp_path / "res"
    track(seq, res, Weights(), TrackingConfig(**CFG), demo=ImageDemo(), verbose=False)
    rows, masks = parse(res)
    for frames_in in (
        np.stack(blobs),
        blobs,
        [b.astype(np.float32) / 65535 for b in blobs],
    ):
        out = track_video(
            ImageDemo(), frames_in, config=TrackingConfig(**CFG), verbose=False
        )
        assert [tuple(r) for r in out.rows.tolist()] == rows
        assert (out.labels == np.stack(masks)).all()
    assert out.n_frames == 30 and out.n_tracks == 3 and out.tracks[1] == (0, 29)
    assert set(out.parents.values()) == {0} and "TrackedVideo(frames=30" in repr(out)
    assert "total" in out.report["seconds"]


def test_track_video_arguments():
    blobs = fk.blob_frames(12)
    demo = ImageDemo()
    kw = dict(chunk_when_capped=0, reseed_every=0, verbose=False)
    with pytest.raises(ValueError, match="2D"):
        track_video(
            demo,
            [np.zeros((128, 128, 3), "uint16")],
            cell_diameter=12.0,
            text_prompt="nuclear",
            **kw,
        )
    # no diameter -> estimated from the frames: see test_scale.py
    with pytest.raises(ValueError, match="text_prompt"):
        track_video(demo, blobs, cell_diameter=12.0, **kw)
    with pytest.raises(ValueError, match="not both"):
        track_video(demo, blobs, preset="PhC-C2DL-PSC", config=TrackingConfig(), **kw)
    with pytest.raises(ValueError, match="no frames"):
        track_video(demo, [], cell_diameter=12.0, text_prompt="nuclear", **kw)
    assert demo.n_init == 0  # nothing reached the model
    # a CTC preset gives the diameter and implies the prompt; keywords override it
    out = track_video(demo, blobs, preset="Fluo-N2DL-HeLa", cell_diameter=12.0, **kw)
    assert out.report["prompt"] == "nuclear" and out.n_tracks == 2
    out = track_video(
        ImageDemo(),
        blobs,
        cell_diameter=12.0,
        text_prompt="nuclear",
        limit_frames=5,
        **kw,
    )
    assert out.labels.shape == (5, 128, 128)


def test_track_video_runs_at_the_config_pool_and_restores_the_model(seq):
    class PoolDemo(ImageDemo):
        def init_state(self, resource_path, offload_video_to_cpu=False):
            self.seen_pool = self.max_num_objects
            return super().init_state(resource_path, offload_video_to_cpu)

    demo = PoolDemo()  # built with the default pool of 768
    frames = fk.blob_frames(30, divide_at=15)
    track_video(
        demo, frames, config=TrackingConfig(**CFG, max_num_objects=384), verbose=False
    )
    assert demo.seen_pool == 384 and demo.max_num_objects == 768


# ------------------------------------------- frame order, df_no_det default, object failure --
def test_unpadded_frame_names_are_refused_before_the_model(tmp_path):
    # t1, t10, t2 in name order (the tracker's) is not the time order t1, t2, t10
    d = tmp_path / "DS" / "01"
    d.mkdir(parents=True)
    for n, f in zip((1, 2, 10), fk.blob_frames(3)):
        tifffile.imwrite(d / f"t{n}.tif", f)
    with pytest.raises(ValueError, match=r"t10\.tif before t2\.tif"):
        # demo=None: the check comes before the model build, so no model is needed
        track(d, tmp_path / "o", Weights(), TrackingConfig(**CFG), verbose=False)


def test_the_tracker_and_the_object_step_read_one_list_of_files(tmp_path, monkeypatch):
    import cellsam3.video.api as api

    d = tmp_path / "DS" / "01"
    d.mkdir(parents=True)
    imgs = fk.blob_frames(5)
    for n, f in zip((1, 2, 3, 7, 12), imgs):  # padded, with gaps
        tifffile.imwrite(d / f"t{n:03d}.tif", f)
    seen = {}
    real = api._track

    def spy(demo, prepared, raw, *a, **kw):
        seen["n_prepared"] = len(prepared)
        seen["raw"] = [raw[t] for t in range(len(raw))]
        return real(demo, prepared, raw, *a, **kw)

    monkeypatch.setattr(api, "_track", spy)
    cfg = TrackingConfig(**CFG, limit_frames=4)
    track(d, tmp_path / "o", Weights(), cfg, demo=ImageDemo(), verbose=False)
    assert seen["n_prepared"] == len(seen["raw"]) == 4
    for t in range(4):
        np.testing.assert_array_equal(seen["raw"][t], imgs[t].astype(np.float32))


def _spy_df_no_det(monkeypatch):
    import cellsam3.video.api as api

    seen = []
    real = api._track

    def spy(*a, **kw):
        seen.append(kw["df_no_det"])
        return real(*a, **kw)

    monkeypatch.setattr(api, "_track", spy)
    return seen


@pytest.mark.parametrize(
    "name, given, expected",
    [
        ("BF-C2DL-HSC", None, True),
        ("BF-C2DL-MuSC", None, True),
        ("BF-C2DL-HSC", False, False),
        ("Fluo-N2DL-HeLa", None, False),
        ("Fluo-N2DL-HeLa", True, True),
    ],
)
def test_df_no_det_follows_the_preset_unless_given(
    tmp_path, monkeypatch, name, given, expected
):
    seen = _spy_df_no_det(monkeypatch)
    frames = np.stack(fk.blob_frames(4))
    kw = {} if given is None else {"df_no_det": given}
    r = track_video(
        ImageDemo(), frames, preset=name, cell_diameter=12.0, verbose=False,
        chunk_frames=0, chunk_when_capped=0, reseed_every=0, **kw,
    )  # fmt: skip
    assert seen[-1] is expected
    assert r.report["objects"]["df_no_det"] is expected
    # the folder runner: the dataset name (here from the folder layout) gives the default
    d = tmp_path / name / "01"
    fk.write_sequence(d, fk.blob_frames(4))
    cfg = TrackingConfig(diameter=12.0, chunk_when_capped=0, reseed_every=0)
    track(d, tmp_path / "o", Weights(), cfg, demo=ImageDemo(), verbose=False, **kw)
    assert seen[-1] is expected


@pytest.mark.parametrize("given, expected", [(None, True), (False, False)])
def test_df_no_det_is_on_without_a_preset_unless_given(
    tmp_path, monkeypatch, given, expected
):
    seen = _spy_df_no_det(monkeypatch)
    frames = np.stack(fk.blob_frames(4))
    kw = {} if given is None else {"df_no_det": given}
    r = track_video(
        ImageDemo(), frames, text_prompt="nuclear", cell_diameter=12.0, verbose=False,
        chunk_frames=0, chunk_when_capped=0, reseed_every=0, **kw,
    )  # fmt: skip
    assert seen[-1] is expected
    assert r.report["objects"]["df_no_det"] is expected
    # the folder runner: a parent folder name that is not a preset is no preset
    d = tmp_path / "macrophages" / "01"
    fk.write_sequence(d, fk.blob_frames(4))
    cfg = TrackingConfig(diameter=12.0, prompt="nuclear", chunk_when_capped=0, reseed_every=0)
    track(d, tmp_path / "o", Weights(), cfg, demo=ImageDemo(), verbose=False, **kw)
    assert seen[-1] is expected


def test_track_movie_has_no_preset_so_df_no_det_is_on(tmp_path, monkeypatch):
    from cellsam3.video.run import track_movie

    seen = _spy_df_no_det(monkeypatch)
    movie = tmp_path / "m.tif"
    tifffile.imwrite(movie, np.stack(fk.blob_frames(6)))
    track_movie(
        movie, tmp_path / "out", Weights(), TrackingConfig(**CFG), demo=ImageDemo(),
        verbose=False,
    )  # fmt: skip
    assert seen == [True]


def test_an_object_step_error_keeps_the_tracker_labels(tmp_path, monkeypatch, capsys):
    from test_detections import DetDemo

    from cellsam3.video import objects as ob

    frames = np.stack(fk.blob_frames(8))
    cfg = TrackingConfig(**CFG)
    trk = track_video(DetDemo(), frames, config=cfg, objects=False, verbose=False)

    def boom(*a, **k):
        raise RuntimeError("plain DF broke")

    monkeypatch.setattr(ob, "plain_df", boom)
    r = track_video(DetDemo(), frames, config=cfg, verbose=False)
    o = r.report["objects"]
    assert o["mode"] == "failed" and o["stage"] == "plain_df"
    assert o["error"] == "RuntimeError: plain DF broke"
    np.testing.assert_array_equal(r.labels, trk.labels)
    np.testing.assert_array_equal(r.rows, trk.rows)
    assert "WARNING: object step failed at stage 'plain_df'" in capsys.readouterr().out
    json.dumps(r.report, default=str)
    with pytest.raises(RuntimeError, match="plain DF broke"):
        track_video(DetDemo(), frames, config=cfg, verbose=False, strict_objects=True)
    # the folder runner writes the tracker RES and returns the report with the failure
    d = tmp_path / "DS" / "01"
    fk.write_sequence(d, fk.blob_frames(8))
    out = tmp_path / "RES"
    rep = track(d, out, Weights(), cfg, demo=DetDemo(), verbose=False)
    assert rep["objects"]["mode"] == "failed"
    rows, masks = parse(out)
    np.testing.assert_array_equal(np.stack(masks), trk.labels)
    assert rows == [tuple(x) for x in trk.rows.tolist()]


@pytest.mark.parametrize("recover", [True, False])
def test_track_video_reports_no_points_on_nonempty_frames(recover):
    # Both cells stay visible. Inject the multiplex propagation error independently
    # of the image content, either once or on every remaining re-seeding attempt.
    class Demo(ImageDemo):
        def propagate_in_video(self, state, start_frame_idx, max_frame_num_to_track):
            if not recover and start_frame_idx >= 3:
                raise RuntimeError("No points are provided; please add points first")
            return super().propagate_in_video(
                state, start_frame_idx, max_frame_num_to_track
            )

    result = track_video(
        Demo(lose_at={3}),
        fk.blob_frames(8),
        config=TrackingConfig(**CFG, bridge_max_gap=0),
        objects=False,
        verbose=False,
    )
    assert result.labels[:3, 90, 90].all()
    assert result.report["restarts_total"] == int(recover)
    if recover:
        assert result.report["windows_truncated"] == []
        assert result.labels[3:, 90, 90].all()
        assert result.labels[2, 90, 90] != result.labels[3, 90, 90]
    else:
        assert result.report["windows_truncated"] == [{"index": 0, "after_frame": 2}]
        assert not result.labels[3:].any()


def test_other_multiplex_propagation_errors_surface():
    class BrokenDemo(ImageDemo):
        def propagate_in_video(self, *args, **kwargs):
            yield next(super().propagate_in_video(*args, **kwargs))
            raise RuntimeError("unexpected tracker failure")

    with pytest.raises(RuntimeError, match="unexpected tracker failure"):
        track_video(
            BrokenDemo(),
            fk.blob_frames(4),
            config=TrackingConfig(**CFG),
            objects=False,
            verbose=False,
        )


# --------------------------- Phase 1 working-resolution scaling & density forwarding --


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return inter / union if union else 0.0


def _large_dividing_movie(
    n_frames: int,
    size: int,
    divide_at: int,
    *,
    cell_a_start: tuple[float, float],
    cell_a_step: float,
    r_a: float,
    mother_pos: tuple[float, float],
    r_mother: float,
    daughter_sep: float,
    r_daughter: float,
) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
    """Synthetic uint16 movie + per-frame native ground-truth instance masks."""
    frames = np.full((n_frames, size, size), 100, dtype=np.uint16)
    gt_per_frame: list[dict[str, np.ndarray]] = []
    ay0, ax0 = cell_a_start
    my, mx = mother_pos
    for t in range(n_frames):
        gt: dict[str, np.ndarray] = {}
        ma = fk.disc(size, ay0, ax0 + cell_a_step * t, r_a)
        frames[t][ma] = 3000
        gt["a"] = ma
        if t < divide_at:
            mm = fk.disc(size, my, mx, r_mother)
            frames[t][mm] = 3000
            gt["mother"] = mm
        else:
            ml = fk.disc(size, my, mx - daughter_sep, r_daughter)
            mr = fk.disc(size, my, mx + daughter_sep, r_daughter)
            frames[t][ml] = 3000
            frames[t][mr] = 3000
            gt["d_left"] = ml
            gt["d_right"] = mr
        gt_per_frame.append(gt)
    return frames, gt_per_frame


def _assert_gt_masks_matched(
    labels: np.ndarray,
    gt_per_frame: list[dict[str, np.ndarray]],
    min_iou: float = 0.90,
) -> dict[str, list[int]]:
    """Assert every native GT disc on every frame matches a distinct predicted label > min_iou."""
    matched: dict[str, list[int]] = {}
    for t, gt in enumerate(gt_per_frame):
        used: set[int] = set()
        for name, gt_mask in gt.items():
            cy, cx = (int(round(v.mean())) for v in np.nonzero(gt_mask))
            lab = int(labels[t, cy, cx])
            assert lab > 0, f"frame {t} {name}: background at center {(cy, cx)}"
            assert lab not in used, f"frame {t} {name}: label {lab} merged two GT discs"
            used.add(lab)
            iou = _mask_iou(labels[t] == lab, gt_mask)
            assert iou > min_iou, f"frame {t} {name}: IoU {iou:.4f} <= {min_iou}"
            matched.setdefault(name, []).append(lab)
    return matched


def test_large_cell_default_cap_and_hybrid_lineage_end_to_end(tmp_path):
    """4 frames of 1400 x 1400 with cell_diameter=160 (native side 2016 > 1008):
    checks default max_window_side=1008 vs uncapped max_window_side=0, report metadata,
    mask IoU > 0.90, and objects=False vs objects=True (DetDemo + random bundle hybrid lineage)."""
    from lineage_bundle import make_random_bundle
    from test_detections import DetDemo

    from cellsam3.video.lineage.candidates import load_config

    class SizeRecordingDetDemo(DetDemo):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.init_sizes: list[tuple[int, int]] = []

        def init_state(self, resource_path, offload_video_to_cpu=False):
            self.init_sizes.extend(img.size for img in resource_path)
            return super().init_state(resource_path, offload_video_to_cpu)

    T, H, W = 4, 1400, 1400
    frames, gt = _large_dividing_movie(
        T,
        H,
        divide_at=2,
        cell_a_start=(220.0, 200.0),
        cell_a_step=16.0,
        r_a=80.0,
        mother_pos=(1080.0, 1050.0),
        r_mother=80.0,
        daughter_sep=76.0,
        r_daughter=56.0,
    )
    base_kw = dict(
        cell_diameter=160.0,
        text_prompt="nuclear",
        chunk_when_capped=0,
        reseed_every=0,
        verbose=False,
    )

    # 1. Capped default (max_window_side=1008) with objects=False
    demo_trk = SizeRecordingDetDemo()
    trk = track_video(demo_trk, frames, objects=False, **base_kw)
    assert demo_trk.init_sizes and all(
        max(sz) <= 1008 for sz in demo_trk.init_sizes
    )
    assert trk.labels.shape == (T, H, W) and trk.labels.dtype == np.int32
    assert trk.report["native"] == [H, W]
    assert trk.report["plan"]["side"] <= 1008
    assert trk.report["plan"]["native_side"] == 2016 > 1008
    assert 0.0 < trk.report["plan"]["work_zoom"] < 1.0
    assert trk.n_tracks == 3 and (trk.rows[:, 3] == 0).all()
    assert sorted((b, e) for _, b, e, _ in trk.rows.tolist()) == [
        (0, 3),
        (0, 3),
        (2, 3),
    ]
    matched_trk = _assert_gt_masks_matched(trk.labels, gt, min_iou=0.90)
    assert len(set(matched_trk["a"])) == 1
    assert len(set(matched_trk["d_right"])) == 1

    # 2. Uncapped (max_window_side=0) passes native 2016 x 2016 images to demo.init_state
    demo_uncapped = SizeRecordingDetDemo()
    uncapped = track_video(
        demo_uncapped, frames, objects=False, max_window_side=0, **base_kw
    )
    assert demo_uncapped.init_sizes and all(
        sz == (2016, 2016) for sz in demo_uncapped.init_sizes
    )
    assert uncapped.report["plan"]["side"] == 2016
    assert "work_zoom" not in uncapped.report["plan"]
    assert "native_side" not in uncapped.report["plan"]
    assert uncapped.labels.shape == (T, H, W)
    _assert_gt_masks_matched(uncapped.labels, gt, min_iou=0.90)

    # 3. Capped default with objects=True + DetDemo + lineage_bundle.make_random_bundle hybrid lineage
    lc = json.loads(json.dumps(load_config()))
    lc["decode"]["event_bias"] = -10.0  # ensure the candidate division split is chosen
    bundle_path = tmp_path / "lineage_bundle.pt"
    make_random_bundle(bundle_path, lc["cand"], seed=0)

    demo_hyb = SizeRecordingDetDemo()
    hyb = track_video(
        demo_hyb,
        frames,
        objects=True,
        lineage=str(bundle_path),
        lineage_config=lc,
        **base_kw,
    )
    assert demo_hyb.init_sizes and all(
        max(sz) <= 1008 for sz in demo_hyb.init_sizes
    )
    assert hyb.labels.shape == (T, H, W) and hyb.labels.dtype == np.int32
    assert hyb.report["native"] == [H, W]
    assert hyb.report["plan"]["side"] <= 1008
    assert hyb.report["plan"]["native_side"] == 2016 > 1008
    assert 0.0 < hyb.report["plan"]["work_zoom"] < 1.0
    assert hyb.report["objects"]["mode"] == "hybrid"
    assert hyb.report["objects"]["output"]["n_dividing_parents"] == 1
    assert hyb.n_tracks == 4
    div_rows = [tuple(r) for r in hyb.rows.tolist() if r[3] > 0]
    assert len(div_rows) == 2
    mother_ids = {r[3] for r in div_rows}
    assert len(mother_ids) == 1
    (mother_id,) = mother_ids
    assert hyb.tracks[mother_id] == (0, 1) and hyb.parents[mother_id] == 0
    for d_lab, b, e, par in div_rows:
        assert (b, e, par) == (2, 3, mother_id)
    matched_hyb = _assert_gt_masks_matched(hyb.labels, gt, min_iou=0.90)
    assert set(matched_hyb["mother"]) == {mother_id}
    assert len(set(matched_hyb["d_left"])) == 1
    assert len(set(matched_hyb["d_right"])) == 1
    assert {matched_hyb["d_left"][0], matched_hyb["d_right"][0]} == {
        r[0] for r in div_rows
    }


def test_large_cell_multiwindow_fallback_and_capture_upsampling(monkeypatch):
    """6 frames of 600 x 600 with cell_diameter=40 (native side 504 > 256) and max_window_side=256:
    verifies multi-window capped crops, strict_objects=False fallback upsampling to native (T, H, W),
    and direct run_sequence(..., capture={'keep_shards': True}) native shard/plan geometry."""
    from test_detections import DetDemo

    from cellsam3.video import detections as dt
    from cellsam3.video import objects as ob

    class SizeRecordingDetDemo(DetDemo):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.init_sizes: list[tuple[int, int]] = []

        def init_state(self, resource_path, offload_video_to_cpu=False):
            self.init_sizes.extend(img.size for img in resource_path)
            return super().init_state(resource_path, offload_video_to_cpu)

    T, H, W = 6, 600, 600
    frames, gt = _large_dividing_movie(
        T,
        H,
        divide_at=3,
        cell_a_start=(90.0, 90.0),
        cell_a_step=12.0,
        r_a=22.0,
        mother_pos=(460.0, 440.0),
        r_mother=26.0,
        daughter_sep=28.0,
        r_daughter=20.0,
    )
    cfg = TrackingConfig(
        diameter=40.0,
        prompt="nuclear",
        max_window_side=256,
        chunk_when_capped=0,
        reseed_every=0,
    )

    # 1. Tracker baseline across 4 overlapping 256x256 working windows
    demo_trk = SizeRecordingDetDemo()
    trk = track_video(demo_trk, frames, config=cfg, objects=False, verbose=False)
    assert trk.report["plan"]["n_windows"] == 4
    assert trk.report["plan"]["side"] <= 256
    assert trk.report["plan"]["native_side"] == 504 > 256
    assert 0.0 < trk.report["plan"]["work_zoom"] < 1.0
    assert demo_trk.init_sizes and all(
        max(sz) <= 256 for sz in demo_trk.init_sizes
    )
    assert trk.labels.shape == (T, H, W)
    _assert_gt_masks_matched(trk.labels, gt, min_iou=0.90)

    # 2. Direct run_sequence(..., capture={"keep_shards": True}) upsamples shards & plan to native
    prep = preprocess_grays([to_gray01(f) for f in frames])
    cap = {"keep_shards": True}
    seq_demo = SizeRecordingDetDemo()
    prepare_model(seq_demo, cfg)
    seq_labels, seq_rows, seq_rep = run_sequence(
        seq_demo, prep, cfg, "nuclear", verbose=False, capture=cap
    )
    assert seq_demo.init_sizes and all(max(sz) <= 256 for sz in seq_demo.init_sizes)
    assert seq_labels.shape == (T, H, W)
    np.testing.assert_array_equal(seq_labels, trk.labels)
    np.testing.assert_array_equal(seq_rows, trk.rows)
    assert seq_rep["native"] == [H, W]
    assert cap["native_shape"] == (H, W) and 0.0 < cap["work_zoom"] < 1.0
    native_plan = plan_windows(H, W, 40.0, target=cfg.target, overlap=cfg.overlap)
    assert cap["plan"] == native_plan
    assert cap["plan"].native_h == H and cap["plan"].native_w == W
    assert cap["plan"].side == 504
    assert len(cap["shards"]) == native_plan.n_windows == 4
    for sh, nw in zip(cap["shards"], native_plan.windows):
        assert sh.window == nw
        assert sh.labels.shape == (T, nw.side, nw.side)
        assert sh.dets is not None and sh.dets.shape == (T, nw.side, nw.side)
    det_maps = dt.detection_maps(
        [(s.window, s.dets) for s in cap["shards"]], H, W, T
    )
    assert det_maps.shape == (T, H, W) and det_maps.any()

    # 3. Object step failure (strict_objects=False) under work_zoom < 1.0 STILL upsamples fallback
    def boom(*a, **k):
        raise RuntimeError("plain DF broke at work scale")

    monkeypatch.setattr(ob, "plain_df", boom)
    fallback = track_video(
        SizeRecordingDetDemo(),
        frames,
        config=cfg,
        objects=True,
        strict_objects=False,
        verbose=False,
    )
    assert fallback.report["objects"]["mode"] == "failed"
    assert fallback.report["objects"]["stage"] == "plain_df"
    assert fallback.labels.shape == (T, H, W)
    np.testing.assert_array_equal(fallback.labels, trk.labels)
    np.testing.assert_array_equal(fallback.rows, trk.rows)

    with pytest.raises(RuntimeError, match="plain DF broke at work scale"):
        track_video(
            SizeRecordingDetDemo(),
            frames,
            config=cfg,
            objects=True,
            strict_objects=True,
            verbose=False,
        )


def test_track_video_auto_diameter_forwards_max_per_window_to_fit_config(monkeypatch):
    """track_video with automatic diameter (cell_diameter=None and cell_diameter=0) forwards
    est.max_per_window into fit_config(..., objects_per_window=...)."""
    import cellsam3.video.sequence as seq_mod

    H = W = 512
    centers = (110, 256, 402)
    frame = np.full((H, W), 100, dtype=np.uint16)
    for cy in centers:
        for cx in centers:
            frame[fk.disc(H, cy, cx, 16)] = 3000
    frames = np.stack([frame, frame])

    seen_objects_per_window: list[float | None] = []
    real_fit_config = fit.fit_config

    def spy_fit_config(*args, **kwargs):
        seen_objects_per_window.append(kwargs.get("objects_per_window"))
        return real_fit_config(*args, **kwargs)

    monkeypatch.setattr(seq_mod, "fit_config", spy_fit_config)

    for cell_diam in (None, 0):
        res = track_video(
            ImageDemo(),
            frames,
            cell_diameter=cell_diam,
            text_prompt="nuclear",
            objects=False,
            chunk_when_capped=0,
            reseed_every=0,
            verbose=False,
        )
        est_max = res.report["scale"]["max_per_window"]
        assert est_max == 9
        assert seen_objects_per_window[-1] == pytest.approx(float(est_max))
    assert len(seen_objects_per_window) == 2

