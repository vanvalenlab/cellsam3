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

from cellsam3.video import LineageConfig, TrackingConfig, Weights, fit, track_video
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


def test_track_function_replaces_the_res(seq, tmp_path):
    out = tmp_path / "DS" / "01_RES"
    out.mkdir()
    (out / "old.txt").write_text("x")
    rep = track(
        seq, out, Weights(), TrackingConfig(**CFG), demo=ImageDemo(), verbose=False
    )
    assert not (out / "old.txt").exists()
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
    # reproduces the training repo's long-pass anchor (68.4 GiB at 1764 frames) within 2%,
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
    assert [(p[1], p[2]) for p in demo.propagations] == [(0, 12), (12, 12), (24, 6)]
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
    assert LineageConfig().bias == -1.0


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
