"""run_sequence / track() end to end on a synthetic sequence with a stand-in predictor."""

import json

import numpy as np
import pytest
import test_tracking_fakes as fk
import tifffile
from scipy import ndimage

from cellsam3.video import LineageConfig, TrackingConfig, Weights
from cellsam3.video.run import track
from cellsam3.video.sequence import (
    estimate_gpu_gib,
    gpu_budget_gib,
    prepare_model,
    run_sequence,
)
from cellsam3.video.windowtrack import install_chunk_bound_fix


class ImageDemo(fk.FakeDemo):
    """Stand-in predictor that "segments" the bright discs of the images it is given and keeps
    ids stable by the discs' left-to-right order."""

    def __init__(self, **kw):
        super().__init__(self._scene, **kw)
        self._pils = None

    def init_state(self, resource_path, offload_video_to_cpu=False):
        self._pils = [np.asarray(p) for p in resource_path]
        return super().init_state(resource_path, offload_video_to_cpu)

    def _scene(self, f):
        bright = self._pils[f][..., 2] > 200
        lab, n = ndimage.label(bright)
        comps = [
            (ndimage.center_of_mass(lab == i)[1], lab == i) for i in range(1, n + 1)
        ]
        comps.sort(key=lambda c: c[0])
        return [(k + 1, m) for k, (_, m) in enumerate(comps)]


CFG = dict(diameter=12.0, prompt="nuclear", chunk_when_capped=0, reseed_every=0)


@pytest.fixture
def seq(tmp_path):
    d = tmp_path / "DS" / "01"
    fk.write_sequence(d, fk.blob_frames(30, divide_at=15))
    return d


def parse(res):
    rows = [
        tuple(int(v) for v in ln.split())
        for ln in (res / "res_track.txt").read_text().splitlines()
    ]
    masks = [tifffile.imread(p) for p in sorted(res.glob("mask*.tif"))]
    return rows, masks


def test_run_sequence_writes_a_valid_res(seq, tmp_path):
    out = tmp_path / "res"
    rep = run_sequence(ImageDemo(), seq, out, TrackingConfig(**CFG), verbose=False)
    rows, masks = parse(out)
    assert len(masks) == 30 and rep["frames"] == 30 and rep["native"] == [128, 128]
    assert rep["plan"]["n_windows"] == 1 and rep["plan"]["side"] == 151
    # cell A all 30 frames, cell B all 30 frames (its tracker id continues into one daughter),
    # the other daughter is born at frame 15; parent column is 0 everywhere
    assert sorted((b, e) for _, b, e, _ in rows) == [(0, 29), (0, 29), (15, 29)]
    assert all(p == 0 for *_, p in rows)
    assert masks[0].shape == (128, 128) and masks[0].dtype == np.uint16
    assert rep["restarts_total"] == 0 and not rep["windows_empty"]
    assert rep["write"]["tracks_written"] == 3
    # masks land where the discs are
    assert masks[0][40, 30] != 0 and masks[0][90, 90] != 0 and masks[0][5, 5] == 0
    assert masks[29][90, 98] != 0 and masks[29][90, 98] != masks[29][90, 82]


def test_track_function_places_the_res_and_cleans_up(seq, tmp_path):
    out = tmp_path / "DS" / "01_RES"
    out.mkdir()
    (out / "old.txt").write_text("x")
    work = tmp_path / "work"
    rep = track(
        seq,
        out,
        Weights(),
        TrackingConfig(**CFG),
        demo=ImageDemo(),
        work_dir=work,
        verbose=False,
    )
    assert not (out / "old.txt").exists()
    assert rep["output"] == {"dir": str(out), "masks": 30}
    assert "total" in rep["seconds"] and "lineage" not in rep
    assert (out / "res_track.txt").exists()
    assert not (work / "tracker_res").exists()  # moved into place


def test_track_uses_a_temporary_work_dir_by_default(seq, tmp_path):
    out = tmp_path / "res"
    track(seq, out, Weights(), TrackingConfig(**CFG), demo=ImageDemo(), verbose=False)
    assert len(list(out.glob("mask*.tif"))) == 30


def test_prompt_comes_from_the_ctc_dataset_name(tmp_path):
    d = tmp_path / "Fluo-N2DL-HeLa" / "01"
    fk.write_sequence(d, fk.blob_frames(12))
    demo = ImageDemo()
    cfg = TrackingConfig(diameter=12.0, chunk_when_capped=0, reseed_every=0)
    run_sequence(
        demo, d, tmp_path / "a", cfg, verbose=False
    )  # N2D -> "nuclear": no error
    with pytest.raises(ValueError, match="prompt"):
        run_sequence(
            demo, seq_with_name(tmp_path, "mydata"), tmp_path / "b", cfg, verbose=False
        )


def seq_with_name(tmp_path, name):
    d = tmp_path / name / "01"
    fk.write_sequence(d, fk.blob_frames(12))
    return d


def test_guards_refuse_before_tracking(seq, tmp_path):
    demo = ImageDemo()
    with pytest.raises(ValueError, match="diameter"):
        run_sequence(
            demo, seq, tmp_path / "o", TrackingConfig(prompt="nuclear"), verbose=False
        )
    with pytest.raises(MemoryError, match="label store"):
        run_sequence(
            demo,
            seq,
            tmp_path / "o",
            TrackingConfig(**CFG, max_store_gib=1e-6),
            verbose=False,
        )
    with pytest.raises(MemoryError, match="GPU"):
        run_sequence(
            demo,
            seq,
            tmp_path / "o",
            TrackingConfig(**CFG, max_gpu_gib=1e-9),
            verbose=False,
        )
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        run_sequence(demo, empty, tmp_path / "o", TrackingConfig(**CFG), verbose=False)
    assert demo.n_init == 0  # nothing reached the model


def test_gpu_estimate_and_budget():
    cfg = TrackingConfig(diameter=10.0, max_gpu_gib=7.5)
    assert gpu_budget_gib(cfg) == 7.5
    # the single calibration point is reproduced exactly, and chunking caps the frames per pass
    big = TrackingConfig(diameter=10.0, max_num_objects=768)
    assert estimate_gpu_gib(big, 36, 1764, 243) == pytest.approx(260.0)
    chunked = TrackingConfig(
        diameter=10.0, max_num_objects=768, chunk_frames=441, chunk_when_capped=0
    )
    assert estimate_gpu_gib(chunked, 36, 1764, 243) == pytest.approx(65.0)


def test_capped_window_is_retracked_in_chunks_and_the_pool_restored(seq, tmp_path):
    demo = ImageDemo()
    demo.max_num_objects = 2  # the window mints 3 local ids -> pool "full"
    cfg = TrackingConfig(**{**CFG, "chunk_when_capped": 10}, capped_pool=5)
    rep = run_sequence(demo, seq, tmp_path / "res", cfg, verbose=False)
    assert rep["capped_windows"] == [0]
    assert demo.max_num_objects == 2
    # first pass is one 30-frame propagation, the re-track uses 10-frame chunks
    assert (1, 0, 30) in demo.propagations
    assert [p[2] for p in demo.propagations if p[0] > 1] == [10, 10, 10]
    rows, _ = parse(tmp_path / "res")
    assert len(rows) >= 3


def test_uncapped_window_keeps_the_single_pass(seq, tmp_path):
    demo = ImageDemo()
    cfg = TrackingConfig(**{**CFG, "chunk_when_capped": 10}, capped_pool=5)
    rep = run_sequence(demo, seq, tmp_path / "res", cfg, verbose=False)
    assert rep["capped_windows"] == [] and demo.propagations == [(1, 0, 30)]


def test_chunk_frames_mode(seq, tmp_path):
    demo = ImageDemo()
    cfg = TrackingConfig(**CFG, chunk_frames=12)
    run_sequence(demo, seq, tmp_path / "res", cfg, verbose=False)
    assert [(p[1], p[2]) for p in demo.propagations] == [(0, 12), (12, 12), (24, 6)]
    rows, masks = parse(tmp_path / "res")
    # identities survive the seams, so still three tracks
    assert sorted((b, e) for _, b, e, _ in rows) == [(0, 29), (0, 29), (15, 29)]


def test_prepare_model_installs_wrappers_only_when_chunking():
    class Det:
        def run_backbone_and_detection(self, **k):
            return k

    d = Det()
    orig = d.run_backbone_and_detection
    assert prepare_model(d, TrackingConfig(diameter=1, chunk_when_capped=0)) == []
    assert d.run_backbone_and_detection == orig
    notes = prepare_model(d, TrackingConfig(diameter=1, chunk_when_capped=10))
    assert len(notes) == 2 and d.run_backbone_and_detection != orig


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


def test_report_is_json_serialisable(seq, tmp_path):
    rep = run_sequence(
        ImageDemo(), seq, tmp_path / "res", TrackingConfig(**CFG), verbose=False
    )
    json.dumps(rep, default=str)
    assert LineageConfig().bias == -1.0
