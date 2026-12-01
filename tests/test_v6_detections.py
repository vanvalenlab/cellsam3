"""T2 of the v6 deploy: detection recording during tracking and the per-frame detection maps.

- The recorder (`detections.install` / `DetRecorder`) reads the detector's outputs only: with a
  stand-in predictor that calls `run_backbone_and_detection` on every frame it scores, the
  tracks equal the golden tracker outputs, and the recorded maps equal what the reference
  recorder (`cleanroom.detrecord`) records from the same calls.
- `write_shard_npz` writes the reference shard schema (`cleanroom.track.save_shards`).
- `detection_maps` equals the reference `cleanroom.l141_challenge.det_maps` run on our shard
  file, byte for byte, on synthetic windows with moving, dividing, merging and appearing discs,
  noise and a division in the last two frames.

The reference tests import `cleanroom` from the training repo (`CELLSAM3_TRAINING_REPO`,
default `/data/xwang3/Projects/cellsam3-training`) and skip when it is absent.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import test_tracking_fakes as fk
import tifffile
from test_tracking_fakes import ImageDemo

from cellsam3.video import TrackingConfig, track_video
from cellsam3.video import detections as dt
from cellsam3.video.frames import preprocess_grays, to_gray01
from cellsam3.video.sequence import prepare_model, run_sequence
from cellsam3.video.window import Window, plan_windows
from cellsam3.video.windowtrack import Shard, track_window

TR = Path(
    os.environ.get("CELLSAM3_TRAINING_REPO", "/data/xwang3/Projects/cellsam3-training")
)
CFG = dict(diameter=12.0, prompt="nuclear", chunk_when_capped=0, reseed_every=0)


def ref(name: str):
    """`cleanroom.<name>` from the training repo, or skip."""
    if not (TR / "cleanroom").is_dir():
        pytest.skip(f"training repo not found at {TR}")
    if str(TR) not in sys.path:
        sys.path.append(str(TR))  # appended: its top-level modules must not shadow ours
    return importlib.import_module(f"cleanroom.{name}")


# ---------------------------------------------------------------------------------------
# a stand-in predictor that runs the detector hook
# ---------------------------------------------------------------------------------------


class DetDemo(ImageDemo):
    """`ImageDemo` that calls `self.run_backbone_and_detection(frame_idx=f, ...)` on every frame
    it scores (the seeded frame and every propagated frame), as SAM 3 does.

    The hook returns `(det_out, pos)`: `det_out["mask"]` `(1, N, h, w)` low-res logits of the
    frame's discs (stride 3, so `h` is not a divisor of the window side), plus one noise
    detection, and `pos` `(1, N)` that rejects every third detection. Frames scored twice get
    a different keep mask the second time (the recorder keeps the last). Every call is logged
    in `calls` as `(args, kwargs, det_out, pos)`.
    """

    def __init__(self, **kw):
        super().__init__(**kw)
        self.calls = []
        self._scored = set()

    def run_backbone_and_detection(self, *a, **k):
        f = int(k["frame_idx"])
        objs = self._scene(f)
        side = self._pils[f].shape[0]
        ms = [m for _, m in objs]
        noise = np.zeros((side, side), bool)
        noise[(7 * f) % (side - 6) : (7 * f) % (side - 6) + 5, 2:8] = True
        ms.append(noise)
        low = np.stack([m[::3, ::3] for m in ms]).astype("float32")
        logits = np.where(low, 2.5, -4.0).astype("float32")[None]
        keep = np.array([(j % 3) != 2 for j in range(len(ms))])
        if f in self._scored:
            keep = ~keep
        self._scored.add(f)
        det_out = {"mask": logits, "bbox": np.zeros((1, len(ms), 4), "float32")}
        pos = keep[None]
        self.calls.append((a, dict(k), det_out, pos))
        return det_out, pos

    def _hook(self, state, f):
        self.run_backbone_and_detection(
            frame_idx=f,
            num_frames=state["T"],
            input_batch=None,
            geometric_prompt=None,
            feature_cache=state["feature_cache"],
            reverse=False,
        )

    def add_prompt(self, state, frame_idx, text_str):
        self._hook(state, frame_idx)
        return super().add_prompt(state, frame_idx, text_str)

    def propagate_in_video(self, state, start_frame_idx, max_frame_num_to_track):
        g = super().propagate_in_video(state, start_frame_idx, max_frame_num_to_track)

        def gen():
            n = min(max_frame_num_to_track, state["T"] - start_frame_idx)
            for f in range(start_frame_idx, start_frame_idx + n):
                self._hook(state, f)
                yield next(g)

        return gen()


@pytest.fixture(scope="module")
def frames():
    return preprocess_grays([to_gray01(f) for f in fk.blob_frames(20, divide_at=18)])


# ---------------------------------------------------------------------------------------
# recorder
# ---------------------------------------------------------------------------------------


def test_paint_equals_the_reference():
    detrecord = ref("detrecord")
    rng = np.random.default_rng(0)
    for side, h, w in [(96, 24, 24), (101, 34, 34), (50, 12, 24), (7, 9, 9)]:
        masks = rng.normal(size=(6, h, w)).astype("float32")
        keep = rng.random(6) > 0.3
        np.testing.assert_array_equal(
            dt.paint(masks, keep, side), detrecord.paint(masks, keep, side)
        )
    assert dt.paint(masks, np.zeros(6, bool), 10).dtype == np.uint16


def test_recorder_matches_the_reference_recorder(frames):
    """Each window's `Shard.dets` equals what the reference recorder records from the same
    detector calls (replayed through `cleanroom.detrecord.install`)."""
    detrecord = ref("detrecord")
    plan = plan_windows(128, 128, 6.0, overlap=0.4)
    assert plan.n_windows > 1
    demo = DetDemo()
    prepare_model(demo, TrackingConfig(**CFG))
    got = []
    for i, w in enumerate(plan.windows):
        demo.calls.clear()
        demo._scored.clear()
        sh = track_window(
            demo, frames, w, "nuclear", i, verbose=False, record_detections=True
        )
        got.append((w, sh, list(demo.calls)))
    assert demo._det_recorder.report()["no_window"] == 0

    class Replay:
        def __init__(self):
            self.queue = []

        def run_backbone_and_detection(self, *a, **k):
            return self.queue.pop(0)

    stub = Replay()
    assert not detrecord.installed()
    detrecord.install(stub)
    try:
        for i, (w, sh, calls) in enumerate(got):
            detrecord.set_window(i, w.side, len(frames))
            for a, k, det_out, pos in calls:
                stub.queue.append((det_out, pos))
                stub.run_backbone_and_detection(*a, **k)
            want = detrecord.drain()
            assert sh.dets.dtype == np.uint16 and sh.dets.shape == want.shape
            np.testing.assert_array_equal(sh.dets, want)
            assert sh.dets.any()
    finally:
        detrecord._INSTALLED[0] = False
        detrecord._WIN.update(index=None, side=None, T=None)
        detrecord._BUF.clear()


def test_recorder_refuses_and_counts():
    rec = dt.DetRecorder()
    with pytest.raises(RuntimeError, match="drain"):
        rec.drain()
    det = {"mask": np.ones((1, 2, 4, 4), "float32")}
    rec.observe((), {"frame_idx": 0}, det, np.ones((1, 2), bool))  # not armed: dropped
    assert rec.report()["no_window"] == 1
    rec.set_window(0, 8, 3)
    rec.observe((), {"frame_idx": 5}, det, np.ones((1, 2), bool))
    rec.observe((2,), {}, det, np.array([[True, False]]))  # positional frame index
    assert rec.window_stats()["out_of_range"] == 1
    d = rec.drain()
    assert d.shape == (3, 8, 8) and d[2].max() == 1 and d[0].max() == 0
    rec.set_window(0, 8, 3)
    with pytest.raises(RuntimeError, match="batch of 1"):
        rec.observe((), {"frame_idx": 0}, det, np.ones((2, 2), bool))
    with pytest.raises(RuntimeError, match="no frame index"):
        rec.observe((), {}, det, np.ones((1, 2), bool))
    with pytest.raises(RuntimeError, match="hook point"):
        dt.install(object())


def test_install_is_idempotent():
    demo = DetDemo()
    r1 = dt.install(demo)
    hook = demo.run_backbone_and_detection
    assert dt.install(demo) is r1 and demo.run_backbone_and_detection is hook


@pytest.mark.parametrize("name", ["blob", "grid", "grid_chunked", "gap_bridge"])
def test_recording_does_not_change_the_golden_tracks(name):
    """With a predictor that calls the detector hook, the tracks with the recorder on equal
    the golden outputs (and the run with it off)."""
    from test_tracking_parity import CASES, golden

    fr, masks, rows = golden(name)
    for on in (True, False):
        cfg = TrackingConfig(**CFG, **CASES[name], save_detections=on)
        demo = DetDemo()
        result = track_video(demo, fr, config=cfg, objects=False, verbose=False)
        np.testing.assert_array_equal(result.labels, masks)
        np.testing.assert_array_equal(result.rows, rows)
        assert hasattr(demo, "_det_recorder") == on and demo.calls
        if on:
            assert demo._det_recorder.report()["painted"] > 0


def test_run_sequence_capture(frames):
    cap = {"keep_shards": True}
    labels, rows, rep = run_sequence(
        DetDemo(), frames, TrackingConfig(**CFG), "nuclear", verbose=False, capture=cap
    )
    l2, r2, _ = run_sequence(
        DetDemo(),
        frames,
        TrackingConfig(**CFG, save_detections=False),
        "nuclear",
        verbose=False,
        capture=(cap_off := {"keep_shards": True}),
    )
    np.testing.assert_array_equal(labels, l2)
    np.testing.assert_array_equal(rows, r2)
    assert cap_off["detections"] is None and len(cap_off["shards"]) == 1
    assert cap["plan"].n_windows == len(cap["shards"]) == len(cap["detections"]) == 1
    (w, d), sh = cap["detections"][0], cap["shards"][0]
    assert w == sh.window and d is sh.dets and d.shape == (20, w.side, w.side)
    maps = dt.detection_maps(cap["detections"], 128, 128, 20)
    assert maps.shape == (20, 128, 128) and maps.dtype == np.uint16 and maps.any()
    # without capture the return values are unchanged
    l3, r3, rep3 = run_sequence(
        DetDemo(), frames, TrackingConfig(**CFG), "nuclear", verbose=False
    )
    np.testing.assert_array_equal(labels, l3)
    assert set(rep3) == set(rep)


def test_capture_keeps_the_shards_only_on_request(frames):
    # the shards hold every window's label store: by default only the detections are kept
    cap = {}
    run_sequence(
        DetDemo(), frames, TrackingConfig(**CFG), "nuclear", verbose=False, capture=cap
    )
    assert cap["shards"] == [] and len(cap["detections"]) == cap["plan"].n_windows == 1
    assert cap["detections"][0][1].shape[0] == 20


def test_detection_maps_widen_to_uint32_only_when_a_frame_needs_it(monkeypatch):
    frames = {
        0: np.array([[1, 0], [0, 2]], np.uint16),
        1: np.array([[70000, 0], [0, 1]], np.uint32),
        2: np.array([[0, 3], [0, 0]], np.uint16),
    }
    monkeypatch.setattr(
        dt, "detection_map", lambda maps, H, W: (frames[maps[0][1]], {})
    )
    # the fake reads the frame number from the window's map (v[t] = t)
    wins = [(None, np.arange(3).reshape(3, 1))]
    out = dt.detection_maps([(w, v[:, 0]) for w, v in wins], 2, 2, 3)
    assert out.dtype == np.uint32
    for t in range(3):
        np.testing.assert_array_equal(out[t], frames[t])
    out16 = dt.detection_maps([(None, np.array([0, 2]))], 2, 2, 2)
    assert out16.dtype == np.uint16
    np.testing.assert_array_equal(out16, np.stack([frames[0], frames[2]]))


def test_store_guard_counts_the_detections(frames):
    # one 151 px window x 20 frames: 0.00085 GiB of labels, twice that with detections
    lim = 0.0012
    run_sequence(
        ImageDemo(),
        frames,
        TrackingConfig(**CFG, max_store_gib=lim, save_detections=False),
        "nuclear",
        verbose=False,
    )
    with pytest.raises(MemoryError, match=r"label store \(with detections\)"):
        run_sequence(
            ImageDemo(),
            frames,
            TrackingConfig(**CFG, max_store_gib=lim),
            "nuclear",
            verbose=False,
        )


# ---------------------------------------------------------------------------------------
# synthetic windows + detections
# ---------------------------------------------------------------------------------------


def _scene_full(H, W, T, rng):
    """Full-frame instance labels: A moves, B divides at T-2 (last two frames), C and D merge
    at frame 4, E appears at frame 3, F leaves the frame across the border."""
    out = np.zeros((T, H, W), np.int64)
    for t in range(T):
        lab = out[t]

        def put(k, cy, cx, r):
            lab[fk.disc(max(H, W), cy, cx, r)[:H, :W]] = k

        put(1, 30, 20 + 3 * t, 8)
        if t < T - 2:
            put(2, 90, 100, 10)
        else:
            put(7, 90, 92, 6)
            put(8, 90, 108, 6)
        if t < 4:
            put(3, 140, 40 + 2 * t, 7)
            put(4, 140, 70 - 2 * t, 7)
        else:
            put(3, 140, 55, 10)
        if t >= 3:
            put(5, 40, 150, 9)
        put(6, 5 + 2 * t, W - 6, 9)
    return out


def _window_dets(full, w: Window, rng, drop_p=0.2):
    """One window's detection volume: the scene cropped into the window (zero-padded), each
    cell shifted by up to 1 px, some cells dropped, noise blobs added, labels 1..K in a
    random detection order with later-wins overlap."""
    T, H, W = full.shape
    out = np.zeros((T, w.side, w.side), np.uint16)
    for t in range(T):
        crop = np.zeros((w.side, w.side), np.int64)
        y0, x0 = max(0, w.y), max(0, w.x)
        y1, x1 = min(H, w.y + w.side), min(W, w.x + w.side)
        if y1 > y0 and x1 > x0:
            crop[y0 - w.y : y1 - w.y, x0 - w.x : x1 - w.x] = full[t, y0:y1, x0:x1]
        ms = []
        for k in np.unique(crop[crop > 0]).tolist():
            if rng.random() < drop_p:
                continue
            m = np.roll(crop == k, tuple(rng.integers(-1, 2, 2)), axis=(0, 1))
            ms.append(m)
        for _ in range(rng.integers(0, 3)):
            m = np.zeros((w.side, w.side), bool)
            cy, cx = rng.integers(0, w.side, 2)
            m[cy : cy + rng.integers(2, 9), cx : cx + rng.integers(2, 9)] = True
            ms.append(m)
        if t == 1:
            ms = []  # a frame this window's detector never scored
        order = rng.permutation(len(ms))
        for j, o in enumerate(order):
            out[t][ms[o]] = j + 1
    return out


def _synthetic(seed=0):
    rng = np.random.default_rng(seed)
    H, W, T = 170, 190, 8
    full = _scene_full(H, W, T, rng)
    plan = plan_windows(H, W, 7.5, overlap=0.4)
    wins = list(plan.windows) + [Window(-20, -30, 60), Window(H + 5, 0, 40)]
    shards = []
    for i, w in enumerate(wins):
        d = _window_dets(full, w, rng)
        shards.append(
            Shard(
                index=i,
                window=w,
                labels=np.zeros((T, w.side, w.side), np.uint16),
                local_to_obj=[],
                n_objects_per_frame=[0] * T,
                overlap_pixels=0,
                dets=d,
            )
        )
    return H, W, T, plan, shards


def _ref_det_maps(tmp_path, shard_path, T, H, W):
    l141 = ref("l141_challenge")
    res, img, out = tmp_path / "RES", tmp_path / "img", tmp_path / "DET"
    res.mkdir()
    img.mkdir()
    for t in range(T):
        tifffile.imwrite(
            res / f"mask{t:03d}.tif", np.zeros((H, W), np.uint16), compression="zlib"
        )
        tifffile.imwrite(img / f"t{t:03d}.tif", np.zeros((H, W), np.uint16))
    info = l141.det_maps(shard_path, res, img, out)
    return [tifffile.imread(out / f"mask{t:03d}.tif") for t in range(T)], info


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_detection_maps_equal_the_reference(tmp_path, seed):
    H, W, T, plan, shards = _synthetic(seed)
    assert plan.n_windows >= 4
    path = dt.write_shard_npz(
        tmp_path / "DS__01.npz", shards, plan, [f"t{t:03d}" for t in range(T)], {}
    )
    want, info = _ref_det_maps(tmp_path, Path(path), T, H, W)
    assert info["n_windows"] == len(shards) and info["assembly"]["dup_dropped"] > 0
    wins, pd, meta = dt.load_det_windows(path)
    assert meta["save_detections"] is True and pd["native_h"] == H
    got = dt.detection_maps([(s.window, s.dets) for s in shards], H, W, T)
    assert got.dtype == np.uint16 and got.shape == (T, H, W)
    for t in range(T):
        assert want[t].dtype == got[t].dtype
        np.testing.assert_array_equal(got[t], want[t])
    # the division in the last two frames is two detections
    assert len(np.unique(got[T - 1][85:96, 85:115])) >= 3
    np.testing.assert_array_equal(
        dt.detection_maps(wins, H, W, T), got
    )  # the file round trip


def test_assemble_matches_the_reference_per_frame():
    detassemble = ref("detassemble")
    window = ref("window")
    H, W, T, plan, shards = _synthetic(3)
    for t in range(T):
        ours, oi = dt.assemble([(s.window, s.dets[t]) for s in shards], H, W)
        theirs, ti = detassemble.assemble(
            [(window.Window(**s.window.to_dict()), s.dets[t]) for s in shards], H, W
        )
        np.testing.assert_array_equal(ours, theirs)
        assert oi == ti


def test_relabel_dtype_rule_equals_the_reference():
    l54 = ref("l54_trackastra")
    rng = np.random.default_rng(0)
    small = rng.integers(0, 50, (40, 40)) * 1000
    big = np.arange(300 * 300, dtype=np.int64).reshape(300, 300) + 5  # 90000 labels
    edge = np.arange(65536, dtype=np.int64).reshape(256, 256)  # 0 + 65535 labels
    for a in (small, big, edge, np.zeros((4, 4), np.int64)):
        ours, theirs = dt.relabel_consecutive(a), l54.relabel_consecutive(a)
        assert ours.dtype == theirs.dtype
        np.testing.assert_array_equal(ours, theirs)
        assert dt.same_partition(a, ours) == l54.same_partition(a, theirs)
    assert dt.relabel_consecutive(big).dtype == np.uint32
    assert dt.relabel_consecutive(edge).dtype == np.uint16


def test_write_shard_npz_matches_the_reference_schema(tmp_path):
    track = ref("track")
    window = ref("window")
    H, W, T, plan, shards = _synthetic(0)
    shards[0].dets = None
    shards[1].init_trail = [{"frame": 0, "objects": 3, "outcome": "ok"}]
    shards[1].local_to_obj = [5, 9]
    meta = {"prompt": "nuclear", "save_detections": True}
    stems = [f"t{t:03d}" for t in range(T)]
    rplan = window.SeqPlan(
        **{
            **{k: getattr(plan, k) for k in plan.__dataclass_fields__},
            "windows": tuple(window.Window(**s.window.to_dict()) for s in shards),
        }
    )
    rsh = [
        track.Shard(
            index=s.index,
            window=window.Window(**s.window.to_dict()),
            labels=s.labels,
            local_to_obj=s.local_to_obj,
            n_objects_per_frame=s.n_objects_per_frame,
            overlap_pixels=s.overlap_pixels,
            init_frame=s.init_frame,
            restarts=s.restarts,
            truncated_at=s.truncated_at,
            init_trail=s.init_trail,
            dets=s.dets,
        )
        for s in shards
    ]
    theirs = track.save_shards(tmp_path / "b.npz", rsh, rplan, stems, meta)
    from dataclasses import replace

    ours = dt.write_shard_npz(
        tmp_path / "a.npz",
        shards,
        replace(plan, windows=tuple(s.window for s in shards)),
        stems,
        meta,
    )
    za, zb = np.load(ours), np.load(theirs)
    assert sorted(za.files) == sorted(zb.files) and "d0" not in za.files
    for k in za.files:
        if k != "_meta":
            assert za[k].dtype == zb[k].dtype
            np.testing.assert_array_equal(za[k], zb[k])
    ma, mb = (json.loads(bytes(z["_meta"]).decode()) for z in (za, zb))
    assert ma == mb
    assert list(ma["plan"]) == list(mb["plan"])


def test_chunked_recorder_paints_movie_frames(frames):
    demo = DetDemo()
    sh = track_window(
        demo,
        frames,
        Window(0, 0, 128),
        "nuclear",
        0,
        chunk_frames=7,
        verbose=False,
        record_detections=True,
    )
    assert len(frames) == 20
    assert [p[2] for p in demo.propagations] == [7, 7, 6]
    # Last call wins, including the second call on each chunk's first frame.
    expected = np.zeros_like(sh.dets)
    offset = 0
    for _, kwargs, det_out, pos in demo.calls:
        local = kwargs["frame_idx"]
        expected[offset + local] = dt.paint(det_out["mask"][0], pos[0], 128)
        if local == kwargs["num_frames"] - 1:
            offset += kwargs["num_frames"]
    np.testing.assert_array_equal(sh.dets, expected)
