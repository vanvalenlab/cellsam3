"""Window plan and per-window tracking logic (seeding, re-seed scan, restart, chunk seams)."""

import numpy as np
import pytest
import test_tracking_fakes as fk

from cellsam3.video.window import (
    Window,
    coverage_gaps,
    interiority,
    overlap_rect,
    plan_windows,
    read,
    resize_frame,
    resolve_work_scale,
    side_for_target,
    upsample_labels,
)
from cellsam3.video.windowtrack import INIT_CANDIDATES, link_iou, track_window

SIDE = 64


# ---------------------------------------------------------------- window plan -------------
def test_side_and_single_window_is_centred():
    assert side_for_target(80.0) == 1008
    plan = plan_windows(500, 700, 40.0)  # side 504 < 700 -> tiled
    assert plan.n_windows > 1
    plan = plan_windows(100, 120, 20.0)  # side 252 >= frame -> one centred window
    assert plan.n_windows == 1
    w = plan.windows[0]
    assert (w.y, w.x) == ((100 - 252) // 2, (120 - 252) // 2)


@pytest.mark.parametrize(
    "hw,d", [((520, 696), 23.3), ((1010, 1010), 12.0), ((832, 992), 98.9)]
)
def test_plan_covers_frame_and_read_paste_roundtrip(hw, d):
    plan = plan_windows(*hw, d, overlap=0.4)
    assert coverage_gaps(plan) == 0
    rng = np.random.default_rng(0)
    img = rng.integers(1, 200, hw).astype("uint8")
    back = np.zeros_like(img)
    for w in plan.windows:
        tile = read(img, w)
        assert tile.shape == (w.side, w.side)
        y0, x0 = max(0, w.y), max(0, w.x)
        y1, x1 = min(hw[0], w.y + w.side), min(hw[1], w.x + w.side)
        back[y0:y1, x0:x1] = tile[y0 - w.y : y1 - w.y, x0 - w.x : x1 - w.x]
    assert (back == img).all()


def test_snap_covers_slightly_larger_frame_with_one_window():
    d = 90.6  # ideal side 1141 on a 1200 px axis
    plan = plan_windows(1200, 1200, d, overlap=0.4)
    assert plan.n_windows == 1 and plan.side == 1200


def test_plan_windows_max_side_clamps_and_bounds_snap():
    # max_side=None preserves existing SNAP above 1008
    unclamped = plan_windows(1050, 1050, 75.0, overlap=0.4, max_side=None)
    assert unclamped.n_windows == 1 and unclamped.side == 1050

    # max_side=1008 prevents SNAP from exceeding 1008 (945 < 1050, 945 * 1.15 > 1050 > 1008)
    no_snap = plan_windows(1050, 1050, 75.0, overlap=0.4, max_side=1008)
    assert no_snap.side == 945 <= 1008 and no_snap.n_windows == 4
    assert coverage_gaps(no_snap) == 0

    # max_side=1008 clamps large ideal side (d=120 -> side 1512 -> clamped to 1008)
    clamped = plan_windows(1200, 1200, 120.0, overlap=0.4, max_side=1008)
    assert clamped.side == 1008 and clamped.n_windows == 4
    assert coverage_gaps(clamped) == 0

    # max_side=1008 still snaps when longest <= 1008 (d=72 -> side 907, longest 1000 <= 1008)
    snapped_under_cap = plan_windows(1000, 1000, 72.0, overlap=0.4, max_side=1008)
    assert snapped_under_cap.n_windows == 1 and snapped_under_cap.side == 1000


def test_resolve_work_scale_keeps_small_cells_and_downscales_large_cells():
    for d_small in (23.3, 80.0):
        plan, hw, d_work, zoom = resolve_work_scale(
            2000, 1600, d_small, overlap=0.4
        )
        assert zoom == 1.0 and hw == (2000, 1600) and d_work == d_small
        assert plan.side <= 1008 and coverage_gaps(plan) == 0

    for (nh, nw), d_big in [((2867, 2867), 99.2), ((3000, 2400), 200.0)]:
        work_plan, (wh, ww), d_work, zoom = resolve_work_scale(
            nh, nw, d_big, overlap=0.4
        )
        assert 0.0 < zoom < 1.0
        assert (wh, ww) == (work_plan.native_h, work_plan.native_w)
        assert work_plan.side <= 1008
        assert work_plan.apparent_diam == pytest.approx(80.0, rel=0.02)
        assert coverage_gaps(work_plan) == 0


@pytest.mark.parametrize("dtype", [np.uint16, np.uint32, np.int32])
def test_upsample_labels_preserves_every_label_and_dtype(dtype):
    rng = np.random.default_rng(7)
    T, h0, w0 = 4, 37, 43
    H, W = 95, 112
    labels = np.zeros((T, h0, w0), dtype=dtype)
    # Mix 1-pixel labels (including corners and random interior pixels) and multi-pixel blocks
    labels[0, 0, 0] = 1
    labels[0, 0, w0 - 1] = 2
    labels[0, h0 - 1, 0] = 3
    labels[0, h0 - 1, w0 - 1] = 4
    labels[0, 10:14, 15:20] = 5
    for t in range(1, T):
        ys = rng.choice(h0, size=12, replace=False)
        xs = rng.choice(w0, size=12, replace=False)
        for k, (y, x) in enumerate(zip(ys, xs), start=1):
            labels[t, y, x] = k + 10 * t
        labels[t, 5:8, 5:9] = 99 + t

    up = upsample_labels(labels, (H, W))
    assert up.shape == (T, H, W) and up.dtype == dtype
    for t in range(T):
        assert set(np.unique(up[t]).tolist()) == set(np.unique(labels[t]).tolist())

    # 2D input and no-op identity when already at target size
    frame0 = labels[0]
    up2d = upsample_labels(frame0, (H, W))
    assert up2d.shape == (H, W) and up2d.dtype == dtype
    assert np.array_equal(up2d, up[0])
    assert upsample_labels(labels, (h0, w0)) is labels
    assert upsample_labels(frame0, (h0, w0)) is frame0


def test_resize_frame_2d_3d_and_fallback(monkeypatch):
    import builtins

    img3 = np.full((120, 160, 3), 128, dtype=np.uint8)
    assert resize_frame(img3, (120, 160)) is img3
    shrunk = resize_frame(img3, (60, 80))
    grown = resize_frame(img3, (180, 200))
    assert shrunk.shape == (60, 80, 3) and shrunk.dtype == np.uint8
    assert grown.shape == (180, 200, 3) and grown.dtype == np.uint8

    img2 = np.full((100, 120), 1000, dtype=np.uint16)
    out2 = resize_frame(img2, (50, 60))
    assert out2.shape == (50, 60) and out2.dtype == np.uint16

    real_import = builtins.__import__

    def no_cv2(name, *args, **kwargs):
        if name == "cv2":
            raise ImportError("no cv2")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_cv2)
    fb3 = resize_frame(img3, (60, 80))
    fb2 = resize_frame(img2, (50, 60))
    assert fb3.shape == (60, 80, 3) and fb3.dtype == np.uint8
    assert fb2.shape == (50, 60) and fb2.dtype == np.uint16


def test_tiling_needs_enough_overlap():
    with pytest.raises(AssertionError):
        plan_windows(2000, 2000, 40.0, overlap=0.05)


def test_overlap_rect_and_interiority():
    a, b = Window(0, 0, 100), Window(60, 60, 100)
    assert overlap_rect(a, b) == (60, 60, 100, 100)
    assert overlap_rect(a, Window(200, 200, 50)) is None
    # a cell against a seam scores low; the same cell far from it scores high
    assert interiority((10, 10, 20, 20), Window(50, 50, 100), 400, 400) < interiority(
        (60, 60, 70, 70), Window(50, 50, 100), 400, 400
    )
    # a window edge lying on the frame border is not a seam
    assert interiority((0, 0, 10, 10), Window(0, 0, 100), 400, 400) == pytest.approx(
        0.9
    )


# ---------------------------------------------------------------- link_iou ----------------
def test_link_iou_one_to_one_and_threshold():
    prev = np.zeros((20, 20), "uint16")
    prev[2:8, 2:8] = 1
    prev[12:18, 12:18] = 2
    cur = np.zeros_like(prev)
    cur[3:9, 3:9] = 1  # overlaps prev 1
    cur[12:18, 12:18] = 2  # same as prev 2
    cur[0:2, 18:20] = 3  # new, no overlap
    assert link_iou(prev, cur, 2, 3, 0.1) == {1: 1, 2: 2}
    assert link_iou(prev, cur, 2, 3, 0.99) == {2: 2}
    assert link_iou(prev * 0, cur, 2, 3, 0.1) == {}


# ---------------------------------------------------------------- track_window ------------
def _frames(T):
    return [np.zeros((SIDE, SIDE, 3), "uint8") for _ in range(T)]


def _scene(appear=0, T=60, disappear_after=None):
    def scene(f):
        if f < appear or (disappear_after is not None and f > disappear_after):
            return []
        return [(1, fk.disc(SIDE, 20, 20 + f * 0.1, 6)), (2, fk.disc(SIDE, 45, 45, 6))]

    return scene


def test_track_window_plain_pass():
    demo = fk.FakeDemo(_scene())
    sh = track_window(
        demo, _frames(40), Window(0, 0, SIDE), "nuclear", 3, verbose=False
    )
    assert sh.index == 3 and sh.init_frame == 0 and sh.restarts == 0
    assert sh.truncated_at is None and sh.n_local == 2
    assert sh.labels.shape == (40, SIDE, SIDE)
    assert all(n == 2 for n in sh.n_objects_per_frame)
    # the same local id marks the same object on every frame
    assert {int(v) for v in np.unique(sh.labels) if v} == {1, 2}
    assert sh.labels[0, 45, 45] == sh.labels[39, 45, 45] != 0
    assert demo.prompts == [(1, 0)]


def test_late_init_walks_candidate_frames():
    demo = fk.FakeDemo(_scene(appear=6))
    sh = track_window(
        demo, _frames(40), Window(0, 0, SIDE), "nuclear", 0, verbose=False
    )
    assert sh.init_frame == 8  # first of INIT_CANDIDATES at or after 6
    assert not sh.labels[:8].any() and sh.labels[8:].any()
    assert [d["outcome"] for d in sh.init_trail][-1] == "ok"
    assert [p[1] for p in demo.prompts] == [0, 1, 2, 3, 5, 8]


def test_empty_window_without_reseed():
    demo = fk.FakeDemo(_scene(appear=35))
    sh = track_window(
        demo, _frames(60), Window(0, 0, SIDE), "nuclear", 0, verbose=False
    )
    assert sh.init_frame is None and sh.n_local == 0 and not sh.labels.any()
    assert len(sh.init_trail) == len(INIT_CANDIDATES)


def test_reseed_scan_seeds_late_cells():
    demo = fk.FakeDemo(_scene(appear=35))
    sh = track_window(
        demo,
        _frames(60),
        Window(0, 0, SIDE),
        "nuclear",
        0,
        reseed_every=10,
        verbose=False,
    )
    # probes at 30 (nothing) and 40 (hit); the seed is made on frame 40
    assert sh.init_frame == 40
    assert not sh.labels[:40].any() and sh.labels[40:].any()
    assert sh.init_trail[-1]["phase"] == "reseed"
    assert "seeded" in sh.init_trail[-1]["outcome"]


def test_reseed_probe_beyond_end_leaves_window_empty():
    demo = fk.FakeDemo(_scene(appear=55))
    sh = track_window(
        demo,
        _frames(60),
        Window(0, 0, SIDE),
        "nuclear",
        0,
        reseed_every=10,
        verbose=False,
    )
    # probes at 30, 40 and 50 all see nothing
    assert sh.init_frame is None
    assert "3 probes" in sh.init_trail[-1]["outcome"]


def test_total_loss_restarts_and_keeps_ids_apart():
    demo = fk.FakeDemo(_scene(), lose_at={20})
    sh = track_window(
        demo, _frames(40), Window(0, 0, SIDE), "nuclear", 0, verbose=False
    )
    assert sh.restarts == 1 and sh.truncated_at is None
    assert sh.labels[19].any() and sh.labels[20].any() and sh.labels[39].any()
    # ids restart with the new state, so the same cell gets a new local id after the restart
    assert sh.n_local == 4
    assert {s for s, _ in sh.obj_to_local} == {0, 1}
    assert [p[1] for p in demo.prompts] == [0, 20]


def test_loss_with_nothing_left_truncates():
    demo = fk.FakeDemo(_scene(disappear_after=24), lose_at={25})
    sh = track_window(
        demo, _frames(40), Window(0, 0, SIDE), "nuclear", 0, verbose=False
    )
    assert sh.truncated_at == 24
    assert sh.labels[24].any() and not sh.labels[25:].any()
    assert sh.restarts == 0


class ChunkDemo(fk.FakeDemo):
    """Read movie time encoded in each image, like a predictor on an actual slice."""

    def __init__(self, scene):
        self.movie_scene = scene
        self.state_lengths = []
        super().__init__(lambda local: self.movie_scene(self.frame_numbers[local]))

    def init_state(self, resource_path, offload_video_to_cpu=False):
        self.frame_numbers = [
            int(np.asarray(image)[0, 0, 0]) for image in resource_path
        ]
        self.state_lengths.append(len(resource_path))
        return super().init_state(resource_path, offload_video_to_cpu)


def _numbered_frames(n):
    return [np.full((SIDE, SIDE, 3), f, "uint8") for f in range(n)]


def test_chunked_pass_inherits_local_ids_across_seams():
    demo = ChunkDemo(_scene())
    sh = track_window(
        demo,
        _numbered_frames(60),
        Window(0, 0, SIDE),
        "nuclear",
        0,
        chunk_frames=25,
        seam_iou=0.1,
        verbose=False,
    )
    assert [(p[1], p[2]) for p in demo.propagations] == [(0, 25), (0, 25), (0, 10)]
    assert demo.state_lengths == [25, 25, 10]
    # identities carry over, so two cells stay two local ids for the whole window
    assert sh.n_local == 2
    assert sh.labels[24, 45, 45] == sh.labels[25, 45, 45] == sh.labels[59, 45, 45] != 0
    assert sh.restarts == 0 and sh.truncated_at is None
    assert {s for s, _ in sh.obj_to_local} == {0, 1, 2}


def test_chunked_pass_truncates_when_no_frame_reinitialises():
    demo = ChunkDemo(_scene(disappear_after=29))
    sh = track_window(
        demo,
        _numbered_frames(60),
        Window(0, 0, SIDE),
        "nuclear",
        0,
        chunk_frames=25,
        verbose=False,
    )
    assert sh.truncated_at == 29
    assert not sh.labels[30:].any()


def test_chunked_reseed_probes_use_one_frame():
    demo = ChunkDemo(_scene(appear=35))
    sh = track_window(
        demo,
        _numbered_frames(60),
        Window(0, 0, SIDE),
        "cell",
        0,
        chunk_frames=8,
        reseed_every=10,
        verbose=False,
    )
    assert max(demo.state_lengths) == 8
    assert 1 in demo.state_lengths and sh.init_frame == 40
    assert not sh.labels[:40].any() and all(sh.n_objects_per_frame[40:])


def test_restarts_release_previous_state_before_init():
    import weakref

    class State(dict):
        pass

    class Demo(ChunkDemo):
        previous = None

        def init_state(self, resource_path, offload_video_to_cpu=False):
            assert self.previous is None or self.previous() is None
            state = State(super().init_state(resource_path, offload_video_to_cpu))
            self.previous = weakref.ref(state)
            return state

    demo = Demo(_scene(appear=1))
    demo.lose_at.add(3)
    sh = track_window(
        demo,
        _numbered_frames(24),
        Window(0, 0, SIDE),
        "cell",
        0,
        chunk_frames=8,
        verbose=False,
    )
    assert sh.restarts == 1 and sh.init_frame == 1 and sh.truncated_at is None
