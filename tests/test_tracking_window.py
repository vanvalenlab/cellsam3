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
    side_for_target,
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
