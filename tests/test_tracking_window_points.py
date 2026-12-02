"""Per-window tracking from point prompts: forward and reverse sweeps, groups, segments and
carried seeds, lost cells, the object pool and overlaps."""

import numpy as np
import pytest
import test_tracking_fakes as fk

from cellsam3.video.window import Window
from cellsam3.video.windowtrack import (
    CACHE_LOOKBACK,
    interior_point,
    track_window_points,
)

SIDE = 128
WIN = Window(0, 0, SIDE)


def _movie(discs, T=30):
    """`discs(t) -> [(cy, cx, r)]` -> T frames `(SIDE, SIDE, 3)` uint8, discs bright in plane 2."""
    frames = []
    for t in range(T):
        img = np.zeros((SIDE, SIDE, 3), "uint8")
        for cy, cx, r in discs(t):
            img[fk.disc(SIDE, cy, cx, r), 2] = 255
        frames.append(img)
    return frames


def _a(t):
    return 30, 20 + t, 9


def _b(t):
    return 90, 100 - 0.5 * t, 10


def _c(t):
    return 100, 30, 8


def _mask(d):
    return fk.disc(SIDE, *d)


def _track(demo, frames, clicks, **kw):
    return track_window_points(demo, frames, WIN, clicks, 0, verbose=False, **kw)


def _cell(sh, cell):
    """The bool volume of one cell."""
    return sh.labels == sh.local_to_obj.index(cell) + 1


def _passes(sh, sweep):
    return [p for p in sh.init_trail if p["sweep"] == sweep]


def test_click_on_frame0_tracks_forward():
    frames = _movie(lambda t: [_a(t), _b(t)])
    demo = fk.PointDemo()
    sh = _track(demo, frames, {3: [(0, 30.0, 20.0, 1)], 8: [(0, 90.0, 100.0, 1)]})
    assert sh.local_to_obj == [3, 8]
    assert sh.obj_to_local == {(0, 3): 1, (0, 8): 2}
    assert sh.init_frame == 0 and sh.overlap_pixels == 0
    for t in range(30):
        assert (_cell(sh, 3)[t] == _mask(_a(t))).all()
        assert (_cell(sh, 8)[t] == _mask(_b(t))).all()
    assert sh.n_objects_per_frame == [2] * 30
    assert sh.init_trail == [
        {
            "sweep": "forward",
            "segment": [0, 30],
            "group_frame": 0,
            "cells": [3, 8],
            "lost": {},
        }
    ]
    assert demo.propagations == [(1, 0, 30)]


def test_points_are_x_then_y_relative():
    frames = _movie(lambda t: [_a(t)])
    demo = fk.PointDemo()
    sh = _track(demo, frames, {3: [(0, 30.0, 20.0, 1)]})
    n, f, obj, pts, lab = demo.clicks[0]
    assert (n, f, obj) == (1, 0, 3)
    np.testing.assert_allclose(pts, [[20.0 / SIDE, 30.0 / SIDE]])
    assert lab.tolist() == [1]
    # (y, x) swapped is (20, 30), off the disc: only the [x, y] order finds the cell
    assert (_cell(sh, 3)[0] == _mask(_a(0))).all()


def test_cache_is_prefilled():
    frames = _movie(lambda t: [_a(t), _c(t)])
    demo = fk.PointDemo()
    _track(
        demo,
        frames,
        {1: [(0, 30.0, 20.0, 1)], 2: [(20, 100.0, 30.0, 1)]},
        chunk_frames=8,
    )
    assert demo.cache_sizes and len(demo.cache_sizes) == len(demo.clicks)
    assert all(size == n_frames for _, size, n_frames in demo.cache_sizes)
    assert {n_frames for _, _, n_frames in demo.cache_sizes} == {8, 2}


def test_cache_is_pruned_behind_the_pass():
    frames = _movie(lambda t: [_c(t)], T=50)
    demo = fk.PointDemo()
    _track(demo, frames, {1: [(0, 100.0, 30.0, 1)]})
    kept = sorted(demo.states[0]["cached_frame_outputs"])
    assert kept == list(range(49 - CACHE_LOOKBACK, 50))


def test_click_on_frame20_tracks_backward_too():
    frames = _movie(lambda t: [_a(t)])
    demo = fk.PointDemo()
    sh = _track(demo, frames, {5: [(20, 30.0, 40.0, 1)]})
    for t in range(30):
        assert (_cell(sh, 5)[t] == _mask(_a(t))).all()
    assert sh.init_frame == 20
    assert _passes(sh, "reverse") == [
        {
            "sweep": "reverse",
            "segment": [0, 30],
            "group_frame": 20,
            "cells": [5],
            "lost": {},
        }
    ]
    # the reverse state holds the reversed frames; frame 20 is its frame 9
    rev = demo.states[1]["images"]
    assert np.array_equal(rev[0], frames[29]) and np.array_equal(rev[29], frames[0])
    assert [(c[0], c[1]) for c in demo.clicks] == [(1, 20), (2, 9)]
    assert demo.propagations == [(1, 20, 10), (2, 9, 21)]


def test_clicks_on_two_frames_are_one_group():
    # the disc jumps at frame 15: only the second click finds it again
    frames = _movie(lambda t: [_a(0) if t < 15 else _b(0)])
    demo = fk.PointDemo()
    sh = _track(demo, frames, {4: [(0, 30.0, 20.0, 1), (15, 90.0, 100.0, 1)]})
    assert [(c[0], c[1], c[2]) for c in demo.clicks] == [(1, 0, 4), (1, 15, 4)]
    assert demo.propagations == [(1, 0, 30)]
    assert [(p["sweep"], p["group_frame"]) for p in sh.init_trail] == [("forward", 0)]
    assert (_cell(sh, 4)[14] == _mask(_a(0))).all()
    assert (_cell(sh, 4)[15:] == _mask(_b(0))).all()


def test_reverse_sweep_seeds_only_the_first_click_frame():
    frames = _movie(lambda t: [_a(t)])
    demo = fk.PointDemo()
    sh = _track(demo, frames, {2: [(10, 30.0, 30.0, 1), (20, 30.0, 40.0, 1)]})
    assert [(p["sweep"], p["group_frame"]) for p in sh.init_trail] == [
        ("forward", 10),
        ("reverse", 10),
    ]
    # forward: both clicks in one state; reverse: only frame 10 (its frame 19)
    assert [(c[0], c[1]) for c in demo.clicks] == [(1, 10), (1, 20), (2, 19)]
    assert all(_cell(sh, 2)[t].any() for t in range(30))


def test_late_first_click_is_its_own_group():
    frames = _movie(lambda t: [_a(t), _b(t)])
    demo = fk.PointDemo()
    sh = _track(demo, frames, {1: [(0, 30.0, 20.0, 1)], 2: [(10, 90.0, 95.0, 1)]})
    assert [(p["sweep"], p["group_frame"], p["cells"]) for p in sh.init_trail] == [
        ("forward", 0, [1]),
        ("forward", 10, [2]),
        ("reverse", 10, [2]),
    ]
    # the forward pass of B starts at frame 10; the reverse pass covers frames 10..0
    assert demo.propagations == [(1, 0, 30), (2, 10, 20), (3, 19, 11)]
    for t in range(30):
        assert (_cell(sh, 1)[t] == _mask(_a(t))).all()
        assert (_cell(sh, 2)[t] == _mask(_b(t))).all()


def test_reverse_false_keeps_only_the_frames_from_the_first_click():
    frames = _movie(lambda t: [_a(t), _b(t)])
    clicks = {1: [(0, 30.0, 20.0, 1)], 2: [(10, 90.0, 95.0, 1)]}
    both = _track(fk.PointDemo(), frames, clicks)
    demo = fk.PointDemo()
    sh = _track(demo, frames, clicks, reverse=False)
    assert [(p["sweep"], p["group_frame"], p["cells"]) for p in sh.init_trail] == [
        ("forward", 0, [1]),
        ("forward", 10, [2]),
    ]
    assert demo.propagations == [(1, 0, 30), (2, 10, 20)]  # no reverse state
    assert not _cell(sh, 2)[:10].any()
    # the forward sweep is that of the default call
    assert (_cell(sh, 1) == _cell(both, 1)).all()
    assert (sh.labels[10:] == both.labels[10:]).all()
    assert sh.n_objects_per_frame == [1] * 10 + [2] * 20
    assert sh.init_frame == 0


def test_lost_cell_stays_empty_and_is_reported():
    # the disc of cell 6 is away on frames 12..17 and back from 18, with no new click
    frames = _movie(lambda t: [_a(t)] + ([_c(t)] if not 12 <= t < 18 else []))
    demo = fk.PointDemo()
    sh = _track(demo, frames, {2: [(0, 30.0, 20.0, 1)], 6: [(0, 100.0, 30.0, 1)]})
    assert all(_cell(sh, 6)[t].any() for t in range(12))
    assert not _cell(sh, 6)[12:].any()
    assert all(_cell(sh, 2)[t].any() for t in range(30))
    assert sh.init_trail[0]["lost"] == {6: 12}


def test_no_points_error_marks_the_group_lost():
    frames = _movie(lambda t: [_a(t), _c(t)])
    demo = fk.PointDemo(lose_at={5})
    sh = _track(demo, frames, {2: [(0, 30.0, 20.0, 1)], 6: [(0, 100.0, 30.0, 1)]})
    assert sh.labels[:5].any(axis=(1, 2)).all() and not sh.labels[5:].any()
    assert sh.init_trail[0]["lost"] == {2: 5, 6: 5}


def test_other_errors_propagate():
    class Broken(fk.PointDemo):
        def propagate_in_video(self, *a, **k):
            raise RuntimeError("CUDA out of memory")

    frames = _movie(lambda t: [_a(t)])
    with pytest.raises(RuntimeError, match="out of memory"):
        _track(Broken(), frames, {1: [(0, 30.0, 20.0, 1)]})


def test_chunked_carries_seeds_across_segments():
    frames = _movie(lambda t: [_a(t), _b(t), _c(t)])
    clicks = {
        1: [(0, 30.0, 20.0, 1)],
        2: [(0, 90.0, 100.0, 1)],
        3: [(20, 100.0, 30.0, 1)],
    }
    whole = _track(fk.PointDemo(), frames, clicks)
    demo = fk.PointDemo()
    sh = _track(demo, frames, clicks, chunk_frames=8)
    assert (sh.labels == whole.labels).all()
    # a carried cell keeps the previous segment's mask on the shared frame: no double write
    assert sh.overlap_pixels == 0
    assert sh.n_objects_per_frame == whole.n_objects_per_frame == [3] * 30
    fwd = [(p["segment"], p["group_frame"], p["cells"]) for p in _passes(sh, "forward")]
    assert fwd == [
        ([0, 8], 0, [1, 2]),
        ([7, 15], 7, [1, 2]),
        ([14, 22], 14, [1, 2]),
        ([14, 22], 20, [3]),
        ([21, 29], 21, [1, 2, 3]),
        ([28, 30], 28, [1, 2, 3]),
    ]
    # reverse segments in original time; the one with no seed ([22, 30]) is skipped
    rev = [(p["segment"], p["group_frame"]) for p in _passes(sh, "reverse")]
    assert rev == [([15, 23], 20), ([8, 16], 15), ([1, 9], 8), ([0, 2], 1)]
    # every forward segment after the first starts with one carried click per cell, at the
    # interior point of the previous segment's mask on the shared frame
    starts = {2: 7, 3: 14, 5: 21, 6: 28}  # state number -> shared frame
    for n, a in starts.items():
        got = {c[2]: c[3] for c in demo.clicks if c[0] == n}
        assert set(got) == set(fwd[n - 1][2])
        for cell, pts in got.items():
            y, x = interior_point(_cell(sh, cell)[a])
            np.testing.assert_allclose(pts, [[x / SIDE, y / SIDE]])


def test_lost_on_segment_last_frame_is_not_carried():
    # cell 3's disc is away on frame 7 (the last frame of segment [0, 8]) and back from 8
    frames = _movie(lambda t: [_a(t)] + ([_c(t)] if t != 7 else []))
    demo = fk.PointDemo()
    sh = _track(
        demo,
        frames,
        {1: [(0, 30.0, 20.0, 1)], 3: [(0, 100.0, 30.0, 1)]},
        chunk_frames=8,
    )
    assert sh.init_trail[0]["lost"] == {3: 7}
    assert all(c[2] != 3 for c in demo.clicks if c[0] >= 2)
    assert all(p["cells"] == [1] for p in sh.init_trail[1:])
    assert all(_cell(sh, 3)[t].any() for t in range(7))
    assert not _cell(sh, 3)[7:].any()
    assert all(_cell(sh, 1)[t].any() for t in range(30))


def test_pool_limit_raises():
    frames = _movie(lambda t: [_a(t), _b(t)])
    demo = fk.PointDemo()
    demo.max_num_objects = 1
    with pytest.raises(ValueError, match="exceed the object pool") as e:
        track_window_points(
            demo,
            frames,
            WIN,
            {1: [(0, 30.0, 20.0, 1)], 2: [(0, 90.0, 100.0, 1)]},
            4,
            verbose=False,
        )
    assert str(e.value) == (
        "window 4: 2 clicked cells exceed the object pool max_num_objects=1"
    )
    assert demo.n_init == 0


def test_overlap_written_in_cell_order():
    # cells 4 and 7 click the same disc; cell 4's passes run after cell 7's
    frames = _movie(lambda t: [_a(t)])
    demo = fk.PointDemo()
    sh = _track(demo, frames, {7: [(0, 30.0, 20.0, 1)], 4: [(10, 30.0, 30.0, 1)]})
    assert [p["cells"] for p in sh.init_trail] == [[7], [4], [4]]
    assert sh.local_to_obj == [4, 7]
    assert not _cell(sh, 4).any()
    for t in range(30):
        assert (_cell(sh, 7)[t] == _mask(_a(t))).all()
    assert sh.overlap_pixels == int((sh.labels > 0).sum()) > 0


def test_interior_point():
    m = np.zeros((20, 20), bool)
    m[5:10, 2:15] = True
    assert interior_point(m) == (7, 4)  # the first of the row of maxima
    # the array border is an edge: a corner cell is clicked inside, not on the border
    m = np.zeros((20, 20), bool)
    m[0:5, 0:5] = True
    assert interior_point(m) == (2, 2)
