"""Clicked cells merged into the text-prompt result (`merge_click_volume`), pure numpy."""

import numpy as np
import pytest
import test_tracking_fakes as fk

from cellsam3.video.merge import CLIP_COVER, CLIP_MIN_FRAMES, merge_click_volume

SIDE = 64


def disc(cy, cx, r):
    return fk.disc(SIDE, cy, cx, r)


def box(y0, y1, x0, x1):
    m = np.zeros((SIDE, SIDE), bool)
    m[y0:y1, x0:x1] = True
    return m


def on(mask, frames):
    return {t: mask for t in frames}


def paint(T, tracks):
    """`tracks`: {id: {frame: mask}} -> `(T, SIDE, SIDE)` int32; later ids paint on top."""
    vol = np.zeros((T, SIDE, SIDE), "int32")
    for i, track in tracks.items():
        for t, m in track.items():
            vol[t][m] = i
    return vol


def merge(auto, clicks, **kw):
    """Consume the canvases -> `(volume, conflicts per frame, stats)`."""
    canvases, stats = merge_click_volume(auto, clicks, iou_thresh=0.5, **kw)
    out = np.zeros_like(auto)
    conflicts = []
    for t, canvas, n in canvases:
        out[t] = canvas
        conflicts.append(n)
    return out, conflicts, stats


# ------------------------------------------------------------------ spec cases -----------
def test_missed_cell_is_added():
    T = 6
    auto = paint(
        T, {1: on(disc(16, 16, 6), range(T)), 2: on(disc(16, 48, 6), range(T))}
    )
    clicks = paint(T, {1: on(disc(48, 32, 6), range(T))})
    out, conflicts, stats = merge(auto, clicks)
    want = np.where(auto > 0, auto + 1, 0).astype("int32")
    want[clicks > 0] = 1
    np.testing.assert_array_equal(out, want)
    assert stats["offset"] == 1
    assert stats["cells_added"] == [1]
    assert (stats["auto_dropped"], stats["auto_split"], stats["clipped"]) == (0, 0, 0)
    assert conflicts == [0] * T


def test_found_cell_replaced_no_duplicate():
    T = 8
    auto = paint(
        T, {1: on(disc(32, 30, 8), range(T)), 2: on(disc(10, 54, 5), range(T))}
    )
    clicks = paint(T, {1: on(disc(32, 32, 8), range(T))})
    out, conflicts, stats = merge(auto, clicks)
    # the clicked mask replaces the auto mask: the auto-only pixels of the cell are empty
    want = np.where(auto == 2, 3, 0).astype("int32")
    want[clicks > 0] = 1
    np.testing.assert_array_equal(out, want)
    assert not (out == 2).any()  # auto id 1 (+ offset 1) on no frame
    assert stats["auto_dropped"] == T
    assert stats["cells_added"] == []
    assert stats["auto_split"] == 0 and stats["handed_over"] == {}
    assert conflicts == [0] * T  # a dropped mask is the same cell, not a conflict


def test_auto_track_switching_to_a_neighbour_is_split():
    T = 20
    a, b = disc(32, 20, 6), disc(32, 44, 6)
    auto = paint(T, {1: {**on(a, range(10)), **on(b, range(10, T))}})
    clicks = paint(T, {1: on(a, range(T))})
    out, _, stats = merge(auto, clicks)
    split = stats["offset"] + auto.max() + 1
    want = np.zeros_like(auto)
    want[:, a] = 1
    want[10:, b] = split
    np.testing.assert_array_equal(out, want)
    assert stats["auto_split"] == 1
    assert stats["auto_dropped"] == 10
    assert stats["handed_over"] == {}


def test_hand_over_after_lost_click():
    T = 20
    cell = {t: disc(32, 20 + t, 6) for t in range(T)}  # moves 1 px per frame
    far = disc(10, 54, 5)
    auto = paint(T, {1: cell, 2: on(far, range(T))})
    clicks = paint(T, {1: {t: disc(32, 21 + t, 6) for t in range(10)}})  # lost after 9
    out, _, stats = merge(auto, clicks)
    want = np.zeros_like(auto)
    want[:, far] = 3
    want[clicks > 0] = 1
    for t in range(10, T):
        want[t][cell[t]] = 1  # the auto mask, under the cell number
    np.testing.assert_array_equal(out, want)
    assert stats["handed_over"] == {1: 1}
    assert stats["auto_split"] == 0
    assert stats["auto_dropped"] == 10


def test_hand_over_ends_when_the_auto_id_is_dropped_for_another_cell():
    T = 20
    a, c, d = disc(16, 16, 6), disc(48, 16, 6), disc(48, 48, 6)
    auto = paint(T, {1: {**on(a, range(15)), **on(c, (15, 16)), **on(d, range(17, T))}})
    clicks = paint(T, {1: on(a, range(10)), 2: on(c, range(15, T))})
    out, _, stats = merge(auto, clicks)
    split = stats["offset"] + auto.max() + 1
    want = np.zeros_like(auto)
    want[:15, a] = 1  # clicked on 0-9, the hand-over on 10-14
    want[15:, c] = 2  # auto id 1 matches cell 2 on 15-16: dropped, the hand-over ends
    want[17:, d] = split  # auto id 1 kept again: a new id, not cell 1
    np.testing.assert_array_equal(out, want)
    assert stats["handed_over"] == {1: 1}
    assert stats["auto_split"] == 1
    assert stats["auto_dropped"] == 12


def test_far_auto_tracks_unchanged():
    T = 6
    far = {1: disc(10, 10, 5), 2: disc(10, 54, 5), 3: disc(54, 10, 5)}
    auto = paint(
        T,
        {
            **{i: on(m, range(T)) for i, m in far.items()},
            4: on(disc(40, 44, 7), range(T)),
        },
    )
    clicks = paint(
        T, {1: on(disc(40, 45, 7), range(T)), 2: on(disc(28, 28, 5), range(T))}
    )
    out, conflicts, stats = merge(auto, clicks)
    assert stats["offset"] == 2
    for i in far:
        np.testing.assert_array_equal(out == i + 2, auto == i)
    assert not (out == 4 + 2).any()  # the found cell's auto id is dropped
    assert stats["cells_added"] == [2]
    assert conflicts == [0] * T


# ------------------------------------------------------------------ clip rule ------------
def test_clicked_mask_grown_over_a_detected_cell_is_clipped():
    T = 6
    a, b = disc(32, 24, 6), disc(32, 35, 4)  # neighbours, no shared pixel
    auto = paint(T, {1: on(a, range(T)), 2: on(b, range(T))})
    # cell 1's clicked mask grows over all of b on frame 5; b is there since frame 0
    clicks = paint(T, {1: {**on(a, range(5)), 5: a | b}})
    out, conflicts, stats = merge(auto, clicks)
    want = np.zeros_like(auto)
    want[:, a] = 1  # cell 1 keeps only its own area
    want[:, b] = 3  # b keeps its pixels and its id (2 + offset 1)
    np.testing.assert_array_equal(out, want)
    assert stats["clipped"] == 1
    assert conflicts == [0] * T


def test_new_fragment_inside_a_clicked_mask_is_not_clipped():
    T = 6
    cell, frag = disc(32, 32, 8), disc(32, 32, 3)
    # the detector splits a fragment off the cell on the last frame only
    auto = paint(T, {1: on(cell, range(T)), 2: {T - 1: frag}})
    clicks = paint(T, {1: on(cell, range(T))})
    out, conflicts, stats = merge(auto, clicks)
    want = np.zeros_like(auto)
    want[:, cell] = 1  # the clicked pixels win
    np.testing.assert_array_equal(out, want)
    assert stats["clipped"] == 0
    assert conflicts[T - 1] == int(frag.sum())


@pytest.mark.parametrize(
    "earlier, clipped", [(CLIP_MIN_FRAMES, True), (CLIP_MIN_FRAMES - 1, False)]
)
def test_clip_needs_a_detected_cell(earlier, clipped):
    t = 5
    a, b = disc(32, 24, 6), disc(32, 35, 4)
    auto = paint(t + 1, {1: on(a, range(t + 1)), 2: on(b, range(t - earlier, t + 1))})
    clicks = paint(t + 1, {1: {**on(a, range(t)), t: a | b}})
    out, conflicts, stats = merge(auto, clicks)
    assert stats["clipped"] == int(clipped)
    assert (out[t][b] == (3 if clipped else 1)).all()
    assert (out[t][a] == 1).all()
    assert conflicts[t] == (0 if clipped else int(b.sum()))


@pytest.mark.parametrize(
    "cover, clipped", [(CLIP_COVER, True), (CLIP_COVER - 0.1, False)]
)
def test_clip_needs_half_of_the_auto_mask(cover, clipped):
    T = 4
    t = T - 1
    a, b = box(20, 40, 10, 30), box(26, 34, 30, 40)  # b: 8 x 10 px, right of a
    leak = box(26, 34, 30, 30 + round(cover * 10))  # `cover` of b's columns
    auto = paint(T, {1: on(a, range(T)), 2: on(b, range(T))})
    clicks = paint(T, {1: {**on(a, range(t)), t: a | leak}})
    out, conflicts, stats = merge(auto, clicks)
    assert stats["clipped"] == int(clipped)
    assert (out[t][leak] == (3 if clipped else 1)).all()
    assert (out[t][b & ~leak] == 3).all()
    assert conflicts[t] == (0 if clipped else int(leak.sum()))


def test_clip_protects_a_handed_over_track():
    T = 10
    a, d = disc(32, 20, 5), disc(32, 36, 9)  # no shared pixel
    auto = paint(T, {1: on(a, range(T)), 2: on(d, range(T))})
    # cell 1 is lost after frame 4; cell 2's clicked mask grows over a on frame 7
    clicks = paint(T, {1: on(a, range(5)), 2: {**on(d, range(T)), 7: d | a}})
    out, _, stats = merge(auto, clicks)
    want = np.zeros_like(auto)
    want[:, a] = 1  # clicked on 0-4, the hand-over from 5, also on frame 7
    want[:, d] = 2
    np.testing.assert_array_equal(out, want)
    assert stats["handed_over"] == {1: 1}
    assert stats["clipped"] == 1


# ------------------------------------------------------------------ ids ------------------
def test_offset_reserves_cells_without_a_mask():
    T = 3
    auto = paint(T, {1: on(disc(16, 16, 5), range(T))})
    clicks = paint(T, {1: on(disc(48, 48, 5), range(T))})
    out, _, stats = merge(auto, clicks, n_cells=3)  # cells 2 and 3 got no mask
    assert stats["offset"] == 3
    np.testing.assert_array_equal(out == 4, auto == 1)


def test_shapes_must_agree():
    with pytest.raises(ValueError, match="one"):
        merge_click_volume(
            np.zeros((2, 4, 4), "int32"), np.zeros((2, 4, 5), "int32"), iou_thresh=0.5
        )


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_every_output_id_has_one_source(seed):
    """Random tracks that jump between spots: no id collides, no auto id holds two cells."""
    rng = np.random.default_rng(seed)
    spots = [disc(cy, cx, 5) for cy in (10, 32, 54) for cx in (10, 32, 54)]
    T = 16

    def tracks(n, leak):
        out = {}
        for i in range(1, n + 1):
            t0, t1 = sorted(rng.integers(0, T, 2).tolist())
            out[i] = {}
            for t in range(t0, t1 + 1):
                if t == t0 or rng.random() < 0.2:
                    m = spots[rng.integers(len(spots))]
                if leak and rng.random() < 0.2:
                    out[i][t] = m | spots[rng.integers(len(spots))]
                else:
                    out[i][t] = m
        return out

    auto = paint(T, tracks(6, leak=False))
    clicks = paint(T, tracks(3, leak=True))
    out, _, stats = merge(auto, clicks)
    offset = stats["offset"]
    assert (
        out[clicks > 0] != 0
    ).all()  # a clicked pixel holds its cell or a clipped cell
    assert ((out == clicks) | (auto > 0))[
        out > 0
    ].all()  # every other pixel is an auto pixel
    for o in np.unique(out[out > offset]).tolist():
        assert np.unique(auto[out == o]).size == 1  # one auto id per offset or new id
    for c in range(1, offset + 1):
        held = (out == c) & (
            clicks != c
        )  # a hand-over: one auto id, never the cell's frames
        assert np.unique(auto[held]).size <= 1
        assert not held[(clicks == c).any(axis=(1, 2))].any()
