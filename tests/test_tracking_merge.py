"""Clicked cells merged into the text-prompt result (`merge_click_volume`), pure numpy."""

import numpy as np
import pytest
import test_tracking_fakes as fk

from cellsam3.video.merge import (
    CLIP_COVER,
    CLIP_MIN_AREA,
    CLIP_MIN_FRAMES,
    merge_click_volume,
)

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


def merge(auto, clicks, *, iou_thresh=0.5, n_cells=None):
    """Consume the canvases -> `(volume, conflicts per frame, stats)`."""
    if n_cells is None:
        n_cells = int(clicks.max())
    canvases, stats = merge_click_volume(
        auto, clicks, iou_thresh=iou_thresh, n_cells=n_cells
    )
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
    # auto id 1 (+ offset 1) on no frame
    assert not (out == 2).any()
    assert stats["auto_dropped"] == T
    assert stats["cells_added"] == []
    assert stats["auto_split"] == 0 and stats["handed_over"] == {}
    # a dropped mask is the same cell, not a conflict
    assert conflicts == [0] * T


def test_auto_track_switching_to_a_neighbour_is_split():
    T = 20
    a, b = disc(32, 20, 6), disc(32, 44, 6)
    # after the switch the auto mask still touches the clicked cell, but covers less than half
    # of it: the cell does not keep it as its match
    sliver = a & (np.arange(SIDE) >= 25)
    auto = paint(T, {1: {**on(a, range(10)), **on(b | sliver, range(10, T))}})
    clicks = paint(T, {1: on(a, range(T))})
    out, conflicts, stats = merge(auto, clicks)
    split = stats["offset"] + auto.max() + 1
    want = np.zeros_like(auto)
    want[:, a] = 1
    want[10:, b] = split
    np.testing.assert_array_equal(out, want)
    assert stats["auto_split"] == 1
    assert stats["auto_dropped"] == 10
    assert stats["handed_over"] == {}
    assert conflicts == [0] * 10 + [int(sliver.sum())] * 10


def test_hand_over_after_lost_click():
    T = 20
    # moves 1 px per frame
    cell = {t: disc(32, 20 + t, 6) for t in range(T)}
    far = disc(10, 54, 5)
    auto = paint(T, {1: cell, 2: on(far, range(T))})
    # lost after frame 9
    clicks = paint(T, {1: {t: disc(32, 21 + t, 6) for t in range(10)}})
    out, _, stats = merge(auto, clicks)
    want = np.zeros_like(auto)
    want[:, far] = 3
    want[clicks > 0] = 1
    for t in range(10, T):
        want[t][cell[t]] = 1  # the auto mask, under the cell number
    np.testing.assert_array_equal(out, want)
    assert stats["handed_over"] == {1: 1}
    assert stats["hand_overs"] == 1
    assert stats["auto_split"] == 0
    assert stats["auto_dropped"] == 10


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
    # the found cell's auto id is dropped
    assert not (out == 4 + 2).any()
    assert stats["cells_added"] == [2]
    assert conflicts == [0] * T


# ------------------------------------------------------------------ match ----------------
@pytest.mark.parametrize("r, sister_clipped", [(13, False), (10, True)])
def test_grown_mask_keeps_its_own_match(r, sister_clipped):
    """Review probe 1: cell 2's mask grows to more than 2x its own auto match (IoU < 0.5) and
    over its sister, cell 1, whose track was handed over after frame 4."""
    T = 10
    a139, a140 = disc(32, 20, 6), disc(32, 34, 6)
    grown = disc(32, 27, r) | a139 | a140
    assert a140.sum() < 0.5 * grown.sum()
    assert (a139.sum() >= CLIP_MIN_AREA * grown.sum()) == sister_clipped
    auto = paint(T, {1: on(a139, range(T)), 2: on(a140, range(T))})
    clicks = paint(T, {1: on(a139, range(5)), 2: {**on(a140, range(T)), 7: grown}})
    out, conflicts, stats = merge(auto, clicks)
    want = np.zeros_like(auto)
    want[:, a139] = 1  # clicked on 0-4, the hand-over from 5
    want[:, a140] = 2
    # cell 2 keeps its own pixels: its match carries over from frame 6, so it is dropped, not
    # clipped. The sister is clipped only when it is CLIP_MIN_AREA of the grown mask.
    want[7][grown & ~a139] = 2
    want[7][a139] = 1 if sister_clipped else 2
    np.testing.assert_array_equal(out, want)
    assert stats["clipped"] == int(sister_clipped)
    assert conflicts == [0] * 7 + [0 if sister_clipped else int(a139.sum())] + [0] * 2
    assert stats["handed_over"] == {1: 1}
    assert (stats["auto_split"], stats["auto_dropped"]) == (0, 5 + T)


def test_equal_size_sister_after_hand_over_is_clipped():
    """Review probe 2: cell 2's grown mask has IoU >= 0.5 with its sister's handed-over track
    (149 of 286 px), not with its own (137 px). One to one, the sister keeps its track."""
    T = 10
    a139, a140 = disc(32, 20, 7), disc(32, 36, 6.5)
    auto = paint(T, {1: on(a139, range(T)), 2: on(a140, range(T))})
    clicks = paint(
        T, {1: on(a139, range(5)), 2: {**on(a140, range(T)), 7: a139 | a140}}
    )
    out, conflicts, stats = merge(auto, clicks)
    want = np.zeros_like(auto)
    want[:, a139] = 1  # clicked on 0-4, the hand-over from 5, clipped-protected on 7
    want[:, a140] = 2
    np.testing.assert_array_equal(out, want)
    assert stats["clipped"] == 1
    assert stats["handed_over"] == {1: 1}
    assert (stats["auto_split"], stats["auto_dropped"]) == (0, 5 + T)
    assert conflicts == [0] * T


@pytest.mark.parametrize("cover, kept", [(CLIP_COVER, True), (CLIP_COVER - 0.1, False)])
def test_cell_keeps_its_match_while_it_covers_half(cover, kept):
    T = 4
    t = T - 1
    own = box(20, 28, 10, 20)  # 80 px
    part = box(20, 28, 10, 10 + round(cover * 10))
    leak = box(40, 48, 40, 50)  # 80 px of background: IoU with own < 0.5
    auto = paint(T, {1: on(own, range(T))})
    clicks = paint(T, {1: {**on(own, range(t)), t: part | leak}})
    out, conflicts, stats = merge(auto, clicks)
    split = stats["offset"] + auto.max() + 1
    want = np.zeros_like(auto)
    want[:t, own] = 1
    want[t][own] = 0 if kept else split  # a kept match is dropped, else a new id
    want[t][part | leak] = 1
    np.testing.assert_array_equal(out, want)
    assert stats["auto_dropped"] == t + int(kept)
    assert stats["auto_split"] == int(not kept)
    assert conflicts[t] == (0 if kept else int(part.sum()))


def test_leaking_last_frame_still_hands_over():
    T = 10
    a = disc(32, 32, 6)
    leak = a | box(10, 20, 10, 30)  # 313 px: IoU with a is 0.36
    auto = paint(T, {1: on(a, range(T))})
    clicks = paint(T, {1: {**on(a, range(5)), 5: leak}})
    out, _, stats = merge(auto, clicks)
    want = np.zeros_like(auto)
    want[:, a] = 1  # clicked on 0-5, the hand-over from 6
    want[5][leak] = 1
    np.testing.assert_array_equal(out, want)
    assert stats["handed_over"] == {1: 1}
    assert (stats["auto_split"], stats["auto_dropped"], stats["clipped"]) == (0, 6, 0)


def test_handed_over_track_is_matched_to_its_cell():
    """A handed-over track counts as matched to its cell, so another cell cannot match it:
    here cell 2's clicked mask sits on it and is clipped there (ruling 2026-10-29)."""
    T = 20
    a, c, d = disc(16, 16, 6), disc(48, 16, 6), disc(48, 48, 6)
    auto = paint(T, {1: {**on(a, range(15)), **on(c, (15, 16)), **on(d, range(17, T))}})
    clicks = paint(T, {1: on(a, range(10)), 2: on(c, range(15, T))})
    out, conflicts, stats = merge(auto, clicks)
    want = np.zeros_like(auto)
    want[:15, a] = 1  # clicked on 0-9, the hand-over on 10-14
    want[15:17, c] = 1  # still the hand-over: cell 2 is clipped on it
    want[17:, c] = 2
    want[17:, d] = 1
    np.testing.assert_array_equal(out, want)
    assert stats["handed_over"] == {1: 1}
    assert stats["clipped"] == 2
    assert stats["cells_added"] == [2]
    assert (stats["auto_split"], stats["auto_dropped"]) == (0, 10)
    assert conflicts == [0] * T


def test_hand_over_in_a_gap():
    """Cell 1 is clicked on 0-2, 6-8 and 12-15. Auto id 1 follows it to frame 11, then moves to
    another cell on the return frame 12."""
    T = 16
    p, q = disc(32, 20, 6), disc(32, 44, 6)
    auto = paint(T, {1: {**on(p, range(12)), **on(q, range(12, T))}})
    clicks = paint(T, {1: on(p, [*range(3), *range(6, 9), *range(12, T)])})
    out, _, stats = merge(auto, clicks)
    split = stats["offset"] + auto.max() + 1
    want = np.zeros_like(auto)
    # clicked, or the auto mask under the cell number in the gaps 3-5 and 9-11
    want[:, p] = 1
    # on 6 the track matches the cell again and is dropped; on 12 it does not: a new id,
    # never a second mask with id 1
    want[12:, q] = split
    np.testing.assert_array_equal(out, want)
    assert stats["hand_overs"] == 2
    assert stats["handed_over"] == {1: 1}
    assert stats["auto_split"] == 1
    assert stats["auto_dropped"] == 6


def test_hand_over_records_cell_and_auto_id():
    T = 8
    p, q = disc(32, 20, 6), disc(32, 44, 6)
    far1, far2 = disc(8, 8, 4), disc(8, 56, 4)
    auto = paint(T, {1: on(far1, range(T)), 2: on(far2, range(T)), 3: on(p, range(T))})
    # cell 1: no auto mask; cell 2: auto id 3 on 0-3, then lost
    clicks = paint(T, {1: on(q, range(T)), 2: on(p, range(4))})
    out, _, stats = merge(auto, clicks)
    want = np.zeros_like(auto)
    want[:, far1] = 1 + 2
    want[:, far2] = 2 + 2
    want[:, q] = 1
    want[:, p] = 2
    np.testing.assert_array_equal(out, want)
    assert stats["handed_over"] == {2: 3}
    assert stats["cells_added"] == [1]


def test_iou_tie_at_the_threshold_goes_to_the_lower_auto_id():
    """Two auto halves of one cell, each with IoU exactly 0.5: the lower auto id is the match,
    so the cell hands over to it after frame 2."""
    T = 5
    left, right = box(28, 36, 20, 25), box(28, 36, 25, 30)
    auto = paint(T, {1: on(left, range(T)), 2: on(right, range(T))})
    clicks = paint(T, {1: on(left | right, range(3))})
    out, conflicts, stats = merge(auto, clicks)
    want = np.zeros_like(auto)
    want[:, left] = 1
    want[:3, right] = (
        1  # pasted: auto id 2 is present on fewer than CLIP_MIN_FRAMES frames
    )
    want[3:, right] = 2 + 1
    np.testing.assert_array_equal(out, want)
    assert stats["handed_over"] == {1: 1}
    assert (stats["auto_dropped"], stats["clipped"]) == (3, 0)
    assert conflicts == [int(right.sum())] * 3 + [0] * 2


def test_iou_tie_between_two_cells_goes_to_the_lower_cell():
    """One auto mask, two clicked halves with IoU exactly 0.5 each: cell 1 matches it."""
    T = 4
    left, right = box(28, 36, 20, 25), box(28, 36, 25, 30)
    auto = paint(T, {1: on(left | right, range(T))})
    clicks = paint(T, {1: on(left, range(2)), 2: on(right, range(2))})
    out, conflicts, stats = merge(auto, clicks)
    want = np.zeros_like(auto)
    want[:2] = clicks[:2]
    want[2:, left | right] = 1  # cell 1 hands over after frame 1
    np.testing.assert_array_equal(out, want)
    assert stats["cells_added"] == [2]
    assert stats["handed_over"] == {1: 1}
    assert stats["auto_dropped"] == 2
    assert conflicts == [0] * T


def test_low_iou_thresh_drops_only_the_best_match():
    """At `iou_thresh` 0.3 two auto masks pass for one cell (IoU 0.6 and 0.4): only the best
    is dropped; the other goes to the clip rule."""
    T = 5
    big, small = box(28, 36, 20, 26), box(28, 36, 26, 30)
    auto = paint(T, {1: on(big, range(T)), 2: on(small, range(T))})
    clicks = paint(T, {1: on(big | small, range(T))})
    out, conflicts, stats = merge(auto, clicks, iou_thresh=0.3)
    want = np.zeros_like(auto)
    want[:, big | small] = 1
    want[CLIP_MIN_FRAMES:, small] = 2 + 1
    np.testing.assert_array_equal(out, want)
    assert stats["auto_dropped"] == T
    assert stats["clipped"] == T - CLIP_MIN_FRAMES
    assert conflicts == [int(small.sum())] * CLIP_MIN_FRAMES + [0] * (
        T - CLIP_MIN_FRAMES
    )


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


def test_lasting_fragment_is_not_clipped():
    """Review probe 2b: the detector splits a small part (29 of 253 px) off the cell on every
    frame. It is less than CLIP_MIN_AREA of the clicked mask, so the clicked pixels win."""
    T = 8
    cell, frag = disc(32, 32, 9), disc(32, 36, 3)
    auto = paint(T, {1: on(cell, range(T)), 2: on(frag, range(T))})
    clicks = paint(T, {1: on(cell, range(T))})
    out, conflicts, stats = merge(auto, clicks)
    np.testing.assert_array_equal(out, clicks)
    assert stats["clipped"] == 0
    assert conflicts == [int(frag.sum())] * T


@pytest.mark.parametrize("missing, clipped", [(0, True), (1, False)])
def test_clip_needs_a_cell_sized_auto_mask(missing, clipped):
    """An auto mask of exactly CLIP_MIN_AREA of the clicked mask is clipped; 1 px less is
    not."""
    T = 4
    t = T - 1
    cell = box(28, 36, 20, 30)  # 80 px
    part = box(28, 32, 20, 25)  # 20 px = CLIP_MIN_AREA of the cell
    assert part.sum() == CLIP_MIN_AREA * cell.sum()
    part[28, 20 : 20 + missing] = False
    auto = paint(T, {1: on(cell & ~part, range(T)), 2: on(part, range(T))})
    clicks = paint(T, {1: on(cell, range(T))})
    out, conflicts, stats = merge(auto, clicks)
    want = clicks.copy()
    if clipped:
        want[t][part] = 2 + 1
    np.testing.assert_array_equal(out, want)
    assert stats["clipped"] == int(clipped)
    assert conflicts[t] == (0 if clipped else int(part.sum()))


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
    a, b = box(26, 34, 20, 30), box(26, 34, 30, 40)  # 8 x 10 px each, b right of a
    leak = box(26, 34, 30, 30 + round(cover * 10))  # `cover` of b's columns
    auto = paint(T, {1: on(a, range(T)), 2: on(b, range(T))})
    clicks = paint(T, {1: {**on(a, range(t)), t: a | leak}})
    out, conflicts, stats = merge(auto, clicks)
    assert stats["clipped"] == int(clipped)
    assert (out[t][leak] == (3 if clipped else 1)).all()
    assert (out[t][b & ~leak] == 3).all()
    assert conflicts[t] == (0 if clipped else int(leak.sum()))


# ------------------------------------------------------------------ ids ------------------
def test_offset_reserves_cells_without_a_mask():
    T = 3
    auto = paint(T, {1: on(disc(16, 16, 5), range(T))})
    clicks = paint(T, {1: on(disc(48, 48, 5), range(T))})
    # cells 2 and 3 got no mask
    out, _, stats = merge(auto, clicks, n_cells=3)
    assert stats["offset"] == 3
    np.testing.assert_array_equal(out == 4, auto == 1)


def test_n_cells_is_required():
    z = np.zeros((2, 4, 4), "int32")
    with pytest.raises(TypeError, match="n_cells"):
        merge_click_volume(z, z, iou_thresh=0.5)


def test_shapes_must_agree():
    with pytest.raises(ValueError, match="one"):
        merge_click_volume(
            np.zeros((2, 4, 4), "int32"),
            np.zeros((2, 4, 5), "int32"),
            iou_thresh=0.5,
            n_cells=0,
        )


@pytest.mark.parametrize("seed", range(8))
def test_every_output_id_has_one_source(seed):
    """Random tracks that jump between spots, clicked tracks with gaps and leaks: no id
    collides, no auto id holds two cells, and a cell number holds one auto id per gap."""
    rng = np.random.default_rng(seed)
    spots = [disc(cy, cx, 5) for cy in (10, 32, 54) for cx in (10, 32, 54)]
    T = 16

    def tracks(n, clicked):
        out = {}
        for i in range(1, n + 1):
            t0, t1 = sorted(rng.integers(0, T, 2).tolist())
            out[i] = {}
            for t in range(t0, t1 + 1):
                if t == t0 or rng.random() < 0.2:
                    m = spots[rng.integers(len(spots))]
                if clicked and t > t0 and rng.random() < 0.2:
                    continue  # a gap in the click track
                if clicked and rng.random() < 0.2:
                    out[i][t] = m | spots[rng.integers(len(spots))]
                else:
                    out[i][t] = m
        return out

    auto = paint(T, tracks(6, clicked=False))
    clicks = paint(T, tracks(3, clicked=True))
    out, _, stats = merge(auto, clicks)
    offset = stats["offset"]
    # one auto id per offset or new id
    for o in np.unique(out[out > offset]).tolist():
        assert np.unique(auto[out == o]).size == 1
    for c in range(1, offset + 1):
        # a hand-over: never on the cell's frames, never before its first frame, and one
        # auto id per gap
        held = (out == c) & (clicks != c)
        present = (clicks == c).any(axis=(1, 2))
        assert not held[present].any()
        assert not held[: np.argmax(present) if present.any() else T].any()
        gap = np.cumsum(present)
        for g in np.unique(gap[~present]).tolist():
            frames = ~present & (gap == g)
            assert np.unique(auto[frames][held[frames]]).size <= 1
