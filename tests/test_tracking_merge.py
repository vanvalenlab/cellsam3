"""Clicked cells merged onto the text-prompt result (`merge_click_volume`, and the detect
path's assembly `sequence._assemble_detect` on the text path's labels), pure numpy."""

import numpy as np
import pytest
import test_tracking_fakes as fk

from cellsam3.video.config import TrackingConfig
from cellsam3.video.merge import (
    CLIP_COVER,
    CLIP_MIN_AREA,
    CLIP_MIN_FRAMES,
    NOT_ADOPTED_LATE,
    NOT_ADOPTED_NO_FRAMES,
    NOT_ADOPTED_TAKEN,
    merge_click_volume,
)
from cellsam3.video.sequence import _assemble_detect, _assemble_text

SIDE = 64
D = 20.0  # the text path bridges 0.5 * D = 10 px per frame of gap, over 8 frames at most
CFG = TrackingConfig(diameter=D, bridge_max_gap=8, bridge_max_move=0.5)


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


def merge(auto, clicks, *, iou_thresh=0.5, n_cells=None, runs=None, points=None):
    """Consume the canvases -> `(volume, conflicts per frame, stats)`."""
    if n_cells is None:
        n_cells = int(clicks.max())
    canvases, stats = merge_click_volume(
        auto,
        clicks,
        iou_thresh=iou_thresh,
        n_cells=n_cells,
        runs=runs,
        points=points,
    )
    out = np.zeros_like(auto)
    conflicts = []
    for t, canvas, n in canvases:
        out[t] = canvas
        conflicts.append(n)
    return out, conflicts, stats


def text_labels(auto):
    """The text path's final labels of the text canvases `auto` (`sequence._assemble_text`,
    as `run_sequence` without points) -> `(labels, rows as tuples)`."""
    canvases = ((t, auto[t], 0) for t in range(len(auto)))
    labels, rows, _ = _assemble_text(canvases, auto.shape, CFG, D, False)
    return labels, [tuple(r) for r in rows.tolist()]


def merged_labels(auto, clicks, *, n_cells=None, points=None):
    """`run_sequence(detect=True)` from the text canvases `auto` on: the text path's final
    labels, then the merge (with the text labels' runs from their rows, and `points` in cell
    numbers) and the final assembly (`sequence._assemble_detect`) -> `(labels, rows as
    tuples, assemble stats, merge stats)`."""
    if n_cells is None:
        n_cells = int(clicks.max())
    text, text_rows = text_labels(auto)
    runs = {lab: (b, e) for lab, b, e, _ in text_rows}
    seams = np.zeros(len(auto), "int64")
    labels, rows, st, ms = _assemble_detect(
        text, clicks, seams, n_cells, CFG, False, runs=runs, points=points
    )
    return labels, [tuple(r) for r in rows.tolist()], st, ms


def click(cell, t, y, x, label=1):
    """One click row `(cell number, frame, y, x, label)`, as the merge reads it."""
    return [cell, t, y, x, label]


def owners(labels, sources):
    """`{output label: set of source ids under it on any frame}`."""
    out = {}
    for lab, src in zip(labels.ravel().tolist(), sources.ravel().tolist()):
        if lab and src:
            out.setdefault(lab, set()).add(src)
    return out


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
    # the cell takes the auto track on the track's first frame: no earlier frames to adopt
    assert (stats["join_ids"], stats["adopted"]) == ({}, {})
    assert stats["not_adopted"] == {1: NOT_ADOPTED_NO_FRAMES}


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
@pytest.mark.parametrize("r, protected", [(10, True), (13, True), (20, False)])
def test_grown_mask_keeps_its_own_match(r, protected):
    """Review probe 1: cell 2's mask grows to more than 2x its own auto match (IoU < 0.5) and
    over its sister, cell 1, whose track was handed over after frame 4. The sister's track only
    touches cell 2 (IoU < 0.5), so the hand-over holds. The clip protects it also when the leak
    is several times its size: the size is half of cell 2's mask when that is more than its
    match (113 px). r=13 (529 px, the real probe): 113 >= a quarter of 264.5 px. r=20
    (1257 px): 113 < a quarter of 628.5 px, so the leak paints over the sister on frame 7."""
    T = 10
    a139, a140 = disc(32, 20, 6), disc(32, 34, 6)
    grown = disc(32, 27, r) | a139 | a140
    assert a140.sum() < 0.5 * grown.sum()
    assert a139.sum() < 0.5 * grown.sum()
    size = max(a140.sum(), grown.sum() / 2)
    assert (a139.sum() >= CLIP_MIN_AREA * size) == protected
    auto = paint(T, {1: on(a139, range(T)), 2: on(a140, range(T))})
    clicks = paint(T, {1: on(a139, range(5)), 2: {**on(a140, range(T)), 7: grown}})
    out, conflicts, stats = merge(auto, clicks)
    want = np.zeros_like(auto)
    want[:, a139] = 1  # clicked on 0-4, the hand-over from 5
    want[:, a140] = 2
    # cell 2 keeps its own pixels: its match carries over from frame 6, so it is dropped, not
    # clipped
    want[7][grown & ~a139] = 2
    if not protected:
        want[7][a139] = 2
    np.testing.assert_array_equal(out, want)
    assert stats["clipped"] == int(protected)
    assert conflicts == [0] * 7 + [0 if protected else int(a139.sum())] + [0] * 2
    assert (stats["handed_over"], stats["hand_overs"]) == ({1: 1}, 1)
    assert (stats["auto_split"], stats["auto_dropped"]) == (0, 5 + T)


def test_leak_over_a_handed_over_sister_keeps_the_hand_over():
    """Review probe 2: cell 2's grown mask has IoU 0.52 with its sister's handed-over track
    (149 of 286 px), but cell 2 keeps its own match (137 px) from frame 6, so matching does not
    give it the sister's track: the hand-over holds (ruling 2026-10-29). The clip keeps the
    sister's pixels under cell 1's number (149 px >= a quarter of 143 px, half of cell 2's
    mask)."""
    T = 10
    a139, a140 = disc(32, 20, 7), disc(32, 36, 6.5)
    assert (a139.sum(), a140.sum(), (a139 | a140).sum()) == (149, 137, 286)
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
    assert (stats["handed_over"], stats["hand_overs"]) == ({1: 1}, 1)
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


def test_hand_over_ends_when_the_track_switches_to_a_clicked_cell():
    """Cell 1 is lost after frame 9; its handed-over track moves onto clicked cell 2 on 15-16
    and then to a third spot. The hand-over ends on 15: cell 2 keeps its clicked mask and
    matches the track, and cell 1's number never shows on cell 2 (ruling 2026-10-29). Cell 1
    comes back on the last frame: the track is not its hand-over any more, so its id stays."""
    T = 20
    a, c, d = disc(16, 16, 6), disc(48, 16, 6), disc(48, 48, 6)
    auto = paint(T, {1: {**on(a, range(15)), **on(c, (15, 16)), **on(d, range(17, T))}})
    clicks = paint(T, {1: on(a, [*range(10), T - 1]), 2: on(c, range(15, T))})
    out, conflicts, stats = merge(auto, clicks)
    split = stats["offset"] + auto.max() + 1
    want = np.zeros_like(auto)
    want[:15, a] = 1  # clicked on 0-9, the hand-over on 10-14
    want[T - 1, a] = 1
    want[15:, c] = 2  # the track is cell 2's match on 15-16: dropped
    want[17:, d] = split  # the track after its drop
    np.testing.assert_array_equal(out, want)
    assert not (out[15:][:, c] == 1).any()
    assert (stats["handed_over"], stats["hand_overs"]) == ({1: 1}, 1)
    assert stats["clipped"] == 0
    assert stats["cells_added"] == []
    assert (stats["auto_split"], stats["auto_dropped"]) == (1, 10 + 2)
    assert conflicts == [0] * T


@pytest.mark.parametrize("extra", [0, 1])
@pytest.mark.parametrize("own_match", [False, True])
def test_hand_over_ends_when_another_cell_matches_the_track(own_match, extra):
    """Cell 2's mask holds all of cell 1's handed-over track (80 px) and 80 + `extra` px more:
    cell 2's own auto track (`own_match`) or background. The hand-over ends only when cell 2
    takes the track as its match: IoU 0.5 (`extra` 0) and no match of its own. With its own
    match (carried over from frame 4), cell 2 only grows over the track, also at IoU 0.5: the
    hand-over holds, and the clip protects the track under cell 1's number, as below 0.5."""
    ends = extra == 0 and not own_match
    T = 8
    one = box(20, 28, 10, 20)  # 80 px
    two = box(28, 36, 10, 20)  # 80 px
    ext = box(36, 37, 10, 10 + extra)
    grown = one | two | ext
    if own_match:
        auto = paint(T, {1: on(one, range(T)), 2: on(two, range(T))})
        clicks = paint(
            T, {1: on(one, range(3)), 2: {**on(two, range(5)), **on(grown, (5, 6, 7))}}
        )
    else:
        auto = paint(T, {1: on(one, range(T))})
        clicks = paint(T, {1: on(one, range(3)), 2: on(grown, (5, 6, 7))})
    out, conflicts, stats = merge(auto, clicks)
    want = np.where(clicks > 0, clicks, 0).astype("int32")
    want[3:5, one] = 1  # the hand-over
    if not ends:
        want[5:, one] = 1  # the hand-over, clipped-protected
    np.testing.assert_array_equal(out, want)
    assert (stats["handed_over"], stats["hand_overs"]) == ({1: 1}, 1)
    # ends: cell 2 matches cell 1's track on 5-7, so it is dropped
    assert stats["auto_dropped"] == 3 + (T if own_match else 0) + (3 if ends else 0)
    assert stats["clipped"] == (0 if ends else 3)
    assert stats["cells_added"] == ([2] if not (own_match or ends) else [])
    assert stats["auto_split"] == 0
    assert conflicts == [0] * T


@pytest.mark.parametrize("then_lost", [False, True])
def test_hand_over_ends_when_the_other_cells_track_ends(then_lost):
    """Cell 1 is lost after frame 4. Cell 2's own auto track ends after frame 7, and on frame 8
    cell 1's handed-over track moves onto cell 2 (the detector switched it). Cell 2 has no
    match to carry over, so it takes the track by IoU: the hand-over ends, and cell 1's number
    never shows on cell 2. With `then_lost`, cell 2 is lost after frame 8, so the track is
    handed over to cell 2, and cell 1 comes back on the last frame: the hand-over to cell 1
    ended on frame 8, so its return does not touch the track."""
    T = 12
    p, q = disc(20, 20, 6), disc(44, 44, 6)
    auto = paint(T, {1: {**on(p, range(8)), **on(q, range(8, T))}, 2: on(q, range(8))})
    if then_lost:
        clicks = paint(T, {1: on(p, [*range(5), T - 1]), 2: on(q, range(9))})
    else:
        clicks = paint(T, {1: on(p, range(5)), 2: on(q, range(T))})
    out, conflicts, stats = merge(auto, clicks)
    want = np.zeros_like(auto)
    want[:8, p] = 1  # clicked on 0-4, the hand-over on 5-7
    # auto id 2 on 0-7, then auto id 1: cell 2's match (dropped), or its hand-over from 9
    want[:, q] = 2
    if then_lost:
        want[T - 1, p] = 1
    np.testing.assert_array_equal(out, want)
    if then_lost:
        assert (stats["handed_over"], stats["hand_overs"]) == ({1: 1, 2: 1}, 2)
    else:
        assert (stats["handed_over"], stats["hand_overs"]) == ({1: 1}, 1)
    assert stats["auto_dropped"] == 5 + 8 + (1 if then_lost else T - 8)
    assert (stats["auto_split"], stats["clipped"], stats["cells_added"]) == (0, 0, [])
    assert conflicts == [0] * T


def test_hand_over_ends_when_two_auto_tracks_swap():
    """Cell 1 is lost after frame 4. On frame 8 the detector swaps the two tracks: cell 1's
    handed-over track (auto id 1) moves onto cell 2, and cell 2's track (auto id 2) onto cell
    1's spot. Cell 2's old match has left its mask, so cell 2 takes auto id 1 by IoU: the
    hand-over ends. Auto id 2 is kept again after its drops, so it gets a new id."""
    T = 10
    p, q = disc(20, 20, 6), disc(20, 44, 6)
    auto = paint(
        T,
        {
            1: {**on(p, range(8)), **on(q, range(8, T))},
            2: {**on(q, range(8)), **on(p, range(8, T))},
        },
    )
    clicks = paint(T, {1: on(p, range(5)), 2: on(q, range(T))})
    out, conflicts, stats = merge(auto, clicks)
    split = stats["offset"] + auto.max() + 1
    want = np.zeros_like(auto)
    want[:8, p] = 1  # clicked on 0-4, the hand-over on 5-7
    want[8:, p] = split
    want[:, q] = 2  # auto id 2 on 0-7, then auto id 1: cell 2's match, dropped
    np.testing.assert_array_equal(out, want)
    assert (stats["handed_over"], stats["hand_overs"]) == ({1: 1}, 1)
    assert (stats["auto_dropped"], stats["auto_split"]) == (5 + 8 + 2, 1)
    assert (stats["clipped"], stats["cells_added"]) == (0, [])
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
    so the cell hands over to it after frame 2. The other half is a text label of T frames
    (at least CLIP_MIN_FRAMES) and a quarter of the cell's size or more: the clip keeps it."""
    T = 5
    left, right = box(28, 36, 20, 25), box(28, 36, 25, 30)
    auto = paint(T, {1: on(left, range(T)), 2: on(right, range(T))})
    clicks = paint(T, {1: on(left | right, range(3))})
    out, conflicts, stats = merge(auto, clicks)
    want = np.zeros_like(auto)
    want[:, left] = 1
    want[:, right] = 2 + 1
    np.testing.assert_array_equal(out, want)
    assert stats["handed_over"] == {1: 1}
    assert (stats["auto_dropped"], stats["clipped"]) == (3, 3)
    assert conflicts == [0] * T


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
    want[:, big] = 1
    want[:, small] = 2 + 1  # a text label of T frames: clipped from its first frame
    np.testing.assert_array_equal(out, want)
    assert stats["auto_dropped"] == T
    assert stats["clipped"] == T and stats["clipped_per_cell"] == {1: T}
    assert conflicts == [0] * T


@pytest.mark.parametrize("on_text", [True, False])
def test_click_point_on_a_small_text_mask_matches_it(on_text):
    """Review probe P1: the text path segments the cell as a small mask (81 px, IoU 0.26 with
    the clicked mask of 317 px), and the cell is clicked on frame 5. A click point on the text
    mask makes it the cell's match (the user pointed at it): it is dropped, the cell is not
    "added", it adopts the text label's frames 0-4, and no ring is cut out of the clicked
    mask. A click point off the text mask (`on_text` False) leaves the text mask: it matches
    nothing, so it is a detected cell inside the clicked mask, and the clip keeps it."""
    T, t0 = 12, 5
    small, big = disc(32, 32, 5), disc(32, 32, 10)
    auto = paint(T, {1: on(small, range(T))})
    clicks = paint(T, {1: on(big, range(t0, T))})
    pts = [click(1, t0, 32, 32 if on_text else 40)]
    labels, rows, _, ms = merged_labels(auto, clicks, points=pts)
    if on_text:
        assert rows == [(1, 0, T - 1, 0)]
        assert all(((labels[t] == 1) == small).all() for t in range(t0))
        assert all(((labels[t] == 1) == big).all() for t in range(t0, T))
        assert ms["cells_added"] == [] and ms["adopted"] == {1: [0, t0 - 1]}
        assert (ms["auto_dropped"], ms["clipped"]) == (T - t0, 0)
    else:
        assert rows == [(1, t0, T - 1, 0), (2, 0, T - 1, 0)]
        assert all(((labels[t] == 1) == (big & ~small)).all() for t in range(t0, T))
        assert ms["cells_added"] == [1]
        assert (ms["auto_dropped"], ms["clipped"]) == (0, T - t0)
        assert ms["clipped_per_cell"] == {1: T - t0}


def test_click_point_does_not_take_another_cells_match():
    """Cell 1 keeps its text label X from frame 2 (its clicked mask covers X). Cell 2 is clicked
    on frame 3 with a point on X: X is cell 1's match, so cell 2 does not take it, and it is
    added. A negative click on X does not count either."""
    T = 6
    x = disc(32, 24, 6)
    auto = paint(T, {1: on(x, range(T))})
    clicks = paint(T, {1: on(x, range(2, T)), 2: on(disc(32, 44, 6), range(3, T))})
    pts = [click(1, 2, 32, 24), click(2, 3, 32, 44), click(2, 3, 32, 24, 0)]
    out, _, stats = merge(auto, clicks, points=pts)
    assert stats["cells_added"] == [2]
    assert stats["auto_dropped"] == T - 2
    np.testing.assert_array_equal(out[2:], clicks[2:])


@pytest.mark.parametrize(
    "row, match",
    [
        (click(3, 0, 1, 1), "outside the 2 cells"),
        (click(1, 2, 1, 1), "2x8x8 volume"),
        (click(1, 0, 8, 1), "2x8x8 volume"),
        ([1, 0, 1, 1], r"\(N, 5\)"),
    ],
)
def test_points_must_be_in_the_volume(row, match):
    z = np.zeros((2, 8, 8), "int32")
    with pytest.raises(ValueError, match=match):
        merge_click_volume(z, z, iou_thresh=0.5, n_cells=2, points=[row])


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


@pytest.mark.parametrize(
    "run, clipped", [(1, False), (CLIP_MIN_FRAMES - 1, False), (CLIP_MIN_FRAMES, True)]
)
def test_new_fragment_inside_a_clicked_mask(run, clipped):
    """The detector splits a part (81 px, more than a quarter of the cell's 236 px match) off
    the clicked cell on the last `run` frames. A text label of fewer than CLIP_MIN_FRAMES
    frames is a fragment of the clicked cell: the clicked pixels win. A longer one is a
    detected cell, and the merge reads its whole run, so it is clipped from its first frame
    (with the count of earlier frames, never: the run ends on the last frame)."""
    T = 8
    s = T - run
    cell, frag = disc(32, 32, 10), disc(32, 32, 5)
    assert frag.sum() >= CLIP_MIN_AREA * (cell.sum() - frag.sum())
    auto = paint(T, {1: on(cell, range(T)), 2: on(frag, range(s, T))})
    clicks = paint(T, {1: on(cell, range(T))})
    out, conflicts, stats = merge(auto, clicks)
    want = clicks.copy()
    if clipped:
        want[s:, frag] = 2 + 1
    np.testing.assert_array_equal(out, want)
    assert stats["clipped"] == (run if clipped else 0)
    n = 0 if clipped else int(frag.sum())
    assert conflicts == [0] * s + [n] * run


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


@pytest.mark.parametrize("via", ["merge", "detect"])
def test_new_neighbour_under_a_leak_is_clipped_from_its_first_frame(via):
    """The real gate on c48d7ac (run B, GT 139 and 140, frames 58-60; run A, GT 371, frames
    56-58): the text label of a neighbour starts on frame s, and the clicked mask has grown
    over it from that frame. The merge reads the label's whole run (`via` "detect": from the
    text path's rows, as `run_sequence` passes them; "merge": read from the labels), so the
    clip keeps the neighbour from frame s. With the count of earlier frames, the leak painted
    one label over both cells on frames s to s + 2."""
    T, s = 10, 4
    a, b = disc(32, 24, 6), disc(32, 35, 4)
    auto = paint(T, {1: on(a, range(T)), 2: on(b, range(s, T))})
    clicks = paint(T, {1: {**on(a, range(s)), **on(a | b, range(s, T))}})
    if via == "merge":
        out, conflicts, stats = merge(auto, clicks)
        want = np.zeros_like(auto)
        want[:, a] = 1
        want[s:, b] = 2 + 1
        np.testing.assert_array_equal(out, want)
        assert conflicts == [0] * T
    else:
        labels, rows, _, stats = merged_labels(auto, clicks)
        assert rows == [(1, 0, T - 1, 0), (2, s, T - 1, 0)]
        assert all(((labels[t] == 1) == a).all() for t in range(T))
        assert all(((labels[t] == 2) == b).all() for t in range(s, T))
    assert stats["clipped"] == T - s and stats["clipped_per_cell"] == {1: T - s}


@pytest.mark.parametrize("how", ["point", "iou", "no_own_match"])
def test_leak_over_a_neighbours_matched_text_mask_is_clipped(how):
    """The real gate (run B, frame 45, GT 135 and 136), offline: cell 1's clicked mask holds its
    own text label X1 and half or more of X2, the text label of clicked cell 2. On frame 0
    cell 2 matches X2: by its click point ("point": its clicked mask is a small part of X2,
    so it keeps X2 on that frame only) or by IoU 0.5 ("iou": the right half of X2; this gap
    is older than the click point rule). X2 is cell 2 there, so cell 1 is clipped out of X2:
    no label holds X1 and most of X2. "no_own_match": X1 is not a text label, so cell 1 has
    no match and can be a cell that the detector merged into X2: it is not clipped (as in
    `test_iou_tie_between_two_cells_goes_to_the_lower_cell`)."""
    T = 5
    x1, x2 = box(24, 40, 8, 24), box(24, 40, 24, 40)  # 256 px each
    left, right = box(24, 40, 24, 32), box(24, 40, 32, 40)  # the halves of X2
    tracks = {2: on(x2, range(T))}
    if how != "no_own_match":
        tracks[1] = on(x1, range(T))
    auto = paint(T, tracks)
    one, two, pts = x1 | left, right, None
    if how == "point":
        two = box(24, 40, 36, 40)  # 64 px of X2: IoU 0.25
        one = one | box(24, 40, 32, 34)  # 0.62 of X2
        pts = [click(2, 0, 30, 38)]
    clicks = paint(T, {1: on(one, range(T)), 2: on(two, range(T))})
    out, _, stats = merge(auto, clicks, points=pts)
    held = one & x2  # cell 1's pixels on X2
    assert (out[:, two] == 2).all()
    if how == "no_own_match":
        assert stats["cells_added"] == [1]
        assert (out[:, held] == 1).all() and stats["clipped"] == 0
        return
    assert stats["cells_added"] == [] and stats["clipped_per_cell"] == {1: T}
    assert (out[0][held] == 0).all()  # X2 is cell 2's match: dropped, not kept
    if how == "point":
        # frames 1-4: cell 2 covers less than half of X2, so X2 is no match; the clip keeps
        # it, under a new id after its drop
        assert (out[1:, held] == stats["offset"] + auto.max() + 1).all()
    else:
        assert (out[1:, held] == 0).all()


@pytest.mark.parametrize("seed", range(4))
def test_runs_from_the_rows_equal_the_runs_read_from_the_labels(seed):
    """`runs` from the text path's rows (as `run_sequence` passes them) and `runs=None` (read
    from the labels) give the same merge."""
    rng = np.random.default_rng(seed)
    T = 12
    spots = [disc(cy, cx, 6) for cy in (14, 32, 50) for cx in (14, 32, 50)]
    auto = np.zeros((T, SIDE, SIDE), "int32")
    for i, k in enumerate(rng.permutation(len(spots))[:6].tolist(), start=1):
        t0, t1 = sorted(rng.integers(0, T, 2).tolist())
        for t in range(t0, t1 + 1):
            auto[t][spots[k]] = i
    text, text_rows = text_labels(auto)
    clicks = np.zeros_like(auto)
    for c in (1, 2):
        t0 = int(rng.integers(0, T))
        for t in range(t0, T):
            clicks[t][spots[rng.integers(len(spots))] | spots[c]] = c
    runs = {lab: (b, e) for lab, b, e, _ in text_rows}
    out_a, conf_a, st_a = merge(text, clicks, n_cells=2, runs=runs)
    out_b, conf_b, st_b = merge(text, clicks, n_cells=2)
    np.testing.assert_array_equal(out_a, out_b)
    assert conf_a == conf_b and st_a == st_b


@pytest.mark.parametrize("missing, clipped", [(0, True), (1, False)])
@pytest.mark.parametrize("matched", [True, False])
def test_clip_needs_a_cell_sized_auto_mask(matched, missing, clipped):
    """The cell's size is the larger of its matched auto mask's area and half its clicked
    mask's area: with a match, 80 px (the clicked mask with the leak is 100 px); without, 40 px
    (half of 80 px). An auto mask of exactly CLIP_MIN_AREA of that size is clipped; 1 px less
    is not."""
    T = 4
    t = T - 1
    cell = box(28, 36, 20, 30)  # 80 px
    # matched: a neighbour below the cell, under a leak on t; else a fragment inside the cell
    row, rows, size = (36, 4, 80) if matched else (28, 2, 40)
    part = box(row, row + rows, 20, 25)  # 20 or 10 px = CLIP_MIN_AREA of the size
    assert part.sum() == CLIP_MIN_AREA * size
    part[row, 20 : 20 + missing] = False
    if matched:
        auto = paint(T, {1: on(cell, range(T)), 2: on(part, range(T))})
        clicks = paint(T, {1: {**on(cell, range(t)), t: cell | part}})
        want = np.where(auto > 0, 1, 0).astype("int32")
        want[:, part] = 2 + 1
    else:
        auto = paint(T, {2: on(part, range(T))})
        clicks = paint(T, {1: on(cell, range(T))})
        want = clicks.copy()
    # matched: the leak covers the neighbour on t only; else the fragment is under the clicked
    # mask on every frame of its run of T frames
    frames = [t] if matched else range(T)
    for f in frames:
        want[f][part] = 2 + 1 if clipped else 1
    out, conflicts, stats = merge(auto, clicks)
    np.testing.assert_array_equal(out, want)
    assert stats["clipped"] == (len(frames) if clipped else 0)
    assert stats["cells_added"] == ([] if matched else [1])
    assert conflicts[t] == (0 if clipped else int(part.sum()))


@pytest.mark.parametrize("frag_rows, clipped", [(4, False), (8, True)])
def test_clip_size_is_at_least_half_the_clicked_mask(frag_rows, clipped):
    """From frame 3 the detector's track of the cell is only a small part of it (64 of 256 px),
    and the cell keeps it as its match (it covers all of it). The size is then half the
    clicked mask (128 px), not the small match: a lasting fragment of a quarter of the match
    (16 px) is not clipped; one of a quarter of the size (32 px) is."""
    T = 6
    s = 3
    cell = box(16, 32, 16, 32)  # 256 px
    small = box(16, 24, 16, 24)  # 64 px
    frag = box(32 - frag_rows, 32, 28, 32)  # 16 or 32 px, outside `small`
    # the fragment is painted on top of the cell's track on frames 0 to s - 1
    auto = paint(
        T, {1: {**on(cell, range(s)), **on(small, range(s, T))}, 2: on(frag, range(T))}
    )
    clicks = paint(T, {1: on(cell, range(T))})
    out, conflicts, stats = merge(auto, clicks)
    want = clicks.copy()
    if clipped:
        want[s:, frag] = 2 + 1
    np.testing.assert_array_equal(out, want)
    assert (stats["auto_dropped"], stats["auto_split"]) == (T, 0)
    assert stats["clipped"] == (T - s if clipped else 0)
    n = int(frag.sum())
    assert conflicts == [n] * s + [0 if clipped else n] * (T - s)


@pytest.mark.parametrize(
    "first, last, clipped",
    [
        (
            6 - CLIP_MIN_FRAMES,
            5,
            True,
        ),  # a run of CLIP_MIN_FRAMES frames that ends on t
        (7 - CLIP_MIN_FRAMES, 5, False),  # one frame shorter
        (
            5,
            4 + CLIP_MIN_FRAMES,
            True,
        ),  # starts on t: the run is known on its first frame
        (5, 3 + CLIP_MIN_FRAMES, False),
    ],
)
def test_clip_needs_a_detected_cell(first, last, clipped):
    """The clicked mask of cell 1 grows over b on frame t = 5 only. The clip keeps b when b's
    text label has a run (its first to its last frame) of CLIP_MIN_FRAMES frames or more,
    also when that run starts on t."""
    t, T = 5, max(6, last + 1)
    a, b = disc(32, 24, 6), disc(32, 35, 4)
    auto = paint(T, {1: on(a, range(T)), 2: on(b, range(first, last + 1))})
    clicks = paint(T, {1: {**on(a, range(T)), t: a | b}})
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


# ------------------------------------- the detect path on the text path's final labels ----
def test_click_after_a_text_track_starts_adopts_it():
    # E1: the text label follows the cell from frame 0, and the cell is clicked on frame 5: the
    # label ends (under its own id) on frame 4, before the cell's first frame, so the cell
    # keeps its frames 0-4 and is one label over the whole movie
    T = 12
    x = disc(30, 30, 6)
    auto = paint(T, {1: on(x, range(T))})
    clicks = paint(T, {1: on(x, range(5, T))})
    labels, rows, st, ms = merged_labels(auto, clicks)
    assert ms["join_ids"] == {2: 1} and ms["adopted"] == {1: [0, 4]}
    assert ms["not_adopted"] == {}
    assert rows == [(1, 0, T - 1, 0)] and st["labels_of_id"] == {1: [1]}
    assert all(((labels[t] == 1) == x).all() for t in range(T))


def test_text_dropout_on_the_click_frame_is_adopted():
    # E3: the text canvases miss the cell on frame 5 only, and the cell is clicked there (its
    # first missed frame). The text path fills the dropout, so its label is on frame 5 too,
    # and the cell takes it on its first frame and keeps frames 0-4
    T = 12
    x = disc(30, 30, 6)
    auto = paint(T, {1: on(x, [t for t in range(T) if t != 5])})
    assert text_labels(auto)[1] == [(1, 0, T - 1, 0)]
    clicks = paint(T, {1: on(x, range(5, T))})
    labels, rows, st, ms = merged_labels(auto, clicks)
    assert ms["adopted"] == {1: [0, 4]} and ms["cells_added"] == []
    assert rows == [(1, 0, T - 1, 0)] and st["labels_of_id"] == {1: [1]}
    assert all(((labels[t] == 1) == x).all() for t in range(T))


def test_missed_cell_adopts_nothing():
    T = 8
    auto = paint(T, {1: on(disc(16, 16, 6), range(T))})
    clicks = paint(T, {1: on(disc(48, 40, 6), range(3, T))})
    _, rows, _, ms = merged_labels(auto, clicks)
    assert (ms["join_ids"], ms["adopted"], ms["not_adopted"]) == ({}, {}, {})
    assert ms["cells_added"] == [1]
    assert rows == [(1, 3, T - 1, 0), (2, 0, T - 1, 0)]


@pytest.mark.parametrize("x_frames", [range(12), [0, 1, *range(7, 12)]])
def test_only_the_first_match_is_adopted(x_frames):
    # the cell takes text label Z first (frame 3) and keeps Z's frames 0-2. On frame 7 it takes
    # text label X, which is there on frames 0-6 too (the text path fills the gap 2-6 of the
    # second case): X is not adopted, and the part of X before the cell took it keeps its own
    # label. It is not bridged to Y, which starts 3 frames after that part ends in the first
    # case
    T = 12
    end = max(t for t in x_frames if t < 7)  # the last canvas frame of X before frame 7
    # Z is 44 px from Y: too far for the text path to bridge Z to Y over 4 frames
    z, x, y = disc(32, 10, 6), disc(32, 40, 6), disc(32, 54, 5)
    auto = paint(
        T, {1: on(z, range(6)), 2: on(x, x_frames), 3: on(y, range(end + 3, T))}
    )
    assert text_labels(auto)[1] == [
        (1, 0, 5, 0),
        (2, 0, T - 1, 0),
        (3, end + 3, T - 1, 0),
    ]
    clicks = paint(T, {1: {**on(z, range(3, 7)), **on(x, range(7, T))}})
    labels, rows, st, ms = merged_labels(auto, clicks)
    assert ms["join_ids"] == {2: 1} and ms["adopted"] == {1: [0, 2]}
    assert ms["not_adopted"] == {}
    assert rows == [(1, 0, T - 1, 0), (2, 0, 6, 0), (3, end + 3, T - 1, 0)]
    assert st["labels_of_id"] == {1: [1], 3: [2], 4: [3]} and st["bridged"] == 0
    assert all(((labels[t] == 2) == x).all() for t in range(7))
    assert all(((labels[t] == 1) == z).all() for t in range(3))


def test_a_track_is_adopted_once():
    # cell 1 takes text label X first (frame 2) and keeps X's frames 0-1; X continues cell 1
    # after its loss (hand-over, frames 5-7); cell 2 takes X on frame 8, its first match. Cell
    # 1 took X before, so cell 2 adopts nothing
    T = 12
    x = disc(32, 32, 6)
    auto = paint(T, {1: on(x, range(T))})
    clicks = paint(T, {1: on(x, range(2, 5)), 2: on(x, range(8, T))})
    _, rows, st, ms = merged_labels(auto, clicks)
    assert ms["join_ids"] == {3: 1} and ms["adopted"] == {1: [0, 1]}
    assert ms["not_adopted"] == {2: NOT_ADOPTED_TAKEN} and ms["handed_over"] == {1: 1}
    assert rows == [(1, 0, 7, 0), (2, 8, T - 1, 0)]
    assert st["labels_of_id"] == {1: [1], 2: [2]}


def test_adopted_track_is_not_bridged_to_a_neighbour():
    # E2: text label X is clicked from frame 5 (the clicked mask 3 px off), and text label Y
    # starts on frame 6, 17 px away. Y stays its own label (before adoption the part of X
    # before the click was bridged to Y: one label held X on frames 0-4 and Y from frame 6)
    T = 12
    x, y = disc(30, 30, 6), disc(30, 47, 6)
    auto = paint(T, {1: on(x, range(T)), 2: on(y, range(6, T))})
    clicks = paint(T, {1: on(disc(30, 33, 6), range(5, T))})
    labels, rows, st, ms = merged_labels(auto, clicks)
    assert ms["adopted"] == {1: [0, 4]} and st["bridged"] == 0
    assert rows == [(1, 0, T - 1, 0), (2, 6, T - 1, 0)]
    assert st["labels_of_id"] == {1: [1], 3: [2]}
    assert all(((labels[t] == 1) == x).all() for t in range(5))
    assert all(((labels[t] == 2) == y).all() for t in range(6, T))


def test_dropped_piece_is_never_bridged():
    # E2, but the cell is clicked on frame 4 with a mask too large to match X (IoU 0.45), and
    # it takes X on frame 5. X is on frame 4 too, so it does not end before the cell's first
    # frame: it is not adopted (one id would hold both masks there). The part of X on frames
    # 0-4 keeps its own label; no bridging runs after the merge, so it is not joined to Y
    # (17 px in 2 frames: within the text path's bridging)
    T = 12
    x, y = disc(30, 30, 6), disc(30, 47, 6)
    auto = paint(T, {1: on(x, range(T)), 2: on(y, range(6, T))})
    clicks = paint(T, {1: {4: disc(30, 30, 9), **on(disc(30, 33, 6), range(5, T))}})
    labels, rows, st, ms = merged_labels(auto, clicks)
    assert ms["adopted"] == {} and ms["not_adopted"] == {1: NOT_ADOPTED_LATE}
    assert ms["clipped"] == 1 and st["bridged"] == 0
    assert rows == [(1, 4, T - 1, 0), (2, 0, 4, 0), (3, 6, T - 1, 0)]
    assert ((labels[4] == 2) == x).all()  # the clip keeps X whole on frame 4
    assert not (labels[5:] == 2).any()


@pytest.mark.parametrize("probe", ["fragment", "pass_over"])
def test_hidden_text_label_splits_and_the_fill_writes_nothing(probe):
    """Review probe fill_check and P4: a small text label that a clicked mask hides, with no
    match and too small for the clip, on frames 3-5 ("fragment": a 13-px part of the clicked
    cell) or 5-7 ("pass_over": a 29-px label that a moving clicked cell passes over). The fill
    holds the label's last mask only on pixels that no clicked mask holds, and that mask is
    under the clicked mask too: the fill writes nothing, and the label splits into two."""
    if probe == "fragment":
        T, hidden = 10, range(3, 6)
        cell, frag = disc(30, 30, 8), disc(30, 34, 2)
        auto = paint(T, {1: on(cell & ~frag, range(T)), 2: on(frag, range(T))})
        clicks = paint(T, {1: on(cell, hidden)})
        want_rows = [(1, 0, T - 1, 0), (2, 0, 2, 0), (3, 6, T - 1, 0)]
        want_ids = {1: [1], 3: [2, 3]}
    else:
        T, hidden = 14, range(5, 8)
        frag = disc(32, 32, 3)
        auto = paint(T, {1: on(frag, range(T))})
        clicks = paint(T, {1: {t: disc(32, 8 + 4 * t, 10) for t in range(T)}})
        want_rows = [(1, 0, T - 1, 0), (2, 0, 4, 0), (3, 8, T - 1, 0)]
        want_ids = {1: [1], 2: [2, 3]}
    labels, rows, st, ms = merged_labels(auto, clicks)
    assert rows == want_rows and st["labels_of_id"] == want_ids
    assert (st["filled_px"], st["fragments_from_gaps"], ms["clipped"]) == (0, 1, 0)
    assert not np.isin(labels[list(hidden)], want_ids[max(want_ids)]).any()


def test_text_label_keeps_the_unlimited_fill():
    """A text label whose mask jumps under a clicked mask (no match, too small for the clip)
    for 10 frames, more than `bridge_max_gap`: the fill holds its last mask, which no clicked
    pixel covers, over the whole gap, as on the text path (the limit `fill_max_gap_ids` is for
    the clicked cells only). A limit for every id would split the label into two."""
    T, hidden = 16, range(3, 13)
    assert len(hidden) > CFG.bridge_max_gap
    home, away = disc(32, 16, 4), disc(32, 44, 3)
    auto = paint(T, {1: {t: away if t in hidden else home for t in range(T)}})
    clicks = paint(T, {1: on(disc(32, 44, 10), hidden)})
    labels, rows, st, ms = merged_labels(auto, clicks)
    assert ms["cells_added"] == [1] and ms["clipped"] == 0
    assert rows == [(1, 3, 12, 0), (2, 0, T - 1, 0)]
    assert all(((labels[t] == 2) == home).all() for t in range(T))
    assert st["filled_px"] == len(hidden) * int(home.sum())


@pytest.mark.parametrize("speed, extra", [(2, (6, 7)), (4, (5, 7))])
def test_stale_text_fill_beside_a_moving_cell_is_a_short_label(speed, extra):
    """Review probe P5: the text canvases lose a moving cell on frames 4-7, and the text path
    bridges the gap and fills it with the frame-3 mask. The clicked cell is tracked on every
    frame. Where it has moved away from the held mask, the held mask is no match and stays
    as a short extra label (`auto_split` counts it)."""
    T = 12
    pos = {t: (32, 10 + speed * t) for t in range(T)}
    gap = range(4, 8)
    auto = paint(T, {1: {t: disc(*pos[t], 6) for t in range(T) if t not in gap}})
    assert text_labels(auto)[1] == [(1, 0, T - 1, 0)]
    clicks = paint(T, {1: {t: disc(*pos[t], 6) for t in range(T)}})
    labels, rows, _, ms = merged_labels(auto, clicks)
    assert rows == [(1, 0, T - 1, 0), (2, *extra, 0)]
    assert ms["auto_split"] == 1 and ms["clipped"] == 0
    assert all(((labels[t] == 1) == clicks[t].astype(bool)).all() for t in range(T))


def test_a_bridged_text_history_is_adopted():
    # scenario A: the text canvases follow the cell as id 1 (frames 0-3) and id 2 (frames 6-11,
    # same place); the text path bridges the two, and the cell is clicked on frame 8. The
    # cell takes the bridged text label and keeps its frames 0-7 (merged onto the text
    # canvases, it would adopt only frames 6-7 of id 2, and id 1 would stay its own label)
    T = 12
    x = disc(30, 30, 6)
    auto = paint(T, {1: on(x, range(4)), 2: on(x, range(6, T))})
    assert text_labels(auto)[1] == [(1, 0, T - 1, 0)]
    clicks = paint(T, {1: on(x, range(8, T))})
    labels, rows, st, ms = merged_labels(auto, clicks)
    assert ms["adopted"] == {1: [0, 7]}
    assert rows == [(1, 0, T - 1, 0)] and st["labels_of_id"] == {1: [1]}
    assert all(((labels[t] == 1) == x).all() for t in range(T))


@pytest.mark.parametrize("adopts", [True, False])
def test_a_bridged_text_history_and_a_neighbour_stay_apart(adopts):
    # A2: as scenario A, plus text id 3, a neighbour 14 px away. The text path bridges id 1 to
    # id 2, not to id 3. `adopts`: the cell is clicked on frame 8 and keeps frames 0-7 of the
    # bridged label; the neighbour (from frame 6) keeps its own label. Else the first click
    # (frame 7) is too large to match the label, and the neighbour starts on frame 9: the part
    # of the label before frame 8 keeps its own label, and no bridge joins it to the neighbour
    T = 12
    x, n = disc(30, 30, 6), disc(30, 44, 6)
    n_from = 6 if adopts else 9
    auto = paint(
        T, {1: on(x, range(4)), 2: on(x, range(6, T)), 3: on(n, range(n_from, T))}
    )
    text, text_rows = text_labels(auto)
    assert text_rows == [(1, 0, T - 1, 0), (2, n_from, T - 1, 0)]
    clicks = paint(T, {1: on(x, range(8, T))})
    if not adopts:
        clicks[7][disc(30, 30, 9)] = 1
    labels, rows, st, ms = merged_labels(auto, clicks)
    assert st["bridged"] == 0
    if adopts:
        assert ms["adopted"] == {1: [0, 7]}
        assert rows == [(1, 0, T - 1, 0), (2, n_from, T - 1, 0)]
        assert all(((labels[t] == 1) == x).all() for t in range(T))
        cell_labels = {1}
    else:
        assert ms["adopted"] == {} and ms["not_adopted"] == {1: NOT_ADOPTED_LATE}
        assert rows == [(1, 7, T - 1, 0), (2, 0, 7, 0), (3, n_from, T - 1, 0)]
        assert all(((labels[t] == 2) == x).all() for t in range(8))
        cell_labels = {1, 2}
    # the neighbour's label holds the neighbour only, and no label of the cell holds it
    (n_lab,) = set(np.unique(labels[n_from:, n]).tolist()) - {0}
    assert all(
        ((labels[t] == n_lab) == (n if t >= n_from else 0)).all() for t in range(T)
    )
    assert n_lab not in cell_labels
    assert owners(labels, auto)[n_lab] == {3}


@pytest.mark.parametrize("seed", range(8))
def test_untouched_text_tracks_keep_their_masks(seed):
    """Random text canvases (tracks with gaps, which the text path bridges and fills) and random
    clicks: every text label that no clicked mask touches on any frame has the same masks in
    the detect result as in the text-only labels (one to one, IoU 1.0; the label numbers can
    differ)."""
    rng = np.random.default_rng(seed)
    T = 14
    spots = [disc(cy, cx, 5) for cy in (10, 32, 54) for cx in (10, 32, 54)]
    auto = np.zeros((T, SIDE, SIDE), "int32")
    for i, s in enumerate(rng.permutation(len(spots))[:7].tolist(), start=1):
        t0, t1 = sorted(rng.integers(0, T, 2).tolist())
        for t in range(t0, t1 + 1):
            if rng.random() > 0.15:  # a gap in the text canvases
                auto[t][spots[s]] = i
    clicks = np.zeros_like(auto)
    for c in (1, 2):
        s = spots[rng.integers(len(spots))]
        t0 = int(rng.integers(0, T))
        for t in range(t0, T):
            clicks[t][
                s | (spots[rng.integers(len(spots))] if rng.random() < 0.2 else s)
            ] = c
    text, text_rows = text_labels(auto)
    labels, rows, _, _ = merged_labels(auto, clicks, n_cells=2)
    masks = {(labels == lab).tobytes() for lab in [r[0] for r in rows]}
    untouched = [
        lab for lab, _, _, _ in text_rows if not (clicks[text == lab] > 0).any()
    ]
    assert untouched  # the case checks something
    for lab in untouched:
        assert (text == lab).tobytes() in masks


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
        # ... and on an auto mask with IoU >= 0.5 with a clicked cell only when that cell has
        # another match (it covers at least half of another auto mask)
        for t in np.flatnonzero(held.any(axis=(1, 2))).tolist():
            a_t = auto[t]
            m = a_t == a_t[held[t]][0]
            for c2 in np.unique(clicks[t][m & (clicks[t] > 0)]).tolist():
                k = clicks[t] == c2
                if (m & k).sum() >= 0.5 * (m | k).sum():
                    others = np.unique(a_t[k & ~m & (a_t > 0)]).tolist()
                    assert any(
                        (k & (a_t == o)).sum() >= 0.5 * (a_t == o).sum() for o in others
                    )
