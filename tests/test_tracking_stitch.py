"""Cross-window stitching, canvas assembly and the CTC writer, on synthetic label volumes."""

import numpy as np
import pytest
import test_tracking_fakes as fk
import tifffile

from cellsam3.video.api import TrackedVideo, write_ctc
from cellsam3.video.assemble import _segments, assemble, assemble_labels, bridge_gaps
from cellsam3.video.stitch import UnionFind, pair_agreement, stitch
from cellsam3.video.window import SeqPlan, Window
from cellsam3.video.windowtrack import Shard


def make_shard(index, window, T, cells):
    """`cells`: {local_id: {frame: (cy, cx, r)}} in WINDOW coordinates."""
    n = max(cells) if cells else 0
    labels = np.zeros((T, window.side, window.side), "uint16")
    for loc, track in cells.items():
        for t, (cy, cx, r) in track.items():
            labels[t][fk.disc(window.side, cy, cx, r) & (labels[t] == 0)] = loc
    return Shard(
        index=index,
        window=window,
        labels=labels,
        local_to_obj=list(range(1, n + 1)),
        n_objects_per_frame=[len(np.unique(x)) - 1 for x in labels],
        overlap_pixels=0,
    )


def track_of(cy, cx, r, frames):
    return {t: (cy, cx, r) for t in frames}


# ------------------------------------------------------------------ union-find ------------
def test_union_find_keeps_smallest_root():
    uf = UnionFind()
    uf.union((1, 5), (0, 2))
    uf.union((2, 1), (1, 5))
    assert uf.find((2, 1)) == uf.find((0, 2)) == (0, 2)
    assert uf.find((9, 9)) == (9, 9)


# ------------------------------------------------------------------ stitching -------------
def two_windows(T=10):
    # native frame 96 x 64; window A rows 0-63, window B rows 32-95; overlap rows 32-63
    return Window(0, 0, 64), Window(32, 0, 64)


def test_cell_seen_by_two_windows_gets_one_global_id():
    wa, wb = two_windows()
    T = 10
    # cell X at native (48, 30): A coords (48, 30), B coords (16, 30)
    a = make_shard(
        0, wa, T, {1: track_of(48, 30, 6, range(T)), 2: track_of(10, 10, 5, range(T))}
    )  # only in A
    b = make_shard(
        1, wb, T, {1: track_of(16, 30, 6, range(T)), 2: track_of(60, 50, 5, range(T))}
    )  # only in B
    lm, audit = stitch([a, b], iou_thresh=0.5, min_coobs=8, verbose=False)
    assert lm[(0, 1)] == lm[(1, 1)]
    assert len({lm[(0, 1)], lm[(0, 2)], lm[(1, 2)]}) == 3
    assert (
        audit["merges"] == 1 and audit["global_tracks"] == 3 and audit["tracklets"] == 4
    )
    assert sorted(set(lm.values())) == [1, 2, 3]


def test_low_overlap_or_short_coobservation_is_not_merged():
    wa, wb = two_windows()
    T = 10
    a = make_shard(0, wa, T, {1: track_of(48, 30, 6, range(T))})
    shifted = make_shard(
        1, wb, T, {1: track_of(16, 40, 6, range(T))}
    )  # 10 px off: low IoU
    lm, _ = stitch([a, shifted], iou_thresh=0.5, min_coobs=3, verbose=False)
    assert lm[(0, 1)] != lm[(1, 1)]
    brief = make_shard(1, wb, T, {1: track_of(16, 30, 6, range(2))})  # 2 frames, life 2
    lm, _ = stitch([a, brief], iou_thresh=0.5, min_coobs=8, verbose=False)
    assert lm[(0, 1)] == lm[(1, 1)]  # min_coobs is capped by the shorter lifetime
    # two tracklets that share 3 frames, the shorter living 5, are not merged at min_coobs=8
    part = make_shard(1, wb, T, {1: track_of(16, 30, 6, range(5))})
    a_late = make_shard(0, wa, T, {1: track_of(48, 30, 6, range(2, T))})
    lm, _ = stitch([a_late, part], iou_thresh=0.5, min_coobs=8, verbose=False)
    assert lm[(0, 1)] != lm[(1, 1)]
    # but a tracklet seen together for its whole 3-frame life is merged
    short = make_shard(1, wb, T, {1: track_of(16, 30, 6, range(3))})
    lm, _ = stitch([a, short], iou_thresh=0.5, min_coobs=8, verbose=False)
    assert lm[(0, 1)] == lm[(1, 1)]


def test_pair_agreement_counts_only_cobserved_frames():
    wa, wb = two_windows()
    a = make_shard(0, wa, 10, {1: track_of(48, 30, 6, range(10))})
    b = make_shard(1, wb, 10, {1: track_of(16, 30, 6, range(4, 10))})
    acc = pair_agreement(a, b)
    inter, aa, ab, nf = acc[(1, 1)]
    assert nf == 6 and aa == ab == inter  # identical masks on the 6 shared frames
    assert pair_agreement(a, make_shard(1, Window(500, 500, 64), 10, {})) is None


def _random_shards(seed, T=12, n_cells=10):
    """The same moving cells seen by four overlapping windows, with noisy positions and
    randomly fragmented tracks. Dense enough that chains of merges across seams occur."""
    rng = np.random.default_rng(seed)
    cells = [
        (
            rng.uniform(10, 80),
            rng.uniform(10, 80),
            rng.uniform(5, 9),
            rng.uniform(-2, 2),
            rng.uniform(-2, 2),
        )
        for _ in range(n_cells)
    ]
    wins = [Window(0, 0, 64), Window(30, 0, 64), Window(0, 30, 64), Window(30, 30, 64)]
    shards = []
    for i, w in enumerate(wins):
        tracks, nxt = {}, 1
        for cy, cx, r, vy, vx in cells:
            cur = None
            for t in range(T):
                y = cy + vy * t - w.y + rng.normal() * 2
                x = cx + vx * t - w.x + rng.normal() * 2
                if not (r < y < w.side - r and r < x < w.side - r):
                    cur = None
                    continue
                if cur is None or rng.random() < 0.4:  # fragment the track
                    cur = nxt
                    nxt += 1
                    tracks[cur] = {}
                tracks[cur][t] = (y, x, r)
        shards.append(make_shard(i, w, T, tracks))
    return shards


def test_stitch_never_puts_two_coexisting_tracklets_of_one_window_together():
    """After stitching, no window has two present tracklets sharing a global id on one frame."""
    merges = refusals = 0
    for seed in (2, 20, 26, 33, 62, 63, 98, 99, 144, 166, 171, 193, 5, 6, 7):
        shards = _random_shards(seed)
        lm, audit = stitch(shards, iou_thresh=0.2, min_coobs=1, verbose=False)
        merges += audit["merges"]
        refusals += audit["rejected_coexist"]
        for s in shards:
            for t in range(len(s.labels)):
                ids = [int(v) for v in np.unique(s.labels[t]) if v]
                gl = [lm[(s.index, v)] for v in ids]
                assert len(gl) == len(set(gl)), (seed, s.index, t)
    # the property is exercised: merges happen and the guard actually refuses some edges
    assert merges > 100 and refusals > 10


# ------------------------------------------------------------------ assembly --------------
def _plan(h, w, windows):
    return SeqPlan(
        native_h=h,
        native_w=w,
        d_native=10.0,
        target=80.0,
        model_input=1008,
        side=windows[0].side,
        overlap=0.4,
        windows=tuple(windows),
    )


def test_assemble_prefers_the_window_that_sees_the_cell_whole():
    wa, wb = Window(0, 0, 64), Window(32, 0, 64)
    T = 3
    # cell at native (60, 30) radius 8. Window A ends at row 63: A sees it cut at its seam
    # (rows up to 63), window B sees it whole and interior.
    a = make_shard(0, wa, T, {1: track_of(60, 30, 8, range(T))})
    b = make_shard(1, wb, T, {1: track_of(28, 30, 8, range(T))})
    lm = {(0, 1): 1, (1, 1): 1}
    plan = _plan(96, 64, [wa, wb])
    canvases = list(assemble([a, b], lm, plan, T, min_area=0))
    t, canvas, conflicts = canvases[0]
    whole = fk.disc(96, 60, 30, 8)[:, :64]
    assert ((canvas == 1) == whole).all()  # B's whole mask, not A's truncated one
    assert conflicts >= 0 and canvas.dtype == np.int32


def test_assemble_area_floors():
    w = Window(0, 0, 64)
    tracks = {1: track_of(20, 20, 6, range(2)), 2: {0: (45, 45, 1.5), 1: (45, 45, 1.5)}}
    s = make_shard(0, w, 2, tracks)
    lm = {(0, 1): 1, (0, 2): 2}
    plan = _plan(64, 64, [w])
    _, c, _ = next(iter(assemble([s], lm, plan, 2, min_area=0)))
    assert set(np.unique(c)) == {0, 1, 2}
    _, c, _ = next(iter(assemble([s], lm, plan, 2, min_area=40)))
    assert set(np.unique(c)) == {0, 1}  # tiny object dropped by the window floor
    _, c, _ = next(iter(assemble([s], lm, plan, 2, min_area=0, min_area_canvas=40)))
    assert set(np.unique(c)) == {0, 1}  # and by the canvas floor


def test_owner_hysteresis_keeps_previous_owner():
    wa, wb = Window(0, 0, 64), Window(0, 20, 64)
    T = 2
    # one cell visible in both windows; interiority is nearly equal, hysteresis decides
    a = make_shard(0, wa, T, {1: track_of(32, 40, 6, range(T))})
    b = make_shard(1, wb, T, {1: track_of(32, 20, 6, range(T))})
    plan = _plan(64, 84, [wa, wb])
    lm = {(0, 1): 1, (1, 1): 1}
    out = list(assemble([a, b], lm, plan, T, owner_hysteresis=0.05))
    assert out[0][1].max() == 1 and out[1][1].max() == 1


# ------------------------------------------------------------------ bridging --------------
def spans(**kw):
    return {
        g: {"first_t": f, "last_t": e, "first_c": c0, "last_c": c1}
        for g, (f, e, c0, c1) in kw.items()
    }


def test_bridge_gaps_rules():
    sp = {
        1: dict(first_t=0, last_t=4, first_c=(10, 10, 100), last_c=(10, 10, 100)),
        2: dict(
            first_t=7, last_t=12, first_c=(10, 12, 100), last_c=(10, 12, 100)
        ),  # near
        3: dict(
            first_t=7, last_t=12, first_c=(80, 80, 100), last_c=(80, 80, 100)
        ),  # far
        4: dict(
            first_t=20, last_t=25, first_c=(10, 12, 100), last_c=(10, 12, 100)
        ),  # gap 8
        5: dict(first_t=8, last_t=12, first_c=(10, 11, 900), last_c=(10, 11, 900)),
    }  # area
    remap, n = bridge_gaps(sp, max_gap=3, max_move=3.0)
    assert remap[1] == remap[2] and n == 1
    assert len({remap[3], remap[4], remap[5], remap[1]}) == 4
    remap, n = bridge_gaps(sp, max_gap=0, max_move=3.0)
    assert n == 0 and all(remap[g] == g for g in sp)


def test_bridge_gaps_is_one_to_one():
    sp = {
        1: dict(first_t=0, last_t=4, first_c=(10, 10, 100), last_c=(10, 10, 100)),
        2: dict(first_t=0, last_t=4, first_c=(10, 14, 100), last_c=(10, 14, 100)),
        3: dict(first_t=6, last_t=9, first_c=(10, 11, 100), last_c=(10, 11, 100)),
    }
    remap, n = bridge_gaps(sp, max_gap=3, max_move=10.0)
    assert n == 1
    assert (remap[3] == remap[1]) != (remap[3] == remap[2])  # exactly one predecessor


def test_segments():
    assert _segments([]) == []
    assert _segments([3, 4, 5, 9, 10, 2]) == [(2, 5), (9, 10)]


# ------------------------------------------------------------------ RES writer ------------
def read_res(res_dir):
    rows = [
        tuple(int(v) for v in ln.split())
        for ln in (res_dir / "res_track.txt").read_text().splitlines()
    ]
    masks = [tifffile.imread(p) for p in sorted(res_dir.glob("mask*.tif"))]
    return rows, masks


def assert_ctc_valid(rows, masks):
    """Every row's label is on exactly its frames, rows are unique and sorted, parent is a track."""
    labels = [r[0] for r in rows]
    assert labels == sorted(set(labels))
    ids = set(labels)
    for lab, b, e, par in rows:
        assert par == 0 or par in ids
        for t, m in enumerate(masks):
            assert bool((m == lab).any()) == (b <= t <= e), (lab, t)
    for m in masks:
        assert {int(v) for v in np.unique(m)} - {0} <= ids


def canvases_of(script, h=80, w=80):
    """script: {t: {gid: (cy, cx, r)}} -> callable giving a fresh generator of canvases."""
    T = max(script) + 1

    def gen():
        for t in range(T):
            c = np.zeros((h, w), "int32")
            for g, (cy, cx, r) in script.get(t, {}).items():
                c[fk.disc(h, cy, cx, r) if h == w else fk.disc(h, cy, cx, r)[:, :w]] = g
            yield t, c, 0

    return gen


def assembled(script, h=80, w=80, **kw):
    """`assemble_labels` over a script -> (rows as tuples, list of label frames, stats)."""
    T = max(script) + 1
    labels, rows, stats = assemble_labels(
        canvases_of(script, h, w)(), (T, h, w), verbose=False, **kw
    )
    assert labels.dtype == np.int32 and labels.shape == (T, h, w)
    assert rows.dtype == np.int64 and rows.shape[1] == 4
    return [tuple(r) for r in rows.tolist()], list(labels), stats


def test_assemble_labels_bridges_a_short_gap_and_fills_it():
    script = {t: {1: (40, 30 + t * 0.2, 8)} for t in range(5)}
    script.update({t: {2: (40, 31.5 + t * 0.2, 8)} for t in range(8, 14)})
    script.update({t: {} for t in (5, 6, 7)})
    rows, masks, stats = assembled(script, bridge_max_gap=8, bridge_max_move=5.0)
    assert rows == [(1, 0, 13, 0)]
    assert stats["bridged"] == 1 and stats["filled_px"] > 0 and len(masks) == 14
    assert (masks[6] == 1).any()  # the gap holds the last mask
    assert ((masks[6] == 1) == (masks[4] == 1)).all()
    assert_ctc_valid(rows, masks)


def test_assemble_labels_without_bridging_keeps_distinct_ids_apart():
    script = {t: {1: (40, 30, 8)} for t in (0, 1, 2)}
    script.update({t: {2: (40, 30, 8)} for t in (5, 6)})
    script.update({3: {}, 4: {}})
    rows, masks, _ = assembled(script, bridge_max_gap=0)
    assert rows == [(1, 0, 2, 0), (2, 5, 6, 0)]
    assert_ctc_valid(rows, masks)


def test_assemble_labels_fills_a_gap_inside_one_global_id():
    # the same global id returns after a gap: it stays one track and the gap is held open
    script = {t: {1: (40, 30, 8)} for t in (0, 1, 2, 5, 6)}
    script.update({3: {}, 4: {}})
    rows, masks, stats = assembled(script, bridge_max_gap=0)
    assert rows == [(1, 0, 6, 0)] and stats["filled_px"] > 0
    assert_ctc_valid(rows, masks)


def gap_script(gap):
    """Id 5 on frames 0-3, absent for `gap` frames, then on 3 more frames; id 9 throughout."""
    second = range(4 + gap, 7 + gap)
    script = {t: {5: (20, 20, 6), 9: (60, 60, 6)} for t in (*range(4), *second)}
    script.update({t: {9: (60, 60, 6)} for t in range(4, 4 + gap)})
    return script


def test_fill_max_gap_splits_long_gap():
    rows, masks, _ = assembled(gap_script(3), bridge_max_gap=0, fill_max_gap=2)
    assert rows == [(1, 0, 3, 0), (2, 7, 9, 0), (3, 0, 9, 0)]
    assert all(
        not (masks[t] == 1).any() and not (masks[t] == 2).any() for t in (4, 5, 6)
    )
    assert_ctc_valid(rows, masks)


def test_fill_max_gap_fills_short_gap():
    rows, masks, _ = assembled(gap_script(2), bridge_max_gap=0, fill_max_gap=2)
    assert rows == [(1, 0, 8, 0), (2, 0, 8, 0)]
    assert (masks[4] == 1).any() and (masks[5] == 1).any()
    assert ((masks[4] == 1) == (masks[3] == 1)).all()
    assert ((masks[5] == 1) == (masks[3] == 1)).all()


def test_default_fill_unchanged():
    rows, masks, _ = assembled(gap_script(3), bridge_max_gap=0)
    assert rows == [(1, 0, 9, 0), (2, 0, 9, 0)]
    assert (masks[5] == 1).any()


def test_trace_ids_maps_ids_to_labels():
    _, _, stats = assembled(
        gap_script(3), bridge_max_gap=0, fill_max_gap=2, trace_ids=True
    )
    assert stats["labels_of_id"] == {5: [1, 2], 9: [3]}
    _, _, plain = assembled(gap_script(3), bridge_max_gap=0)
    assert "labels_of_id" not in plain


def test_join_ids_joins_before_the_bridging():
    # id 1 (frames 0-3) is joined to id 2 (frames 4-7); id 3 starts on frame 10 next to the
    # end of id 2. Id 8 ends on frame 1 next to the start of id 9 (frames 3-4), which is joined
    # to id 4 (frames 5-7, far away): the join gives id 4 the first centroid of id 9
    script = {t: {1: (20, 20, 6), 8: (60, 20, 6)} for t in range(2)}
    script.update({t: {1: (20, 20, 6)} for t in (2, 3)})
    script.update({t: {**script.get(t, {}), 9: (60, 21, 6)} for t in (3, 4)})
    script.update({t: {2: (20, 20, 6), 4: (60, 60, 6)} for t in range(5, 8)})
    script[4][2] = (20, 20, 6)
    script.update({t: {3: (20, 21, 6)} for t in range(10, 13)})
    script.update({t: {} for t in (8, 9)})
    kw = dict(trace_ids=True, join_ids={1: 2, 9: 4, 7: 5})  # id 7 is on no frame
    rows, masks, stats = assembled(script, bridge_max_gap=0, **kw)
    assert rows == [(1, 0, 7, 0), (2, 10, 12, 0), (3, 3, 7, 0), (4, 0, 1, 0)]
    assert stats["labels_of_id"] == {2: [1], 3: [2], 4: [3], 8: [4]}
    assert stats["global_ids_before_bridge"] == 6
    assert stats["global_ids_after_bridge"] == 4
    assert ((masks[2] == 1) == fk.disc(80, 20, 20, 6)).all()
    assert_ctc_valid(rows, masks)
    rows, masks, stats = assembled(script, bridge_max_gap=8, bridge_max_move=5.0, **kw)
    assert rows == [(1, 0, 12, 0), (2, 0, 7, 0)] and stats["bridged"] == 2
    assert_ctc_valid(rows, masks)
    # None (the default) and {} join nothing; a target that is also a key is refused
    for join in (None, {}):
        rows, _, _ = assembled(script, bridge_max_gap=0, join_ids=join)
        assert len(rows) == 6
    with pytest.raises(ValueError, match="target id is also joined"):
        assembled(script, join_ids={1: 2, 2: 3})


def test_fill_max_gap_ids_limits_only_those_ids():
    # ids 5 and 9 are both absent on frames 4-6, a gap longer than fill_max_gap
    script = {t: {5: (20, 20, 6), 9: (60, 60, 6)} for t in (0, 1, 2, 3, 7, 8, 9)}
    rows, masks, _ = assembled(
        script, bridge_max_gap=0, fill_max_gap=2, fill_max_gap_ids={5}
    )
    # id 5 splits and is empty on the gap; id 9 keeps the fill of every gap
    assert rows == [(1, 0, 3, 0), (2, 7, 9, 0), (3, 0, 9, 0)]
    assert all(
        not (masks[t] == 1).any() and not (masks[t] == 2).any() for t in (4, 5, 6)
    )
    assert all(((masks[t] == 3) == (masks[3] == 3)).all() for t in (4, 5, 6))
    assert_ctc_valid(rows, masks)
    # None limits every id, as before the argument
    split = [(1, 0, 3, 0), (2, 7, 9, 0), (3, 0, 3, 0), (4, 7, 9, 0)]
    for ids in (None, {5, 9}):
        rows, _, _ = assembled(
            script, bridge_max_gap=0, fill_max_gap=2, fill_max_gap_ids=ids
        )
        assert rows == split
    # without fill_max_gap the ids do not matter: every gap is filled
    rows, _, _ = assembled(script, bridge_max_gap=0, fill_max_gap_ids={5})
    assert rows == [(1, 0, 9, 0), (2, 0, 9, 0)]


def test_assemble_labels_does_not_bridge_distant_cells_and_never_overwrites_others():
    script = {t: {1: (20, 20, 6)} for t in range(4)}
    script.update({t: {2: (60, 60, 6)} for t in range(5, 9)})
    script.update({4: {}})
    rows, masks, _ = assembled(script, bridge_max_gap=8, bridge_max_move=2.0)
    assert rows == [(1, 0, 3, 0), (2, 5, 8, 0)]
    # a fill never takes a pixel that another cell holds on that frame
    script = {t: {1: (40, 30, 8)} for t in range(3)}
    script.update({3: {3: (40, 30, 8)}})  # another cell sits where 1 was
    script.update({t: {1: (40, 31, 8)} for t in range(4, 6)})
    rows, masks, _ = assembled(script, bridge_max_gap=8, bridge_max_move=5.0)
    assert_ctc_valid(rows, masks)


def test_assemble_labels_empty_sequence():
    rows, masks, stats = assembled(
        {0: {}, 1: {}}, bridge_max_gap=8, bridge_max_move=3.0
    )
    assert rows == [] and len(masks) == 2 and stats["tracks_written"] == 0


def test_write_ctc_digits_and_round_trip(tmp_path):
    script = {t: {1: (40, 30 + t, 8), 2: (20, 60, 5)} for t in range(3)}
    T = max(script) + 1
    labels, rows, _ = assemble_labels(canvases_of(script)(), (T, 80, 80), verbose=False)
    out = tmp_path / "res"
    out.mkdir()
    write_ctc(TrackedVideo(labels, rows), out, digits=4)
    assert sorted(p.name for p in out.glob("mask*.tif")) == [
        "mask0000.tif",
        "mask0001.tif",
        "mask0002.tif",
    ]
    assert masks_dtype(out) == np.uint16
    got_rows, got_masks = read_res(out)
    assert got_rows == [tuple(r) for r in rows.tolist()]
    assert all((m == lab).all() for m, lab in zip(got_masks, labels))
    # default padding: at least 3 digits, more when the sequence needs them
    out = tmp_path / "default"
    write_ctc(TrackedVideo(labels, rows), out)
    assert sorted(p.name for p in out.glob("mask*.tif"))[0] == "mask000.tif"
    big = TrackedVideo(np.zeros((1001, 2, 2), np.int32), np.zeros((0, 4), np.int64))
    write_ctc(big, tmp_path / "big")
    assert (tmp_path / "big" / "mask1000.tif").exists()
    assert (tmp_path / "big" / "res_track.txt").read_text().strip() == ""


def test_write_ctc_refuses_labels_beyond_uint16(tmp_path):
    labels = np.zeros((1, 2, 2), np.int32)
    labels[0, 0, 0] = 70000
    with pytest.raises(ValueError, match="uint16"):
        write_ctc(TrackedVideo(labels, np.array([[70000, 0, 0, 0]])), tmp_path / "o")


def masks_dtype(out):
    return tifffile.imread(next(iter(sorted(out.glob("mask*.tif"))))).dtype.type


@pytest.mark.parametrize("bad", [0])
def test_canvas_helper_shape(bad):
    c = next(iter(canvases_of({0: {1: (10, 10, 3)}})()))[1]
    assert c.shape == (80, 80) and c.max() == 1


def test_write_ctc_protects_existing_files_and_symlinks(tmp_path):
    result = TrackedVideo(np.zeros((1, 2, 2), np.int32), np.empty((0, 4), int))
    out = tmp_path / "res"
    out.mkdir()
    sentinel = out / "data.txt"
    sentinel.write_text("keep")
    with pytest.raises(FileExistsError):
        write_ctc(result, out)
    assert sentinel.read_text() == "keep"
    link = tmp_path / "link"
    link.symlink_to(out)
    with pytest.raises(FileExistsError):
        write_ctc(result, link)


def test_write_ctc_discards_partial_result(tmp_path, monkeypatch):
    result = TrackedVideo(np.zeros((2, 2, 2), np.int32), np.empty((0, 4), int))
    out = tmp_path / "res"
    calls = []

    def write(path, *args, **kwargs):
        if calls:
            raise OSError("disk full")
        path.touch()
        calls.append(path)

    monkeypatch.setattr(tifffile, "imwrite", write)
    with pytest.raises(OSError, match="disk full"):
        write_ctc(result, out)
    assert list(tmp_path.iterdir()) == []


def test_write_ctc_preserves_concurrent_output(tmp_path, monkeypatch):
    result = TrackedVideo(np.zeros((1, 2, 2), np.int32), np.empty((0, 4), int))
    out = tmp_path / "res"

    def competing_write(path, *args, **kwargs):
        path.touch()
        out.mkdir()
        (out / "result.txt").write_text("other writer")

    monkeypatch.setattr(tifffile, "imwrite", competing_write)
    with pytest.raises(OSError):
        write_ctc(result, out)
    assert [p.name for p in out.iterdir()] == ["result.txt"]
