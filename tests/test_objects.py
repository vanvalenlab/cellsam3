"""Objects and output (`cellsam3.video.objects`) on a synthetic sequence.

The lineage for the hybrid is built with the decode's last stage,
`decode.project_to_ctc_lineage(stats_from_labels(term), chosen)`, on hand-made split events:
one division mid-sequence, one at T-2 (an admitted sister) and one at T-1 (a free-pixel
admission).
"""

from __future__ import annotations

import numpy as np
import pytest

from cellsam3.video import objects as ob
from cellsam3.video.lineage.decode import check_lineage, project_to_ctc_lineage
from cellsam3.video.lineage.stats import stats_from_labels

# ------------------------------------------------------------------ synthetic sequence --------
H = W = 96
T = 8


def disc(cy, cx, r):
    yy, xx = np.ogrid[:H, :W]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def make_sequence(seed=0):
    """TRK labels + rows, DET maps and raw frames with moving, dividing, merging and appearing
    cells, a frame without detections, a TRK blob that DET splits in the last two frames, a free
    DET object near a cell at T-1 (admitted), one on flat raw (low SNR) and one far away."""
    rng = np.random.default_rng(seed)
    trk = np.zeros((T, H, W), np.uint16)
    det_objs = [[] for _ in range(T)]          # per frame: list of masks (DET objects)
    bright = [np.zeros((H, W), bool) for _ in range(T)]

    def put_trk(t, lab, m):
        trk[t][m & (trk[t] == 0)] = lab
        bright[t] |= m

    def put_det(t, m, lit=True):
        det_objs[t].append(m)
        if lit:
            bright[t] |= m

    def jit():
        return int(rng.integers(-1, 2))

    for t in range(T):
        # 1 moves right, divides into 5 / 6 at t=4
        if t <= 3:
            m = disc(20, 12 + 3 * t, 7)
            put_trk(t, 1, m)
            put_det(t, disc(20 + jit(), 12 + 3 * t + jit(), 7))
        else:
            if t == 4:                                # DET-only cell half on daughter 5 (clipped in H)
                put_det(t, disc(13, 33, 3))
            if t == 5:                                # DET-only speck inside daughter 6 (dropped in H)
                put_det(t, disc(28, 29, 2))
            for lab, cy in ((5, 13), (6, 28)):
                put_trk(t, lab, disc(cy, 24 + t, 5))
                put_det(t, disc(cy + jit(), 24 + t + jit(), 5))
        # 2 static, no DET at t=3
        put_trk(t, 2, disc(70, 20, 6))
        if t != 3:
            put_det(t, disc(70 + jit(), 20 + jit(), 6))
        # 3: one disc, then a blob that DET sees as two cells at T-2, T-1
        if t < T - 2:
            put_trk(t, 3, disc(20, 70, 7))
            put_det(t, disc(20 + jit(), 70 + jit(), 7))
        else:
            put_trk(t, 3, disc(20, 64, 6) | disc(20, 77, 6))
            put_det(t, disc(20, 64, 5))               # the larger part keeps label 3
            put_det(t, disc(20, 77, 4))
        # 4 appears at t=2
        if t >= 2:
            put_trk(t, 4, disc(70, 70, 5))
            put_det(t, disc(70 + jit(), 70 + jit(), 5))
        # 7 and 8 merge in TRK at t=4..5 (8 ends), DET keeps two cells; 8 leaves at t=6
        if t <= 3:
            put_trk(t, 7, disc(45, 40, 5))
            put_trk(t, 8, disc(45, 60 - 2 * t, 5))
        elif t <= 5:
            put_trk(t, 7, disc(45, 40, 6) | disc(45, 52, 6))
        else:
            put_trk(t, 7, disc(45, 40, 5))
        put_det(t, disc(45 + jit(), 40, 5))
        if t <= 5:
            put_det(t, disc(45, (60 - 2 * t if t <= 3 else 52) + jit(), 5))
        # a DET-only cell at t=3..5, moving (DF links it by IoU >= 0.3)
        if 3 <= t <= 5:
            put_det(t, disc(50, 85 - 2 * (t - 3), 4))
    # free DET objects at T-1: near 2 (admitted), on flat raw near 4 (low SNR), far away (no parent)
    put_det(T - 1, disc(70, 38, 5))
    put_det(T - 1, disc(84, 70, 4), lit=False)
    put_det(T - 1, disc(90, 45, 4))

    det = np.zeros((T, H, W), np.uint16)
    for t in range(T):
        if t == 1:
            continue                                  # a frame without detections
        objs = det_objs[t]
        order = rng.permutation(len(objs)) + 1        # DET labels 1..n in a random order
        for lab, m in zip(order, objs):
            det[t][m & (det[t] == 0)] = lab
        u = np.unique(det[t][det[t] > 0])
        assert len(u) == len(objs) and u.max() == len(objs)

    raw = np.empty((T, H, W), np.uint16)
    for t in range(T):
        img = 100.0 + rng.normal(0.0, 5.0, (H, W)) + 60.0 * bright[t]
        raw[t] = np.clip(np.round(img), 0, 65535).astype(np.uint16)

    rows = []
    for lab in np.unique(trk[trk > 0]).tolist():
        ts = [t for t in range(T) if (trk[t] == lab).any()]
        rows.append((lab, ts[0], ts[-1], 0))
    rows = np.array(rows, np.int64)
    rows[rows[:, 0] == 5, 3] = 1                      # the tracker's parent links are not read
    rows[rows[:, 0] == 6, 3] = 1
    return trk, rows, det, raw


@pytest.fixture(scope="module")
def seq():
    trk, rows, det, raw = make_sequence()
    return {"trk": trk, "rows": rows, "det": det, "raw": raw.astype(np.float32)}


def hand_lineage(term, term_rows):
    """The `Lineage` of the term stack: `project_to_ctc_lineage` on hand-made split events."""
    stats, _n = stats_from_labels(term)
    born = {int(r[0]): int(r[1]) for r in term_rows}
    sister = [lab for lab, b in born.items() if b == T - 2]
    late = [lab for lab, b in born.items() if b == T - 1]
    assert len(sister) == 1 and len(late) == 1, (sister, late)
    chosen = [
        {"etype": "split", "t": 4, "mother": 1, "children": [("new", 5), ("new", 6)]},
        {"etype": "split", "t": T - 2, "mother": 3, "children": [("self", 3), ("new", sister[0])]},
        {"etype": "split", "t": T - 1, "mother": 2, "children": [("self", 2), ("new", late[0])]},
    ]
    lin, _split_chosen, info = project_to_ctc_lineage(stats, chosen)
    assert info["applied"] == 3 and not check_lineage(lin, stats)
    return lin


def run_objects(seq, df_no_det=False):
    term, term_rows, _ch = ob.admit_terminal(seq["trk"], seq["rows"], seq["det"], seq["raw"])
    df, _ = ob.plain_df(seq["trk"], seq["det"], df_no_det=df_no_det)
    info = {}
    hyb, rows = ob.build_hybrid(
        seq["trk"], seq["det"], df, term, hand_lineage(term, term_rows), df_no_det=df_no_det,
        info=info,
    )
    return hyb, rows, info


# ------------------------------------------------------------------ admission and hybrid ------
def test_admission_reaches_every_branch(seq):
    info = {}
    term, term_rows, changed = ob.admit_terminal(seq["trk"], seq["rows"], seq["det"], seq["raw"], info=info)
    assert term.dtype == np.uint16 and term.shape == seq["trk"].shape
    assert changed == [T - 2, T - 1]
    assert info["family"] == "trk_term"
    c1, c2 = info["t_minus_1"], info["t_minus_2"]
    assert c2["trk_split"] == 1 and c1["trk_split"] == 1
    assert c1["free_admitted"] == 1 and c1["rejected_low_snr"] == 1 and c1["rejected_no_parent"] == 1
    assert (term_rows[:, 3] == 0).all()
    # frames before T-2 are not touched
    assert np.array_equal(term[: T - 2], seq["trk"][: T - 2])


def test_hybrid_counts_cover_branches(seq):
    _hyb, _rows, info = run_objects(seq)
    c = info["frame_counts"]
    assert c["skipped_shared_id"] > 0 and c["dropped_lt50"] > 0 and c["clipped"] > 0
    assert info["protected"]["b_divisions_protected"] == 3


@pytest.mark.parametrize("df_no_det", [False, True], ids=["det", "df-no-det"])
def test_hybrid_keeps_the_divisions_and_validates(seq, df_no_det):
    hyb, rows, _info = run_objects(seq, df_no_det=df_no_det)
    assert hyb.dtype == np.uint16 and hyb.shape == seq["trk"].shape
    # three divisions survive, one of them in the last two frames
    _par, n = np.unique(rows[rows[:, 3] > 0, 3], return_counts=True)
    assert (n == 2).sum() == 3
    births = {int(r[1]) for r in rows if r[3] > 0}
    assert T - 1 in births and T - 2 in births
    v, _ex, _st = ob.validate_counts(hyb, rows)
    assert not any(v.get(k) for k in ob.FATAL), v
    assert not [s for s in ob.validate_ctc(hyb, rows) if s.startswith("FATAL")]


def test_plain_df_without_det_is_the_tracker_partition(seq):
    df, rows = ob.plain_df(seq["trk"], seq["det"], df_no_det=True)
    assert df.dtype == np.uint16
    assert ob.same_partition(df.astype(np.int64), seq["trk"].astype(np.int64))
    assert (rows[:, 3] == 0).all()


def test_validate_flags_bad_tables(seq):
    hyb, rows, _info = run_objects(seq)
    bad = rows.copy().tolist()
    bad.append(list(bad[0]))                                   # dup_label
    bad.append([900, 2, 1, 0])                                 # end_before_birth (+ label not in mask)
    bad.append([901, 3, 4, 77777])                             # missing_parent
    bad.append([902, 5, 6, bad[1][0]])                         # parent overlap or gap, one_child
    bad.append([903, 1, 1, 903])                               # self_parent
    lab = hyb.copy()
    lab[2][:3, :3] = 950                                       # mask_not_in_track
    lab[5][:] = 0                                              # empty_frame + label_not_in_mask
    v, _ex, _st = ob.validate_counts(lab, np.array(bad))
    for k in ("dup_label", "end_before_birth", "missing_parent", "label_not_in_mask",
              "mask_not_in_track", "self_parent", "empty_frame"):
        assert v.get(k), (k, v)
    fat = [s.split()[1] for s in ob.validate_ctc(lab, np.array(bad)) if s.startswith("FATAL")]
    assert fat == [k for k in ob.FATAL if v.get(k)]


def test_short_sequence_admits_nothing():
    trk, rows, det, raw = make_sequence(seed=1)
    trk, det, raw = trk[:2], det[:2], raw[:2].astype(np.float32)
    rows = np.array([(lab, 0, 1, 0) for lab in np.unique(trk[trk > 0]).tolist()], np.int64)
    term, term_rows, changed = ob.admit_terminal(trk, rows, det, raw)
    assert changed == []
    assert np.array_equal(term, trk) and np.array_equal(term_rows, rows)


# ------------------------------------------------------------------ plain unit checks --------
def test_build_hybrid_refuses_foreign_df():
    trk, rows, det, raw = make_sequence()
    df, _ = ob.plain_df(trk, det)

    class Ident:
        def __init__(self, vol):
            labs = sorted(set(np.unique(vol[vol > 0]).tolist()))
            self.span = {lab: [t for t in range(len(vol)) if (vol[t] == lab).any()] for lab in labs}

        def frame_map(self, n):
            return [{lab: lab for lab, ts in self.span.items() if t in ts} for t in range(n)]

        def comp_tracks(self):
            return np.array([[lab, ts[0], ts[-1], 0] for lab, ts in sorted(self.span.items())], int)

    with pytest.raises(ValueError, match="recomputed DF"):
        ob.build_hybrid(trk, det, df, trk, Ident(trk), df_no_det=True)
    # no division: the hybrid is the DF relabelled into tracks, every parent 0
    hyb, hrows = ob.build_hybrid(trk, det, df, trk, Ident(trk))
    assert (hrows[:, 3] == 0).all() and not ob.validate_ctc(hyb, hrows)
