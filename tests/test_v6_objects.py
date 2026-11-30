"""T3: objects and output (`cellsam3.video.objects`) against the reference `cleanroom` code.

The reference reads files; this test writes the synthetic sequence as the files the reference
reads (`mask%03d.tif` uint16 zlib, `res_track.txt`, `t%03d.tif`), runs the reference functions
(`l141_challenge.admit_term`, `l141_challenge.plain_df`, `l138_val_data.build_trk_term_hybrid`,
`res_validate.validate_dir`) and requires array-equal output from the in-memory port.

The lineage for the hybrid is built with the reference decode's last stage,
`dag_schema.project_to_ctc_lineage(load_stats(term), chosen)` (the call inside
`linchallenge.p4_decode`), on hand-made split events: one division mid-sequence, one at T-2
(an admitted sister) and one at T-1 (a free-pixel admission). Both sides get the same object.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from cellsam3.video import objects as ob

TR = Path(os.environ.get("CELLSAM3_TRAINING_REPO", "/data/xwang3/Projects/cellsam3-training"))
tifffile = pytest.importorskip("tifffile")


def _ref():
    if not (TR / "cleanroom" / "l141_challenge.py").is_file():
        pytest.skip(f"training repo not found at {TR} (set CELLSAM3_TRAINING_REPO)")
    if str(TR) not in sys.path:
        sys.path.insert(0, str(TR))
    import cleanroom.l141_challenge as l141

    return l141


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


def write_res(d: Path, labels, rows=None):
    d.mkdir(parents=True)
    for t, lab in enumerate(labels):
        tifffile.imwrite(str(d / f"mask{t:03d}.tif"), np.asarray(lab), compression="zlib")
    if rows is not None:
        (d / "res_track.txt").write_text("".join(f"{a} {b} {c} {p}\n" for a, b, c, p in np.asarray(rows).tolist()))
    return d


def write_img(d: Path, raw):
    d.mkdir(parents=True)
    for t, im in enumerate(raw):
        tifffile.imwrite(str(d / f"t{t:03d}.tif"), im)
    return d


def read_res(d: Path):
    ps = sorted(d.glob("mask*.tif"))
    vol = np.stack([tifffile.imread(str(p)) for p in ps])
    rows = [tuple(int(x) for x in ln.split()) for ln in (d / "res_track.txt").read_text().splitlines() if ln.strip()]
    return vol, np.array(rows, np.int64).reshape(-1, 4)


def read_gray_all(img_dir: Path):
    from cleanroom.l81_mit import img_frames, read_gray

    return np.stack([read_gray(p) for p in img_frames(img_dir)])


@pytest.fixture(scope="module")
def seq(tmp_path_factory):
    _ref()
    trk, rows, det, raw = make_sequence()
    root = tmp_path_factory.mktemp("v6obj")
    write_res(root / "trk", trk, rows)
    write_res(root / "det", det)
    write_img(root / "img", raw)
    return {"root": root, "trk": trk, "rows": rows, "det": det, "raw": read_gray_all(root / "img")}


def ref_lineage(term_dir: Path, cache: Path, term_rows):
    """The reference `Lineage` of the term stack: `project_to_ctc_lineage` on hand-made split events."""
    from cleanroom import div_frontier as dfm
    from cleanroom.dag_schema import project_to_ctc_lineage
    from cleanroom.lindecode import check_lineage

    old = dfm.CACHE
    try:
        dfm.CACHE = cache
        cache.mkdir(parents=True, exist_ok=True)
        stats, n = dfm.load_stats(term_dir, "t3_test", force=True)
    finally:
        dfm.CACHE = old
    born = {int(r[0]): int(r[1]) for r in term_rows}
    sister = [lab for lab, b in born.items() if b == T - 2]
    late = [lab for lab, b in born.items() if b == T - 1]
    assert len(sister) == 1 and len(late) == 1, (sister, late)
    chosen = [
        {"etype": "split", "t": 4, "mother": 1, "children": [("new", 5), ("new", 6)]},
        {"etype": "split", "t": T - 2, "mother": 3, "children": [("self", 3), ("new", sister[0])]},
        {"etype": "split", "t": T - 1, "mother": 2, "children": [("self", 2), ("new", late[0])]},
    ]
    lin, split_chosen, info = project_to_ctc_lineage(stats, chosen)
    assert info["applied"] == 3 and not check_lineage(lin, stats)
    return lin, n


# ------------------------------------------------------------------ equivalence --------------
def run_reference(seq, name, df_no_det=False):
    l141 = _ref()
    from cleanroom import res_validate
    from cleanroom.l138_val_data import build_trk_term_hybrid

    r = seq["root"] / name
    r.mkdir()
    adm = l141.admit_term(seq["root"] / "trk", seq["root"] / "det", seq["root"] / "img", r / "term")
    det_df = seq["root"] / "det"
    if df_no_det:
        l141.empty_det(seq["root"] / "det", r / "det0")
        det_df = r / "det0"
    l141.plain_df(seq["root"] / "trk", det_df, r / "df")
    term, term_rows = read_res(r / "term")
    lin, n = ref_lineage(r / "term", r / "_divfrontier", term_rows)
    build_trk_term_hybrid(trk_dir=seq["root"] / "trk", det_dir=det_df, df_dir=r / "df", trk_term_dir=r / "term",
                          lin_bstar=lin, n_frames=n, h_out_dir=r / "hybrid")
    v, _ex, _st = res_validate.validate_dir(r / "hybrid", check_masks=True, mask_stride=1)
    return {"adm": adm, "term": (term, term_rows), "df": read_res(r / "df"), "hyb": read_res(r / "hybrid"),
            "lin": lin, "valid": v}


@pytest.fixture(scope="module")
def ref(seq):
    return run_reference(seq, "ref")


def test_admission_equals_reference(seq, ref):
    info = {}
    term, term_rows, changed = ob.admit_terminal(seq["trk"], seq["rows"], seq["det"], seq["raw"], info=info)
    rterm, rrows = ref["term"]
    assert term.dtype == rterm.dtype and np.array_equal(term, rterm)
    assert np.array_equal(term_rows, rrows)
    assert changed == ref["adm"]["frames_modified"] == [T - 2, T - 1]
    assert info["family"] == ref["adm"]["family"] == "trk_term"
    assert info["t_minus_2"] == ref["adm"]["t_minus_2"] and info["t_minus_1"] == ref["adm"]["t_minus_1"]
    # the synthetic sequence reaches every admission branch
    c1, c2 = info["t_minus_1"], info["t_minus_2"]
    assert c2["trk_split"] == 1 and c1["trk_split"] == 1
    assert c1["free_admitted"] == 1 and c1["rejected_low_snr"] == 1 and c1["rejected_no_parent"] == 1
    assert (term_rows[:, 3] == 0).all()


def test_hybrid_counts_cover_branches(seq, ref):
    term, _rows, _ch = ob.admit_terminal(seq["trk"], seq["rows"], seq["det"], seq["raw"])
    df, _ = ob.plain_df(seq["trk"], seq["det"])
    info = {}
    ob.build_hybrid(seq["trk"], seq["det"], df, term, ref["lin"], info=info)
    c = info["frame_counts"]
    assert c["skipped_shared_id"] > 0 and c["dropped_lt50"] > 0 and c["clipped"] > 0
    assert info["protected"]["b_divisions_protected"] == 3


def test_plain_df_equals_reference(seq, ref):
    df, rows = ob.plain_df(seq["trk"], seq["det"])
    rdf, rrows = ref["df"]
    assert df.dtype == rdf.dtype == np.uint16 and np.array_equal(df, rdf)
    assert np.array_equal(rows, rrows)


def test_hybrid_equals_reference(seq, ref):
    term, _rows, _ch = ob.admit_terminal(seq["trk"], seq["rows"], seq["det"], seq["raw"])
    df, _ = ob.plain_df(seq["trk"], seq["det"])
    info = {}
    hyb, rows = ob.build_hybrid(seq["trk"], seq["det"], df, term, ref["lin"], info=info)
    rh, rrows = ref["hyb"]
    assert hyb.dtype == rh.dtype and np.array_equal(hyb, rh)
    assert np.array_equal(rows, rrows)
    # three divisions survive, one of them in the last two frames
    par, n = np.unique(rows[rows[:, 3] > 0, 3], return_counts=True)
    assert (n == 2).sum() == 3
    births = {int(r[1]) for r in rows if r[3] > 0}
    assert T - 1 in births and T - 2 in births


def test_validate_equals_reference(seq, ref):
    hyb, rows = ref["hyb"]
    v, _ex, _st = ob.validate_counts(hyb, rows)
    assert v == ref["valid"]
    assert not [s for s in ob.validate_ctc(hyb, rows) if s.startswith("FATAL")]


def test_validate_bad_tables_equal_reference(seq, ref, tmp_path):
    _ref()
    from cleanroom import res_validate

    hyb, rows = ref["hyb"]
    bad = rows.copy().tolist()
    bad.append(list(bad[0]))                                   # dup_label
    bad.append([900, 2, 1, 0])                                 # end_before_birth (+ label not in mask)
    bad.append([901, 3, 4, 77777])                             # missing_parent
    bad.append([902, 5, 6, bad[1][0]])                         # parent overlap or gap, one_child
    bad.append([903, 1, 1, 903])                               # self_parent
    lab = hyb.copy()
    lab[2][:3, :3] = 950                                       # mask_not_in_track
    lab[5][:] = 0                                              # empty_frame + label_not_in_mask
    d = write_res(tmp_path / "bad", lab, np.array(bad))
    rv, _rex, rst = res_validate.validate_dir(d, check_masks=True, mask_stride=1)
    v, _ex, st = ob.validate_counts(lab, np.array(bad))
    assert v == rv and st == rst
    fat = [s.split()[1] for s in ob.validate_ctc(lab, np.array(bad)) if s.startswith("FATAL")]
    assert fat == [k for k in res_validate.FATAL if rv.get(k)]


def test_df_no_det_equals_reference(seq):
    r = run_reference(seq, "ref_nodet", df_no_det=True)
    df, rows = ob.plain_df(seq["trk"], seq["det"], df_no_det=True)
    assert np.array_equal(df, r["df"][0]) and np.array_equal(rows, r["df"][1])
    term, _rows, _ch = ob.admit_terminal(seq["trk"], seq["rows"], seq["det"], seq["raw"])
    assert np.array_equal(term, r["term"][0])
    hyb, hrows = ob.build_hybrid(seq["trk"], seq["det"], df, term, r["lin"], df_no_det=True)
    assert np.array_equal(hyb, r["hyb"][0]) and np.array_equal(hrows, r["hyb"][1])


def test_short_sequence_equals_reference(tmp_path):
    l141 = _ref()
    trk, rows, det, raw = make_sequence(seed=1)
    trk, det, raw = trk[:2], det[:2], raw[:2]
    rows = np.array([(lab, 0, 1, 0) for lab in np.unique(trk[trk > 0]).tolist()], np.int64)
    write_res(tmp_path / "trk", trk, rows)
    write_res(tmp_path / "det", det)
    write_img(tmp_path / "img", raw)
    adm = l141.admit_term(tmp_path / "trk", tmp_path / "det", tmp_path / "img", tmp_path / "term")
    rterm, rrows = read_res(tmp_path / "term")
    term, term_rows, changed = ob.admit_terminal(trk, rows, det, read_gray_all(tmp_path / "img"))
    assert np.array_equal(term, rterm) and np.array_equal(term_rows, rrows)
    assert changed == adm["frames_modified"] == []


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
