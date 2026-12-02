"""T4a equivalence: P5 candidates + crops (`candidates.build_cands`) vs the reference
`cleanroom` lineage step 4 (`div_frontier.load_stats` + `linchallenge.p4_cands` + the
`cands.npz` round trip of `l141_challenge.lineage`). Every array must be equal: same keys,
dtypes, shapes and values (floats exactly)."""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from cellsam3.video.lineage import candidates
from cellsam3.video.lineage.candidates import build_cands, cands_view, load_config, params_key

TR = Path(os.environ.get("CELLSAM3_TRAINING_REPO", "../cellsam3-training"))


def _ref():
    if not (TR / "cleanroom" / "linchallenge.py").exists():
        pytest.skip(f"training repo not found at {TR}")
    pytest.importorskip("tifffile")
    if str(TR) not in sys.path:
        sys.path.append(str(TR))
    return {m: importlib.import_module(f"cleanroom.{m}") for m in ("div_frontier", "linchallenge")}


# ------------------------------------------------------------------ synthetic sequences

def _paint(T, H, W, tracks, seed):
    """`tracks`: {label: {t: (cy, cx, r)}}; painted in label order (a later label wins)."""
    rng = np.random.default_rng(seed)
    lab = np.zeros((T, H, W), np.uint16)
    yy, xx = np.mgrid[:H, :W]
    for lb in sorted(tracks):
        for t, (cy, cx, r) in tracks[lb].items():
            lab[t][(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = lb
    bright = rng.uniform(600, 1400, size=max(tracks) + 1)
    raw = rng.normal(200.0, 25.0, size=(T, H, W))
    raw += bright[lab] * (lab > 0)
    raw = np.clip(raw, 0, 65535).astype(np.uint16)
    rows = []
    for lb in sorted(tracks):
        ts = [t for t in range(T) if (lab[t] == lb).any()]
        assert ts == list(range(ts[0], ts[-1] + 1)), (lb, ts)
        rows.append((lb, ts[0], ts[-1], 0))
    return lab, np.array(rows, np.int64), raw


def _seq_events(T=14, H=160, W=160, seed=0):
    """Moving discs with: a birth-pair division, a carry division (mother continues), an appearing
    and a vanishing cell, a 2->1 merge followed by a split (clump), a touching pair, and divisions
    in the last two frames (daughters born at T-2 and at T-1)."""
    tr: dict[int, dict] = {}

    def mv(lb, t0, t1, y0, x0, vy, vx, r, dr=0.0):
        tr.setdefault(lb, {})
        for t in range(t0, t1 + 1):
            k = t - t0
            tr[lb][t] = (y0 + vy * k, x0 + vx * k, r + dr * k)

    # 1 -> (2, 3) at t=6 (mother ends at 5)
    mv(1, 0, 5, 20, 20, 0.5, 1.5, 7.0, 0.3)
    mv(2, 6, T - 1, 14, 29, -0.4, 1.0, 5.5)
    mv(3, 6, T - 1, 27, 31, 0.6, 1.2, 5.5)
    # 4 continues and shrinks; 5 is born next to it at t=5 (carry)
    mv(4, 0, 4, 60, 30, 0.0, 0.8, 8.0)
    mv(4, 5, T - 1, 58, 33, 0.0, 0.8, 5.5)
    mv(5, 5, T - 1, 66, 37, 0.3, 0.8, 5.5)
    # 6 appears at 3, 7 vanishes after 9
    mv(6, 3, T - 1, 120, 25, -0.5, 0.5, 6.0)
    mv(7, 0, 9, 135, 130, -1.0, -0.5, 6.0)
    # 8 + 9 merge into newborn 10 at t=4, 10 splits into 11, 12 at t=9 (clump)
    mv(8, 0, 3, 90, 80, 0.0, 1.5, 5.0)
    mv(9, 0, 3, 90, 102, 0.0, -1.5, 5.0)
    mv(10, 4, 8, 90, 91, 0.0, 0.2, 8.5)
    mv(11, 9, T - 1, 84, 88, -0.5, -0.3, 5.5)
    mv(12, 9, T - 1, 96, 95, 0.5, 0.3, 5.5)
    # touching pair 13 | 14 (shared edge), 13 continues while 14 grows into it
    mv(13, 0, T - 1, 30, 120, 0.3, 0.0, 6.0)
    mv(14, 0, T - 1, 30, 131, 0.3, 0.0, 5.0, 0.15)
    # 15 -> (16, 17) at T-2;  18 -> (19, 20) at T-1
    mv(15, 0, T - 3, 130, 60, -0.3, 0.6, 7.0, 0.2)
    mv(16, T - 2, T - 1, 125, 66, -0.5, 0.3, 5.0)
    mv(17, T - 2, T - 1, 136, 70, 0.5, 0.3, 5.0)
    mv(18, 0, T - 2, 60, 130, 0.8, 0.0, 7.0, 0.1)
    mv(19, T - 1, T - 1, 74, 124, 0.0, 0.0, 5.0)
    mv(20, T - 1, T - 1, 74, 138, 0.0, 0.0, 5.0)
    # 21 continues past a merge: 22 ends at 6 inside 21's grown disc at t=7 (merge into a live track)
    mv(21, 0, 6, 150, 100, 0.0, 0.5, 5.0)
    mv(21, 7, T - 1, 150, 106, 0.0, 0.3, 8.0)
    mv(22, 0, 6, 150, 114, 0.0, -0.7, 5.0)
    return _paint(T, H, W, tr, seed)


def _seq_random(T=12, H=128, W=128, seed=1, n0=9):
    """Random-walk discs with random divisions (birth pairs and carries) and late divisions."""
    rng = np.random.default_rng(seed)
    tr: dict[int, dict] = {}
    alive = {}
    nxt = 1
    for _ in range(n0):
        alive[nxt] = [rng.uniform(15, H - 15), rng.uniform(15, W - 15), rng.uniform(5, 7)]
        tr[nxt] = {}
        nxt += 1
    for t in range(T):
        for lb, (y, x, r) in list(alive.items()):
            if t > 0 and rng.random() < 0.12 and len(alive) < 16:
                ang = rng.uniform(0, np.pi)
                dy, dx = 0.9 * r * np.sin(ang), 0.9 * r * np.cos(ang)
                kids = [(y + dy, x + dx), (y - dy, x - dx)]
                carry = rng.random() < 0.5
                del alive[lb]
                if carry:
                    alive[lb] = [kids[0][0], kids[0][1], 0.75 * r]
                    kids = kids[1:]
                for ky, kx in kids:
                    alive[nxt] = [ky, kx, 0.75 * r]
                    tr[nxt] = {}
                    nxt += 1
        for lb, s in alive.items():
            s[0] = float(np.clip(s[0] + rng.normal(0, 1.2), 8, H - 8))
            s[1] = float(np.clip(s[1] + rng.normal(0, 1.2), 8, W - 8))
            tr[lb][t] = (s[0], s[1], s[2])
    tr = {lb: v for lb, v in tr.items() if v}
    if not _contig(T, H, W, tr):          # overlaps erased a disc somewhere: draw another seed
        return None
    return _paint(T, H, W, tr, seed)


def _contig(T, H, W, tr):
    yy, xx = np.mgrid[:H, :W]
    lab = np.zeros((T, H, W), np.int32)
    for lb in sorted(tr):
        for t, (cy, cx, r) in tr[lb].items():
            lab[t][(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = lb
    for lb in tr:
        ts = [t for t in range(T) if (lab[t] == lb).any()]
        if not ts or ts != list(range(ts[0], ts[-1] + 1)) or set(ts) != set(tr[lb]):
            return False
    return True


# ------------------------------------------------------------------ reference run

def _write_inputs(tmp: Path, lab, rows, raw):
    import tifffile

    term, img = tmp / "term", tmp / "img"
    term.mkdir()
    img.mkdir()
    for t in range(len(lab)):
        tifffile.imwrite(str(term / f"mask{t:03d}.tif"), lab[t].astype(np.uint16), compression="zlib")
        tifffile.imwrite(str(img / f"t{t:03d}.tif"), raw[t])
    np.savetxt(term / "res_track.txt", rows, fmt="%d")
    return term, img


def _run_reference(ref, tmp: Path, term: Path, img: Path, p: dict, family: str):
    """`l141_challenge.lineage` up to `c = _load(cands.npz)`, plus the cached stats decode reads."""
    dfm, lc = ref["div_frontier"], ref["linchallenge"]
    from cleanroom.lincand import params_key as ref_params_key

    old = dfm.CACHE
    try:
        dfm.CACHE = tmp / "_divfrontier"
        dfm.CACHE.mkdir(parents=True, exist_ok=True)
        stats, n_frames = dfm.load_stats(term, "k", force=True)
        cand, summary, group_img, opt_mask = lc.p4_cands(stats, n_frames, term, img, p, "k")
        meta = {"kind": lc.P4_KIND, "note": "Visual lineage candidates from the terminal-frame label stack",
                "params_key": ref_params_key(p), "params": p, "source": "CTC",
                "obj_family": family, "res": str(term), "img": str(img), "n_frames": int(n_frames),
                "summary": summary}
        cp = tmp / "cands.npz"
        np.savez_compressed(cp, **cand, group_img=group_img, opt_mask=opt_mask, meta=np.array(json.dumps(meta)))
        c = lc._load(cp)
        stats2, n2 = dfm.load_stats(term, "k")          # the pickled stats that p4_decode reads
    finally:
        dfm.CACHE = old
    return c, stats2, n2


def _assert_same(ours: dict, ref_c: dict, ref_stats: dict, ref_n: int):
    view = cands_view(ours)
    assert set(view) == set(ref_c)
    for k in ref_c:
        if k == "meta":
            continue
        a, b = view[k], ref_c[k]
        assert a.dtype == b.dtype, (k, a.dtype, b.dtype)
        assert a.shape == b.shape, (k, a.shape, b.shape)
        assert np.array_equal(a, b), k
        assert a.tobytes() == b.tobytes(), k
    mo, mr = dict(view["meta"]), dict(ref_c["meta"])
    for k in ("res", "img"):
        mo.pop(k), mr.pop(k)
    assert mo == mr
    assert ours["n_frames"] == ref_n
    assert list(ours["stats"]) == list(ref_stats)
    for lab, s in ref_stats.items():
        o = ours["stats"][lab]
        assert list(o) == list(s)
        assert (o["b"], o["e"]) == (s["b"], s["e"])
        for k in ("a", "cy", "cx"):
            assert o[k].dtype == s[k].dtype and o[k].tobytes() == s[k].tobytes(), (lab, k)


def _check(tmp_path, seq, family="trk_term"):
    ref = _ref()
    lab, rows, raw = seq
    p = dict(load_config()["cand"])
    term, img = _write_inputs(tmp_path, lab, rows, raw)
    ref_c, ref_stats, ref_n = _run_reference(ref, tmp_path, term, img, p, family)
    ours = build_cands(lab, rows, raw.astype(np.float32), p, family=family)
    _assert_same(ours, ref_c, ref_stats, ref_n)
    return ours


def test_events_sequence_equal(tmp_path):
    ours = _check(tmp_path, _seq_events())
    # the sequence must exercise every candidate kind, including the last two frames
    assert len(ours["group_meta"]) > 0 and len(ours["pair_group"]) > 0
    assert len(ours["merge_meta"]) > 0 and len(ours["clump_meta"]) > 0
    T = ours["n_frames"]
    assert {T - 2, T - 1} <= set(ours["group_meta"][:, 1].tolist())
    assert ours["group_img"].any() and ours["opt_mask"].any()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_sequences_equal(tmp_path, seed):
    seq = None
    s = seed
    while seq is None:
        seq = _seq_random(seed=s)
        s += 100
    ours = _check(tmp_path, seq, family="trk")
    assert len(ours["group_meta"]) > 0
    if seed == 3:   # this draw has cut options and physics-gated extra pairs
        assert (ours["opt_meta"][:, 1] == candidates.CUT).any()
        assert (~ours["pair_is_base"]).any()


def test_label_dtype_free_and_float_rejected():
    lab, rows, raw = _seq_events()
    a = build_cands(lab.astype(np.uint16), rows, raw.astype(np.float32), load_config()["cand"])
    b = build_cands(lab.astype(np.int64), rows, raw.astype(np.float32), load_config()["cand"])
    for k in cands_view(a):
        if k != "meta":
            assert a[k].tobytes() == b[k].tobytes(), k
    with pytest.raises(ValueError):
        build_cands(lab.astype(np.float32), rows, raw.astype(np.float32), load_config()["cand"])


def test_config_and_params_key():
    cfg = load_config()
    assert cfg["kind"] == candidates.P4_KIND
    assert params_key(cfg["cand"]) == "a33373fa51cb"
    ref_cfg = TR / "cleanroom" / "lineage_p5.json"
    if ref_cfg.exists():
        reference = json.loads(ref_cfg.read_text())
        # Release notes may differ while every inference parameter matches.
        reference.pop("note", None)
        assert reference == {key: value for key, value in cfg.items() if key != "note"}
