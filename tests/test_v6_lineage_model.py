"""T4b: P5 lineage model, bundle predict and decode vs the reference `cleanroom` code.

The reference (training repo, env `CELLSAM3_TRAINING_REPO`) builds the candidates of a synthetic
dividing sequence (`linchallenge.p4_cands` on tif files), then our `predict_bundle` / `decode` are
compared with `l139_ctc_p4_train.predict_p4_bundle_cpu` / `linchallenge.p4_decode` in the same
process: logits must be bit-equal, events / chosen set / lineage identical.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from v6_bundle import make_random_bundle, params_key  # noqa: E402

from cellsam3.video.lineage import p5_decode, p5_model, p5_predict  # noqa: E402

TR = Path(
    os.environ.get("CELLSAM3_TRAINING_REPO", "/data/xwang3/Projects/cellsam3-training")
)
CFG_PATH = TR / "cleanroom" / "lineage_p5.json"


@pytest.fixture(scope="module")
def ref():
    if not (TR / "cleanroom").is_dir():
        pytest.skip(f"reference repo not found at {TR}")
    if str(TR) not in sys.path:
        sys.path.insert(0, str(TR))
    pytest.importorskip("cleanroom")
    pytest.importorskip("tifffile")
    from cleanroom import (
        div_frontier,
        l137_p4_train,
        l139_ctc_p4_train,
        linchallenge,
        lindecode,
    )

    return {
        "dfm": div_frontier,
        "l137": l137_p4_train,
        "l139": l139_ctc_p4_train,
        "lc": linchallenge,
        "ld": lindecode,
    }


# ---------------------------------------------------------------------------------------------- synthetic data


def _disc(H, W, cy, cx, r):
    yy, xx = np.ogrid[:H, :W]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def synth_sequence(seed=0, T=14, H=160, W=160):
    """Moving, dividing (one in the last two frames), merging, appearing discs + noise."""
    rng = np.random.default_rng(seed)
    lab = np.zeros((T, H, W), np.uint16)
    rows: dict = {}

    def put(lb, t, cy, cx, r):
        m = _disc(H, W, cy, cx, r) & (lab[t] == 0)
        lab[t][m] = lb
        b, e, p = rows.get(lb, (t, t, 0))
        rows[lb] = (min(b, t), max(e, t), p)

    for t in range(0, 6):  # 1 moves right, divides at t=6 into 2, 3
        put(1, t, 40, 20 + 2 * t, 9 + 0.3 * t)
    for t in range(6, T):
        d = 4 + 2 * (t - 6)
        put(2, t, 40 - d, 32 + t, 7)
        put(3, t, 40 + d, 32 + t, 7)
    for t in range(0, T - 2):  # 4 divides at T-2 into 5, 6
        put(4, t, 110, 40, 9 + 0.2 * t)
    for t in range(T - 2, T):
        d = 5 + 3 * (t - (T - 2))
        put(5, t, 110, 40 - d, 7)
        put(6, t, 110, 40 + d, 7)
    for t in range(0, 7):  # 7, 8 approach and merge into 9 at t=7
        put(7, t, 120 - 2 * t, 110, 7)
        put(8, t, 120 + 2 * t - 30, 140, 7)
    for t in range(7, T):
        put(9, t, 112, 125, 10)
    for t in range(4, T):  # 10 appears at t=4
        put(10, t, 75, 100 + t, 8)
    for t in range(2, 9):  # 11 short-lived
        put(11, t, 140, 80 + t, 6)
    for t in range(0, T):  # 12 continues, 13 is born next to it at t=9
        put(12, t, 20 + (t >= 9) * 3, 130, 8)
    for t in range(9, T):
        put(13, t, 34 + t - 9, 130, 7)
    raw = np.zeros((T, H, W), np.float32)
    for t in range(T):
        raw[t] = (lab[t] > 0) * 900.0 + rng.normal(200, 40, (H, W))
    raw = np.clip(raw, 0, 65535).astype(np.uint16)
    track_rows = np.array(
        [(lb, b, e, p) for lb, (b, e, p) in sorted(rows.items())], np.int64
    )
    return lab, track_rows, raw


def write_seq(d: Path, lab, rows, raw):
    import tifffile

    res, img = d / "RES", d / "img"
    res.mkdir(parents=True, exist_ok=True)
    img.mkdir(parents=True, exist_ok=True)
    for t in range(lab.shape[0]):
        tifffile.imwrite(
            res / f"mask{t:03d}.tif", lab[t].astype(np.uint16), compression="zlib"
        )
        tifffile.imwrite(img / f"t{t:03d}.tif", raw[t])
    np.savetxt(res / "res_track.txt", rows, fmt="%d")
    return res, img


@pytest.fixture(scope="module")
def seq(ref, tmp_path_factory):
    """Reference candidates of the synthetic sequence, round-tripped through cands.npz as l141 does."""
    d = tmp_path_factory.mktemp("p5seq")
    res, img = write_seq(d, *synth_sequence())
    cfg = json.loads(CFG_PATH.read_text())
    p = dict(cfg["cand"])
    dfm = ref["dfm"]
    old_cache = dfm.CACHE
    dfm.CACHE = d / "_divfrontier"
    dfm.CACHE.mkdir()
    try:
        stats, n_frames = dfm.load_stats(res, "synth", force=True)
        cand, _summary, gi, om = ref["lc"].p4_cands(
            stats, n_frames, res, img, p, "synth"
        )
        meta = {
            "kind": "p4_vis_dag_milp",
            "params_key": params_key(p),
            "params": p,
            "source": "CTC",
            "obj_family": "trk_term",
            "n_frames": int(n_frames),
        }
        cp = d / "cands.npz"
        np.savez_compressed(
            cp, **cand, group_img=gi, opt_mask=om, meta=np.array(json.dumps(meta))
        )
        c = ref["lc"]._load(cp)
        stats, _ = dfm.load_stats(res, "synth")
    finally:
        dfm.CACHE = old_cache
    assert len(c["group_meta"]) > 10 and len(c["pair_group"]) > 10
    assert len(c["clump_meta"]) > 0 and len(c["merge_x"]) > 0
    return {"c": c, "stats": stats, "n_frames": n_frames, "cfg": cfg, "dir": d}


# ---------------------------------------------------------------------------------------------- model / bundle


def test_state_dict_keys_equal_reference(ref):
    from cleanroom.linmodel import EventScorer as RefScorer

    ours = p5_model.build_vis_dag_model_v4(
        n_sources=5, source_dropout=0.0, use_d4_aug=False
    )
    theirs = ref["l137"].build_vis_dag_model_v4(
        n_sources=5, source_dropout=0.0, use_d4_aug=False
    )
    so, st = ours.state_dict(), theirs.state_dict()
    assert list(so) == list(st)
    assert all(so[k].shape == st[k].shape for k in so)
    b_o = p5_model.EventScorer(14, 20, 5, max_tokens=96, n_sources=3)
    b_t = RefScorer(14, 20, 5, max_tokens=96, n_sources=3)
    assert list(b_o.state_dict()) == list(b_t.state_dict())
    # same RNG use in the constructors: same init at a given seed
    torch.manual_seed(3)
    a = p5_model.build_vis_dag_model_v4(n_sources=4).state_dict()
    torch.manual_seed(3)
    b = ref["l137"].build_vis_dag_model_v4(n_sources=4).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_random_bundle_loads_strictly_in_reference(ref, tmp_path):
    cfg = json.loads(CFG_PATH.read_text())
    path = tmp_path / "b.pt"
    make_random_bundle(path, cfg["cand"], seed=1)
    b = p5_predict.load_bundle(path, params_key="a33373fa51cb")
    assert b["params_key"] == "a33373fa51cb" and len(b["members"]) == 15
    m = b["members"][0]
    ref["l139"]._build_base_scorer_from_member(m["base"])  # strict load
    d = ref["l137"].build_vis_dag_model_v4(
        n_sources=len(m["dag"]["sources"]), source_dropout=0.0, use_d4_aug=False
    )
    d.load_state_dict(m["dag"]["state_dict"], strict=True)


def test_load_bundle_checks(tmp_path):
    cfg = json.loads(CFG_PATH.read_text()) if CFG_PATH.exists() else {"cand": {"K": 8}}
    b = make_random_bundle(None, cfg["cand"], seed=2)
    p5_predict.load_bundle(b, params_key=params_key(cfg["cand"]))
    with pytest.raises(ValueError, match="params_key"):
        p5_predict.load_bundle(b, params_key="000000000000")
    with pytest.raises(ValueError, match="not a"):
        p5_predict.load_bundle({**b, "kind": "other"})
    with pytest.raises(ValueError, match="5 folds x 3 seeds"):
        p5_predict.load_bundle({**b, "members": b["members"][:14]})
    m = b["members"][0]
    model = p5_model.build_vis_dag_model_v4(
        n_sources=len(m["dag"]["sources"]), source_dropout=0.0, use_d4_aug=False
    )
    bad = dict(m["dag"]["state_dict"])
    bad["extra.weight"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="unexpected"):
        p5_model.load_dag_state(model, bad)
    bad = dict(m["dag"]["state_dict"])
    bad.pop("head_site.bias")
    with pytest.raises(RuntimeError, match="missing"):
        p5_model.load_dag_state(model, bad)


# ---------------------------------------------------------------------------------------------- predict


def _assert_logits_equal(ours, theirs):
    assert set(ours) == set(theirs)
    for k in theirs:
        assert ours[k].dtype == theirs[k].dtype == np.float32, k
        assert ours[k].shape == theirs[k].shape, k
        diff = float(np.max(np.abs(ours[k] - theirs[k]))) if ours[k].size else 0.0
        assert np.array_equal(ours[k], theirs[k]), f"{k}: max abs diff {diff}"


@pytest.mark.parametrize(
    "kw, chunk",
    [
        ({}, 256),
        (
            {
                "base_token": True,
                "v3_members": (0, 7),
                "dag_sources": ["DynamicNuclearNet", "CTC"],
            },
            7,
        ),
        ({"dag_sources": ["VanVliet"]}, 256),
    ],
    ids=["v6-layout", "token-v3-chunk7", "no-CTC-source"],
)
def test_predict_equals_reference(ref, seq, kw, chunk):
    c = seq["c"]
    bundle = make_random_bundle(None, seq["cfg"]["cand"], seed=5, cands=c, **kw)
    prev = (torch.are_deterministic_algorithms_enabled(), torch.get_num_threads())
    ours = p5_predict.predict_bundle(bundle, c, chunk_groups=chunk)
    assert (
        torch.are_deterministic_algorithms_enabled(),
        torch.get_num_threads(),
    ) == prev
    theirs = ref["l139"].predict_p4_bundle_cpu(bundle, c, chunk_groups=chunk)
    torch.use_deterministic_algorithms(prev[0])
    torch.set_num_threads(prev[1])
    _assert_logits_equal(ours, theirs)
    assert ours["pair_logit"].shape == (len(c["pair_group"]),)
    assert np.isfinite(ours["pair_logit"]).all()


def test_predict_empty_cands(ref, seq):
    c = {k: (v[:0] if isinstance(v, np.ndarray) else v) for k, v in seq["c"].items()}
    bundle = make_random_bundle(None, seq["cfg"]["cand"], seed=6)
    ours = p5_predict.predict_bundle(bundle, c)
    theirs = ref["l139"].predict_p4_bundle_cpu(bundle, c)
    _assert_logits_equal(ours, theirs)


# ---------------------------------------------------------------------------------------------- decode


def _logit_sets(seq, ref):
    c = seq["c"]
    bundle = make_random_bundle(None, seq["cfg"]["cand"], seed=5, cands=c)
    pred = p5_predict.predict_bundle(bundle, c)
    rng = np.random.default_rng(0)
    # large random logits: many positive events, so the packer has conflicts to resolve
    big = {
        k: (rng.normal(0.0, 3.0, v.shape).astype(np.float32)) for k, v in pred.items()
    }
    return {"bundle": pred, "random": big}


def _cmp_decode(ours, theirs):
    for k in (
        "split_chosen",
        "chosen",
        "milp_info",
        "apply_info",
        "dag_info",
        "check_dag",
        "bias",
        "bias_clump",
    ):
        assert ours[k] == theirs[k], k
    assert ours["lin"].segs == theirs["lin"].segs
    assert ours["lin"]._next == theirs["lin"]._next
    assert np.array_equal(ours["lin"].comp_tracks(), theirs["lin"].comp_tracks())


@pytest.mark.parametrize("solver", ["highs", "milp"])
def test_decode_equals_reference(ref, seq, solver):
    dcfg = dict(seq["cfg"]["decode"], solver=solver)
    n_events = 0
    for name, lg in _logit_sets(seq, ref).items():
        bias = float(dcfg.get("event_bias", 0.0))
        try:
            theirs = ref["lc"].p4_decode(seq["c"], lg, seq["stats"], dcfg, bias)
        except SystemExit as e:  # the reference refused: so must we
            with pytest.raises(RuntimeError):
                p5_decode.decode(seq["c"], lg, seq["stats"], dcfg)
            pytest.fail(f"{name}: reference decode refused the synthetic input: {e}")
        assert ref["ld"].check_lineage(theirs["lin"], seq["stats"]) == []
        ours = p5_decode.decode(seq["c"], lg, seq["stats"], dcfg)
        _cmp_decode(ours, theirs)
        assert ours["lin"].frame_map(seq["n_frames"]) == theirs["lin"].frame_map(
            seq["n_frames"]
        )
        n_events += len(ours["split_chosen"])
        if ours["milp_info"]["n_positive"]:
            want = "greedy" if solver == "highs" else ("milp", "milp(time_limit)")
            assert ours["milp_info"]["solver"] in (
                want if isinstance(want, tuple) else (want,)
            )
    assert n_events > 0, "no division chosen: the comparison is vacuous"


def test_v6_config_takes_greedy():
    from cellsam3.video.lineage.p5_cands import load_config

    assert load_config()["decode"]["solver"] == "highs"
    evs = [
        {
            "etype": "split",
            "g": 0,
            "mother": 1,
            "t": 3,
            "children": [("new", 2), ("new", 3)],
            "w": 1.0,
        },
        {
            "etype": "split",
            "g": 0,
            "mother": 1,
            "t": 3,
            "children": [("new", 2), ("new", 4)],
            "w": 2.0,
        },
    ]
    chosen, info = p5_decode.solve_dag_milp(evs, {1: 2}, solver="highs")
    assert info["solver"] == "greedy" and chosen == [evs[1]]


def test_lineage_api():
    from test_v6_cands import _seq_events
    from cellsam3.video.lineage.p5_stats import stats_from_labels

    lab, _, _ = _seq_events()
    stats, n_frames = stats_from_labels(lab)
    lin = p5_decode.Lineage(stats)
    rows = lin.comp_tracks()
    assert rows.shape[1] == 4 and (rows[:, 3] == 0).all()
    fm = lin.frame_map(n_frames)
    assert len(fm) == n_frames and all(
        fm[t][b] == b for t in range(len(fm)) for b in fm[t]
    )
