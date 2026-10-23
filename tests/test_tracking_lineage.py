"""Parent-link step: candidates, decoding, legality, and the volume and track table it emits."""

import numpy as np
import pytest
import test_tracking_fakes as fk
import torch
from test_tracking_fakes import ImageDemo
from test_tracking_sequence import parse

from cellsam3.video import LineageConfig, TrackingConfig, Weights, track_video
from cellsam3.video.lineage import add_parent_links
from cellsam3.video.lineage.candidates import (
    MOTHER_DIM,
    OPT_DIM,
    PAIR_DIM,
    FrameRows,
    build_groups,
    pair_feats,
    params_key,
)
from cellsam3.video.lineage.decode import (
    apply_base_events,
    build_events,
    check_lineage,
    decode,
    decode_sequence,
)
from cellsam3.video.lineage.features import FEATURE_NAMES, N_FEATURES, node_features
from cellsam3.video.lineage.frontier import Lineage, emit, load_stats
from cellsam3.video.lineage.scorer import EventScorer, cand_params_key, predict
from cellsam3.video.run import track

CAND = LineageConfig().cand


def make_labels(tracks, shape=(60, 60)):
    """tracks: {label: {frame: (cy, cx, r)}} -> `(T, H, W)` int32 volume, track rows (parent 0)."""
    T = 1 + max(t for tr in tracks.values() for t in tr)
    labels = np.zeros((T, *shape), "int32")
    for t in range(T):
        for lab, tr in tracks.items():
            if t in tr:
                cy, cx, r = tr[t]
                labels[t][fk.disc(shape[0], cy, cx, r)[:, : shape[1]]] = lab
    rows = [(lab, min(tr), max(tr), 0) for lab, tr in sorted(tracks.items())]
    return labels, rows


def as_tuples(rows):
    return [tuple(r) for r in rows.tolist()]


def dividing_tracks():
    """Mother 1 lives frames 0-5 at (30, 30). Daughters 2 and 3 start at frame 6 on both sides."""
    return {
        1: {t: (30, 30, 8) for t in range(6)},
        2: {t: (30, 24, 6) for t in range(6, 12)},
        3: {t: (30, 37, 6) for t in range(6, 12)},
        4: {t: (10, 50, 5) for t in range(12)},
    }  # bystander


def tiny_ckpt(path, width=16):
    cfg = {
        "cand": CAND,
        "model": {
            "arch": "transformer",
            "width": width,
            "layers": 1,
            "heads": 2,
            "dropout": 0.0,
        },
    }
    torch.manual_seed(0)
    model = EventScorer(
        MOTHER_DIM,
        OPT_DIM,
        PAIR_DIM,
        width=width,
        layers=1,
        heads=2,
        dropout=0.0,
        max_tokens=CAND["max_pairs"] + 1,
    )
    norm = {
        k: ([0.0] * d, [1.0] * d)
        for k, d in (("mother_x", MOTHER_DIM), ("opt_x", OPT_DIM), ("pair_x", PAIR_DIM))
    }
    torch.save({"state_dict": model.state_dict(), "config": cfg, "norm": norm}, path)
    return path


# ------------------------------------------------------------------ features -------------
def test_node_features_means_what_the_names_say():
    F = {n: i for i, n in enumerate(FEATURE_NAMES)}
    lab = np.zeros((16, 16), np.uint16)
    lab[2:6, 2:6] = 1
    lab[8:10, 8:10] = 2
    f = node_features(lab, n_rows=2)
    assert f.shape == (2, N_FEATURES) == (2, 12)
    assert f[0, F["area"]] == pytest.approx(16 / 256)
    assert (
        f[0, F["cy"]]
        == pytest.approx(3.5 / 16)
        == pytest.approx(f[0, F["border_dist"]])
    )
    assert f[0, F["eq_diam"]] > f[1, F["eq_diam"]]
    assert (
        f[0, F["i_yy"]] == pytest.approx(f[0, F["i_xx"]])
        and abs(f[0, F["i_yx"]]) < 1e-9
    )
    img = np.zeros((16, 16, 3), np.uint8)
    img[2:6, 2:6] = 255
    fi = node_features(lab, image=img, n_rows=2)
    assert fi[0, F["int_mean"]] == pytest.approx(1.0) and fi[1, F["int_mean"]] == 0
    sparse = np.zeros((16, 16), np.uint16)
    sparse[1:3, 1:3] = 3
    fs = node_features(sparse, n_rows=4)
    assert fs.shape[0] == 4 and fs[2, F["area"]] > 0 and fs[0].sum() == fs[3].sum() == 0
    with pytest.raises(ValueError):
        node_features(np.zeros((2, 2, 2), np.uint16))


# ------------------------------------------------------------------ statistics ------------
def test_load_stats_and_lineage_roundtrip():
    labels, rows = make_labels(dividing_tracks())
    stats, n = load_stats(labels)
    assert n == len(labels) == 12 and sorted(stats) == [1, 2, 3, 4]
    assert (stats[1]["b"], stats[1]["e"]) == (0, 5) and len(stats[1]["a"]) == 6
    lin = Lineage(stats)
    out, out_rows = emit(labels.copy(), lin)
    assert as_tuples(out_rows) == rows and out_rows.dtype == np.int64
    assert (out == labels).all()


def test_load_stats_rejects_a_hole():
    labels, _ = make_labels(
        {1: {0: (10, 10, 4), 1: (10, 10, 4), 3: (10, 10, 4)}, 2: {2: (30, 30, 4)}}
    )
    with pytest.raises(ValueError, match="contiguous"):
        load_stats(labels)


def test_lineage_cut():
    stats = {
        1: {"b": 0, "e": 9, "a": np.ones(10), "cy": np.zeros(10), "cx": np.zeros(10)}
    }
    lin = Lineage(stats)
    tail = lin.cut(1, 4)
    assert lin.segs[1]["e"] == 3 and lin.segs[tail] == {
        "base": 1,
        "b": 4,
        "e": 9,
        "parent": 0,
    }
    assert lin.frame_map(10)[3] == {1: 1} and lin.frame_map(10)[4] == {1: tail}
    with pytest.raises(AssertionError):
        lin.cut(1, 4)  # the cut point must be inside the segment


# ------------------------------------------------------------------ candidates ------------
def candidate_arrays(tmp_path):
    labels, _ = make_labels(dividing_tracks())
    stats, n = load_stats(labels)
    lin = Lineage(stats)
    zero_row = lambda t, lab: np.zeros(N_FEATURES, np.float32)  # noqa: E731
    return stats, n, lin, build_groups(lin, stats, n, zero_row, dict(CAND))


def test_build_groups_finds_the_birth_event(tmp_path):
    stats, n, lin, c = candidate_arrays(tmp_path)
    assert c["mother_x"].shape[1] == MOTHER_DIM and c["opt_x"].shape[1] == OPT_DIM
    assert c["pair_x"].shape[1] == PAIR_DIM
    groups = {(int(m), int(t)) for m, t, _ in c["group_meta"]}
    assert (1, 6) in groups  # mother 1, daughters born at frame 6
    g = [i for i, (m, t, _) in enumerate(c["group_meta"].tolist()) if (m, t) == (1, 6)][
        0
    ]
    pairs = [p for p in range(len(c["pair_group"])) if c["pair_group"][p] == g]
    kids = {
        frozenset(int(c["opt_meta"][i, 2]) for i in c["pair_idx"][p]) for p in pairs
    }
    assert frozenset({2, 3}) in kids  # the true (birth, birth) pair
    # pair features are symmetric by construction
    o1, o2 = (1, 2, 50.0, 10.0, 12.0, 3.0), (1, 3, 30.0, 14.0, 18.0, 4.0)
    m = (100.0, 12.0, 15.0, 11.0)
    assert np.allclose(pair_feats(o1, o2, m), pair_feats(o2, o1, m))


def test_candidate_params_key_matches_the_checkpoint_helper(tmp_path):
    ck = tiny_ckpt(tmp_path / "ck.pt")
    cfg = torch.load(ck, weights_only=False)["config"]
    assert params_key(CAND) == cand_params_key(cfg)
    assert params_key({**CAND, "K": 9}) != params_key(CAND)


def test_frame_rows_checks_counts_and_reads_images():
    labels, _ = make_labels(dividing_tracks())
    img = np.zeros((12, 60, 60), "uint16")
    img[:, :, :30] = 500  # the left half is bright
    rows = FrameRows(labels, img)
    F = {n: i for i, n in enumerate(FEATURE_NAMES)}
    assert rows(0, 1).shape == (N_FEATURES,) and rows(0, 1)[0] > 0
    assert rows(0, 4)[F["int_mean"]] == 0 and rows(0, 1)[F["int_mean"]] > 0
    with pytest.raises(ValueError, match="label frames vs"):
        FrameRows(labels, [np.zeros((60, 60), "uint16")] * 3)


# ------------------------------------------------------------------ decoding --------------
def ev(g, mother, t, kids, w):
    return {"g": g, "p": g, "mother": mother, "t": t, "children": kids, "w": w}


@pytest.mark.parametrize("solver", ["milp", "greedy"])
def test_decode_constraints(solver):
    mother_end = {1: 20, 2: 20, 9: 5}
    events = [
        ev(0, 1, 10, [("self", 1), ("new", 5)], 3.0),  # best use of newborn 5
        ev(1, 2, 10, [("new", 5), ("new", 6)], 2.0),  # needs newborn 5 as well
        ev(
            2, 1, 11, [("self", 1), ("new", 7)], 1.0
        ),  # too close to event 0 (min_cycle 2)
        ev(3, 1, 12, [("self", 1), ("new", 8)], 0.5),  # far enough from event 0
        ev(
            4, 9, 8, [("new", 3), ("new", 4)], 4.0
        ),  # mother ended at frame 5: one allowed
        ev(
            6, 9, 9, [("new", 12), ("new", 13)], 1.5
        ),  # a second post-death event: refused
        ev(5, 2, 15, [("new", 10), ("new", 11)], -1.0),  # not worth it: negative weight
    ]
    chosen, info = decode(events, mother_end, min_cycle=2, solver=solver)
    assert [e["g"] for e in chosen] == [4, 0, 3] and info["n_chosen"] == 3
    assert info["n_positive"] == 6


def test_decode_prefers_the_jointly_best_set_where_greedy_would_not():
    # event 0 blocks events 1 and 2 (same newborn each); 1 + 2 together outweigh 0 alone
    mother_end = {1: 50, 2: 50, 3: 50}
    events = [
        ev(0, 1, 10, [("new", 5), ("new", 6)], 3.0),
        ev(1, 2, 10, [("new", 5), ("new", 7)], 2.0),
        ev(2, 3, 10, [("new", 6), ("new", 8)], 2.0),
    ]
    chosen, info = decode(events, mother_end, solver="milp")
    assert sorted(e["g"] for e in chosen) == [1, 2] and info["solver"] == "milp"
    chosen, info = decode(events, mother_end, solver="greedy")
    assert [e["g"] for e in chosen] == [0] and info["solver"] == "greedy"


def test_decode_without_positive_events():
    assert decode([ev(0, 1, 3, [("new", 2), ("new", 3)], -1.0)], {1: 9})[0] == []
    assert decode([], {})[0] == []


def scripted_logits(c, want):
    """+5 on the pair whose child labels are `want`, -5 elsewhere; 0 for 'no division'."""
    pl = np.full(len(c["pair_group"]), -5.0, np.float32)
    for p in range(len(pl)):
        kids = {int(c["opt_meta"][i, 2]) for i in c["pair_idx"][p]}
        if kids == want:
            pl[p] = 5.0
    return {"null_logit": np.zeros(len(c["group_meta"]), np.float32), "pair_logit": pl}


def test_decode_sequence_writes_the_scripted_division(tmp_path):
    stats, n, lin0, c = candidate_arrays(tmp_path)
    lg = scripted_logits(c, {2, 3})
    lin, chosen, info = decode_sequence(c, lg, stats, bias=0.0)
    assert len(chosen) == 1 and info["applied"] == 1 and info["skipped"] == {}
    assert lin.segs[2]["parent"] == 1 and lin.segs[3]["parent"] == 1
    assert lin.segs[1]["parent"] == 0 and lin.segs[4]["parent"] == 0
    assert check_lineage(lin, stats) == []
    labels, _ = make_labels(dividing_tracks())
    _, rows = emit(labels, lin)
    rows = as_tuples(rows)
    assert (2, 6, 11, 1) in rows and (3, 6, 11, 1) in rows and (1, 0, 5, 0) in rows
    # a bias above the score removes the event
    lin, chosen, _ = decode_sequence(c, lg, stats, bias=6.0)
    assert chosen == [] and all(s["parent"] == 0 for s in lin.segs.values())


def test_carry_event_cuts_a_living_mother(tmp_path):
    # mother 1 survives past frame 6 and a single newborn 2 appears next to her
    tracks = {
        1: {t: (30, 24, 8) for t in range(12)},
        2: {t: (30, 40, 6) for t in range(6, 12)},
    }
    before, _ = make_labels(tracks)
    stats, n = load_stats(before)
    lin0 = Lineage(stats)
    c = build_groups(
        lin0, stats, n, lambda t, lab: np.zeros(N_FEATURES, np.float32), dict(CAND)
    )
    lin, chosen, info = decode_sequence(c, scripted_logits(c, {1, 2}), stats, bias=0.0)
    assert info["applied"] == 1
    tail = [k for k in lin.segs if k not in (1, 2)]
    assert len(tail) == 1
    assert lin.segs[1]["e"] == 5 and lin.segs[tail[0]] == {
        "base": 1,
        "b": 6,
        "e": 11,
        "parent": 1,
    }
    assert lin.segs[2]["parent"] == 1
    masks, rows = emit(before.copy(), lin)
    assert as_tuples(rows) == [(1, 0, 5, 0), (2, 6, 11, 1), (3, 6, 11, 1)]
    # mask pixels did not move: only the tail's label changed
    assert ((masks > 0) == (before > 0)).all()
    assert (masks[8][fk.disc(60, 30, 24, 8)[:, :60]] == 3).all()


def test_check_lineage_flags_violations():
    stats = {1: {"b": 0, "e": 5}, 2: {"b": 6, "e": 9}}
    lin = Lineage(
        {
            k: {
                **v,
                "a": np.ones(v["e"] - v["b"] + 1),
                "cy": np.zeros(1),
                "cx": np.zeros(1),
            }
            for k, v in stats.items()
        }
    )
    lin.segs[2]["parent"] = 7
    assert any("missing" in v for v in check_lineage(lin, stats))
    lin.segs[2]["parent"] = 1
    assert check_lineage(lin, stats) == []
    lin.segs[1]["e"] = 6  # parent now overlaps the child's first frame
    assert check_lineage(lin, stats)


def test_build_events_checks_shapes(tmp_path):
    stats, n, lin0, c = candidate_arrays(tmp_path)
    with pytest.raises(ValueError):
        build_events(c, {"null_logit": np.zeros(1), "pair_logit": np.zeros(1)}, 0.0)
    evs = build_events(c, scripted_logits(c, {2, 3}), bias=1.0)
    assert len(evs) == len(c["pair_group"]) and max(
        e["w"] for e in evs
    ) == pytest.approx(4.0)


def test_apply_base_events_skips_inconsistent_events(tmp_path):
    stats, n, lin0, c = candidate_arrays(tmp_path)
    lin = Lineage(stats)
    bad = [{"mother": 1, "t": 6, "children": [("new", 2), ("new", 99)]}]
    r = apply_base_events(lin, bad)
    assert r["applied"] == 0 and r["skipped"] == {"newborn_not_free_at_t": 1}


# ------------------------------------------------------------------ scorer ----------------
def test_predict_shapes_and_permutation_invariance(tmp_path):
    stats, n, lin0, c = candidate_arrays(tmp_path)
    ck = torch.load(tiny_ckpt(tmp_path / "ck.pt"), weights_only=False)
    out = predict(ck, c)
    assert out["null_logit"].shape == (len(c["group_meta"]),)
    assert out["pair_logit"].shape == (len(c["pair_group"]),)
    swapped = dict(c, pair_idx=c["pair_idx"][:, ::-1].copy(), pair_x=c["pair_x"])
    out2 = predict(ck, swapped)
    assert np.allclose(out["pair_logit"], out2["pair_logit"], atol=1e-5)
    empty = {k: v[:0] for k, v in c.items()}
    assert predict(ck, empty)["null_logit"].shape == (0,)


# ------------------------------------------------------------------ whole step ------------
def test_add_parent_links_extreme_biases(tmp_path):
    ck = tiny_ckpt(tmp_path / "ck.pt")
    before, rows0 = make_labels(dividing_tracks())
    img = np.full(before.shape, 7, "uint16")
    # a bias far above every score keeps all tracks parentless
    _, rows, info = add_parent_links(
        before.copy(), img, ck, LineageConfig(bias=1e4), verbose=False
    )
    assert info["events"] == 0 and info["groups"] > 0
    assert as_tuples(rows) == rows0
    # a bias far below every score accepts every event the constraints allow
    masks, rows, info = add_parent_links(
        before.copy(), img, ck, LineageConfig(bias=-1e4), verbose=False
    )
    assert info["events"] >= 1 and info["solver"] == "milp"
    rows = as_tuples(rows)
    ids = {r[0] for r in rows}
    byid = {r[0]: r for r in rows}
    kids = {}
    for lab, b, e, par in rows:
        if par:
            assert (
                par in ids and byid[par][2] < b
            )  # parent ends before the child starts
            kids.setdefault(par, []).append(lab)
    assert kids and all(
        len(v) == 2 for v in kids.values()
    )  # each parent has exactly two children
    assert ((masks > 0) == (before > 0)).all()  # pixels unchanged
    for lab, b, e, par in rows:  # tracks are contiguous and present
        for t, m in enumerate(masks):
            assert bool((m == lab).any()) == (b <= t <= e)


def test_add_parent_links_rejects_a_mismatched_checkpoint(tmp_path):
    labels, _ = make_labels(dividing_tracks())
    ck = tiny_ckpt(tmp_path / "ck.pt")
    with pytest.raises(ValueError, match="candidate parameters"):
        add_parent_links(
            labels,
            np.zeros(labels.shape, "uint16"),
            ck,
            LineageConfig(cand={**CAND, "K": 5}),
            verbose=False,
        )


def test_track_with_a_lineage_checkpoint(tmp_path):
    seq = tmp_path / "DS" / "01"
    fk.write_sequence(seq, fk.blob_frames(30, divide_at=15))
    ck = tiny_ckpt(tmp_path / "ck.pt")
    cfg = TrackingConfig(
        diameter=12.0, prompt="nuclear", chunk_when_capped=0, reseed_every=0
    )
    out = tmp_path / "RES"
    rep = track(
        seq,
        out,
        Weights(lineage=str(ck)),
        cfg,
        LineageConfig(bias=-1e4),
        demo=ImageDemo(),
        verbose=False,
    )
    assert rep["lineage"]["events"] >= 1
    rows, masks = parse(out)
    assert any(par for *_, par in rows) and len(masks) == 30
    ids = {r[0] for r in rows}
    assert all(par in ids for *_, par in rows if par)


def test_track_video_takes_the_lineage_from_the_model_or_the_argument(tmp_path):
    frames = fk.blob_frames(30, divide_at=15)
    ck = str(tiny_ckpt(tmp_path / "ck.pt"))
    kw = dict(
        cell_diameter=12.0,
        text_prompt="nuclear",
        chunk_when_capped=0,
        reseed_every=0,
        lineage_config=LineageConfig(bias=-1e4),
        verbose=False,
    )
    plain = track_video(ImageDemo(), frames, **kw)
    assert "lineage" not in plain.report and not any(plain.parents.values())
    demo = ImageDemo()
    demo.lineage_ckpt = ck  # what load_video_model(..., lineage=ck) stores
    linked = track_video(demo, frames, **kw)
    assert linked.report["lineage"]["events"] >= 1 and any(linked.parents.values())
    assert set(linked.parents.values()) - {0} <= set(linked.tracks)
    # the argument overrides the model's checkpoint
    again = track_video(ImageDemo(), frames, lineage=ck, **kw)
    assert (again.labels == linked.labels).all() and (again.rows == linked.rows).all()


def test_track_video_takes_an_iterator_with_lineage_and_a_frame_limit(tmp_path):
    frames = fk.blob_frames(30, divide_at=15)
    ck = str(tiny_ckpt(tmp_path / "ck.pt"))
    kw = dict(
        cell_diameter=12.0,
        text_prompt="nuclear",
        chunk_when_capped=0,
        reseed_every=0,
        lineage=ck,
        lineage_config=LineageConfig(bias=-1e4),
        verbose=False,
    )
    want = track_video(ImageDemo(), frames[:20], **kw)
    got = track_video(ImageDemo(), iter(frames), limit_frames=20, **kw)
    assert (got.labels == want.labels).all() and (got.rows == want.rows).all()
    gen = track_video(ImageDemo(), (f for f in frames[:20]), **kw)
    assert (gen.labels == want.labels).all() and (gen.rows == want.rows).all()
