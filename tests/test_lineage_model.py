"""Lineage model, bundle loading and decode (`cellsam3.video.lineage`) without a trained bundle."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from lineage_bundle import make_random_bundle  # noqa: E402

from cellsam3.video.lineage import decode, predict  # noqa: E402
from cellsam3.video.lineage import model as lineage_model
from cellsam3.video.lineage.candidates import (  # noqa: E402
    build_cands,
    cands_view,
    load_config,
    params_key,
)


def test_load_bundle_checks(tmp_path):
    cfg = load_config()
    b = make_random_bundle(None, cfg["cand"], seed=2)
    predict.load_bundle(b, params_key=params_key(cfg["cand"]))
    with pytest.raises(ValueError, match="params_key"):
        predict.load_bundle(b, params_key="000000000000")
    with pytest.raises(ValueError, match="not a"):
        predict.load_bundle({**b, "kind": "other"})
    with pytest.raises(ValueError, match="5 folds x 3 seeds"):
        predict.load_bundle({**b, "members": b["members"][:14]})
    m = b["members"][0]
    model = lineage_model.build_vis_dag_model(
        n_sources=len(m["dag"]["sources"]), source_dropout=0.0, use_d4_aug=False
    )
    bad = dict(m["dag"]["state_dict"])
    bad["extra.weight"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="unexpected"):
        lineage_model.load_dag_state(model, bad)
    bad = dict(m["dag"]["state_dict"])
    bad.pop("head_site.bias")
    with pytest.raises(RuntimeError, match="missing"):
        lineage_model.load_dag_state(model, bad)


def test_predict_bundle_is_finite_and_chunk_free():
    """`predict_bundle` gives finite float32 logits that do not depend on the group chunk size,
    accepts members without `src_pair_bias` and a source list without "CTC", and restores the
    torch thread and determinism settings."""
    from test_lineage_candidates import _seq_events

    lab, rows, raw = _seq_events()
    cfg = load_config()
    c = cands_view(build_cands(lab, rows, raw.astype(np.float32), cfg["cand"]))
    for kw in (
        {},
        {
            "base_token": True,
            "no_pair_bias_members": (0, 7),
            "dag_sources": ["DynamicNuclearNet", "CTC"],
        },
        {"dag_sources": ["VanVliet"]},
    ):
        bundle = make_random_bundle(None, cfg["cand"], seed=5, cands=c, **kw)
        prev = (torch.are_deterministic_algorithms_enabled(), torch.get_num_threads())
        a = predict.predict_bundle(bundle, c, chunk_groups=256)
        assert (torch.are_deterministic_algorithms_enabled(), torch.get_num_threads()) == prev
        b = predict.predict_bundle(bundle, c, chunk_groups=7)
        assert set(a) == set(b)
        for k in a:
            assert a[k].dtype == np.float32 and np.isfinite(a[k]).all(), k
            np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-5, err_msg=k)
        assert a["pair_logit"].shape == (len(c["pair_group"]),)


def test_packaged_config_takes_greedy():
    assert load_config()["decode"]["solver"] == "greedy"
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
    chosen, info = decode.solve_dag_milp(evs, {1: 2}, solver="highs")
    assert info["solver"] == "greedy" and chosen == [evs[1]]


def test_lineage_api():
    from test_lineage_candidates import _seq_events

    from cellsam3.video.lineage.stats import stats_from_labels

    lab, _, _ = _seq_events()
    stats, n_frames = stats_from_labels(lab)
    lin = decode.Lineage(stats)
    rows = lin.comp_tracks()
    assert rows.shape[1] == 4 and (rows[:, 3] == 0).all()
    fm = lin.frame_map(n_frames)
    assert len(fm) == n_frames and all(
        fm[t][b] == b for t in range(len(fm)) for b in fm[t]
    )


def test_solver_validates_names_and_reports_legacy_greedy_without_events():
    assert decode.solve_dag_milp([], {}, solver="highs")[1]["solver"] == "greedy"
    with pytest.raises(ValueError, match="Unknown lineage solver"):
        decode.solve_dag_milp([], {}, solver="typo")
