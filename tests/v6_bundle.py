"""Test helper: a P5 lineage bundle of random weights in the reference layout.

Layout of `l139_ctc_p4_train.cmd_select_final_1c_and_bundle` (training repo `4b413174`): 15 members
(fold 0..4 x seed 0..2), each `base` (an `EventScorer` trained by `cmd_fit_final_bo`: model config
from `lineage_v4orph.json`, `token` False, `norm` from `_base_norm_stats` = `[mu, sd]` float32
lists for `mother_x`, `opt_x`, `pair_x`) and `dag` (a `VisDAGModelV4`, `norm` from
`dag_train.compute_norm_stats` = `(mu, sd)` for the 7 `NORM_KEYS`, `sources` incl. "CTC").
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cellsam3.video.lineage.p5_model import EventScorer, build_vis_dag_model_v4

BUNDLE_KIND = "p4_vis_dag_milp_bundle"
MODEL_CFG = {
    "arch": "transformer",
    "width": 128,
    "layers": 2,
    "heads": 4,
    "dropout": 0.1,
}  # lineage_v4orph.json
BASE_SOURCES = ["CTC", "CellTRACTR", "DynamicNuclearNet", "LFCT", "VanVliet"]
DAG_SOURCES = ["CTC", "CellTRACTR", "DynamicNuclearNet", "LFCT", "VanVliet"]
BASE_DIMS = {"mother_x": 14, "opt_x": 20, "pair_x": 5}
DAG_DIMS = {
    "mother_x": 14,
    "mother_dag_x": 8,
    "opt_x": 20,
    "pair_x": 5,
    "pair_dag_x": 14,
    "clump_x": 10,
    "merge_x": 14,
}


def params_key(cand_cfg: dict) -> str:
    """`lincand.params_key`: sha1 of the sorted-key json of the `cand` block, 12 hex."""
    return hashlib.sha1(json.dumps(cand_cfg, sort_keys=True).encode()).hexdigest()[:12]


def _norm(rng, dims: dict, cands: dict | None, as_list: bool) -> dict:
    out = {}
    for k, d in dims.items():
        if cands is not None and k in cands and len(cands[k]) > 1:
            x = np.asarray(cands[k], np.float64)
            mu = x.mean(axis=0).astype(np.float32)
            sd = np.maximum(x.std(axis=0), 1e-6).astype(np.float32)
        else:
            mu = rng.normal(0.0, 1.0, d).astype(np.float32)
            sd = rng.uniform(0.5, 2.0, d).astype(np.float32)
        out[k] = [mu.tolist(), sd.tolist()] if as_list else (mu.tolist(), sd.tolist())
    return out


def _random_state(model: torch.nn.Module, rng, scale: float) -> dict:
    sd = {}
    for k, v in model.state_dict().items():
        v = v.detach().clone()
        if v.is_floating_point():
            v = v + torch.from_numpy(
                rng.normal(0.0, scale, tuple(v.shape)).astype(np.float32)
            )
        sd[k] = v
    return sd


def make_random_bundle(
    path,
    cand_cfg: dict,
    seed: int = 0,
    *,
    cands: dict | None = None,
    base_token: bool = False,
    dag_sources: list[str] | None = None,
    v3_members: tuple[int, ...] = (),
    scale: float = 0.05,
) -> dict:
    """Write (when `path` is not None) and return a random-weight bundle.

    `cands`: when given, the `norm` stats come from its arrays (as the trainers compute them), so
    the standardised features are O(1); otherwise random. `base_token`: the base scorers use a
    source token. `v3_members`: member indices whose DAG state drops `src_pair_bias` (a `vis_v3`
    checkpoint, which the loader accepts). `scale`: noise added to every float tensor."""
    rng = np.random.default_rng(seed)
    dag_sources = list(DAG_SOURCES if dag_sources is None else dag_sources)
    members = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        i = 0
        for k in range(5):
            for s in range(3):
                base = EventScorer(
                    14,
                    20,
                    5,
                    width=MODEL_CFG["width"],
                    layers=MODEL_CFG["layers"],
                    heads=MODEL_CFG["heads"],
                    arch=MODEL_CFG["arch"],
                    dropout=MODEL_CFG["dropout"],
                    max_tokens=96,
                    n_sources=len(BASE_SOURCES) if base_token else 0,
                )
                dag = build_vis_dag_model_v4(
                    n_sources=len(dag_sources), source_dropout=0.5, use_d4_aug=True
                )
                dag_sd = _random_state(dag, rng, scale)
                if i in v3_members:
                    dag_sd.pop("src_pair_bias")
                members.append(
                    {
                        "fold": k,
                        "seed": s,
                        "base": {
                            "state_dict": _random_state(base, rng, scale),
                            "norm": _norm(rng, BASE_DIMS, cands, as_list=True),
                            "token": bool(base_token),
                            "sources": list(BASE_SOURCES),
                            "model_cfg": dict(MODEL_CFG),
                            "ckpt_src": f"random/bO/k{k}_s{s}",
                        },
                        "dag": {
                            "state_dict": dag_sd,
                            "norm": _norm(rng, DAG_DIMS, cands, as_list=False),
                            "sources": dag_sources,
                            "ckpt_src": f"random/P4/k{k}_s{s}",
                        },
                    }
                )
                i += 1
    bundle = {
        "kind": BUNDLE_KIND,
        "role": f"random test bundle (seed {seed})",
        "params_key": params_key(cand_cfg),
        "bias_split": 0.0,
        "bias_clump": 0.0,
        "E_star_bo": 0,
        "E_star_dag": 0,
        "members": members,
    }
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(bundle, str(path))
    return bundle
