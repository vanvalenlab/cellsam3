"""P5 lineage bundle: load it, check it, and predict the event logits of one candidate set (CPU).

Port of the reference (training repo `4b413174`): `l139_ctc_p4_train.predict_p4_bundle_cpu` 174-225
and its helpers `_prepare_cand_for_bundle_infer`, `_build_base_scorer_from_member`,
`_predict_base_member_cpu`; `l137_p4_train.predict_unit_dag_p4` / `_slice_unit_groups_p4`;
`dag_train._slice_unit_groups` / `_slice_unit_merges` / `to_model_batch`;
`l136_vis_train.to_model_batch_vis`; `l138_val_infer.average_fold_seed_logits`.

The candidate dict `cands` holds the arrays of the reference `cands.npz` (`mother_x`, `group_meta`,
`opt_x`, `opt_meta`, `pair_*`, `merge_*`, `clump_*`, `track_meta`, `group_img`, `opt_mask`, ...)
and a `meta` dict. Only `meta["source"]` (default `"CTC"`) and `meta["obj_family"]` (default
`"trk"`) are read.

Bundle (`l139_ctc_p4_train.cmd_select_final_1c_and_bundle`): a dict with `kind ==
"p4_vis_dag_milp_bundle"`, `params_key`, `bias_split`, `bias_clump` and 15 `members`
`{fold 0..4, seed 0..2, base: {state_dict, norm, token, sources, model_cfg}, dag: {state_dict,
norm, sources}}`.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from cellsam3.video.lineage.p5_model import (
    EventScorer,
    build_vis_dag_model_v4,
    load_dag_state,
)

BUNDLE_KIND = "p4_vis_dag_milp_bundle"
SEEDS = (0, 1, 2)
FOLDS = (0, 1, 2, 3, 4)
DFH_FAMILIES = ("dfh", "dfh_ct4")
LOGIT_KEYS = ("null_logit", "pair_logit", "clump_logit", "merge_logit")


def _is_dfh_family(obj_family: str | None) -> bool:
    return str(obj_family or "") in DFH_FAMILIES


def _meta(c: dict) -> dict:
    m = dict(c.get("meta") or {})
    m.setdefault("source", "CTC")
    m.setdefault("obj_family", "trk")
    return m


# ---------------------------------------------------------------------------------------------- bundle


def load_bundle(bundle, params_key: str | None = None) -> dict:
    """Load (a path) and check a P5 lineage bundle; returns the bundle dict.

    Checks (the reference `l141_challenge.lineage` checks `kind` and `params_key`; the member
    set is what `average_fold_seed_logits` needs): `kind == "p4_vis_dag_milp_bundle"`,
    `bundle["params_key"] == params_key` when `params_key` is given, and the members are exactly
    the 15 `(fold, seed)` pairs `0..4 x 0..2`, each with `base` and `dag` entries."""
    if isinstance(bundle, (str, Path)):
        from cellsam3._weights import resolve_weights

        resolved = resolve_weights(bundle, kind="lineage")
        bundle = torch.load(str(resolved), map_location="cpu", weights_only=False)
    if not (isinstance(bundle, dict) and bundle.get("kind") == BUNDLE_KIND):
        raise ValueError(f"not a {BUNDLE_KIND} checkpoint")
    if params_key is not None and str(params_key) != bundle.get("params_key"):
        raise ValueError(
            f"params_key {params_key} != the bundle's {bundle.get('params_key')}"
        )
    members = bundle.get("members")
    if not isinstance(members, list):
        raise ValueError("bundle has no member list")
    ks = sorted((int(m["fold"]), int(m["seed"])) for m in members)
    want = sorted((k, s) for k in FOLDS for s in SEEDS)
    if ks != want:
        raise ValueError(f"bundle members {ks} are not the 5 folds x 3 seeds {want}")
    for m in members:
        for part in ("base", "dag"):
            if part not in m or "state_dict" not in m[part] or "norm" not in m[part]:
                raise ValueError(
                    f"member fold {m['fold']} seed {m['seed']}: no {part} state_dict / norm"
                )
        if "model_cfg" not in m["base"]:
            raise ValueError(
                f"member fold {m['fold']} seed {m['seed']}: no base model_cfg"
            )
        if "sources" not in m["dag"]:
            raise ValueError(
                f"member fold {m['fold']} seed {m['seed']}: no dag sources"
            )
    return bundle


# ---------------------------------------------------------------------------------------------- helpers


def prepare_cands(c: dict) -> dict:
    """Attach `clump_in_merge_x`, `clump_in_kymo`, `group_is_dfh` (`_prepare_cand_for_bundle_infer`)."""
    u = {k: v for k, v in c.items()}
    C_n = len(u["clump_meta"])
    M_n = len(u["merge_x"])
    d_m = u["merge_x"].shape[1] if u["merge_x"].ndim == 2 else 14
    if C_n > 0:
        m_idx = u["clump_meta"][:, 2]
        in_mx = np.zeros((C_n, d_m), np.float32)
        in_mk = np.zeros((C_n, 3, 5, 32), np.uint8)
        valid = (m_idx >= 0) & (m_idx < M_n)
        if valid.any():
            in_mx[valid] = u["merge_x"][m_idx[valid]]
            in_mk[valid] = u["merge_kymo"][m_idx[valid]]
        u["clump_in_merge_x"] = in_mx
        u["clump_in_kymo"] = in_mk
    else:
        u["clump_in_merge_x"] = np.zeros((0, d_m), np.float32)
        u["clump_in_kymo"] = np.zeros((0, 3, 5, 32), np.uint8)

    G_n = len(u["group_meta"])
    P_n = len(u["pair_group"])
    u.setdefault("group_state", np.zeros(G_n, dtype=np.int8))
    u.setdefault("pair_pos", np.zeros(P_n, dtype=bool))
    u.setdefault("clump_gt_pos", np.zeros(C_n, dtype=bool))
    is_dfh = 1 if _is_dfh_family((u.get("meta") or {}).get("obj_family", "trk")) else 0
    u["group_is_dfh"] = np.full(G_n, is_dfh, dtype=np.int64)
    u["group_img"] = u["group_img"].astype(np.uint8)
    u["opt_mask"] = u["opt_mask"].astype(np.uint8)
    return u


def build_base_scorer(
    b_spec: dict,
    m_dim: int = 14,
    o_dim: int = 20,
    p_dim: int = 5,
    device: torch.device | str = "cpu",
) -> dict:
    """The member's `EventScorer`, strict load (`_build_base_scorer_from_member`)."""
    m_cfg = b_spec["model_cfg"]
    token = bool(b_spec.get("token", False))
    sources = list(b_spec.get("sources", []))
    model = EventScorer(
        m_dim,
        o_dim,
        p_dim,
        width=int(m_cfg["width"]),
        layers=int(m_cfg["layers"]),
        heads=int(m_cfg["heads"]),
        arch=str(m_cfg["arch"]),
        dropout=float(m_cfg["dropout"]),
        max_tokens=96,
        n_sources=len(sources) if token else 0,
    ).to(device)
    model.load_state_dict(b_spec["state_dict"])
    model.eval()
    return {
        "model": model,
        "norm": b_spec["norm"],
        "token": token,
        "sources": sources,
        "device": torch.device(device),
    }


@torch.no_grad()
def predict_base_member(loaded_b: dict, u: dict) -> tuple[np.ndarray, np.ndarray]:
    """Base null / pair logits over all groups in one pass (`_predict_base_member_cpu`)."""
    G = len(u["group_meta"])
    if G == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    norm = loaded_b["norm"]
    model = loaded_b["model"]
    dev = loaded_b.get("device") or next(model.parameters()).device

    def _n(key: str) -> torch.Tensor:
        mu, sd = norm[key]
        return torch.from_numpy(
            ((u[key] - np.float32(mu)) / np.float32(sd)).astype(np.float32)
        ).to(dev)

    kw = {}
    if loaded_b["token"]:
        src_name = str((u.get("meta") or {}).get("source", "CTC"))
        srcs = loaded_b["sources"]
        idx = srcs.index(src_name) if src_name in srcs else -1
        kw["source_idx"] = torch.full((G,), idx, dtype=torch.int64, device=dev)

    nl, pl = model(
        _n("mother_x"),
        _n("opt_x"),
        torch.from_numpy(u["pair_idx"].astype(np.int64)).to(dev),
        torch.from_numpy(u["pair_group"].astype(np.int64)).to(dev),
        _n("pair_x"),
        **kw,
    )
    return nl.detach().cpu().numpy().astype(np.float32), pl.detach().cpu().numpy().astype(np.float32)


def _slice_unit_groups(unit: dict, g0: int, g1: int, s_idx: int):
    """Contiguous group range `[g0, g1)` (`dag_train._slice_unit_groups`)."""
    o_grp = unit["opt_meta"][:, 0] if len(unit["opt_meta"]) else np.zeros(0, np.int32)
    o0 = int(np.searchsorted(o_grp, g0, side="left"))
    o1 = int(np.searchsorted(o_grp, g1, side="left"))

    p_grp = unit["pair_group"]
    p0 = int(np.searchsorted(p_grp, g0, side="left"))
    p1 = int(np.searchsorted(p_grp, g1, side="left"))

    c_grp = (
        unit["clump_meta"][:, 0] if len(unit["clump_meta"]) else np.zeros(0, np.int32)
    )
    c0 = int(np.searchsorted(c_grp, g0, side="left"))
    c1 = int(np.searchsorted(c_grp, g1, side="left"))

    om = unit["opt_meta"][o0:o1].copy()
    if len(om):
        om[:, 0] -= g0
    pidx = (unit["pair_idx"][p0:p1] - o0) if p1 > p0 else np.zeros((0, 2), np.int32)
    pg = (unit["pair_group"][p0:p1] - g0) if p1 > p0 else np.zeros(0, np.int32)
    cm = unit["clump_meta"][c0:c1].copy()
    if len(cm):
        cm[:, 0] -= g0
        cm[:, 1] -= p0

    b_sub = {
        "mother_x": unit["mother_x"][g0:g1],
        "mother_dag_x": unit["mother_dag_x"][g0:g1],
        "group_state": unit["group_state"][g0:g1],
        "base_null_logit": unit["base_null_logit"][g0:g1],
        "group_source": np.full(g1 - g0, s_idx, np.int64),
        "opt_x": unit["opt_x"][o0:o1],
        "opt_meta": om,
        "pair_idx": pidx,
        "pair_group": pg,
        "pair_x": unit["pair_x"][p0:p1],
        "pair_dag_x": unit["pair_dag_x"][p0:p1],
        "pair_kymo": unit["pair_kymo"][p0:p1],
        "pair_pos": unit["pair_pos"][p0:p1],
        "base_pair_logit": unit["base_pair_logit"][p0:p1],
        "clump_meta": cm,
        "clump_x": unit["clump_x"][c0:c1],
        "clump_in_merge_x": unit["clump_in_merge_x"][c0:c1],
        "clump_in_kymo": unit["clump_in_kymo"][c0:c1],
        "clump_gt_pos": unit["clump_gt_pos"][c0:c1],
    }
    return b_sub, (p0, p1), (c0, c1)


def _slice_unit_groups_p4(unit: dict, g0: int, g1: int, s_idx: int):
    """`_slice_unit_groups` + the visual arrays (`l137_p4_train._slice_unit_groups_p4`)."""
    b_sub, (p0, p1), (c0, c1) = _slice_unit_groups(unit, g0, g1, s_idx)
    o_grp = unit["opt_meta"][:, 0] if len(unit["opt_meta"]) else np.zeros(0, np.int32)
    o0 = int(np.searchsorted(o_grp, g0, side="left"))
    o1 = int(np.searchsorted(o_grp, g1, side="left"))

    b_sub["pair_is_base"] = unit["pair_is_base"][p0:p1]
    is_dfh = 1 if _is_dfh_family(unit["meta"].get("obj_family")) else 0
    b_sub["group_is_dfh"] = np.full(g1 - g0, is_dfh, np.int64)
    b_sub["group_img"] = unit["group_img"][g0:g1]
    b_sub["opt_mask"] = unit["opt_mask"][o0:o1]
    b_sub["opt_group"] = (
        (unit["opt_meta"][o0:o1, 0] - g0).astype(np.int64)
        if o1 > o0
        else np.zeros(0, np.int64)
    )
    return b_sub, (p0, p1), (c0, c1)


def _slice_unit_merges(unit: dict, m0: int, m1: int, s_idx: int) -> dict:
    return {
        "merge_x": unit["merge_x"][m0:m1],
        "merge_kymo": unit["merge_kymo"][m0:m1],
        "merge_source": np.full(m1 - m0, s_idx, np.int64),
    }


def to_model_batch(
    b: dict,
    norm: dict,
    include_merges: bool = False,
    merge_slice: dict | None = None,
) -> dict[str, torch.Tensor]:
    """Standardised tensors of one slice (`dag_train.to_model_batch` + `l136_vis_train.to_model_batch_vis`)."""

    def _std(arr: np.ndarray, key: str) -> torch.Tensor:
        if len(arr) == 0:
            return torch.zeros(arr.shape, dtype=torch.float32)
        mu, sd = norm[key]
        return torch.from_numpy(
            ((arr - np.float32(mu)) / np.float32(sd)).astype(np.float32)
        )

    out = {
        "mother_x": _std(b["mother_x"], "mother_x"),
        "mother_dag_x": _std(b["mother_dag_x"], "mother_dag_x"),
        "opt_x": _std(b["opt_x"], "opt_x"),
        "pair_idx": torch.from_numpy(b["pair_idx"].astype(np.int64)),
        "pair_group": torch.from_numpy(b["pair_group"].astype(np.int64)),
        "pair_x": _std(b["pair_x"], "pair_x"),
        "pair_dag_x": _std(b["pair_dag_x"], "pair_dag_x"),
        "pair_kymo": torch.from_numpy(b["pair_kymo"]),
        "clump_meta": torch.from_numpy(b["clump_meta"].astype(np.int64)),
        "clump_x": _std(b["clump_x"], "clump_x"),
        "clump_in_merge_x": _std(b["clump_in_merge_x"], "merge_x"),
        "clump_in_kymo": torch.from_numpy(b["clump_in_kymo"]),
        "base_null_logit": torch.from_numpy(b["base_null_logit"].astype(np.float32)),
        "base_pair_logit": torch.from_numpy(b["base_pair_logit"].astype(np.float32)),
    }
    if "group_source" in b:
        out["source_idx"] = torch.from_numpy(b["group_source"].astype(np.int64))
    if merge_slice is not None:
        out["merge_x"] = _std(merge_slice["merge_x"], "merge_x")
        out["merge_kymo"] = torch.from_numpy(merge_slice["merge_kymo"])
        out["merge_source_idx"] = torch.from_numpy(
            merge_slice["merge_source"].astype(np.int64)
        )
    elif include_merges and "merge_x" in b:
        out["merge_x"] = _std(b["merge_x"], "merge_x")
        out["merge_kymo"] = torch.from_numpy(b["merge_kymo"])
        if "merge_source" in b:
            out["merge_source_idx"] = torch.from_numpy(
                b["merge_source"].astype(np.int64)
            )
    # to_model_batch_vis
    out["pair_is_base"] = torch.from_numpy(b["pair_is_base"].astype(bool))
    out["group_is_dfh"] = torch.from_numpy(b["group_is_dfh"].astype(np.int64))
    out["group_img"] = torch.from_numpy(b["group_img"])
    out["opt_mask"] = torch.from_numpy(b["opt_mask"])
    out["opt_group"] = torch.from_numpy(b["opt_group"].astype(np.int64))
    return out


@torch.no_grad()
def predict_member_dag(
    loaded: dict, unit: dict, chunk_groups: int = 256, chunk_merges: int = 512
) -> dict:
    """One member's DAG logits, groups in chunks of 256, merges in chunks of 512 (`predict_unit_dag_p4`)."""
    model = loaded["model"]
    norm = loaded["norm"]
    sources = loaded["sources"]
    dev = loaded.get("device") or next(model.parameters()).device

    def _move(tb: dict) -> dict:
        if dev.type == "cpu":
            return tb
        return {
            k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in tb.items()
        }

    src_name = unit["meta"]["source"]
    s_idx = sources.index(src_name) if src_name in sources else -1
    G = len(unit["group_meta"])
    P = len(unit["pair_group"])
    C_n = len(unit["clump_meta"])
    M = len(unit["merge_x"])

    nl_out = np.zeros(G, np.float32)
    pl_out = np.zeros(P, np.float32)
    cl_out = np.zeros(C_n, np.float32)
    ml_out = np.zeros((M, 3), np.float32)

    for g0 in range(0, G, chunk_groups):
        g1 = min(G, g0 + chunk_groups)
        b_sub, (p0, p1), (c0, c1) = _slice_unit_groups_p4(unit, g0, g1, s_idx)
        pred = model(_move(to_model_batch(b_sub, norm, include_merges=False)))
        nl_out[g0:g1] = pred["null_logit"].detach().cpu().numpy().astype(np.float32)
        if p1 > p0:
            pl_out[p0:p1] = pred["pair_logit"].detach().cpu().numpy().astype(np.float32)
        if c1 > c0:
            cl_out[c0:c1] = (
                pred["clump_logit"].detach().cpu().numpy().astype(np.float32)
            )

    if M > 0:
        empty_g, _, _ = _slice_unit_groups_p4(unit, 0, 0, s_idx)
        for m0 in range(0, M, chunk_merges):
            m1 = min(M, m0 + chunk_merges)
            ms = _slice_unit_merges(unit, m0, m1, s_idx)
            tb_m = _move(to_model_batch(empty_g, norm, merge_slice=ms))
            ml_out[m0:m1] = (
                model(tb_m)["merge_logit"].detach().cpu().numpy().astype(np.float32)
            )

    return {
        "null_logit": nl_out,
        "pair_logit": pl_out,
        "clump_logit": cl_out,
        "merge_logit": ml_out,
    }


def average_fold_seed_logits(per_ks_preds: dict) -> dict:
    """Mean of the 5 folds per seed (float64 -> float32), then of the 3 seeds (float64 -> float32).

    Returns `{"s0", "s1", "s2", "ens"}` (`l138_val_infer.average_fold_seed_logits`)."""
    out: dict = {}
    for s in SEEDS:
        s_dict = {}
        for key in LOGIT_KEYS:
            arrs = [per_ks_preds[(k, s)][key].astype(np.float64) for k in range(5)]
            s_dict[key] = np.mean(np.stack(arrs, axis=0), axis=0).astype(np.float32)
        out[f"s{s}"] = s_dict
    ens_dict = {}
    for key in LOGIT_KEYS:
        arrs = [out[f"s{s}"][key].astype(np.float64) for s in SEEDS]
        ens_dict[key] = np.mean(np.stack(arrs, axis=0), axis=0).astype(np.float32)
    out["ens"] = ens_dict
    return out


@contextmanager
def _torch_settings(threads: int):
    """The reference's torch settings (`l139:177-183`), restored on exit so the caller's
    (GPU tracking) settings are unchanged."""
    threads = int(threads)
    if threads < 1:
        raise ValueError(f"threads must be >= 1, got {threads}")
    prev = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.mkldnn.enabled,
        torch.get_num_threads(),
    )
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.mkldnn.enabled = True
        torch.set_num_threads(threads)
        yield
    finally:
        torch.use_deterministic_algorithms(prev[0], warn_only=prev[1])
        torch.backends.mkldnn.enabled = prev[2]
        torch.set_num_threads(prev[3])


# ---------------------------------------------------------------------------------------------- predict


def predict_bundle(
    bundle: dict, cands: dict, chunk_groups: int = 256, threads: int | None = None
) -> dict:
    """Ensemble logits of a P5 bundle on one candidate set (port of `predict_p4_bundle_cpu`).

    `threads`: torch CPU threads; None = env `P4_BUNDLE_THREADS` (default 1, as the reference;
    the reference's bit-exactness across CPUs assumes 1 thread and `DNNL_MAX_CPU_ISA=AVX2`,
    `MKL_CBWR=AVX2,STRICT` set before torch loads). Returns float32 arrays `null_logit (G,)`,
    `pair_logit (P,)`, `clump_logit (C,)`, `merge_logit (M, 3)`."""
    if threads is None:
        threads = int(os.environ.get("P4_BUNDLE_THREADS", "1"))
    c = dict(cands)
    c["meta"] = _meta(cands)
    with _torch_settings(int(threads)), torch.no_grad(), torch.amp.autocast("cpu", enabled=False):
        dev = torch.device("cpu")
        u = prepare_cands(c)
        G = len(u["group_meta"])
        M = len(u["merge_x"])
        if G == 0 and M == 0:
            return {
                "null_logit": np.zeros(0, np.float32),
                "pair_logit": np.zeros(0, np.float32),
                "clump_logit": np.zeros(0, np.float32),
                "merge_logit": np.zeros((0, 3), np.float32),
            }

        m_dim = u["mother_x"].shape[1] if u["mother_x"].ndim == 2 else 14
        o_dim = u["opt_x"].shape[1] if u["opt_x"].ndim == 2 else 20
        p_dim = u["pair_x"].shape[1] if u["pair_x"].ndim == 2 else 5

        per_ks: dict = {}
        for mem in bundle["members"]:
            k = int(mem["fold"])
            s = int(mem["seed"])
            loaded_b = build_base_scorer(
                mem["base"], m_dim=m_dim, o_dim=o_dim, p_dim=p_dim
            )
            bnl, bpl = predict_base_member(loaded_b, u)
            u_mem = {**u, "base_null_logit": bnl, "base_pair_logit": bpl}

            d_spec = mem["dag"]
            d_sources = list(d_spec["sources"])
            dag_model = build_vis_dag_model_v4(
                n_sources=len(d_sources), source_dropout=0.0, use_d4_aug=False
            ).to(dev)
            load_dag_state(dag_model, d_spec["state_dict"])
            dag_model.eval()
            loaded_dag = {
                "model": dag_model,
                "norm": d_spec["norm"],
                "sources": d_sources,
                "device": dev,
            }
            per_ks[(k, s)] = predict_member_dag(
                loaded_dag, u_mem, chunk_groups=chunk_groups
            )

        return average_fold_seed_logits(per_ks)["ens"]
