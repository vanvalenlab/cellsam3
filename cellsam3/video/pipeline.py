"""The object and lineage steps after tracking (steps 2-5 of the v6 GT-free path), in memory.

    labels, rows, info = objects_and_lineage(trk, trk_rows, det, raw, bundle="lineage.pt")

Port of `l141_challenge.run_sequence` (training repo `cellsam3-training` at `4b413174`) after
its step 1 (the detection maps, `detections.detection_maps`), with arrays in place of folders:

1. admission    `objects.admit_terminal(TRK, DET, raw)` -> the term stack and its family
                (`trk_term` when the admission changed a frame, else `trk`).
2. plain DF     `objects.plain_df(TRK, DET)`; with `df_no_det`, on all-zero DET maps.
3. lineage      on the term stack: `p5_cands.build_cands` (family from step 1, source
                `default_source` of the config, default "CTC") -> `p5_predict.load_bundle`
                (kind and `params_key` checks) -> `p5_predict.predict_bundle` -> `p5_decode.decode`
                at the config's `decode.event_bias` (the reference does not read the bundle's
                `bias_split`) with `check_dag` and `check_lineage`.
4. output       `objects.build_hybrid(TRK, DET, DF, term, lineage)`; with `df_no_det` the hybrid
                also sees all-zero DET maps, as the plain DF. Then `objects.validate_ctc`: a FATAL
                class, a lineage violation or a frame count that is not T raises RuntimeError.

`df_no_det` is the reference's `--df-no-det` (used for BF-C2DL-HSC and BF-C2DL-MuSC): plain DF
and the hybrid see all-zero DET maps; the admission and the lineage read the real DET maps.

Without a bundle (`bundle=None`) there is no lineage, and the output is the plain DF objects
(step 2) with every parent 0; steps 1, 3 and 4 do not run. On the synthetic test sequences the
hybrid with an event-free lineage (`p5_stats.Lineage(stats)` of the term stack) gives the same
objects and the same tracks (equal space-time partition) as the plain DF, with other label
numbers: with no division there is no protected site, so the hybrid takes the DF objects
everywhere. The plain DF is that result without the admission and the hybrid's second DF pass.
A term stack with no object (nothing to divide) also gives the plain DF.

The decode is greedy: the v6 config has `"solver": "highs"`, and only `"milp"` selects the MILP
(see `p5_decode`). This is kept as is: it is the behaviour of the v6 system.
"""

from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np

from cellsam3.video import objects as ob

#: CTC masks are uint16: the reference reads the tracker RES as uint16 TIFF files
_MAX_U16 = int(np.iinfo(np.uint16).max)


@contextmanager
def _one_blas_thread():
    """One BLAS / OpenMP thread for the CPU lineage step when `threadpoolctl` is installed (the
    reference runs it with `OMP/MKL/OPENBLAS_NUM_THREADS=1`); otherwise the settings stay."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        yield
        return
    with threadpool_limits(limits=1):
        yield


def _as_u16(name: str, v) -> np.ndarray:
    """A label volume as the uint16 values the reference reads from `mask*.tif`."""
    v = np.asarray(v)
    if v.ndim != 3:
        raise ValueError(
            f"{name}: expected a (T, H, W) label volume, got shape {v.shape}"
        )
    if v.dtype.kind not in "ui":
        raise ValueError(f"{name}: expected integer labels, got {v.dtype}")
    if v.size and (int(v.min()) < 0 or int(v.max()) > _MAX_U16):
        raise ValueError(
            f"{name}: labels must be in 0..{_MAX_U16} (a uint16 CTC mask), "
            f"got {int(v.min())}..{int(v.max())}"
        )
    return v.astype(np.uint16, copy=False)


def _lineage_config(lineage_cfg):
    from cellsam3.video.lineage.p5_cands import P4_KIND, load_config

    cfg = load_config() if lineage_cfg is None else lineage_cfg
    if not isinstance(cfg, dict):
        cfg = load_config(cfg)  # a path
    if cfg.get("kind") != P4_KIND:
        raise ValueError(f"lineage config kind {cfg.get('kind')!r} is not {P4_KIND!r}")
    return cfg


def _rows_summary(rows) -> dict:
    rows = np.asarray(rows).reshape(-1, 4)
    par = rows[rows[:, 3] != 0, 3]
    n_div = int((np.unique(par, return_counts=True)[1] >= 2).sum()) if len(par) else 0
    return {
        "n_tracks": int(len(rows)),
        "n_parent_links": int(len(par)),
        "n_dividing_parents": n_div,
    }


def objects_and_lineage(
    trk,
    trk_rows,
    det,
    raw,
    bundle=None,
    lineage_cfg=None,
    *,
    df_no_det: bool = False,
    threads: int | None = None,
    verbose: bool = True,
    stage: list | None = None,
):
    """Tracker labels + DET maps + raw frames -> the v6 output `(labels, rows, info)`.

    Args:
        trk: `(T, H, W)` tracker labels (TRK), 0 = background, at most 65535.
        trk_rows: the TRK track table `(N, 4)` `(label, first, last, parent)`.
        det: `(T, H, W)` detection maps (`detections.detection_maps`).
        raw: `(T, H, W)` raw frames as float32 (`frames.read_gray_raw` of the `t*.tif` files);
            the admission reads frames T-2 and T-1, the lineage every frame.
        bundle: the P5 lineage bundle (a path or the loaded dict); None = no lineage (plain DF
            objects, every parent 0; see the module docstring).
        lineage_cfg: the lineage config (`lineage_p5.json` content as a dict, or a path);
            None = the packaged `lineage_p5.json`. Its `cand` block must give the bundle's
            `params_key`.
        df_no_det: plain DF and the hybrid on all-zero DET maps (`--df-no-det`).
        threads: torch CPU threads for the bundle (None = env `P4_BUNDLE_THREADS`, default 1).
        stage: optional one-item list that receives the name of the step that runs
            ("inputs", "admission", "plain_df", "lineage", "hybrid", "validate"), so that a
            caller can name the step of an error.

    Returns:
        `(labels, rows)`: `(T, H, W)` uint16 labels and the `(N, 4)` int64 CTC track table; `info`:
        a JSON-ready dict (no arrays) with `mode` ("hybrid" or "plain_df"), `df_no_det`, the
        step records (`admission`, `df`, `lineage`, `hybrid`), `validate` (the
        `validate_ctc` lines), `output` and `seconds`.
    """
    if stage is None:
        stage = [""]
    stage[0] = "inputs"
    trk = _as_u16("trk", trk)
    T = trk.shape[0]
    det = np.asarray(det)
    if det.shape != trk.shape:
        raise ValueError(f"det {det.shape} vs trk {trk.shape}")
    if raw is not None or bundle is not None:
        if raw is None:
            raise ValueError("raw frames are required when bundle is provided")
        raw = np.asarray(raw)
        if raw.shape != trk.shape:
            raise ValueError(f"raw {raw.shape} vs trk {trk.shape}")
        raw = raw.astype(np.float32, copy=False)
    resolved_cfg = None
    resolved_bundle = None
    if lineage_cfg is not None or bundle is not None:
        resolved_cfg = _lineage_config(lineage_cfg)
    if bundle is not None:
        from cellsam3.video.lineage.p5_cands import params_key
        from cellsam3.video.lineage.p5_predict import load_bundle

        resolved_bundle = load_bundle(
            bundle, params_key=params_key(dict(resolved_cfg["cand"]))
        )
    info: dict = {"df_no_det": bool(df_no_det), "seconds": {}}

    def log(msg):
        if verbose:
            print(f"  objects: {msg}", flush=True)

    term = term_rows = None
    if bundle is not None:
        t0 = time.time()
        stage[0] = "admission"
        adm: dict = {}
        term, term_rows, _changed = ob.admit_terminal(trk, trk_rows, det, raw, info=adm)
        info["admission"] = {
            k: adm.get(k)
            for k in (
                "family",
                "modified",
                "frames_modified",
                "n_new_tracks",
                "t_minus_2",
                "t_minus_1",
            )
        }
        info["seconds"]["admission"] = round(time.time() - t0, 2)
        log(
            f"admission family={adm['family']} frames changed={adm.get('frames_modified')}"
        )

    t0 = time.time()
    stage[0] = "plain_df"
    df, df_rows = ob.plain_df(trk, det, df_no_det=df_no_det)
    info["df"] = {"n_tracks": int(len(df_rows))}
    info["seconds"]["df"] = round(time.time() - t0, 2)
    log(f"plain DF: {len(df_rows)} tracks")

    if bundle is None or not term.any():
        info["mode"] = "plain_df"
        info["why_plain_df"] = (
            "no lineage bundle" if bundle is None else "empty term stack"
        )
        labels, rows = df, df_rows
    else:
        stage[0] = "lineage"
        lin, info["lineage"] = _lineage(
            term,
            term_rows,
            raw,
            resolved_bundle,
            resolved_cfg,
            info["admission"]["family"],
            threads,
            info["seconds"],
        )
        del raw
        log(f"lineage: {info['lineage']['n_split_chosen']} divisions chosen")
        t0 = time.time()
        stage[0] = "hybrid"
        hinfo: dict = {}
        labels, rows = ob.build_hybrid(
            trk, det, df, term, lin, df_no_det=df_no_det, info=hinfo
        )
        info["hybrid"] = {
            k: hinfo.get(k) for k in ("protected", "frame_counts", "h_counts")
        }
        info["seconds"]["hybrid"] = round(time.time() - t0, 2)
        info["mode"] = "hybrid"

    stage[0] = "validate"
    problems = ob.validate_ctc(labels, rows)
    info["validate"] = problems
    fatal = [
        p
        for p in problems
        if p.startswith("FATAL") or p.startswith("OTHER fewer_masks_than_frames")
    ]
    viol = ob.lineage_violations([tuple(r) for r in rows.tolist()])
    if fatal or viol or len(labels) != T:
        raise RuntimeError(
            f"output check FAIL: FATAL {fatal[:3]}, lineage {viol[:3]}, "
            f"{len(labels)} masks vs {T} frames"
        )
    info["output"] = _rows_summary(rows)
    log(f"output: {info['output']}")
    return labels, rows, info


def _lineage(term, term_rows, raw, bundle, lineage_cfg, family, threads, seconds):
    """Step 4 of `l141_challenge.run_sequence` (`l141_challenge.lineage`) -> (Lineage, report)."""
    from cellsam3.video.lineage.p5_cands import build_cands, cands_view
    from cellsam3.video.lineage.p5_decode import decode
    from cellsam3.video.lineage.p5_predict import load_bundle, predict_bundle

    cfg = _lineage_config(lineage_cfg)
    t0 = time.time()
    with _one_blas_thread():
        cands = build_cands(
            term,
            term_rows,
            raw,
            dict(cfg["cand"]),
            family=family,
            source=str(cfg.get("default_source", "CTC")),
        )
    seconds["cands"] = round(time.time() - t0, 2)
    key = cands["meta"]["params_key"]
    b = load_bundle(bundle, params_key=key)
    t0 = time.time()
    with _one_blas_thread():
        logits = predict_bundle(b, cands_view(cands), threads=threads)
    seconds["predict"] = round(time.time() - t0, 2)
    dcfg = cfg["decode"]
    t0 = time.time()
    d = decode(cands, logits, cands["stats"], dcfg, float(dcfg.get("event_bias", 0.0)))
    seconds["decode"] = round(time.time() - t0, 2)
    rep = {
        "params_key": key,
        "bundle_params_key": b.get("params_key"),
        "n_members": len(b["members"]),
        "obj_family": family,
        "source": cands["meta"]["source"],
        "groups": int(len(cands["group_meta"])),
        "pairs": int(len(cands["pair_group"])),
        "clumps": int(len(cands["clump_meta"])),
        "merges": int(len(cands["merge_meta"])),
        "bias_split": d["bias"],
        "bias_clump": d["bias_clump"],
        "n_split_chosen": len(d["split_chosen"]),
        "n_clump_chosen": sum(1 for e in d["chosen"] if e["etype"] == "clump"),
        "solver": {k: v for k, v in d["milp_info"].items() if not isinstance(v, list)},
        "check_dag": d["check_dag"],
    }
    return d["lin"], rep


__all__ = ["objects_and_lineage"]
