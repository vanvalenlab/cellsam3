#!/usr/bin/env python
"""Real-model verification of the easy-use tracker (plan Task 6, Step 3 (a) and (b)).

    # (a) inside the container, on a GPU: estimate_diameter on the seven MSK macrophage movies
    python scripts/verify_real_model.py diameters --out DIR/diameters.json \
        --weights W --backbone-ckpt B --tracker-ckpt T [--commit SHA]
    # (b) anywhere with numpy + tifffile (scipy optional): RES vs the production RES
    python scripts/verify_real_model.py parity --new NEW_RES --prod PROD_RES --out DIR/parity.json
    # (a') anywhere: re-score a diameters.json against REFERENCE (no model, no GPU)
    python scripts/verify_real_model.py rescore --in DIR/diameters.json --out NEW.json \
        [--logs PRODUCTION_LOG_DIR]

(a) For each movie, `cellsam3.read_movie(path, channel=0)` (one movie in memory at a time),
then the cell diameter is estimated in the two ways a user gets one:
  * `api`:   `estimate_diameter(demo, frames, "wholecell")`, the documented direct call (raw
             frames; normalised over the probed frames only);
  * `track`: what `track_video` / `cellsam3 track-movie` do before they track:
             `preprocess_grays([to_gray01(f) for f in frames])` over the whole movie, then
             `estimate_diameter(..., prepared=True)` (api.py `_fill_diameter`).
Gate: every |estimated / reference - 1| <= 0.10, in both modes. The reference (`REFERENCE`) is
the training repo's pre-polish fixed point of 2026-10-06, the estimator that this package
ports (the spec removed the density polish). The polished value that run tracked at
(`RECORDED_POLISHED`) is reported as `recorded_polished` / `rel_err_polished`, for
information only. The top-level fields of a movie are the `api` mode; `via_track` holds the
`track` mode. `_gate` and `_meta` hold the verdict and the provenance. Exit 0 = gate passed,
1 = gate failed, 2 = error.

(a') `rescore` recomputes the fields and the gate of a `diameters.json` from its stored
estimates against `REFERENCE` (job 5324408 compared against the polished values). With
`--logs`, it first checks `REFERENCE` against the production logs: the last `refine` line
before the first `polish` line of each `msk0911_*.out`.

(b) Per-frame matching of the instance masks of two CTC RES folders on IoU (Hungarian with
scipy, else greedy), and the track counts of their `res_track.txt`. Gate: mean matched IoU
>= 0.95 and track counts within 5%. Exit 0 = passed, 1 = failed, 3 = `--new` is not a usable
RES for this comparison (missing, other frame count or frame size), 4 = `--prod` is not.
`parity` imports neither cellsam3 nor torch.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import resource
import socket
import sys
import time
from pathlib import Path

import numpy as np

RAW = Path(
    "/resnick/groups/vanvalenlab/eemerson/macrophages/MSK/20260911-AN_fibroblast-death"
)
#: The gate reference: the 2026-10-06 run's refine fixed point BEFORE its density polish (the
#: last `refine side=... d_native=...` line before the first `polish` line of
#: `$MYOUT/_adhoc/msk_20260911/logs/msk0911_4042994_<0-6>.out`, training repo bb776e4). The
#: approved spec ports the estimator without the polish (training log 40 adopted no-polish
#: later that day, commit 0b17a31: the polish mis-scales sparse fields).
REFERENCE = {
    "3t3_death_1/fov1": 117.8,
    "3t3_death_1/fov2": 125.4,
    "3t3_death_2/fov1": 105.8,
    "3t3_death_2/fov2": 106.1,
    "3t3_death_2/fov3": 119.6,
    "no_death/fov1": 103.7,
    "no_death/fov2": 117.2,
}
#: The diameters that 2026-10-06 run tracked at, after the polish (`_adhoc/msk_20260911/
#: REPORT.md` section 4). Informational only: the package has no polish.
RECORDED_POLISHED = {
    "3t3_death_1/fov1": 99.2,
    "3t3_death_1/fov2": 108.9,
    "3t3_death_2/fov1": 93.0,
    "3t3_death_2/fov2": 98.7,
    "3t3_death_2/fov3": 98.3,
    "no_death/fov1": 97.2,
    "no_death/fov2": 117.2,
}
PROD_LOGS = Path(
    "/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill/_adhoc/msk_20260911/logs"
)
DIAM_TOL = 0.10
IOU_GATE = 0.95
TRACK_TOL = 0.05


def movie_path(movie: str) -> Path:
    cond, fov = movie.split("/")
    return RAW / cond / "fovs" / "full_scale" / "registered" / f"{fov}.tiff"


def peak_rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # KiB on Linux


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------
# (a) diameters
# --------------------------------------------------------------------------------------
def _score(d: float | None, ok: bool, movie: str) -> dict:
    """The fields that compare one estimate with `REFERENCE` (gate) and the polished value."""
    ref, pol = REFERENCE[movie], RECORDED_POLISHED[movie]
    have = ok and d is not None
    rel = (d / ref - 1.0) if have else None
    return {
        "reference": ref,
        "recorded_polished": pol,
        "ratio": None if rel is None else round(d / ref, 4),
        "rel_err": None if rel is None else round(rel, 4),
        "rel_err_polished": round(d / pol - 1.0, 4) if have else None,
        "within_tol": bool(rel is not None and abs(rel) <= DIAM_TOL),
    }


def _est_fields(est, movie: str, wall: float, gpu_peak: float) -> dict:
    d = est.d_native
    return {
        "estimated": None if d is None else round(float(d), 2),
        **_score(None if d is None else float(d), bool(est.ok), movie),
        "ok": bool(est.ok),
        "n_instances": int(est.n_instances),
        "probe_calls": int(est.probe_calls),
        "converged": bool(est.converged),
        "n_frames_probed": int(est.n_frames),
        "reason": est.reason,
        "wall_s": round(wall, 1),
        "gpu_peak_gib": round(gpu_peak, 2),
        "trail": est.trail,
    }


def _gate(results: dict, key: str | None, expected: int) -> dict:
    """The gate over the movies done so far; it passes only once all `expected` are in."""
    rows = []
    for m, r in results.items():
        rr = r if key is None else r.get(key)
        if rr is None:
            continue
        rows.append((m, rr))
    bad = [m for m, r in rows if not r["within_tol"]]
    errs = [(m, abs(r["rel_err"])) for m, r in rows if r["rel_err"] is not None]
    worst = max(errs, key=lambda t: t[1]) if errs else (None, None)
    by_movie = dict(rows)
    return {
        "n": len(rows),
        "expected": expected,
        "reference": "pre-polish fixed point of 2026-10-06 (REFERENCE)",
        "pass": bool(rows) and not bad and len(rows) == expected,
        "failed": bad,
        "worst_movie": worst[0],
        "worst_abs_rel_err": worst[1],
        "worst_ratio": by_movie[worst[0]]["ratio"] if worst[0] else None,
    }


def _gate_all(results: dict, modes: list[str], expected: int) -> dict:
    """`_gate` of each mode run, and the overall verdict (every mode passes)."""
    gate = {"api": _gate(results, None, expected) if "api" in modes else None}
    gate["track"] = _gate(results, "via_track", expected) if "track" in modes else None
    gate["all_seven"] = sorted(results) == sorted(REFERENCE)
    gate["pass"] = all(gate[k]["pass"] for k in ("api", "track") if gate[k] is not None)
    return gate


def _print_gate(gate: dict, out: Path) -> None:
    for k in ("api", "track"):
        if gate.get(k):
            g = gate[k]
            print(
                f"gate {k}: {'PASS' if g['pass'] else 'FAIL'} (|estimate / pre-polish "
                f"reference - 1| <= {DIAM_TOL}; worst {g['worst_movie']} ratio "
                f"{g['worst_ratio']}; failed {g['failed']})"
            )
    print(f"gate: {'PASS' if gate['pass'] else 'FAIL'}  -> {out}")


def print_table(results: dict) -> None:
    hdr = (
        f"{'movie':18s} {'ref':>6s} {'polish':>6s} | {'api d':>6s} {'rel':>7s} {'n':>5s} "
        f"{'calls':>5s} {'s':>5s} | {'track d':>7s} {'rel':>7s} {'n':>5s} {'calls':>5s} "
        f"{'s':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))

    def cells(r):
        if r is None:
            return f"{'-':>6s} {'-':>7s} {'-':>5s} {'-':>5s} {'-':>5s}"
        d = "FAIL" if r["estimated"] is None else f"{r['estimated']:.1f}"
        rel = "-" if r["rel_err"] is None else f"{100 * r['rel_err']:+.1f}%"
        return f"{d:>6s} {rel:>7s} {r['n_instances']:5d} {r['probe_calls']:5d} {r['wall_s']:5.0f}"

    for m, r in results.items():
        print(
            f"{m:18s} {r['reference']:6.1f} {r['recorded_polished']:6.1f} | {cells(r)} | "
            f"{cells(r.get('via_track'))}"
        )


def cmd_diameters(a) -> int:
    import torch

    import cellsam3
    from cellsam3.io import read_movie  # cellsam3/io.py:27
    from cellsam3.video.api import load_video_model  # cellsam3/video/api.py:72
    from cellsam3.video.frames import preprocess_grays, to_gray01  # frames.py:76, :17
    from cellsam3.video.scale import estimate_diameter  # cellsam3/video/scale.py:405

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    movies = a.movies or list(REFERENCE)
    missing = [m for m in movies if not movie_path(m).is_file()]
    if missing:
        print(f"missing movie files: {missing}", file=sys.stderr)
        return 2
    modes = a.modes.split(",")
    meta = {
        "cellsam3_file": cellsam3.__file__,
        "commit": a.commit,
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "prompt": a.prompt,
        "modes": modes,
        "tolerance": DIAM_TOL,
        "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "weights": {
            "detector": a.weights,
            "backbone": a.backbone_ckpt,
            "tracker": a.tracker_ckpt,
        },
    }
    print(f"cellsam3 from {cellsam3.__file__} (commit {a.commit})", flush=True)
    t0 = time.time()
    demo = load_video_model(
        detector=a.weights, backbone=a.backbone_ckpt, tracker=a.tracker_ckpt
    )
    meta["model_build_s"] = round(time.time() - t0, 1)

    def run_est(frames, prepared: bool):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t = time.time()
        est = estimate_diameter(demo, frames, a.prompt, verbose=True, prepared=prepared)
        wall = time.time() - t
        peak = (
            torch.cuda.max_memory_allocated() / 2**30
            if torch.cuda.is_available()
            else 0.0
        )
        return est, wall, peak

    results: dict = {}
    for m in movies:
        print(
            f"\n=== {m}  (pre-polish reference d = {REFERENCE[m]}, polished "
            f"{RECORDED_POLISHED[m]})",
            flush=True,
        )
        t = time.time()
        frames = read_movie(movie_path(m), channel=0)
        read_s = time.time() - t
        r: dict = {}
        if "api" in modes:
            est, wall, gpk = run_est(frames, prepared=False)
            r.update(_est_fields(est, m, wall, gpk))
            print(
                f"  api:   d={r['estimated']}  rel_err={r['rel_err']}  ({wall:.0f} s)",
                flush=True,
            )
        else:
            r.update({"estimated": None, **_score(None, False, m)})
        if "track" in modes:
            t = time.time()
            prepared = preprocess_grays([to_gray01(f) for f in frames])  # as api.py:164
            prep_s = time.time() - t
            est, wall, gpk = run_est(prepared, prepared=True)  # as api.py:184
            r["via_track"] = _est_fields(est, m, wall, gpk)
            r["via_track"]["preprocess_s"] = round(prep_s, 1)
            print(
                f"  track: d={r['via_track']['estimated']}  rel_err={r['via_track']['rel_err']}"
                f"  ({wall:.0f} s + {prep_s:.0f} s preprocess)",
                flush=True,
            )
            del prepared
        r.update(
            path=str(movie_path(m)),
            shape=list(frames.shape),
            dtype=str(frames.dtype),
            read_s=round(read_s, 1),
            peak_rss_gib_so_far=round(peak_rss_gib(), 2),
        )
        del frames
        gc.collect()
        results[m] = r
        gate = _gate_all(results, modes, len(movies))
        meta["peak_rss_gib"] = round(peak_rss_gib(), 2)
        meta["elapsed_s"] = round(time.time() - t0, 1)
        write_json(out, {**results, "_gate": gate, "_meta": meta})  # after every movie

    print()
    print_table(results)
    _print_gate(gate, out)
    print(f"peak host RSS {meta['peak_rss_gib']} GiB")
    return 0 if gate["pass"] else 1


def prepolish_from_logs(log_dir: Path) -> dict:
    """`{movie: d}` from the production logs: the last `refine` d before the first `polish`."""
    head = re.compile(r"^=== MSK-(\S+/fov\d+) \|")
    refine = re.compile(r"^\s+refine side=\s*\d+\s+n=\s*\d+\s+d_native=\s*([\d.]+)")
    found = {}
    for log in sorted(log_dir.glob("msk0911_*.out")):
        movie, last = None, None
        for line in log.read_text(errors="replace").splitlines():
            if movie is None and (h := head.match(line)):
                movie = h.group(1)
            elif m := refine.match(line):
                last = float(m.group(1))
            elif line.lstrip().startswith("polish side=") and last is not None:
                break
        if movie and last is not None:
            found[movie] = last
    return found


def cmd_rescore(a) -> int:
    """Re-score a `diameters.json` against `REFERENCE` from its stored estimates."""
    src = Path(a.inp)
    data = json.loads(src.read_text())
    if a.logs:
        logs = prepolish_from_logs(Path(a.logs))
        diff = {
            m: (logs.get(m), ref)
            for m, ref in REFERENCE.items()
            if logs.get(m) is None or abs(logs[m] - ref) > 0.05
        }
        print(f"pre-polish fixed points in {a.logs}: {logs}")
        if diff:
            print(f"REFERENCE disagrees with the logs: {diff}", file=sys.stderr)
            return 2
        print("REFERENCE matches the production logs")
    results = {k: v for k, v in data.items() if not k.startswith("_")}
    for m, r in results.items():
        for rr in (r, r.get("via_track")):
            if rr is None:
                continue
            rr.pop("recorded", None)  # the polished value, under its old name
            rr.update(_score(rr.get("estimated"), bool(rr.get("ok")), m))
    modes = data.get("_meta", {}).get("modes", ["api", "track"])
    gate = _gate_all(results, modes, len(REFERENCE))
    meta = dict(data.get("_meta", {}))
    meta["rescore"] = {
        "source": str(src),
        "source_gate_pass": data.get("_gate", {}).get("pass"),
        "note": "estimates unchanged; fields and gate recomputed against REFERENCE "
        "(pre-polish); recorded_polished is informational",
        "when": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, {**results, "_gate": gate, "_meta": meta})
    print_table(results)
    _print_gate(gate, out)
    return 0 if gate["pass"] else 1


# --------------------------------------------------------------------------------------
# (b) parity
# --------------------------------------------------------------------------------------
def frame_no(p: Path) -> int:
    return int(re.findall(r"\d+", p.stem)[-1])


def res_index(d: Path) -> tuple[dict | None, str | None]:
    """`{frame: path}` of a RES folder's masks and the track count, or (None, reason)."""
    if not d.is_dir():
        return None, f"{d} does not exist"
    masks = sorted(d.glob("mask*.tif"), key=frame_no)
    if not masks:
        return None, f"{d} has no mask*.tif"
    trk = d / "res_track.txt"
    if not trk.is_file():
        return None, f"{d} has no res_track.txt"
    rows = [ln.split() for ln in trk.read_text().splitlines() if ln.strip()]
    return {
        "masks": {frame_no(p): p for p in masks},
        "tracks": rows,
        "track_text": trk.read_text(),
    }, None


def match_frame(a: np.ndarray, b: np.ndarray, use_scipy: bool) -> dict:
    """Instance matching of two label images on IoU."""
    a = a.astype(np.int64, copy=False).ravel()
    b = b.astype(np.int64, copy=False).ravel()
    area_a = np.bincount(a)
    area_b = np.bincount(b)
    ids_a = np.flatnonzero(area_a)
    ids_a = ids_a[ids_a > 0]
    ids_b = np.flatnonzero(area_b)
    ids_b = ids_b[ids_b > 0]
    both = (a > 0) & (b > 0)
    nb = int(b.max()) + 1 if b.size else 1
    pair, cnt = np.unique(a[both] * nb + b[both], return_counts=True)
    pa, pb = pair // nb, pair % nb
    ia = {int(v): i for i, v in enumerate(ids_a)}
    ib = {int(v): i for i, v in enumerate(ids_b)}
    iou = np.zeros((len(ids_a), len(ids_b)))
    for x, y, c in zip(pa.tolist(), pb.tolist(), cnt.tolist()):
        iou[ia[x], ib[y]] = c / (area_a[x] + area_b[y] - c)
    pairs = []
    if iou.size:
        if use_scipy:
            from scipy.optimize import linear_sum_assignment

            r, c = linear_sum_assignment(-iou)
            pairs = [(int(i), int(j)) for i, j in zip(r, c) if iou[i, j] > 0]
        else:  # greedy: highest IoU first
            order = np.dstack(np.unravel_index(np.argsort(-iou, axis=None), iou.shape))[
                0
            ]
            used_a, used_b = set(), set()
            for i, j in order:
                if iou[i, j] <= 0:
                    break
                if i in used_a or j in used_b:
                    continue
                used_a.add(i)
                used_b.add(j)
                pairs.append((int(i), int(j)))
    ious = [float(iou[i, j]) for i, j in pairs]
    return {
        "n_new": len(ids_a),
        "n_prod": len(ids_b),
        "ious": ious,
        "pairs": [(int(ids_a[i]), int(ids_b[j])) for i, j in pairs],
        "identical": bool(np.array_equal(a, b)),
    }


def cmd_parity(a) -> int:
    import tifffile

    try:
        import scipy.optimize  # noqa: F401

        use_scipy = not a.greedy
    except ImportError:
        use_scipy = False
    matcher = (
        "hungarian (scipy.optimize.linear_sum_assignment)"
        if use_scipy
        else "greedy IoU"
    )
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_d, prod_d = Path(a.new), Path(a.prod)
    rep: dict = {"new": str(new_d), "prod": str(prod_d), "matcher": matcher}
    prod, why = res_index(prod_d)
    if prod is None:
        rep.update(usable=False, reason=f"prod: {why}")
        write_json(out, rep)
        print(rep["reason"], file=sys.stderr)
        return 4
    new, why = res_index(new_d)
    if new is None or set(new["masks"]) != set(prod["masks"]):
        why = why or (
            f"frames differ: new has {len(new['masks'])} masks "
            f"({min(new['masks'])}-{max(new['masks'])}), prod {len(prod['masks'])} "
            f"({min(prod['masks'])}-{max(prod['masks'])})"
        )
        rep.update(usable=False, reason=f"new: {why}")
        write_json(out, rep)
        print(rep["reason"], file=sys.stderr)
        return 3
    print(f"parity: {len(prod['masks'])} frames, matcher {matcher}", flush=True)
    per_frame, all_ious, pair_count = [], [], {}
    un_new = un_prod = n_ident = 0
    labels_new, labels_prod = set(), set()
    for t in sorted(prod["masks"]):
        A = tifffile.imread(new["masks"][t])
        B = tifffile.imread(prod["masks"][t])
        if A.shape != B.shape:
            rep.update(
                usable=False, reason=f"new: frame {t} is {A.shape}, prod {B.shape}"
            )
            write_json(out, rep)
            print(rep["reason"], file=sys.stderr)
            return 3
        r = match_frame(A, B, use_scipy)
        labels_new.update(np.unique(A[A > 0]).tolist())
        labels_prod.update(np.unique(B[B > 0]).tolist())
        m = len(r["ious"])
        un_new += r["n_new"] - m
        un_prod += r["n_prod"] - m
        n_ident += int(r["identical"])
        all_ious += r["ious"]
        for p in r["pairs"]:
            pair_count[p] = pair_count.get(p, 0) + 1
        per_frame.append(
            {
                "frame": t,
                "n_new": r["n_new"],
                "n_prod": r["n_prod"],
                "matched": m,
                "mean_iou": round(float(np.mean(r["ious"])), 4) if m else None,
                "min_iou": round(float(np.min(r["ious"])), 4) if m else None,
                "pixel_identical": r["identical"],
            }
        )
    # identity: for each new label, the share of its matched frames spent on its main prod label
    dom: dict = {}
    for (ln, lp), c in pair_count.items():
        dom.setdefault(ln, []).append(c)
    n_pairs = sum(pair_count.values())
    identity = sum(max(v) for v in dom.values()) / n_pairs if n_pairs else None
    n_tn, n_tp = len(new["tracks"]), len(prod["tracks"])
    new_parents = {(int(c), int(p)) for c, _, _, p in new["tracks"] if p != "0"}
    prod_parents = {(int(c), int(p)) for c, _, _, p in prod["tracks"] if p != "0"}
    # Pair each track to at most one reference ID using matched-frame support.
    # Keep unmapped parent links in the precision/recall denominators.
    id_map, used_ref = {}, set()
    for (c, r), _ in sorted(pair_count.items(), key=lambda item: (-item[1], item[0])):
        if c not in id_map and r not in used_ref:
            id_map[c] = r
            used_ref.add(r)
    matched_parents = sum(
        (id_map.get(c), id_map.get(p)) in prod_parents for c, p in new_parents
    )
    mean_matched = float(np.mean(all_ious)) if all_ious else 0.0
    denom = len(all_ious) + un_new + un_prod
    track_rel = (n_tn - n_tp) / n_tp if n_tp else None
    gate_iou = mean_matched >= IOU_GATE
    gate_tracks = track_rel is not None and abs(track_rel) <= TRACK_TOL
    rep.update(
        usable=True,
        n_frames=len(per_frame),
        per_frame_mean_iou=[f["mean_iou"] for f in per_frame],
        mean_matched_iou=round(mean_matched, 5),
        min_matched_iou=round(float(np.min(all_ious)), 5) if all_ious else None,
        n_matched=len(all_ious),
        n_matched_iou_ge_0_5=int(sum(i >= 0.5 for i in all_ious)),
        mean_iou_unmatched_as_zero=round(float(np.sum(all_ious)) / denom, 5)
        if denom
        else None,
        unmatched_new=int(un_new),
        unmatched_prod=int(un_prod),
        n_tracks_new=n_tn,
        n_tracks_prod=n_tp,
        n_parent_links_new=len(new_parents),
        n_parent_links_prod=len(prod_parents),
        parent_links_identical_by_id=new_parents == prod_parents,
        matched_parent_links=matched_parents,
        parent_link_precision=matched_parents / len(new_parents)
        if new_parents
        else None,
        parent_link_recall=matched_parents / len(prod_parents)
        if prod_parents
        else None,
        track_count_rel_diff=None if track_rel is None else round(track_rel, 4),
        n_labels_new=len(labels_new),
        n_labels_prod=len(labels_prod),
        identity_consistency=None if identity is None else round(identity, 5),
        frames_pixel_identical=n_ident,
        res_track_identical=new["track_text"] == prod["track_text"],
        gate={
            "mean_matched_iou_ge": IOU_GATE,
            "track_count_within": TRACK_TOL,
            "iou_pass": bool(gate_iou),
            "tracks_pass": bool(gate_tracks),
            "pass": bool(gate_iou and gate_tracks),
        },
        per_frame=per_frame,
    )
    write_json(out, rep)
    print(
        f"parity: mean matched IoU {mean_matched:.4f} over {len(all_ious)} pairs "
        f"(unmatched new {un_new}, prod {un_prod}); tracks {n_tn} vs {n_tp}; "
        f"{n_ident}/{len(per_frame)} frames pixel-identical; res_track identical "
        f"{rep['res_track_identical']} -> gate {'PASS' if rep['gate']['pass'] else 'FAIL'} "
        f"-> {out}",
        flush=True,
    )
    return 0 if rep["gate"]["pass"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("diameters", help="(a) estimate_diameter on the seven MSK movies")
    d.add_argument("--out", required=True, help="diameters.json to write")
    d.add_argument("--weights", required=True)
    d.add_argument("--backbone-ckpt", required=True)
    d.add_argument("--tracker-ckpt", required=True)
    d.add_argument("--prompt", default="wholecell")
    d.add_argument(
        "--movies", nargs="*", default=None, help=f"default: {' '.join(REFERENCE)}"
    )
    d.add_argument("--modes", default="api,track", help="api, track or both (default)")
    d.add_argument(
        "--commit", default=None, help="commit of the code under test (provenance)"
    )
    p = sp.add_parser(
        "parity", help="(b) per-frame IoU matching of two CTC RES folders"
    )
    p.add_argument("--new", required=True)
    p.add_argument("--prod", required=True)
    p.add_argument("--out", required=True, help="parity.json to write")
    p.add_argument(
        "--greedy", action="store_true", help="greedy matching even with scipy"
    )
    r = sp.add_parser(
        "rescore",
        help="(a') re-score a diameters.json against the pre-polish reference",
    )
    r.add_argument("--in", dest="inp", required=True, help="diameters.json to read")
    r.add_argument("--out", required=True, help="re-scored diameters.json to write")
    r.add_argument(
        "--logs",
        nargs="?",
        const=str(PROD_LOGS),
        default=None,
        help=f"check REFERENCE against the production logs (default dir {PROD_LOGS})",
    )
    a = ap.parse_args(argv)
    cmds = {"diameters": cmd_diameters, "parity": cmd_parity, "rescore": cmd_rescore}
    return cmds[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
