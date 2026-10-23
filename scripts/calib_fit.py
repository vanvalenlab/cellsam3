#!/usr/bin/env python
"""Fit the per-window GPU peak model of `cellsam3/video/fit.py` to the calibration logs.

    .venv/bin/python scripts/calib_fit.py [--logs DIR] [--md OUT.md] [--json OUT.json]
                                          [--include-partial]

Pure numpy, no `cellsam3` import: it runs on the login node. It reads every `calib_*.out`
under `--logs` (the stdout of `scripts/calibrate_gpu.slurm`). Each line

    win N @(y,x) side=S objects=O per-frame med=M overlap_px=.. peak=P GiB

is one sample. The run's tag (`macro_p768_c32`, `hela_p384_offload`, ...) gives the object
pool, the chunk length and the offload flag; frames per pass = min(chunk, movie frames), the
movie frame count read from the log's `prompt=... HxW  T frames` line. An OOM retry line
(`win N: CUDA OOM at F frames/pass -> retry at G`) sets that window's frames per pass to G.

Model (task-6-brief Step 2, with the controller addendum's saturating pool term):

    peak = BASE + K * frames^a * n_eff^b * side^c,   n_eff = min(pool, objects in the window)

* free fit: a, b, c free; BASE profiled on a grid below the smallest peak, and for each BASE an
  ordinary least-squares fit of log(peak - BASE); the BASE with the smallest sum of squared
  relative residuals wins.
* constrained fit: a = b = 1; c profiled on a grid (fixed at 2 when every window has the same
  side); BASE and K by weighted linear least squares (relative residuals).
An exponent whose regressor does not vary in the data cannot be fitted: it is fixed at the
constrained value (a=1, b=1, c=2) and reported as fixed.

Only finished arms (a `DONE <tag>` line) enter the fit; offload arms enter only the offload
factor (the ratio of each offload window's peak to the same window of the non-offload twin).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

MYOUT = "/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill"
DEFAULT_LOGS = f"{MYOUT}/_deploy_calib/logs"

#: The arms of scripts/calibrate_gpu.slurm, in arm order.
EXPECTED_TAGS = [
    "macro_p768",
    "macro_p384",
    "macro_p768_c32",
    "hela_p768",
    "hela_p384",
    "hela_p768_c32",
    "macro_p384_offload",
    "hela_p384_offload",
]
#: Movie frame counts, used only when a log has no `prompt=... T frames` line.
MOVIE_FRAMES = {"macro": 64, "hela": 92}
#: Exponents the constrained fit uses, and the value an unfittable exponent is fixed at.
DEFAULT_EXP = {"a": 1.0, "b": 1.0, "c": 2.0}
#: Pick the constrained fit if its worst residual is at most this times the free fit's.
PICK_RATIO = 1.5

ARM_RE = re.compile(r"^arm\s+(?P<arm>\d+)\s+(?P<tag>\S+)\s+seq=(?P<seq>\S+)")
COMMIT_RE = re.compile(r"code=(?P<code>\S+)\s+\((?P<commit>[^)]*)\)")
MOVIE_RE = re.compile(r"prompt=\S+\s+(?P<h>\d+)x(?P<w>\d+)\s+(?P<t>\d+) frames")
PRED_RE = re.compile(r"predicted per-window GPU peak ~(?P<gib>[\d.]+) GiB")
WIN_RE = re.compile(
    r"win\s+(?P<win>\d+)\s+@\(\s*(?P<y>-?\d+),\s*(?P<x>-?\d+)\)\s+side=\s*(?P<side>\d+)\s+"
    r"objects=\s*(?P<objects>\d+)\s+per-frame med=\s*(?P<med>-?\d+)\s+"
    r"overlap_px=(?P<ov>\d+)\s+peak=(?P<peak>[\d.]+)GiB"
)
OOM_RE = re.compile(
    r"win\s+(?P<win>\d+): CUDA OOM at (?P<n>\d+) frames/pass -> retry at (?P<retry>\d+)"
)
DONE_RE = re.compile(r"^DONE\s+(?P<tag>\S+)\s+rc=(?P<rc>\d+)")
TAG_RE = re.compile(
    r"^(?P<seq>[a-z]+)_p(?P<pool>\d+)(?:_c(?P<chunk>\d+))?(?P<offload>_offload)?$"
)
FILE_RE = re.compile(r"calib_(?P<job>\d+)_(?P<task>\d+)\.out$")


# --------------------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------------------
def parse_tag(tag: str) -> dict:
    m = TAG_RE.match(tag)
    if not m:
        raise ValueError(
            f"tag {tag!r} does not look like <seq>_p<pool>[_c<chunk>][_offload]"
        )
    return {
        "seq": m["seq"],
        "pool": int(m["pool"]),
        "chunk": int(m["chunk"]) if m["chunk"] else 0,
        "offload": bool(m["offload"]),
    }


def parse_log(path: Path) -> dict | None:
    """One calibration log -> its arm record, or None when it has no `arm N <tag>` line."""
    text = path.read_text(errors="replace").splitlines()
    rec = {
        "path": str(path),
        "job": None,
        "task": None,
        "mtime": path.stat().st_mtime,
        "tag": None,
        "commit": None,
        "movie_frames": None,
        "movie_hw": None,
        "placeholder_pred_gib": None,
        "finished": False,
        "rc": None,
        "samples": [],
        "ooms": [],
        "notes": [],
    }
    fm = FILE_RE.search(path.name)
    if fm:
        rec["job"], rec["task"] = int(fm["job"]), int(fm["task"])
    pending_retry: dict[int, int] = {}
    seen_win: set[int] = set()
    for line in text:
        s = line.strip()
        if rec["tag"] is None and (m := ARM_RE.match(s)):
            rec["tag"] = m["tag"]
            rec["arm"] = int(m["arm"])
            if c := COMMIT_RE.search(s):
                rec["commit"] = c["commit"]
            continue
        if rec["movie_frames"] is None and (m := MOVIE_RE.search(s)):
            rec["movie_frames"] = int(m["t"])
            rec["movie_hw"] = (int(m["h"]), int(m["w"]))
            continue
        if rec["placeholder_pred_gib"] is None and (m := PRED_RE.search(s)):
            rec["placeholder_pred_gib"] = float(m["gib"])
            continue
        if m := OOM_RE.search(s):
            w = int(m["win"])
            pending_retry[w] = int(m["retry"])
            rec["ooms"].append(
                {"win": w, "frames_per_pass": int(m["n"]), "retry_at": int(m["retry"])}
            )
            continue
        if m := WIN_RE.search(s):
            w = int(m["win"])
            retry = pending_retry.pop(w, None)
            rec["samples"].append(
                {
                    "win": w,
                    "y": int(m["y"]),
                    "x": int(m["x"]),
                    "side": int(m["side"]),
                    "objects": int(m["objects"]),
                    "per_frame_med": int(m["med"]),
                    "peak": float(m["peak"]),
                    "retry_frames": retry,
                    # a second line for a window without an OOM retry before it is a re-track
                    # (e.g. the capped re-track) at other settings: kept, but not fitted
                    "repeat": w in seen_win and retry is None,
                }
            )
            seen_win.add(w)
            continue
        if m := DONE_RE.match(s):
            rec["finished"] = True
            rec["rc"] = int(m["rc"])
    if rec["tag"] is None:
        return None
    t = parse_tag(rec["tag"])
    rec.update(t)
    if rec["movie_frames"] is None:
        rec["movie_frames"] = MOVIE_FRAMES.get(t["seq"])
        rec["notes"].append(
            f"no 'prompt=... T frames' line; movie frames = {rec['movie_frames']} (default)"
        )
    elif t["seq"] in MOVIE_FRAMES and rec["movie_frames"] != MOVIE_FRAMES[t["seq"]]:
        rec["notes"].append(
            f"log says {rec['movie_frames']} movie frames, expected {MOVIE_FRAMES[t['seq']]}"
        )
    T = rec["movie_frames"]
    for smp in rec["samples"]:
        fpp = min(t["chunk"], T) if t["chunk"] else T
        if smp["retry_frames"] is not None:
            fpp = min(fpp, smp["retry_frames"])
        smp["frames_per_pass"] = int(fpp)
        smp["n_eff"] = int(max(1, min(t["pool"], smp["objects"])))
    return rec


def collect(logs_dir: Path, include_partial: bool) -> tuple[dict, list[str]]:
    """`{tag: arm record}` (the newest finished log per tag) and notes on what was skipped."""
    notes: list[str] = []
    by_tag: dict[str, list[dict]] = {}
    for p in sorted(logs_dir.glob("calib_*.out")):
        rec = parse_log(p)
        if rec is None:
            notes.append(f"{p.name}: no 'arm N <tag>' line, skipped")
            continue
        by_tag.setdefault(rec["tag"], []).append(rec)
    arms = {}
    for tag, recs in by_tag.items():
        done = [r for r in recs if r["finished"]]
        pool = done if done else (recs if include_partial else [])
        if not pool:
            r = max(recs, key=lambda r: r["mtime"])
            notes.append(
                f"{tag}: not finished ({Path(r['path']).name}: {len(r['samples'])} windows "
                "so far); excluded (use --include-partial to fit it)"
            )
            continue
        best = max(pool, key=lambda r: r["mtime"])
        for r in recs:
            if r is not best:
                notes.append(
                    f"{tag}: {Path(r['path']).name} superseded by {Path(best['path']).name}"
                )
        if not best["finished"]:
            notes.append(f"{tag}: PARTIAL log {Path(best['path']).name} included")
        arms[tag] = best
    return arms, notes


# --------------------------------------------------------------------------------------
# fits
# --------------------------------------------------------------------------------------
def design(samples: list[dict]) -> dict:
    f = np.array([s["frames_per_pass"] for s in samples], float)
    n = np.array([s["n_eff"] for s in samples], float)
    side = np.array([s["side"] for s in samples], float)
    p = np.array([s["peak"] for s in samples], float)
    return {"f": f, "n": n, "s": side, "p": p}


def free_exponents(d: dict) -> list[str]:
    """The exponents (of a, b, c) whose log-regressors vary and are not collinear."""
    cols, names = [np.ones_like(d["p"])], []
    for name, key in (("a", "f"), ("b", "n"), ("c", "s")):
        lx = np.log(d[key])
        if np.ptp(lx) < 1e-9:
            continue
        trial = np.column_stack(cols + [lx])
        if np.linalg.matrix_rank(trial, tol=1e-8) == trial.shape[1]:
            cols.append(lx)
            names.append(name)
    return names


def _summary(pred: np.ndarray, p: np.ndarray) -> dict:
    rel = (pred - p) / p
    i = int(np.argmax(np.abs(rel)))
    return {
        "worst_rel": float(abs(rel[i])),
        "worst_gib": float(pred[i] - p[i]),
        "worst_index": i,
        "rms_rel": float(np.sqrt(np.mean(rel**2))),
        "max_under_gib": float(max(0.0, np.max(p - pred))),  # largest underprediction
    }


KEYMAP = {"a": "f", "b": "n", "c": "s"}


def _free_pred(theta: np.ndarray, L: np.ndarray, fixed_term: np.ndarray) -> np.ndarray:
    """theta = [B, log K, exponents...]; L = the fitted exponents' log-regressors (N, m)."""
    return theta[0] + np.exp(theta[1] + L @ theta[2:] + fixed_term)


def _sse(pred: np.ndarray, p: np.ndarray) -> float:
    return float(np.sum(((pred - p) / p) ** 2))


def _lm_refine(theta, L, fixed_term, p, iters: int = 500):
    """Levenberg-Marquardt on the relative residuals (pred - p) / p. Pure numpy."""
    theta = np.asarray(theta, float).copy()
    lam = 1e-3
    cur = _sse(_free_pred(theta, L, fixed_term), p)
    for _ in range(iters):
        E = np.exp(theta[1] + L @ theta[2:] + fixed_term)
        r = (theta[0] + E - p) / p
        J = np.column_stack(
            [1.0 / p, E / p] + [E * L[:, k] / p for k in range(L.shape[1])]
        )
        JtJ, g = J.T @ J, J.T @ r
        improved = False
        for _ in range(30):
            try:
                step = np.linalg.solve(JtJ + lam * np.diag(np.diag(JtJ) + 1e-12), -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            cand = theta + step
            cand[0] = max(cand[0], 0.0)  # BASE holds the weights: never negative
            new = _sse(_free_pred(cand, L, fixed_term), p)
            if np.isfinite(new) and new < cur:
                theta, lam, improved = cand, max(lam / 10, 1e-12), True
                break
            lam *= 10
        if not improved:
            break
        done = abs(cur - new) < 1e-14 * max(cur, 1e-30)
        cur = new
        if done:
            break
    return theta, cur


def fit_free(d: dict, seed: dict | None = None, n_grid: int = 2000) -> dict:
    """peak = B + K f^a n^b s^c, every exponent whose regressor varies fitted.

    Start: B profiled on a grid below the smallest peak; at each B a log-OLS of log(peak - B)
    weighted by (peak - B) / peak, i.e. to first order the relative residual of the peak.
    Then Levenberg-Marquardt on the relative residuals from the best grid point and from
    `seed` (the constrained fit), keeping the better: the free fit can never be worse than
    the constrained one in the sum of squared relative residuals.
    """
    p = d["p"]
    names = free_exponents(d)
    fixed = {k: v for k, v in DEFAULT_EXP.items() if k not in names}
    fixed_term = sum(
        v * np.log(d[KEYMAP[k]]) for k, v in fixed.items()
    ) + np.zeros_like(p)
    if not names:
        return {
            "kind": "free",
            "error": "no regressor varies (frames, n_eff and side constant)",
        }
    L = np.column_stack([np.log(d[KEYMAP[k]]) for k in names])
    X = np.column_stack([np.ones_like(p), L])
    pmin = float(p.min())
    best = None
    for B in np.linspace(0.0, pmin * (1 - 1e-4), n_grid):
        w = (p - B) / p
        y = np.log(p - B) - fixed_term
        beta, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
        theta = np.concatenate([[B], beta])
        obj = _sse(_free_pred(theta, L, fixed_term), p)
        if best is None or obj < best[0]:
            best = (obj, theta)
    starts = [best[1]]
    if seed is not None and "error" not in seed and seed["K"] > 0:
        starts.append(
            np.array([seed["BASE"], math.log(seed["K"])] + [seed[k] for k in names])
        )
    runs = [_lm_refine(t, L, fixed_term, p) for t in starts]
    theta, obj = min(runs, key=lambda r: r[1])
    pred = _free_pred(theta, L, fixed_term)
    exps = dict(fixed)
    exps.update({k: float(v) for k, v in zip(names, theta[2:])})
    out = {
        "kind": "free",
        "BASE": float(theta[0]),
        "K": float(math.exp(theta[1])),
        "a": exps["a"],
        "b": exps["b"],
        "c": exps["c"],
        "fitted": names,
        "fixed": sorted(fixed),
        "sse": obj,
        "grid_start_sse": float(best[0]),
        "pred": pred,
    }
    out.update(_summary(pred, p))
    return out


def _linear_rel_ls(x: np.ndarray, p: np.ndarray) -> tuple[float, float, float]:
    """(B, K, sse) minimising sum(((B + K x - p) / p)^2)."""
    A = np.column_stack([1.0 / p, x / p])
    (B, K), *_ = np.linalg.lstsq(A, np.ones_like(p), rcond=None)
    pred = B + K * x
    return float(B), float(K), float(np.sum(((pred - p) / p) ** 2))


def fit_constrained(d: dict) -> dict:
    """peak = B + K f n s^c with a = b = 1; c profiled (fixed at 2 for one side)."""
    p = d["p"]
    side_varies = np.ptp(np.log(d["s"])) >= 1e-9
    grid = (
        np.round(np.arange(1.0, 3.0 + 1e-9, 0.01), 2)
        if side_varies
        else [DEFAULT_EXP["c"]]
    )
    best = None
    for c in grid:
        x = d["f"] * d["n"] * d["s"] ** c
        if np.ptp(x) <= 0:
            continue  # B and K are not separable on a constant regressor
        B, K, sse = _linear_rel_ls(x, p)
        if best is None or sse < best[0]:
            best = (sse, float(c), B, K, x)
    if best is None:
        return {
            "kind": "constrained",
            "error": "f * n_eff * side^c is constant: B and K not separable",
        }
    sse, c, B, K, x = best
    pred = B + K * x
    out = {
        "kind": "constrained",
        "BASE": B,
        "K": K,
        "a": 1.0,
        "b": 1.0,
        "c": c,
        "fitted": ["c"] if side_varies else [],
        "fixed": ["a", "b"] + ([] if side_varies else ["c"]),
        "c_at_grid_edge": bool(side_varies and c in (1.0, 3.0)),
        # the BASE that makes this K an upper bound on every calibration window
        "BASE_upper": float(np.max(p - K * x)),
        # task-6-brief Step 2's definition: the smallest peak minus its model term
        "BASE_min_peak": float(p[int(np.argmin(p))] - K * x[int(np.argmin(p))]),
        "sse": sse,
        "pred": pred,
    }
    out.update(_summary(pred, p))
    return out


def predict(fit: dict, f, n, s) -> float:
    return float(fit["BASE"] + fit["K"] * f ** fit["a"] * n ** fit["b"] * s ** fit["c"])


def compare_twin(rec: dict, twin: dict | None, twin_tag: str) -> dict:
    """Per-window peak of `rec` against the same window (win, y, x, side) of `twin`."""
    row = {"tag": rec["tag"], "twin": twin_tag}
    if twin is None:
        row["error"] = "twin arm not finished"
        return row

    def key(s):
        return (s["win"], s["y"], s["x"], s["side"])

    tw = {key(s): s for s in twin["samples"] if not s["repeat"]}
    ratios, diffs, same_obj = [], [], 0
    for s in rec["samples"]:
        t = tw.get(key(s))
        if s["repeat"] or t is None or t["peak"] <= 0:
            continue
        if s["retry_frames"] is not None or t["retry_frames"] is not None:
            continue  # an OOM retry changed this window's frames per pass: two levers moved
        ratios.append(s["peak"] / t["peak"])
        diffs.append(s["peak"] - t["peak"])
        same_obj += int(s["objects"] == t["objects"])
    if not ratios:
        row["error"] = "no window matched its twin (win, y, x, side)"
        return row
    r, dd = np.array(ratios), np.array(diffs)
    row.update(
        n=len(r),
        median=float(np.median(r)),
        min=float(r.min()),
        max=float(r.max()),
        median_diff_gib=float(np.median(dd)),
        min_diff_gib=float(dd.min()),
        max_diff_gib=float(dd.max()),
        same_objects=same_obj,
    )
    return row


def offload_factors(arms: dict) -> list[dict]:
    """Each offload arm against its non-offload twin (the same tag without `_offload`)."""
    out = []
    for tag, rec in arms.items():
        if rec["offload"]:
            twin_tag = tag.replace("_offload", "")
            out.append(compare_twin(rec, arms.get(twin_tag), twin_tag))
    return out


def lever_twins(arms: dict) -> list[dict]:
    """Every pair of finished non-offload arms of one sequence that differ in ONE lever (pool
    or chunk): the same windows, so the peak difference is that lever's effect alone."""
    out = []
    tags = [t for t in EXPECTED_TAGS if t in arms] + [
        t for t in arms if t not in EXPECTED_TAGS
    ]
    for i, ta in enumerate(tags):
        for tb in tags[i + 1 :]:
            a, b = arms[ta], arms[tb]
            if a["seq"] != b["seq"] or a["offload"] or b["offload"]:
                continue
            diff = [k for k in ("pool", "chunk") if a[k] != b[k]]
            if len(diff) != 1:
                continue
            row = compare_twin(b, a, ta)
            row["lever"] = diff[0]
            out.append(row)
    return out


# --------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------
def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def arm_table(arms: dict, pick: dict | None) -> list[str]:
    lines = [
        (
            "| arm | tag | job | commit | pool | chunk | offload | frames/pass | windows | "
            "side | objects min/max | n_eff max | peak min / median / max (GiB) | "
            "placeholder pred | fit pred @ n=pool |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    order = {t: i for i, t in enumerate(EXPECTED_TAGS)}
    for tag in sorted(arms, key=lambda t: order.get(t, 99)):
        r = arms[tag]
        ss = [s for s in r["samples"] if not s["repeat"]]
        if not ss:
            lines.append(
                f"| {r.get('arm', '?')} | {tag} | {r['job']} | {r['commit']} | "
                f"{r['pool']} | {r['chunk'] or '-'} | {r['offload']} | - | 0 | - | - | - | - | - | - |"
            )
            continue
        pk = np.array([s["peak"] for s in ss])
        sides = sorted({s["side"] for s in ss})
        fpps = sorted({s["frames_per_pass"] for s in ss})
        obj = [s["objects"] for s in ss]
        neff = max(s["n_eff"] for s in ss)
        pred = "-"
        if pick is not None and "error" not in pick:
            pred = fmt(
                max(predict(pick, fp, r["pool"], sd) for fp in fpps for sd in sides)
            )
        side_txt = "/".join(map(str, sides))
        fpp_txt = "/".join(map(str, fpps))
        lines.append(
            f"| {r.get('arm', '?')} | {tag} | {r['job']} | {r['commit']} | {r['pool']} | "
            f"{r['chunk'] or '-'} | {'yes' if r['offload'] else 'no'} | {fpp_txt} | {len(ss)} | "
            f"{side_txt} | {min(obj)} / {max(obj)} | {neff} | "
            f"{pk.min():.1f} / {np.median(pk):.1f} / {pk.max():.1f} | "
            f"{fmt(r['placeholder_pred_gib'], 0)} | {pred} |"
        )
    return lines


def fit_block(fit: dict, d: dict, samples: list[dict]) -> list[str]:
    if "error" in fit:
        return [f"- **{fit['kind']} fit:** not possible: {fit['error']}"]
    w = samples[fit["worst_index"]]
    fx = ", ".join(fit["fixed"]) or "none"
    lines = [
        (
            f"- **{fit['kind']} fit:** BASE = {fit['BASE']:.3f} GiB, "
            f"K = {fit['K']:.4e} GiB, a = {fit['a']:.3f}, b = {fit['b']:.3f}, "
            f"c = {fit['c']:.3f} (fixed, not fitted: {fx})"
        ),
        (
            f"  - worst residual {100 * fit['worst_rel']:.2f}% "
            f"({fit['worst_gib']:+.2f} GiB) at {w['tag']} win {w['win']} "
            f"(peak {w['peak']:.1f}, f={w['frames_per_pass']}, n_eff={w['n_eff']}, "
            f"side={w['side']}); RMS {100 * fit['rms_rel']:.2f}%; "
            f"largest underprediction {fit['max_under_gib']:.2f} GiB"
        ),
    ]
    if fit["kind"] == "free" and set(fit["fixed"]) & {"a", "c"}:
        lines.append(
            "  - with frames or side constant, BASE and K trade off against the fitted "
            "exponents: only the predictions inside the data range are pinned"
        )
    if fit["kind"] == "constrained":
        lines.append(
            f"  - BASE_upper (no calibration window underpredicted at this K) = "
            f"{fit['BASE_upper']:.3f} GiB; BASE from the smallest peak minus its model term = "
            f"{fit['BASE_min_peak']:.3f} GiB"
        )
        if fit.get("c_at_grid_edge"):
            lines.append(
                "  - c is at the edge of its grid [1, 3]: not pinned by these data"
            )
    if fit["K"] < 0 or fit["BASE"] < 0:
        lines.append(
            "  - **WARNING: negative BASE or K; the model does not describe these data**"
        )
    return lines


def report(arms: dict, notes: list[str], logs_dir: Path) -> tuple[str, dict]:
    out: list[str] = [f"# GPU calibration fit ({logs_dir})", ""]
    present = [t for t in EXPECTED_TAGS if t in arms]
    missing = [t for t in EXPECTED_TAGS if t not in arms]
    extra = [t for t in arms if t not in EXPECTED_TAGS]
    out.append(f"- finished arms used: {', '.join(present) or 'none'}")
    out.append(f"- **missing / unfinished tags: {', '.join(missing) or 'none'}**")
    if extra:
        out.append(f"- tags not in the expected list (used): {', '.join(extra)}")
    for n in notes:
        out.append(f"- note: {n}")
    for tag, r in arms.items():
        for n in r["notes"]:
            out.append(f"- note: {tag}: {n}")
        for o in r["ooms"]:
            out.append(
                f"- note: {tag}: win {o['win']} CUDA OOM at {o['frames_per_pass']} frames/pass, "
                f"retried at {o['retry_at']}"
            )
        rep = [s["win"] for s in r["samples"] if s["repeat"]]
        if rep:
            out.append(
                f"- note: {tag}: repeated window lines (re-track, not fitted): {rep}"
            )
    out.append("")

    samples = []
    for tag, r in arms.items():
        if r["offload"]:
            continue
        for s in r["samples"]:
            if not s["repeat"]:
                samples.append(dict(s, tag=tag, pool=r["pool"], seq=r["seq"]))
    result = {"arms": {}, "samples": samples, "missing": missing, "notes": notes}
    free = cons = pick = ratio = None
    if len(samples) >= 3:
        d = design(samples)
        cons = fit_constrained(d)
        free = fit_free(d, seed=cons)
        ok = [f for f in (cons, free) if "error" not in f]
        if len(ok) == 2:
            ratio = cons["worst_rel"] / max(free["worst_rel"], 1e-12)
            pick = cons if ratio <= PICK_RATIO else free
        elif ok:
            pick = ok[0]
    out.append("## Arms")
    out.append("")
    out.extend(arm_table(arms, pick))
    out.append("")
    out.append(
        "`placeholder pred` = the per-window estimate the run printed (the pre-calibration "
        "constants); `fit pred @ n=pool` = the picked fit with n_eff = pool, the upper bound "
        "`estimate_window_gib` would use."
    )
    out.append("")
    out.append("## Fit (non-offload windows)")
    out.append("")
    if not samples or free is None:
        out.append(f"- not enough samples to fit ({len(samples)})")
    else:
        d = design(samples)
        seqs = sorted({s["seq"] for s in samples})
        out.append(
            f"- {len(samples)} windows from {len({s['tag'] for s in samples})} arms "
            f"({', '.join(seqs)}); model peak = BASE + K * frames^a * n_eff^b * side^c, "
            "n_eff = min(pool, objects)"
        )
        out.append(
            f"- regressor ranges: frames/pass {int(d['f'].min())}-{int(d['f'].max())}, "
            f"n_eff {int(d['n'].min())}-{int(d['n'].max())}, side {int(d['s'].min())}-"
            f"{int(d['s'].max())}; peak {d['p'].min():.1f}-{d['p'].max():.1f} GiB"
        )
        if len(seqs) < 2:
            out.append(
                "- **WARNING: one sequence only. The pool exponent b comes from the spread of "
                "objects per window inside one movie, and side and frames hardly vary: do not "
                "read b or c from this fit (controller addendum: the HeLa arms pin b).**"
            )
        if np.max(d["n"]) / np.min(d["n"]) < 3:
            out.append(
                f"- WARNING: n_eff spans only {np.max(d['n']) / np.min(d['n']):.1f}x; b is weakly "
                "constrained"
            )
        out.extend(fit_block(free, d, samples))
        out.extend(fit_block(cons, d, samples))
        if ratio is not None:
            out.append(
                f"- constrained worst / free worst = {ratio:.2f} (pick constrained if <= "
                f"{PICK_RATIO}) -> **picked: {pick['kind']}**"
            )
        elif pick is not None:
            out.append(
                f"- only the {pick['kind']} fit is possible -> **picked: {pick['kind']}**"
            )
        out.append("")
        out.append("### Implied constants for `cellsam3/video/fit.py`")
        out.append("")
        if pick is None:
            out.append("- none: no fit was possible")
        else:
            out.append(f"- `PEAK_K_GIB = {pick['K']:.6e}`  # {pick['kind']} fit")
            out.append(f"- `BASE_GIB = {pick['BASE']:.2f}`")
            if pick["kind"] == "constrained":
                out.append(
                    f"- `BASE_GIB` upper-bound variant = {pick['BASE_upper']:.2f}"
                )
            for k, name in (("a", "frames"), ("b", "pool"), ("c", "side")):
                how = "fitted" if k in pick["fitted"] else "fixed"
                out.append(f"- exponent of {name}: {pick[k]:.3f} ({how})")
            if "c" in pick["fitted"] and abs(pick["c"] - 2.0) > 0.3:
                out.append(
                    f"- side exponent {pick['c']:.2f} is not 2 within 0.3: Step 2 says set it "
                    "in `estimate_window_gib`"
                )
            result["picked"] = pick["kind"]
        result["fits"] = {
            k: {kk: vv for kk, vv in v.items() if kk != "pred"}
            for k, v in (("free", free), ("constrained", cons))
            if v is not None
        }
        preds = {
            k: v["pred"].tolist()
            for k, v in (("free", free), ("constrained", cons))
            if v is not None and "pred" in v
        }
        for i, s in enumerate(samples):
            s["pred"] = {k: preds[k][i] for k in preds}
    out.append("")
    out.append("## Lever twins (same windows, one lever changed)")
    out.append("")
    twins = lever_twins(arms)
    if not twins:
        out.append("- no pair of finished arms differs in exactly one lever")
    for o in twins:
        if "error" in o:
            out.append(f"- {o['tag']} vs {o['twin']} ({o['lever']}): {o['error']}")
        else:
            out.append(
                f"- {o['tag']} vs {o['twin']} ({o['lever']}): {o['n']} windows, peak ratio "
                f"median {o['median']:.3f} (min {o['min']:.3f}, max {o['max']:.3f}), difference "
                f"median {o['median_diff_gib']:+.2f} GiB (min {o['min_diff_gib']:+.2f}, max "
                f"{o['max_diff_gib']:+.2f}); same object count in {o['same_objects']}/{o['n']}"
            )
    result["lever_twins"] = twins
    out.append("")
    out.append("## Offload factor (offload peak / non-offload twin, same window)")
    out.append("")
    offs = offload_factors(arms)
    if not offs:
        out.append("- no offload arm finished")
    for o in offs:
        if "error" in o:
            out.append(f"- {o['tag']} vs {o['twin']}: {o['error']}")
        else:
            out.append(
                f"- {o['tag']} vs {o['twin']}: {o['n']} windows, ratio median {o['median']:.3f} "
                f"(min {o['min']:.3f}, max {o['max']:.3f}); median saving "
                f"{-o['median_diff_gib']:.2f} GiB; same object count in "
                f"{o['same_objects']}/{o['n']}"
            )
    result["offload"] = offs
    for tag, r in arms.items():
        result["arms"][tag] = {k: v for k, v in r.items() if k != "samples"}
        result["arms"][tag]["n_windows"] = len(r["samples"])
    return "\n".join(out) + "\n", result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--logs", default=DEFAULT_LOGS, help="folder with the calib_*.out logs"
    )
    ap.add_argument("--md", default=None, help="also write the markdown report here")
    ap.add_argument("--json", default=None, help="write samples and fits as JSON here")
    ap.add_argument(
        "--include-partial",
        action="store_true",
        help="fit arms whose log has no DONE line",
    )
    a = ap.parse_args(argv)
    logs = Path(a.logs)
    if not logs.is_dir():
        print(f"no such folder: {logs}", file=sys.stderr)
        return 2
    arms, notes = collect(logs, a.include_partial)
    md, result = report(arms, notes, logs)
    print(md, end="")
    if a.md:
        Path(a.md).write_text(md)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(result, f, indent=1, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
