"""Real-model gate for click-only tracking (PR 1) on Fluo-N2DL-HeLa/01, against GT.

One model load, then four runs in this order. Each run is wrapped: a failure is recorded and
the next run still goes.

  run0_text         text-only reference: track_video(demo, frames, preset="Fluo-N2DL-HeLa")
  run1_f0           one click at the interior point of every GT TRA marker on frame 0,
                    cell_diameter=23.3, no text prompt
  run2_f0_chunk32   run 1 with chunk_frames=32 (and chunk_when_capped=0: TrackingConfig
                    refuses the two together, and the click path does not use the second)
  run3_f45          clicks on frame 45 only, for GT ids alive from before frame 35 to after
                    frame 55 (the reverse sweep)

The cell id of a click is the GT TRA id. Metrics per click run, per clicked cell over its GT
life [first, last] (01_GT/TRA/man_track.txt):
  frac       frames where its predicted mask (pixels of any label in prompt_labels[cell])
             covers >= 50% of its TRA marker, over the frames where the marker exists
  iou_median median IoU against its ST mask (01_ST/SEG; the ST label that covers most of the
             TRA marker) on those frames
  click_frame_iou  the IoU on the click frame (0 when the cell has no mask there)
  frame0_iou the IoU on frame 0 (None when the cell has no marker there); in run 3 only the
             backward sweep reaches frame 0
and the same numbers for the text run, following the text label that covers most of the
cell's TRA marker on the click frame. Per run also: n_cells_clicked, n_with_labels (cells with
at least one label in prompt_labels), merged_label_frames (each (frame, label) where one
output label covers >= 50% of the TRA markers of two clicked cells), report["seconds"],
report["prompts"]["routing_fallback"], and the cells whose `lost` trail frames are followed
by later masks (the model found the cell again).

Gate (spec "Real-model gate (PR 1)"): runs 1-3 complete; every clicked cell has a label;
median frame-0 IoU >= 0.7 in runs 1 and 3; run 1 median frac >= 0.5 (a floor: tracking that
stops after the click frame scores 0.01-0.07); run 2 median frac within 0.05 of run 1; no
merged (frame, label) in any click run.

Outputs in OUT, rewritten after every run: <run>.json (metrics), <run>_report.json (the run
report), <run>_labels.npz (the label volume), <run>_clicks.csv, summary.json (the gate checks
as booleans, `all_pass` last).

    python scripts/verify_point_prompts.py OUT --weights D --backbone-ckpt B --tracker-ckpt T
    python scripts/verify_point_prompts.py OUT --rescore   # metrics again from OUT, no GPU
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy import ndimage

DATA = Path("/resnick/groups/vanvalenlab/etsou/datasets/ctc/Fluo-N2DL-HeLa")
PRESET = "Fluo-N2DL-HeLa"
DIAM = 23.3
COVER = 0.5  # a mask is on its cell when it covers this fraction of the TRA marker
T_MID, ALIVE_BEFORE, ALIVE_AFTER = 45, 35, 55  # run 3
GATE_IOU = 0.7
GATE_FRAC = 0.5
GATE_FRAC_DIFF = 0.05

TEXT = "run0_text"
CLICK_RUNS = {
    # name: (click frame, extra track_video keywords)
    "run1_f0": (0, {}),
    "run2_f0_chunk32": (0, {"chunk_frames": 32, "chunk_when_capped": 0}),
    "run3_f45": (T_MID, {}),
}


def _rnd(v, k=3):
    return None if v is None else round(float(v), k)


def _med(vals):
    return _rnd(np.median(vals)) if len(vals) else None


def _mean(vals):
    return _rnd(np.mean(vals)) if len(vals) else None


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


def _keys(o):
    """`o` with every dict key JSON can hold (a tuple or numpy key becomes its str)."""
    if isinstance(o, dict):
        return {
            (
                k if isinstance(k, (str, int, float, bool)) or k is None else str(k)
            ): _keys(v)
            for k, v in o.items()
        }
    if isinstance(o, (list, tuple)):
        return [_keys(v) for v in o]
    return o


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(_keys(obj), indent=1, default=_json_default))


class GT:
    """Frames, TRA markers, ST masks and the GT track lives of one CTC sequence."""

    def __init__(self, root: Path, seq: str):
        from cellsam3.video.frames import frame_number, read_raw

        paths = sorted((root / seq).glob("t*.tif"), key=frame_number)
        if not paths:
            raise FileNotFoundError(f"no t*.tif in {root / seq}")
        self.frames = [read_raw(p) for p in paths]
        T = len(self.frames)
        self.T = T
        self.tra = np.stack(
            [read_raw(root / f"{seq}_GT/TRA/man_track{t:03d}.tif") for t in range(T)]
        ).astype(np.int32)
        self.st = np.stack(
            [read_raw(root / f"{seq}_ST/SEG/man_seg{t:03d}.tif") for t in range(T)]
        ).astype(np.int32)
        self.life = {}
        for line in (root / f"{seq}_GT/TRA/man_track.txt").read_text().splitlines():
            if line.strip():
                i, b, e, _p = map(int, line.split())
                self.life[i] = (b, e)
        self.tra_box = [ndimage.find_objects(x) for x in self.tra]
        self.tra_area = [np.bincount(x.ravel()) for x in self.tra]
        self.st_box = [ndimage.find_objects(x) for x in self.st]
        self.st_area = [np.bincount(x.ravel()) for x in self.st]
        self._st_id = {}

    def box(self, gid: int, t: int):
        """Bounding slice of TRA marker `gid` on frame `t`, None when it is absent."""
        boxes = self.tra_box[t]
        return boxes[gid - 1] if 0 < gid <= len(boxes) else None

    def ids_on(self, t: int) -> list[int]:
        return [int(g) for g in np.unique(self.tra[t]) if g]

    def interior_point(self, gid: int, t: int) -> tuple[int, int]:
        """(y, x) of the marker pixel farthest from the marker's edge (first in raster order)."""
        sl = self.box(gid, t)
        crop = np.pad(self.tra[t][sl] == gid, 1)  # a zero ring: the crop's EDT is exact
        dt = ndimage.distance_transform_edt(crop)
        y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
        return int(y - 1 + sl[0].start), int(x - 1 + sl[1].start)

    def st_id(self, gid: int, t: int):
        """The ST label that covers most of TRA marker `gid` on frame `t`, None if none."""
        key = (gid, t)
        if key not in self._st_id:
            sl = self.box(gid, t)
            sid = None
            if sl is not None:
                v = self.st[t][sl][self.tra[t][sl] == gid]
                v = v[v > 0]
                if v.size:
                    sid = int(np.bincount(v).argmax())
            self._st_id[key] = sid
        return self._st_id[key]


class Volume:
    """A predicted label volume with per-frame label areas and boxes, computed on demand."""

    def __init__(self, labels: np.ndarray):
        self.labels = labels
        self._area, self._box = {}, {}

    def area(self, t: int) -> np.ndarray:
        if t not in self._area:
            self._area[t] = np.bincount(self.labels[t].ravel().astype(np.int64))
        return self._area[t]

    def pred_area(self, t: int, labs) -> int:
        a = self.area(t)
        return int(sum(a[lab] for lab in labs if 0 < lab < len(a)))

    def mask(self, t: int, labs, sl) -> np.ndarray:
        crop = self.labels[t][sl]
        return crop == labs[0] if len(labs) == 1 else np.isin(crop, labs)

    def pred_box(self, t: int, labs):
        """Union bounding slice of `labs` on frame `t`, None when none of them is there."""
        if t not in self._box:
            self._box[t] = ndimage.find_objects(self.labels[t])
        boxes = [
            self._box[t][lab - 1]
            for lab in labs
            if 0 < lab <= len(self._box[t]) and self._box[t][lab - 1] is not None
        ]
        if not boxes:
            return None
        return (
            slice(min(b[0].start for b in boxes), max(b[0].stop for b in boxes)),
            slice(min(b[1].start for b in boxes), max(b[1].stop for b in boxes)),
        )


def st_iou(gt: GT, vol: Volume, gid: int, t: int, labs):
    """IoU of the predicted mask `labs` with the ST mask of `gid` on frame `t` (None: no ST)."""
    sid = gt.st_id(gid, t)
    if sid is None:
        return None
    pa = vol.pred_area(t, labs) if labs else 0
    if pa == 0:
        return 0.0
    sl = gt.st_box[t][sid - 1]
    inter = int((vol.mask(t, labs, sl) & (gt.st[t][sl] == sid)).sum())
    return inter / (pa + int(gt.st_area[t][sid]) - inter)


def on_other_cell(gt: GT, vol: Volume, gid: int, t: int, labs) -> bool:
    """True when the mask `labs` covers >= COVER of a TRA marker other than `gid`."""
    sl = vol.pred_box(t, labs)
    if sl is None:
        return False
    v = gt.tra[t][sl][vol.mask(t, labs, sl)]
    counts = np.bincount(v[v > 0], minlength=1)
    area = gt.tra_area[t]
    return any(
        g != gid and c >= COVER * area[g] for g, c in enumerate(counts.tolist()) if c
    )


def score_cell(gt: GT, vol: Volume, gid: int, labs, t_click: int) -> dict:
    """One cell's metrics over its GT life; `labs` are the predicted labels that follow it."""
    b, e = gt.life[gid]
    alive = present = correct = other = 0
    ious, first_fail = [], None
    for t in range(b, e + 1):
        sl = gt.box(gid, t)
        if sl is None:
            continue
        alive += 1
        if not labs or vol.pred_area(t, labs) == 0:
            first_fail = t if first_fail is None else first_fail
            continue
        present += 1
        mk = gt.tra[t][sl] == gid
        if (vol.mask(t, labs, sl) & mk).sum() < COVER * mk.sum():
            other += on_other_cell(gt, vol, gid, t, labs)
            first_fail = t if first_fail is None else first_fail
            continue
        correct += 1
        iou = st_iou(gt, vol, gid, t, labs)
        if iou is not None:
            ious.append(iou)
    return {
        "life": [b, e],
        "alive": alive,
        "present": present,
        "correct": correct,
        "frac": _rnd(correct / alive) if alive else None,
        "iou_median": _med(ious),
        "iou_mean": _mean(ious),
        "n_iou": len(ious),
        "frames_on_other_cell": other,
        "first_fail": first_fail,
        "click_frame_iou": _rnd(st_iou(gt, vol, gid, t_click, labs)),
        "frame0_iou": (
            _rnd(st_iou(gt, vol, gid, 0, labs)) if gt.box(gid, 0) is not None else None
        ),
    }


def summarize(per: dict) -> dict:
    vals = [v for v in per.values() if v["alive"]]
    frac = [v["frac"] for v in vals]
    iou = [v["iou_median"] for v in vals if v["iou_median"] is not None]
    ciou = [
        v["click_frame_iou"] for v in per.values() if v["click_frame_iou"] is not None
    ]
    f0iou = [v["frame0_iou"] for v in per.values() if v["frame0_iou"] is not None]
    return {
        "cells": len(per),
        "frac_median": _med(frac),
        "frac_mean": _mean(frac),
        "cells_fully_correct": int(sum(f == 1.0 for f in frac)),
        "iou_median": _med(iou),
        "click_frame_iou_median": _med(ciou),
        "click_frame_iou_mean": _mean(ciou),
        "click_frame_iou_n": len(ciou),
        "frame0_iou_median": _med(f0iou),
        "frame0_iou_mean": _mean(f0iou),
        "frame0_iou_n": len(f0iou),
        "frames_on_other_cell": int(sum(v["frames_on_other_cell"] for v in vals)),
    }


def merged_label_frames(gt: GT, labels: np.ndarray, cells) -> list[dict]:
    """Each `{frame, label, cells}` where one output label covers >= COVER of the TRA markers
    of two or more of `cells`: two clicked cells merged on that frame, read from the pixels,
    whatever the bookkeeping in prompt_labels says."""
    out = []
    for t in range(gt.T):
        on = {}  # label -> the cells whose marker it covers
        for g in cells:
            sl = gt.box(g, t)
            if sl is None:
                continue
            v = labels[t][sl][gt.tra[t][sl] == g]
            v = v[v > 0]
            if not v.size:
                continue
            counts = np.bincount(v.astype(np.int64))
            for lab in np.nonzero(counts >= COVER * gt.tra_area[t][g])[0].tolist():
                on.setdefault(lab, []).append(g)
        out += [
            {"frame": t, "label": lab, "cells": cs}
            for lab, cs in sorted(on.items())
            if len(cs) > 1
        ]
    return out


def text_label(gt: GT, text: Volume, gid: int, t: int):
    """The text-run label that covers most of TRA marker `gid` on frame `t`, None if none."""
    sl = gt.box(gid, t)
    if sl is None:
        return None
    v = text.labels[t][sl][gt.tra[t][sl] == gid]
    v = v[v > 0]
    return int(np.bincount(v).argmax()) if v.size else None


def click_set(gt: GT, name: str) -> tuple[int, list[int]]:
    """(click frame, GT ids clicked) of a click run."""
    t, _ = CLICK_RUNS[name]
    ids = gt.ids_on(t)
    if t == T_MID:
        ids = [
            g
            for g in ids
            if gt.life[g][0] < ALIVE_BEFORE and gt.life[g][1] > ALIVE_AFTER
        ]
    return t, ids


def make_clicks(gt: GT, t: int, ids: list[int]) -> np.ndarray:
    """(N, 5) clicks (cell, t, y, x, 1): one per id at its marker's interior point."""
    rows = [(g, t, *gt.interior_point(g, t), 1) for g in ids]
    return np.asarray(rows, dtype=np.float64).reshape(-1, 5)


def evaluate_click_run(gt, name, clicks, labels, prompt_labels, report, text) -> dict:
    """Metrics of one click run; `text` is the text run's Volume or None."""
    t_click = int(clicks[0, 1])
    cells = sorted({int(c) for c in clicks[:, 0]})
    vol = Volume(labels)
    pl = {int(c): [int(x) for x in v] for c, v in prompt_labels.items()}
    per_cell_rep = {int(c): v for c, v in report["prompts"]["per_cell"].items()}

    per, per_text, extra = {}, {}, {}
    for c in cells:
        labs = pl.get(c, [])
        per[c] = score_cell(gt, vol, c, labs, t_click)
        present = [t for t in range(gt.T) if labs and vol.pred_area(t, labs) > 0]
        pres = set(present)
        lost = per_cell_rep.get(c, {}).get("lost", [])
        # a lost trail frame with a mask after it in the sweep's direction: found again
        # (the literal count; a mask from another window that still had the cell counts
        # too). `found_again_after_gap` also needs the output to lack the cell on that frame.
        found = [
            d
            for d in lost
            if any(
                (t > d["frame"]) if d["sweep"] == "forward" else (t < d["frame"])
                for t in present
            )
        ]
        found_gap = [d for d in found if d["frame"] not in pres]
        extra[c] = {
            "labels": labs,
            "frames_with_mask": len(present),
            "mask_frames": [present[0], present[-1]] if present else None,
            "gap": bool(present) and present[-1] - present[0] + 1 > len(present),
            "lost": lost,
            "found_again": found,
            "found_again_after_gap": found_gap,
        }
        if text is not None:
            lab = text_label(gt, text, c, t_click)
            per_text[c] = score_cell(gt, text, c, [] if lab is None else [lab], t_click)
            per_text[c]["text_label"] = lab
        per[c].update(extra[c])

    merged = merged_label_frames(gt, labels, cells)
    fallback = report["prompts"].get("routing_fallback", [])
    head = None
    if text is not None:
        pairs = [(per[c], per_text[c]) for c in cells if per[c]["alive"]]
        head = {
            "clicks_better": sum(a["correct"] > b["correct"] for a, b in pairs),
            "text_better": sum(a["correct"] < b["correct"] for a, b in pairs),
            "tie": sum(a["correct"] == b["correct"] for a, b in pairs),
            "text_cells_unmatched_on_click_frame": sum(
                v["text_label"] is None for v in per_text.values()
            ),
        }
    return {
        "click_frame": t_click,
        "n_clicks": int(len(clicks)),
        "n_cells_clicked": len(cells),
        "n_in_prompt_labels": sum(c in prompt_labels for c in cells),
        "missing_from_prompt_labels": [c for c in cells if c not in prompt_labels],
        "n_with_labels": sum(bool(pl.get(c)) for c in cells),
        "cells_without_labels": [c for c in cells if not pl.get(c)],
        "n_split": sum(len(pl.get(c, [])) > 1 for c in cells),
        "n_merged_label_frames": len(merged),
        "merged_label_frames": merged[:100],
        "n_cells_lost": sum(bool(extra[c]["lost"]) for c in cells),
        "n_cells_found_again": sum(bool(extra[c]["found_again"]) for c in cells),
        "n_cells_found_again_after_gap": sum(
            bool(extra[c]["found_again_after_gap"]) for c in cells
        ),
        "n_cells_with_gap": sum(extra[c]["gap"] for c in cells),
        "routing_fallback_n": len(fallback),
        "routing_fallback": fallback,
        "seconds": report.get("seconds"),
        "windows_tracked": len(report["prompts"].get("windows", {})),
        "fit_levers": (report.get("fit") or {}).get("levers"),
        "oom_retries": (report.get("fit") or {}).get("oom_retries"),
        "summary": summarize(per),
        "text_summary": summarize(per_text) if text is not None else None,
        "head_to_head": head,
        "per_cell": per,
        "text_per_cell": per_text if text is not None else None,
    }


def save_run(out: Path, name: str, labels, report) -> None:
    lab = labels.astype(np.uint16) if int(labels.max(initial=0)) <= 65535 else labels
    np.savez_compressed(out / f"{name}_labels.npz", labels=lab)
    dump(out / f"{name}_report.json", report)


def gates(runs: dict) -> dict:
    def m(name):
        return (runs.get(name) or {}).get("metrics") or {}

    def ok(name):
        return bool((runs.get(name) or {}).get("ok")) and bool(m(name))

    def frame0_iou_ok(name):
        # run 1: frame 0 is the click frame; run 3: only the backward sweep reaches it
        v = m(name).get("summary", {}).get("frame0_iou_median")
        return v is not None and v >= GATE_IOU

    f1 = m("run1_f0").get("summary", {}).get("frac_median")
    f2 = m("run2_f0_chunk32").get("summary", {}).get("frac_median")
    g = {
        "runs_1_3_completed": all(ok(n) for n in CLICK_RUNS),
        "every_clicked_cell_has_a_label": all(
            ok(n) and m(n)["n_with_labels"] == m(n)["n_cells_clicked"]
            for n in CLICK_RUNS
        ),
        "run1_frame0_iou_median_ge_0.7": frame0_iou_ok("run1_f0"),
        "run3_frame0_iou_median_ge_0.7": frame0_iou_ok("run3_f45"),
        "run1_frac_median_ge_0.5": f1 is not None and f1 >= GATE_FRAC,
        "run2_frac_median_within_0.05_of_run1": (
            f1 is not None and f2 is not None and abs(f1 - f2) <= GATE_FRAC_DIFF + 1e-9
        ),
        "no_two_cells_merged_on_pixels": all(
            ok(n) and m(n)["n_merged_label_frames"] == 0 for n in CLICK_RUNS
        ),
    }
    g["all_pass"] = all(g.values())
    return g


def headline(runs: dict) -> dict:
    out = {}
    for name, r in runs.items():
        m = r.get("metrics") or {}
        out[name] = {
            "ok": r.get("ok"),
            "error": r.get("error"),
            "metrics_error": r.get("metrics_error"),
            "seconds_wall": r.get("seconds_wall"),
            "peak_gib": r.get("peak_gib"),
        }
        if name == TEXT:
            out[name].update({k: m.get(k) for k in ("n_tracks", "seconds")})
            continue
        s, ts = m.get("summary") or {}, m.get("text_summary") or {}
        out[name].update(
            {
                "n_cells_clicked": m.get("n_cells_clicked"),
                "n_with_labels": m.get("n_with_labels"),
                "frac_median": s.get("frac_median"),
                "frac_mean": s.get("frac_mean"),
                "iou_median": s.get("iou_median"),
                "click_frame_iou_median": s.get("click_frame_iou_median"),
                "frame0_iou_median": s.get("frame0_iou_median"),
                "frame0_iou_n": s.get("frame0_iou_n"),
                "text_frac_median": ts.get("frac_median"),
                "text_frac_mean": ts.get("frac_mean"),
                "text_iou_median": ts.get("iou_median"),
                "text_click_frame_iou_median": ts.get("click_frame_iou_median"),
                "text_frame0_iou_median": ts.get("frame0_iou_median"),
                "head_to_head": m.get("head_to_head"),
                "n_merged_label_frames": m.get("n_merged_label_frames"),
                "n_cells_found_again": m.get("n_cells_found_again"),
                "n_cells_found_again_after_gap": m.get("n_cells_found_again_after_gap"),
                "routing_fallback_n": m.get("routing_fallback_n"),
                "seconds": m.get("seconds"),
            }
        )
    return out


def write_summary(out: Path, runs: dict, meta: dict) -> None:
    dump(
        out / "summary.json",
        {**meta, "gates": gates(runs), "runs": headline(runs)},
    )


def text_metrics(result) -> dict:
    rep = result.report
    return {
        "n_tracks": int(result.n_tracks),
        "seconds": rep.get("seconds"),
        "fit_levers": (rep.get("fit") or {}).get("levers"),
        "capped_windows": rep.get("capped_windows"),
    }


def run_all(args, gt: GT, out: Path, meta: dict) -> dict:
    import torch

    from cellsam3.video import load_video_model, track_video

    t0 = time.time()
    try:
        demo = load_video_model(
            detector=args.weights,
            backbone=args.backbone_ckpt,
            tracker=args.tracker_ckpt,
        )
    except Exception as e:
        meta["load_error"] = f"{type(e).__name__}: {e}"
        write_summary(out, {}, meta)
        raise
    meta["load_seconds"] = round(time.time() - t0, 1)
    runs, text = {}, None

    def attempt(name, fn, score):
        """Track (`fn`), save the result, then score it; each step's failure is recorded."""
        print(f"=== {name}  {time.strftime('%H:%M:%S')}", flush=True)
        r = runs[name] = {"ok": False}
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        result = None
        try:
            result = fn()
            r["ok"] = True
        except Exception as e:
            r["error"] = f"{type(e).__name__}: {e}"
            r["traceback"] = traceback.format_exc()[-6000:]
            print(r["traceback"], flush=True)
        r["seconds_wall"] = round(time.time() - t, 1)
        r["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
        if result is not None:
            try:
                save_run(out, name, result.labels, result.report)
            except Exception as e:
                r["save_error"] = f"{type(e).__name__}: {e}"
            try:
                r["metrics"] = score(result)
            except Exception as e:
                r["metrics_error"] = f"{type(e).__name__}: {e}"
                r["metrics_traceback"] = traceback.format_exc()[-6000:]
                print(r["metrics_traceback"], flush=True)
        dump(out / f"{name}.json", r)
        write_summary(out, runs, meta)
        print(json.dumps(headline({name: r}), default=_json_default)[:3000], flush=True)
        torch.cuda.empty_cache()
        return result

    res = attempt(
        TEXT,
        lambda: track_video(demo, gt.frames, preset=PRESET, verbose=True),
        text_metrics,
    )
    if res is not None:
        text = Volume(res.labels)
    del res

    for name, (t, kw) in CLICK_RUNS.items():
        _, ids = click_set(gt, name)
        clicks = make_clicks(gt, t, ids)
        np.savetxt(
            out / f"{name}_clicks.csv",
            clicks,
            fmt="%d",
            delimiter=",",
            header="cell,frame,y,x,label",
            comments="",
        )
        print(f"{name}: {len(clicks)} clicks on frame {t}", flush=True)
        attempt(
            name,
            lambda c=clicks, k=kw: track_video(
                demo, gt.frames, points=c, cell_diameter=DIAM, verbose=True, **k
            ),
            lambda result, c=clicks, n=name: evaluate_click_run(
                gt, n, c, result.labels, result.prompt_labels, result.report, text
            ),
        )
    return runs


def rescore(gt: GT, out: Path, meta: dict) -> dict:
    """Metrics again from the saved labels and reports in `out` (no model)."""
    runs = {}
    old = {}
    for name in [TEXT, *CLICK_RUNS]:
        p = out / f"{name}.json"
        old[name] = json.loads(p.read_text()) if p.exists() else {"ok": False}
    text = None
    if (out / f"{TEXT}_labels.npz").exists():
        text = Volume(np.load(out / f"{TEXT}_labels.npz")["labels"])
    runs[TEXT] = old[TEXT]
    for name in CLICK_RUNS:
        r = runs[name] = {
            k: v for k, v in old[name].items() if k not in ("metrics", "metrics_error")
        }
        lp, rp, cp = (
            out / f"{name}{s}" for s in ("_labels.npz", "_report.json", "_clicks.csv")
        )
        if not (lp.exists() and rp.exists() and cp.exists()):
            continue
        report = json.loads(rp.read_text())
        clicks = np.loadtxt(cp, delimiter=",", skiprows=1, ndmin=2)
        pl = {int(c): v["labels"] for c, v in report["prompts"]["per_cell"].items()}
        try:
            r["metrics"] = evaluate_click_run(
                gt, name, clicks, np.load(lp)["labels"], pl, report, text
            )
        except Exception as e:
            r["metrics_error"] = f"{type(e).__name__}: {e}"
            r["metrics_traceback"] = traceback.format_exc()[-6000:]
            print(r["metrics_traceback"], flush=True)
        dump(out / f"{name}.json", r)
    write_summary(out, runs, meta)
    return runs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--seq", default="01")
    ap.add_argument("--weights", help="detector checkpoint")
    ap.add_argument("--backbone-ckpt")
    ap.add_argument("--tracker-ckpt")
    ap.add_argument("--commit", default="?")
    ap.add_argument("--code", default=None, help="checkout cellsam3 must import from")
    ap.add_argument("--rescore", action="store_true", help="metrics from OUT, no model")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    import cellsam3

    meta = {
        "commit": args.commit,
        "cellsam3_file": cellsam3.__file__,
        "data": str(args.data / args.seq),
        "diameter": DIAM,
        "argv": sys.argv,
        "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    if args.code and not str(Path(cellsam3.__file__).resolve()).startswith(
        str(Path(args.code).resolve())
    ):
        meta["code_mismatch"] = (
            f"cellsam3 imports from {cellsam3.__file__}, not {args.code}"
        )
        print(meta["code_mismatch"], flush=True)
        dump(args.out / "summary.json", meta)
        return 2
    print(f"cellsam3 from {cellsam3.__file__}  commit {args.commit}", flush=True)

    t0 = time.time()
    gt = GT(args.data, args.seq)
    meta["gt"] = {
        "frames": gt.T,
        "shape": list(gt.frames[0].shape),
        "gt_tracks": len(gt.life),
        "load_seconds": round(time.time() - t0, 1),
    }
    print(f"GT loaded: {meta['gt']}", flush=True)
    if args.rescore:
        runs = rescore(gt, args.out, meta)
    else:
        if not (args.weights and args.backbone_ckpt and args.tracker_ckpt):
            ap.error("--weights, --backbone-ckpt and --tracker-ckpt are required")
        runs = run_all(args, gt, args.out, meta)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    write_summary(args.out, runs, meta)
    g = gates(runs)
    print("GATES " + json.dumps(g), flush=True)
    return 0 if g["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
