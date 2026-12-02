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

    python scripts/verify_point_prompts.py OUT --weights D [--backbone-ckpt B] --tracker-ckpt T
    python scripts/verify_point_prompts.py OUT --rescore   # metrics again from OUT, no GPU

`--pr 2`: the gate for text tracking plus clicks (spec "Real-model gate (PR 2)"), one model
load, four runs in this order (run A's clicks come from run 0's output):

  run0_text     as above
  run0b_text    run 0 again in the same process: the determinism control of the
                untouched-track check (recorded, not gated)
  runA_missed   track_video(..., preset="Fluo-N2DL-HeLa", text_prompt="nuclear", points=P,
                detect=True). P: one click on each GT cell that run 0 misses (no run-0 label
                covers >= 50% of its TRA marker on some frame), on its first missed frame; if
                fewer than 3 cells are missed, the 3 cells with the lowest run-0 fraction, each
                on its first missed frame, else on its first frame. Plus one click on frame 0
                on each of the 10 lowest GT ids that run 0 finds on frame 0, that are not in
                the first group and that are not a GT ancestor of a cell in it. The choice is
                in runA_missed_selection.json.
  runB_f45      the same call with run 3's clicks (frame 45, GT ids alive from before frame 35
                to after frame 55), where click-only tracking let a mask grow over a sister

The preset gives run A and B the same config as run 0 (diameter 23.3, prompt "nuclear"), so
the text part of each run is run 0's. Metrics per click run: the PR 1 metrics, plus
n_pixel_merges (each (frame, label) where one output label covers >= 50% of the TRA markers of
two GT cells, clicked or not), the merge counters (report["prompts"]["merge"]), the missed
group's cover on its click frames (run A), and `untouched`: the run-0 labels that no clicked
cell's mask (the pixels of the clicked cells' labels in the run) overlaps on any frame, and
whether each one has the same masks in the run under one label (IoU 1.0 on every frame). With
`--compare PR1_OUT` (a PR 1 output folder), each clicked cell's frac and IoU are also set
against PR 1's run with the same click (run A's frame-0 clicks: run 1; run B: run 3).
Recorded, not gated (spec amendment after the Task 8 review):
  missed_group               per missed cell also its GT birth frame and mother, whether it
                             is clicked on its birth frame (a GT track that starts after frame
                             0), and when it is not covered on its click frame, the label with
                             the most of its marker (`holder`: its share, its clicked cell, the
                             GT cells it is on)
  neighbour_losses           cell-frames of unclicked GT cells that run 0 covers and the run
                             does not, the worst cells first, with the holder of each one
  clicked_label_on_other_cell  each (frame, clicked cell, other GT cell) where the clicked
                             cell's label covers >= 50% of the other cell's TRA marker, on any
                             frame (also outside the clicked cell's GT life)
  new_pixel_merges_vs_run0   the (frame, GT pair) merges that run 0 does not have, and the
                             other way (the gate compares counts only)
  run0b vs_run0              untouched_tracks(run 0, run 0b, no clicks): how many run-0 tracks
                             come back identical; a run-A track that run 0b also changes
                             (`n_changed_also_in_run0b`) changed without a click

Gate (PR 2): runs 0, A and B complete; every clicked cell has a label (A, B); run A every
clicked missed cell is covered by its own labels on its click frame; runs A and B have no more
pixel merges than run 0; run A every untouched run-0 track has the same masks.

    python scripts/verify_point_prompts.py OUT --pr 2 --compare PR1_OUT --weights D ...
    python scripts/verify_point_prompts.py OUT --pr 2 --compare PR1_OUT --rescore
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

# PR 2: text tracking plus clicks (detect=True)
# run 0 again, in the same process: the determinism control of the untouched-track check
TEXT_B = "run0b_text"
RUN_A, RUN_B = "runA_missed", "runB_f45"
PR2_RUNS = (RUN_A, RUN_B)
PR1_RUN_OF = {RUN_A: "run1_f0", RUN_B: "run3_f45"}  # the PR 1 run with the same clicks
N_FOUND = 10  # run A: cells that run 0 finds on frame 0, clicked too
MIN_MISSED = 3  # run A: fewer missed cells -> the cells with the lowest run-0 fraction
TEXT_KEYS = ("n_tracks", "seconds", "fit_levers", "capped_windows")
N_WORST = 20  # neighbour losses: the cells listed, most lost frames first
N_LIST = 200  # longest list of frame entries kept in a run's metrics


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
        self.life, self.parent = {}, {}  # parent 0: no GT mother
        for line in (root / f"{seq}_GT/TRA/man_track.txt").read_text().splitlines():
            if line.strip():
                i, b, e, p = map(int, line.split())
                self.life[i] = (b, e)
                self.parent[i] = p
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

    def ancestors(self, gid: int) -> list[int]:
        """The GT mother of `gid`, her mother, and so on."""
        out, p = [], self.parent.get(gid, 0)
        while p and p not in out:
            out.append(p)
            p = self.parent.get(p, 0)
        return out

    def relation(self, gid: int, other: int) -> str:
        """`other` seen from `gid`: descendant, ancestor, sister (same GT mother) or other."""
        if gid in self.ancestors(other):
            return "descendant"
        if other in self.ancestors(gid):
            return "ancestor"
        p = self.parent.get(gid, 0)
        return "sister" if p and p == self.parent.get(other, 0) else "other"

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
    """Metrics of one click run; `text` is the text run's Volume or None.

    A cell's click frame is the first frame of its clicks (PR 1 runs click one frame).
    """
    t_of = {}
    for c, t in clicks[:, :2].astype(int).tolist():
        t_of[c] = min(t_of.get(c, t), t)
    cells = sorted(t_of)
    click_frames = sorted(set(t_of.values()))
    vol = Volume(labels)
    pl = {int(c): [int(x) for x in v] for c, v in prompt_labels.items()}
    per_cell_rep = {int(c): v for c, v in report["prompts"]["per_cell"].items()}

    per, per_text, extra = {}, {}, {}
    for c in cells:
        labs = pl.get(c, [])
        t_click = t_of[c]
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
            "click_frame": t_click,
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
        "click_frame": click_frames[0] if len(click_frames) == 1 else None,
        "click_frames": click_frames,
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


def save_clicks(out: Path, name: str, clicks: np.ndarray) -> None:
    np.savetxt(
        out / f"{name}_clicks.csv",
        clicks,
        fmt="%d",
        delimiter=",",
        header="cell,frame,y,x,label",
        comments="",
    )


# --- PR 2: text tracking plus clicks -------------------------------------------------------


def text_cover(gt: GT, labels: np.ndarray) -> dict:
    """Per GT cell with a marker: `{first_frame, alive, missed}`, where `missed` lists the frames
    on which no single label of `labels` covers >= COVER of its TRA marker."""
    out = {}
    for g, (b, e) in sorted(gt.life.items()):
        alive, missed = [], []
        for t in range(b, e + 1):
            sl = gt.box(g, t)
            if sl is None:
                continue
            alive.append(t)
            v = labels[t][sl][gt.tra[t][sl] == g]
            v = v[v > 0].astype(np.int64)
            if not v.size or np.bincount(v).max() < COVER * gt.tra_area[t][g]:
                missed.append(t)
        if alive:
            out[g] = {"first_frame": alive[0], "alive": len(alive), "missed": missed}
    return out


def select_run_a(gt: GT, cover: dict) -> dict:
    """Run A's cells from run 0's cover: `missed` ([cell, click frame]) and `found` (cells).

    Spec: click each cell that run 0 misses on some frame, once, on its first missed frame. If
    fewer than MIN_MISSED cells are missed, record it (`fallback`) and take the MIN_MISSED cells
    with the lowest run-0 fraction (ties: lower id), each on its first missed frame, else on
    its first frame (frame 0 for a cell alive there). Then N_FOUND cells that run 0 finds on
    frame 0: the lowest GT ids with a marker on frame 0 that run 0 covers there, not in the
    first group (one click per cell) and not a GT ancestor of a cell in it (spec amendment:
    a mother tracked from frame 0 and her clicked daughter meet at the division, so a merge
    error there would count against a found cell that the text run had right).
    """
    missed = [(g, v["missed"][0]) for g, v in sorted(cover.items()) if v["missed"]]
    sel = {"n_missed_any_frame": len(missed), "fallback": len(missed) < MIN_MISSED}
    if sel["fallback"]:
        low = sorted(
            cover, key=lambda g: (1 - len(cover[g]["missed"]) / cover[g]["alive"], g)
        )
        missed = [
            (
                g,
                cover[g]["missed"][0]
                if cover[g]["missed"]
                else cover[g]["first_frame"],
            )
            for g in low[:MIN_MISSED]
        ]
    taken = {g for g, _ in missed}
    anc = {a for g, _ in missed for a in gt.ancestors(g)}
    on0 = [
        g
        for g in gt.ids_on(0)
        if g not in taken and g in cover and 0 not in cover[g]["missed"]
    ]
    found = [g for g in on0 if g not in anc][:N_FOUND]
    sel.update(
        {
            "missed": [[g, t] for g, t in missed],
            "found": found,
            "n_found_short": N_FOUND - len(found),
            "ancestors_left_out": [g for g in on0 if g in anc],
        }
    )
    return sel


def selection_clicks(gt: GT, sel: dict) -> np.ndarray:
    """(N, 5) clicks of run A: the missed group on their frames, the found group on frame 0."""
    pairs = [(g, t) for g, t in sel["missed"]] + [(g, 0) for g in sel["found"]]
    rows = sorted((g, t, *gt.interior_point(g, t), 1) for g, t in pairs)
    return np.asarray(rows, dtype=np.float64).reshape(-1, 5)


def run0_gt_metrics(gt: GT, labels: np.ndarray) -> dict:
    """Run 0 against GT: its pixel merges and the cells it misses."""
    merges = merged_label_frames(gt, labels, sorted(gt.life))
    cover = text_cover(gt, labels)
    missed = {g: v["missed"] for g, v in cover.items() if v["missed"]}
    return {
        "n_pixel_merges": len(merges),
        "pixel_merges": merges[:100],
        "gt_cells": len(cover),
        "gt_cell_frames": sum(v["alive"] for v in cover.values()),
        "gt_cells_missed_on_a_frame": len(missed),
        "gt_cell_frames_missed": sum(len(v) for v in missed.values()),
        "missed_frames": missed,
    }


def own_cover(gt: GT, vol: Volume, gid: int, t: int, labs) -> float:
    """Fraction of TRA marker `gid` on frame `t` under the labels `labs` (0 when absent)."""
    sl = gt.box(gid, t)
    if sl is None or not labs:
        return 0.0
    mk = gt.tra[t][sl] == gid
    return float((vol.mask(t, labs, sl) & mk).sum() / mk.sum())


def label_owner(prompt_labels: dict) -> dict:
    """Output label -> the clicked cells whose `prompt_labels` hold it."""
    owner = {}
    for c, labs in prompt_labels.items():
        for lab in labs:
            owner.setdefault(int(lab), []).append(int(c))
    return owner


def marker_holder(gt: GT, vol: Volume, gid: int, t: int, owner: dict) -> dict:
    """The output label with the most pixels of TRA marker `gid` on frame `t`.

    `frac` is its share of the marker, `clicked` the clicked cells it belongs to ([] for a
    text-path label), `on_gt` the GT cells whose markers it covers the most of there, as
    [GT id, share], largest share first, at most 3 (the cells the label is on). `label` is
    None when no label touches the marker.
    """
    sl = gt.box(gid, t)
    v = vol.labels[t][sl][gt.tra[t][sl] == gid].astype(np.int64)
    n = np.bincount(v[v > 0])
    if not n.any():
        return {"label": None, "frac": 0.0, "clicked": [], "on_gt": []}
    lab = int(n.argmax())
    lsl = vol.pred_box(t, [lab])
    w = gt.tra[t][lsl][vol.labels[t][lsl] == lab]
    k = np.bincount(w[w > 0], minlength=1)
    share = k / np.maximum(gt.tra_area[t][: len(k)], 1)
    top = sorted(np.nonzero(k)[0].tolist(), key=lambda g: (-share[g], g))[:3]
    return {
        "label": lab,
        "frac": _rnd(n[lab] / v.size),
        "clicked": owner.get(lab, []),
        "on_gt": [[g, _rnd(share[g])] for g in top],
    }


def neighbour_losses(gt: GT, vol: Volume, cover0: dict, cells, owner: dict) -> dict:
    """Cell-frames of unclicked GT cells that run 0 covers and this run does not.

    `cover0` is run 0's `text_cover`, `cells` the clicked cells. Per lost cell-frame the
    holder of the cell's marker says where it went: a clicked cell's label (`under_clicked`,
    per clicked cell), a text-path label that covers less than COVER of it, or no label.
    `n_cell_frames_gained` counts the other way (run 0 misses, this run covers).
    """
    cover = text_cover(gt, vol.labels)
    rows, gained = [], 0
    for g, v in cover.items():
        if g in cells or g not in cover0:
            continue
        miss0 = set(cover0[g]["missed"])
        gained += len(miss0 - set(v["missed"]))
        frames = [t for t in v["missed"] if t not in miss0]
        if not frames:
            continue
        under, n_clicked, text, none = {}, 0, 0, 0
        for t in frames:
            h = marker_holder(gt, vol, g, t, owner)
            n_clicked += bool(h["clicked"])
            text += h["label"] is not None and not h["clicked"]
            none += h["label"] is None
            for c in h["clicked"]:
                under[c] = under.get(c, 0) + 1
        rows.append(
            {
                "cell": g,
                "n_frames": len(frames),
                "frames": frames,
                "n_under_clicked_label": n_clicked,
                "under_clicked": dict(sorted(under.items())),
                "under_text_label": text,
                "no_label": none,
            }
        )
    rows.sort(key=lambda r: (-r["n_frames"], r["cell"]))
    return {
        "n_cells": len(rows),
        "n_cell_frames": sum(r["n_frames"] for r in rows),
        "n_cell_frames_under_clicked_label": sum(
            r["n_under_clicked_label"] for r in rows
        ),
        "n_cell_frames_gained": gained,
        "worst": rows[:N_WORST],
    }


def clicked_on_other_cells(gt: GT, labels: np.ndarray, owner: dict) -> dict:
    """Each `{frame, cell, other}` where a label of clicked cell `cell` covers >= COVER of the
    TRA marker of another GT cell, on any frame (`in_life`: inside the clicked cell's GT life).
    `rel` is `other` seen from `cell` (`GT.relation`): a mask that follows a cell into a
    daughter shows as "descendant", one that grows over a neighbour as "sister" or "other"."""
    labs = np.asarray(sorted(owner), dtype=np.int64)
    rows = []
    for t in range(gt.T):
        tra = gt.tra[t].ravel().astype(np.int64)
        lab = labels[t].ravel().astype(np.int64)
        on = (tra > 0) & np.isin(lab, labs)
        if not on.any():
            continue
        n = len(gt.tra_area[t])
        u, k = np.unique(lab[on] * n + tra[on], return_counts=True)
        for x, g, c in zip((u // n).tolist(), (u % n).tolist(), k.tolist()):
            if c < COVER * gt.tra_area[t][g]:
                continue
            for cell in owner[x]:
                if g != cell:
                    b, e = gt.life[cell]
                    rows.append(
                        {
                            "frame": t,
                            "cell": cell,
                            "other": g,
                            "in_life": b <= t <= e,
                            "rel": gt.relation(cell, g),
                        }
                    )
    by_rel = {}
    for r in rows:
        by_rel[r["rel"]] = by_rel.get(r["rel"], 0) + 1
    return {
        "n": len(rows),
        "n_in_life": sum(r["in_life"] for r in rows),
        "n_outside_life": sum(not r["in_life"] for r in rows),
        "by_rel": dict(sorted(by_rel.items())),
        "cells": sorted({r["cell"] for r in rows}),
        "entries": rows[:N_LIST],
    }


def merge_pairs(merges: list[dict]) -> dict:
    """(frame, cell a, cell b) -> label, for each pair of GT cells under one label."""
    out = {}
    for m in merges:
        cs = sorted(m["cells"])
        for i, a in enumerate(cs):
            for b in cs[i + 1 :]:
                out[(m["frame"], a, b)] = m["label"]
    return out


def new_merges(merges: list[dict], merges0: list[dict]) -> dict:
    """The (frame, GT pair) merges of a run that run 0 does not have, and the other way.

    The gate compares counts only, so a merge the clicks fix and one they make cancel there.
    """
    p, p0 = merge_pairs(merges), merge_pairs(merges0)
    new = [
        {"frame": t, "cells": [a, b], "label": p[(t, a, b)]}
        for t, a, b in sorted(set(p) - set(p0))
    ]
    gone = [
        {"frame": t, "cells": [a, b], "run0_label": p0[(t, a, b)]}
        for t, a, b in sorted(set(p0) - set(p))
    ]
    return {
        "n_new": len(new),
        "new": new[:N_LIST],
        "n_run0_only": len(gone),
        "run0_only": gone[:N_LIST],
    }


def text_repeat(lab0: np.ndarray, lab1: np.ndarray) -> dict:
    """Run 0b against run 0: `untouched_tracks` with no clicked label (every run-0 track must
    come back identical), plus the pixels that are foreground in one run only (a track that
    only run 0b has)."""
    u = untouched_tracks(lab0, lab1, [])
    u["n_foreground_pixels_differ"] = int(
        sum(int(((a > 0) != (b > 0)).sum()) for a, b in zip(lab0, lab1))
    )
    return u


def untouched_tracks(lab0: np.ndarray, lab1: np.ndarray, clicked) -> dict:
    """Run-0 tracks that no clicked mask touches, and whether `lab1` has each one unchanged.

    A run-0 label is touched when one of its pixels is, on the same frame, a pixel of one of
    the labels `clicked` in `lab1`. An untouched label is identical when one `lab1` label has
    exactly its pixels on every frame and no pixel on any other frame (IoU 1.0 on every frame
    of either; the label numbers can differ). Its partner is the `lab1` label with the most of
    its pixels on its first frame. A change shows as `iou_min` < 1 in `changed`: values just
    below 1 on many tracks point to a text path that is not deterministic, a frame range that
    differs points to a different bridge or split.
    """
    clicked = np.asarray(sorted(clicked), dtype=np.int64)
    n1 = int(lab1.max(initial=0)) + 1
    p0, p1 = {}, {}  # label -> {frame: {label of the other volume: pixels}}
    touched = set()
    for t in range(lab0.shape[0]):
        a = lab0[t].ravel().astype(np.int64)
        b = lab1[t].ravel().astype(np.int64)
        if clicked.size:
            touched.update(np.unique(a[np.isin(b, clicked)]).tolist())
        fg = (a > 0) | (b > 0)
        u, n = np.unique(a[fg] * n1 + b[fg], return_counts=True)
        for x, y, k in zip((u // n1).tolist(), (u % n1).tolist(), n.tolist()):
            if x:
                p0.setdefault(x, {}).setdefault(t, {})[y] = k
            if y:
                p1.setdefault(y, {}).setdefault(t, {})[x] = k
    touched.discard(0)
    untouched = sorted(set(p0) - touched)
    changed = []
    for x in untouched:
        fr = p0[x]
        t0 = min(fr)
        y = max(fr[t0].items(), key=lambda kv: (kv[1], -kv[0]))[0]
        fy = p1.get(y, {}) if y else {}
        bad = []
        for t in sorted(set(fr) | set(fy)):
            a0 = sum(fr.get(t, {}).values())
            a1 = sum(fy.get(t, {}).values())
            inter = fr.get(t, {}).get(y, 0) if y else 0
            if not (inter == a0 == a1):
                bad.append((t, inter / (a0 + a1 - inter)))
        if bad:
            changed.append(
                {
                    "run0_label": x,
                    "label": y,
                    "run0_frames": [t0, max(fr)],
                    "frames": [min(fy), max(fy)] if fy else None,
                    "n_bad_frames": len(bad),
                    "first_bad_frame": bad[0][0],
                    "iou_first_bad": _rnd(bad[0][1], 4),
                    "iou_min": _rnd(min(v for _, v in bad), 4),
                }
            )
    return {
        "n_run0_tracks": len(p0),
        "n_touched": len(touched & set(p0)),
        "n_untouched": len(untouched),
        "n_identical": len(untouched) - len(changed),
        "n_changed": len(changed),
        "n_changed_iou_min_ge_0.99": sum(c["iou_min"] >= 0.99 for c in changed),
        "changed_run0_labels": [c["run0_label"] for c in changed],
        "changed": changed[:50],
    }


def compare_pr1(compare: Path, name: str, clicks: np.ndarray, per: dict) -> dict:
    """This run's per-cell frac and IoU against PR 1's click-only run with the same click.

    The cells compared are those that PR 1's run (`PR1_RUN_OF`) clicked on the same frame at
    the same pixel: run A's frame-0 clicks against run 1, run B's against run 3.
    """
    pr1 = PR1_RUN_OF[name]
    mp, cp = compare / f"{pr1}.json", compare / f"{pr1}_clicks.csv"
    if not (mp.exists() and cp.exists()):
        return {"run": pr1, "error": f"missing {mp} or {cp}"}
    per1 = (json.loads(mp.read_text()).get("metrics") or {}).get("per_cell") or {}
    same = {
        int(r[0]): tuple(int(v) for v in r[1:4])
        for r in np.loadtxt(cp, delimiter=",", skiprows=1, ndmin=2)
    }
    rows = {}
    for r in clicks:
        c, v = int(r[0]), per1.get(str(int(r[0])))
        if v is None or same.get(c) != tuple(int(x) for x in r[1:4]):
            continue
        rows[c] = {
            "frac": per[c]["frac"],
            "pr1_frac": v["frac"],
            "iou_median": per[c]["iou_median"],
            "pr1_iou_median": v["iou_median"],
            "correct": per[c]["correct"],
            "pr1_correct": v["correct"],
        }
    vals = list(rows.values())

    def med(key):
        return _med([v[key] for v in vals if v[key] is not None])

    return {
        "run": pr1,
        "dir": str(compare),
        "n_cells": len(rows),
        "frac_median": med("frac"),
        "pr1_frac_median": med("pr1_frac"),
        "frac_mean": _mean([v["frac"] for v in vals if v["frac"] is not None]),
        "pr1_frac_mean": _mean(
            [v["pr1_frac"] for v in vals if v["pr1_frac"] is not None]
        ),
        "iou_median": med("iou_median"),
        "pr1_iou_median": med("pr1_iou_median"),
        "detect_better": sum(v["correct"] > v["pr1_correct"] for v in vals),
        "pr1_better": sum(v["correct"] < v["pr1_correct"] for v in vals),
        "tie": sum(v["correct"] == v["pr1_correct"] for v in vals),
        "per_cell": rows,
    }


def evaluate_detect_run(
    gt, name, clicks, labels, prompt_labels, report, text, sel, compare
) -> dict:
    """Metrics of one PR 2 run: `evaluate_click_run` plus the PR 2 gate numbers.

    `text` is run 0's Volume or None, `sel` run A's selection (None for run B), `compare` a
    PR 1 output folder or None.
    """
    m = evaluate_click_run(gt, name, clicks, labels, prompt_labels, report, text)
    vol = Volume(labels)
    pl = {int(c): [int(x) for x in v] for c, v in prompt_labels.items()}
    cells = sorted({int(c) for c in clicks[:, 0]})
    owner = label_owner({c: pl.get(c, []) for c in cells})
    merges = merged_label_frames(gt, labels, sorted(gt.life))
    m["n_pixel_merges"] = len(merges)
    m["pixel_merges"] = merges[:100]
    m["merge_counters"] = report["prompts"].get("merge")
    m["clicked_label_on_other_cell"] = clicked_on_other_cells(gt, labels, owner)
    if sel is not None:
        rows = []
        for g, t in sel["missed"]:
            f = own_cover(gt, vol, g, t, pl.get(g, []))
            b = gt.life[g][0]
            rows.append(
                {
                    "cell": g,
                    "frame": t,
                    "birth": b,
                    "parent": gt.parent.get(g, 0),
                    # a track that starts on frame 0 can be older than the movie
                    "click_on_birth_frame": t == b > 0,
                    "own_cover": _rnd(f),
                    "covered": f >= COVER,
                }
            )
            if f < COVER:
                rows[-1]["holder"] = marker_holder(gt, vol, g, t, owner)
        m["missed_group"] = rows
        m["n_missed_clicked"] = len(rows)
        m["n_missed_covered"] = sum(r["covered"] for r in rows)
        m["n_missed_click_on_birth_frame"] = sum(
            r["click_on_birth_frame"] for r in rows
        )
        anc = {a for g, _ in sel["missed"] for a in gt.ancestors(g)}
        m["selection"] = {
            k: sel[k] for k in ("n_missed_any_frame", "fallback", "n_found_short")
        }
        m["selection"]["n_found"] = len(sel["found"])
        # from the saved selection, so an output made before the rule shows the breach
        m["selection"]["found_ancestors_of_missed"] = [
            g for g in sel["found"] if g in anc
        ]
    if text is not None:
        cover = text_cover(gt, text.labels)
        for c in cells:
            v = cover.get(c)
            m["per_cell"][c]["run0_cover_frac"] = (
                _rnd(1 - len(v["missed"]) / v["alive"]) if v else None
            )
        if sel is not None:
            now = select_run_a(gt, cover)
            m["selection"]["matches_run0"] = (
                now["missed"] == sel["missed"] and now["found"] == sel["found"]
            )
        m["new_pixel_merges_vs_run0"] = new_merges(
            merges, merged_label_frames(gt, text.labels, sorted(gt.life))
        )
        m["neighbour_losses"] = neighbour_losses(gt, vol, cover, set(cells), owner)
        clicked = {lab for c in cells for lab in pl.get(c, [])}
        m["untouched"] = untouched_tracks(text.labels, labels, clicked)
    if compare is not None:
        m["pr1"] = compare_pr1(compare, name, clicks, m["per_cell"])
    return m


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


def gates_pr2(runs: dict) -> dict:
    """The checks of the spec's "Real-model gate (PR 2)", as booleans, `all_pass` last."""

    def m(name):
        return (runs.get(name) or {}).get("metrics") or {}

    def ok(name):
        return bool((runs.get(name) or {}).get("ok")) and bool(m(name))

    a, u = m(RUN_A), m(RUN_A).get("untouched") or {}
    merges0 = m(TEXT).get("n_pixel_merges")
    g = {
        "runs_0_A_B_completed": all(ok(n) for n in (TEXT, *PR2_RUNS)),
        "every_clicked_cell_has_a_label": all(
            ok(n) and m(n)["n_with_labels"] == m(n)["n_cells_clicked"] for n in PR2_RUNS
        ),
        "runA_every_missed_cell_covered_on_its_click_frame": (
            ok(RUN_A)
            and a.get("n_missed_clicked", 0) > 0
            and a["n_missed_covered"] == a["n_missed_clicked"]
        ),
        "runs_A_B_pixel_merges_le_run0": ok(TEXT)
        and merges0 is not None
        and all(ok(n) and m(n)["n_pixel_merges"] <= merges0 for n in PR2_RUNS),
        "runA_untouched_run0_tracks_identical": (
            ok(RUN_A)
            and u.get("n_untouched", 0) > 0
            and u["n_identical"] == u["n_untouched"]
        ),
    }
    g["all_pass"] = all(g.values())
    return g


def headline_pr2(runs: dict) -> dict:
    out = {}
    rep = ((runs.get(TEXT_B) or {}).get("metrics") or {}).get("vs_run0")
    for name, r in runs.items():
        m = r.get("metrics") or {}
        h = out[name] = {
            "ok": r.get("ok"),
            "error": r.get("error"),
            "metrics_error": r.get("metrics_error"),
            "seconds_wall": r.get("seconds_wall"),
            "peak_gib": r.get("peak_gib"),
            "n_pixel_merges": m.get("n_pixel_merges"),
        }
        if name == TEXT_B:
            v = m.get("vs_run0") or {}
            h.pop("n_pixel_merges")
            h["n_tracks"] = m.get("n_tracks")
            h["vs_run0"] = {
                k: v.get(k)
                for k in (
                    "n_run0_tracks",
                    "n_identical",
                    "n_changed",
                    "n_changed_iou_min_ge_0.99",
                    "n_foreground_pixels_differ",
                )
            }
            continue
        if name == TEXT:
            h.update(
                {
                    k: m.get(k)
                    for k in (
                        "n_tracks",
                        "gt_cells",
                        "gt_cells_missed_on_a_frame",
                        "gt_cell_frames_missed",
                        "fit_levers",
                        "seconds",
                    )
                }
            )
            continue
        s, ts = m.get("summary") or {}, m.get("text_summary") or {}
        u, p, mc = m.get("untouched") or {}, m.get("pr1") or {}, m.get("merge_counters")
        nm, nl = m.get("new_pixel_merges_vs_run0"), m.get("neighbour_losses")
        oc = m.get("clicked_label_on_other_cell")
        h.update(
            {
                "new_pixel_merges_vs_run0": (
                    None
                    if nm is None
                    else {
                        "n_new": nm["n_new"],
                        "new": nm["new"][:20],
                        "n_run0_only": nm["n_run0_only"],
                    }
                ),
                "n_cells_clicked": m.get("n_cells_clicked"),
                "n_with_labels": m.get("n_with_labels"),
                "selection": m.get("selection"),
                "n_missed_clicked": m.get("n_missed_clicked"),
                "n_missed_covered": m.get("n_missed_covered"),
                "n_missed_click_on_birth_frame": m.get("n_missed_click_on_birth_frame"),
                "missed_uncovered": (
                    None
                    if "missed_group" not in m
                    else [r for r in m["missed_group"] if not r["covered"]]
                ),
                "untouched": {
                    **{
                        k: u.get(k)
                        for k in (
                            "n_run0_tracks",
                            "n_untouched",
                            "n_identical",
                            "n_changed_iou_min_ge_0.99",
                        )
                    },
                    # a track that run 0b changes too changed without any click
                    "n_changed_also_in_run0b": (
                        None
                        if rep is None or not u
                        else len(
                            set(u.get("changed_run0_labels", []))
                            & set(rep.get("changed_run0_labels", []))
                        )
                    ),
                },
                "neighbour_losses": (
                    None
                    if nl is None
                    else {
                        **{k: v for k, v in nl.items() if k != "worst"},
                        "worst": [[w["cell"], w["n_frames"]] for w in nl["worst"][:5]],
                    }
                ),
                "clicked_label_on_other_cell": (
                    None
                    if oc is None
                    else {k: v for k, v in oc.items() if k not in ("entries", "cells")}
                ),
                "frac_median": s.get("frac_median"),
                "frac_mean": s.get("frac_mean"),
                "iou_median": s.get("iou_median"),
                "click_frame_iou_median": s.get("click_frame_iou_median"),
                "run0_frac_median": ts.get("frac_median"),
                "run0_frac_mean": ts.get("frac_mean"),
                "run0_iou_median": ts.get("iou_median"),
                "head_to_head_vs_run0": m.get("head_to_head"),
                "pr1": {k: v for k, v in p.items() if k != "per_cell"} or None,
                # handed_over and cells_added as counts here; the lists are in <run>.json
                "merge_counters": (
                    None
                    if mc is None
                    else {
                        k: len(v) if isinstance(v, (list, dict)) else v
                        for k, v in mc.items()
                    }
                ),
                "n_merged_label_frames_clicked": m.get("n_merged_label_frames"),
                "fit_levers": m.get("fit_levers"),
                "oom_retries": m.get("oom_retries"),
                "seconds": m.get("seconds"),
            }
        )
    return out


def write_summary(out: Path, runs: dict, meta: dict) -> None:
    pr2 = meta.get("pr") == 2
    dump(
        out / "summary.json",
        {
            **meta,
            "gates": gates_pr2(runs) if pr2 else gates(runs),
            "runs": headline_pr2(runs) if pr2 else headline(runs),
        },
    )


def text_metrics(result) -> dict:
    rep = result.report
    return {
        "n_tracks": int(result.n_tracks),
        "seconds": rep.get("seconds"),
        "fit_levers": (rep.get("fit") or {}).get("levers"),
        "capped_windows": rep.get("capped_windows"),
    }


def pr2_runs(attempt, runs, demo, gt, out, meta, text, compare) -> None:
    """Runs 0b, A and B (`--pr 2`) after run 0; `text` is run 0's Volume, None when it
    failed. A failure while making a run's clicks is recorded as that run's error, and the
    next run still goes."""
    from cellsam3.video import track_video

    if text is None:
        for name in (TEXT_B, RUN_A):
            runs[name] = {"ok": False, "error": "not run: it needs run 0's output"}
            dump(out / f"{name}.json", runs[name])
    else:
        res = attempt(
            TEXT_B,
            lambda: track_video(
                demo, gt.frames, preset=PRESET, objects=False, verbose=True
            ),
            lambda result: {
                **text_metrics(result),
                "vs_run0": text_repeat(text.labels, result.labels),
            },
        )
        del res

    def plan_a():
        sel = select_run_a(gt, text_cover(gt, text.labels))
        dump(out / f"{RUN_A}_selection.json", sel)
        print(
            f"{RUN_A}: {len(sel['missed'])} missed cells"
            + (" (fallback: lowest run-0 fraction)" if sel["fallback"] else "")
            + f" on frames {sorted({t for _, t in sel['missed']})}, "
            f"{len(sel['found'])} found cells on frame 0, GT ancestors of missed "
            f"cells left out {sel['ancestors_left_out']}",
            flush=True,
        )
        return selection_clicks(gt, sel), sel

    def plan_b():
        t_b, ids_b = click_set(gt, "run3_f45")
        return make_clicks(gt, t_b, ids_b), None

    plans = {}
    for name, make in ((RUN_A, plan_a), (RUN_B, plan_b)):
        if name == RUN_A and text is None:
            continue
        try:
            plans[name] = make()
        except Exception as e:
            runs[name] = {
                "ok": False,
                "error": f"making the clicks: {type(e).__name__}: {e}",
                "traceback": traceback.format_exc()[-6000:],
            }
            print(runs[name]["traceback"], flush=True)
            dump(out / f"{name}.json", runs[name])
            write_summary(out, runs, meta)
    for name, (clicks, sel) in plans.items():
        save_clicks(out, name, clicks)
        print(f"{name}: {len(clicks)} clicks", flush=True)
        attempt(
            name,
            lambda c=clicks: track_video(
                demo,
                gt.frames,
                preset=PRESET,
                text_prompt="nuclear",
                points=c,
                detect=True,
                verbose=True,
            ),
            lambda result, c=clicks, n=name, s=sel: evaluate_detect_run(
                gt,
                n,
                c,
                result.labels,
                result.prompt_labels,
                result.report,
                text,
                s,
                compare,
            ),
        )
    write_summary(out, runs, meta)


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
    pr2, compare = meta.get("pr") == 2, args.compare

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
        head = headline_pr2 if pr2 else headline
        print(json.dumps(head({name: r}), default=_json_default)[:3000], flush=True)
        torch.cuda.empty_cache()
        return result

    res = attempt(
        TEXT,
        lambda: track_video(
            demo, gt.frames, preset=PRESET, objects=False, verbose=True
        ),
        (
            (
                lambda result: {
                    **text_metrics(result),
                    **run0_gt_metrics(gt, result.labels),
                }
            )
            if pr2
            else text_metrics
        ),
    )
    if res is not None:
        text = Volume(res.labels)
    del res

    if pr2:
        pr2_runs(attempt, runs, demo, gt, out, meta, text, compare)
        return runs

    for name, (t, kw) in CLICK_RUNS.items():
        _, ids = click_set(gt, name)
        clicks = make_clicks(gt, t, ids)
        save_clicks(out, name, clicks)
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


def rescore_pr2(gt: GT, out: Path, meta: dict, compare) -> dict:
    """`--pr 2` metrics again from the saved labels, reports, clicks and run A's selection.

    An output made before run 0b was added has no run 0b: it is recorded as missing (it is
    not gated), and the other numbers are made as usual.
    """
    runs, old = {}, {}
    for name in (TEXT, TEXT_B, *PR2_RUNS):
        p = out / f"{name}.json"
        old[name] = json.loads(p.read_text()) if p.exists() else {"ok": False}
        runs[name] = {
            k: v for k, v in old[name].items() if k not in ("metrics", "metrics_error")
        }
    if not (out / f"{TEXT_B}.json").exists():
        runs[TEXT_B]["error"] = "missing: this output has no run 0b"

    def score(name, fn):
        try:
            runs[name]["metrics"] = fn()
        except Exception as e:
            runs[name]["metrics_error"] = f"{type(e).__name__}: {e}"
            runs[name]["metrics_traceback"] = traceback.format_exc()[-6000:]
            print(runs[name]["metrics_traceback"], flush=True)
        dump(out / f"{name}.json", runs[name])

    text = None
    if (out / f"{TEXT}_labels.npz").exists():
        text = Volume(np.load(out / f"{TEXT}_labels.npz")["labels"])
        kept = {
            k: v for k, v in (old[TEXT].get("metrics") or {}).items() if k in TEXT_KEYS
        }
        score(TEXT, lambda: {**kept, **run0_gt_metrics(gt, text.labels)})
        bp = out / f"{TEXT_B}_labels.npz"
        if bp.exists():
            kept_b = {
                k: v
                for k, v in (old[TEXT_B].get("metrics") or {}).items()
                if k in TEXT_KEYS
            }
            score(
                TEXT_B,
                lambda: {
                    **kept_b,
                    "vs_run0": text_repeat(text.labels, np.load(bp)["labels"]),
                },
            )
    for name in PR2_RUNS:
        lp, rp, cp = (
            out / f"{name}{s}" for s in ("_labels.npz", "_report.json", "_clicks.csv")
        )
        sp = out / f"{RUN_A}_selection.json"
        if not (lp.exists() and rp.exists() and cp.exists()) or (
            name == RUN_A and not sp.exists()
        ):
            continue
        report = json.loads(rp.read_text())
        clicks = np.loadtxt(cp, delimiter=",", skiprows=1, ndmin=2)
        pl = {int(c): v["labels"] for c, v in report["prompts"]["per_cell"].items()}
        sel = json.loads(sp.read_text()) if name == RUN_A else None
        score(
            name,
            lambda n=name, c=clicks, p=pl, r=report, s=sel, f=lp: evaluate_detect_run(
                gt, n, c, np.load(f)["labels"], p, r, text, s, compare
            ),
        )
    write_summary(out, runs, meta)
    return runs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--seq", default="01")
    ap.add_argument(
        "--weights",
        default="video",
        help="assembled video or detector checkpoint (default: 'video')",
    )
    ap.add_argument(
        "--backbone-ckpt",
        default=None,
        help="optional: the strict load of --weights overwrites it",
    )
    ap.add_argument(
        "--tracker-ckpt",
        default=None,
        help="optional stock SAM 3.1 tracker checkpoint (only for bare image-format --weights)",
    )
    ap.add_argument("--commit", default="?")
    ap.add_argument("--code", default=None, help="checkout cellsam3 must import from")
    ap.add_argument("--rescore", action="store_true", help="metrics from OUT, no model")
    ap.add_argument(
        "--pr",
        type=int,
        choices=(1, 2),
        default=1,
        help="1: click-only gate (default); 2: text tracking plus clicks (detect=True)",
    )
    ap.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="--pr 2: a PR 1 output folder; per-cell numbers against its runs 1 and 3",
    )
    args = ap.parse_args(argv)
    if args.compare is not None and args.pr != 2:
        ap.error("--compare needs --pr 2")
    args.out.mkdir(parents=True, exist_ok=True)

    import cellsam3

    meta = {
        "pr": args.pr,
        "compare": None if args.compare is None else str(args.compare),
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
        runs = (
            rescore_pr2(gt, args.out, meta, args.compare)
            if args.pr == 2
            else rescore(gt, args.out, meta)
        )
    else:
        if not args.weights:
            ap.error("--weights is required")
        runs = run_all(args, gt, args.out, meta)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    write_summary(args.out, runs, meta)
    g = gates_pr2(runs) if args.pr == 2 else gates(runs)
    print("GATES " + json.dumps(g), flush=True)
    return 0 if g["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
