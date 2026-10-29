"""Throwaway spike: can the deployed SAM 3.1 model track cells from point prompts alone?

Answers, on one window of Fluo-N2DL-HeLa/01:
  R1  points on a fresh state (no text prompt): does add_prompt + propagate run?
  R2  partial propagation with no full pass first: does it yield masks?
  XY  point order: (x, y) or (y, x)?
  BW  a click on a middle frame, then reverse=True: do earlier frames get masks?
  Q   quality vs GT, against text-mode tracking of the same cells (track_window).
"""

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
D = Path("/resnick/groups/vanvalenlab/etsou/datasets/ctc/Fluo-N2DL-HeLa")
M = Path("/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill")
G = Path("/resnick/groups/vanvalenlab/etsou")
SEQ = "01"
DIAM = 23.3
MARGIN = DIAM / 2

R = {"steps": {}}


def save():
    (OUT / "spike.json").write_text(json.dumps(R, indent=2, default=str))


def step(name):
    def deco(fn):
        def run(*a, **k):
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            try:
                res = fn(*a, **k)
                R["steps"][name] = {"ok": True, **(res or {})}
            except Exception as e:
                R["steps"][name] = {
                    "ok": False,
                    "error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc()[-4000:],
                }
                res = None
            R["steps"][name]["seconds"] = round(time.time() - t0, 1)
            R["steps"][name]["peak_gib"] = round(
                torch.cuda.max_memory_allocated() / 2**30, 1
            )
            print(
                name,
                json.dumps(
                    {k: v for k, v in R["steps"][name].items() if k != "traceback"},
                    default=str,
                )[:1500],
                flush=True,
            )
            save()
            return res

        return run

    return deco


from cellsam3.video import load_video_model
from cellsam3.video.config import preset
from cellsam3.video.frames import preprocess_grays, read_raw, to_gray01
from cellsam3.video.sequence import prepare_model
from cellsam3.video.window import plan_windows, read
from cellsam3.video.windowtrack import track_window

paths = sorted((D / SEQ).glob("t*.tif"))
raw = [read_raw(p) for p in paths]
T = len(raw)
tra = np.stack([read_raw(D / f"{SEQ}_GT/TRA/man_track{t:03d}.tif") for t in range(T)])
st = np.stack([read_raw(D / f"{SEQ}_ST/SEG/man_seg{t:03d}.tif") for t in range(T)])
life = {}
for line in (D / f"{SEQ}_GT/TRA/man_track.txt").read_text().split("\n"):
    if line.strip():
        i, b, e, p = map(int, line.split())
        life[i] = (b, e, p)
H, W = raw[0].shape
prepared = preprocess_grays([to_gray01(f) for f in raw])
cfg = preset("Fluo-N2DL-HeLa")
plan = plan_windows(H, W, DIAM, target=cfg.target, overlap=cfg.overlap)
side = plan.side
R["plan"] = {"H": H, "W": W, "side": side, "n_windows": plan.n_windows}


def interior_point(mask):
    """(y, x) of the pixel farthest from the mask's edge."""
    dt = ndimage.distance_transform_edt(mask)
    y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
    return int(y), int(x)


def clicks_in(win, t):
    """{gt_id: (wy, wx)} for GT cells on frame t whose interior point is >= MARGIN inside win."""
    out = {}
    for gid in np.unique(tra[t]):
        if gid == 0:
            continue
        y, x = interior_point(tra[t] == gid)
        wy, wx = y - win.y, x - win.x
        if MARGIN <= wy < side - MARGIN and MARGIN <= wx < side - MARGIN:
            out[int(gid)] = (wy, wx)
    return out


# the window with the most clickable cells on frame 0
best = max(range(plan.n_windows), key=lambda i: len(clicks_in(plan.windows[i], 0)))
win = plan.windows[best]
R["window"] = {"index": best, **win.to_dict()}
tra_w = np.stack([read(tra[t], win) for t in range(T)])
st_w = np.stack([read(st[t], win) for t in range(T)])
pils = [Image.fromarray(read(f, win)) for f in prepared]

t0 = time.time()
demo = load_video_model(
    detector=str(M / "ckpt_final_step03500.pt"),
    backbone=str(M / "experiments/retrain_cont_final/soup_15_34.pt"),
    tracker=str(G / "hf_cache/sam3.1_multiplex.pt"),
)
prepare_model(demo, cfg)
demo.max_num_objects = int(cfg.max_num_objects)
R["load_seconds"] = round(time.time() - t0, 1)
save()


def score(gid, pred_of_t, frames):
    """Per-cell metrics over `frames` where its GT marker is mostly inside the window."""
    n_alive = n_present = n_correct = 0
    ious, first_fail = [], None
    for t in frames:
        mk = tra_w[t] == gid
        full = (tra[t] == gid).sum()
        if full == 0 or mk.sum() < 0.9 * full:
            continue
        n_alive += 1
        pm = pred_of_t(t)
        if pm is None or not pm.any():
            first_fail = first_fail if first_fail is not None else t
            continue
        n_present += 1
        if (pm & mk).sum() < 0.5 * mk.sum():
            first_fail = first_fail if first_fail is not None else t
            continue
        n_correct += 1
        sl = st_w[t][mk]
        sl = sl[sl > 0]
        if sl.size:
            sid = np.bincount(sl).argmax()
            sm = st_w[t] == sid
            ious.append(float((pm & sm).sum() / max(1, (pm | sm).sum())))
    return dict(
        alive=n_alive,
        present=n_present,
        correct=n_correct,
        mean_iou=round(float(np.mean(ious)), 3) if ious else None,
        first_fail=first_fail,
    )


def summarize(per):
    vals = [v for v in per.values() if v["alive"]]
    frac = [v["correct"] / v["alive"] for v in vals]
    iou = [v["mean_iou"] for v in vals if v["mean_iou"] is not None]
    return dict(
        cells=len(vals),
        frac_frames_correct_median=round(float(np.median(frac)), 3) if frac else None,
        frac_frames_correct_mean=round(float(np.mean(frac)), 3) if frac else None,
        cells_fully_correct=int(sum(f == 1.0 for f in frac)),
        mean_iou_median=round(float(np.median(iou)), 3) if iou else None,
    )


def to_np(out):
    """{obj_id: bool mask} from a postprocessed output."""
    if isinstance(out, tuple):
        out = out[1]
    if out is None:
        return {}
    ids = np.asarray(out["out_obj_ids"]).astype("int64").ravel()
    masks = np.asarray(out["out_binary_masks"])
    if masks.ndim == 4:
        masks = masks[:, 0]
    return {int(i): masks[k].astype(bool) for k, i in enumerate(ids)}


def add_clicks(state, frame, clicks, order="xy"):
    first = {}
    for gid, (wy, wx) in clicks.items():
        p = [wx / side, wy / side] if order == "xy" else [wy / side, wx / side]
        out = demo.add_prompt(
            state,
            frame_idx=frame,
            points=torch.tensor([p], dtype=torch.float32),
            point_labels=torch.tensor([1], dtype=torch.int32),
            obj_id=gid,
        )
        first = to_np(out)
    return first


def fresh(frames_pil):
    """A state whose every frame has an (empty) cached output, so that
    `_build_sam2_output` keeps the clicked masks on frames with no detector pass."""
    s = demo.init_state(resource_path=frames_pil)
    for f in range(len(frames_pil)):
        s["cached_frame_outputs"].setdefault(f, {})
    return s


def frame_iou(masks, clicks, t):
    """Median IoU, on frame t, between each clicked cell's mask and its ST mask."""
    vals = []
    for gid in clicks:
        pm = masks.get(gid)
        mk = tra_w[t] == gid
        sl = st_w[t][mk]
        sl = sl[sl > 0]
        if pm is None or not sl.size:
            vals.append(0.0)
            continue
        sm = st_w[t] == np.bincount(sl).argmax()
        vals.append(float((pm & sm).sum() / max(1, (pm | sm).sum())))
    return round(float(np.median(vals)), 3) if vals else None


C0 = clicks_in(win, 0)
R["n_clicks_frame0"] = len(C0)
sub = dict(list(C0.items())[:6])


@step("XY_order")
def xy_order():
    res = {}
    for order in ("xy", "yx"):
        s = fresh(pils)
        m = add_clicks(s, 0, sub, order)
        res[order] = {"n_masks": len(m), "median_iou_f0": frame_iou(m, sub, 0)}
        del s
        torch.cuda.empty_cache()
    return res


TRACKS = {}


@step("R1R2_points_only_forward_all_cells")
def forward_all():
    s = fresh(pils)
    t0 = time.time()
    m0 = add_clicks(s, 0, C0)
    t_add = time.time() - t0
    per_t = {}
    for f, out in demo.propagate_in_video(
        s, start_frame_idx=0, max_frame_num_to_track=T
    ):
        per_t[int(f)] = to_np(out)
    TRACKS["fwd"] = per_t
    per = {
        gid: score(
            gid,
            lambda t, g=gid: per_t.get(t, {}).get(g),
            range(life[gid][0], life[gid][1] + 1),
        )
        for gid in C0
    }
    TRACKS["fwd_per"] = per
    return dict(
        clicks=len(C0),
        masks_on_click_frame=len(m0),
        median_iou_f0=frame_iou(m0, C0, 0),
        add_seconds=round(t_add, 1),
        frames_yielded=len(per_t),
        frames_range=[min(per_t), max(per_t)] if per_t else None,
        objects_per_frame=[len(per_t[t]) for t in sorted(per_t)][::10],
        summary=summarize(per),
        per_cell=per,
    )


@step("BW_middle_click_forward_then_reverse")
def middle():
    tm = 45
    Cm = {
        g: p
        for g, p in clicks_in(win, tm).items()
        if life[g][0] < tm - 10 and life[g][1] > tm + 10
    }
    Cm = dict(list(Cm.items())[:12])
    s = fresh(pils)
    add_clicks(s, tm, Cm)
    per_t = {}
    for f, out in demo.propagate_in_video(
        s, start_frame_idx=tm, max_frame_num_to_track=T - tm
    ):
        per_t[int(f)] = to_np(out)
    n_fwd = len(per_t)
    for f, out in demo.propagate_in_video(
        s, start_frame_idx=tm, max_frame_num_to_track=tm, reverse=True
    ):
        per_t.setdefault(int(f), to_np(out))
    per = {
        gid: score(
            gid,
            lambda t, g=gid: per_t.get(t, {}).get(g),
            range(life[gid][0], life[gid][1] + 1),
        )
        for gid in Cm
    }
    before = {
        gid: score(
            gid, lambda t, g=gid: per_t.get(t, {}).get(g), range(life[gid][0], tm)
        )
        for gid in Cm
    }
    return dict(
        clicks=len(Cm),
        frames_forward=n_fwd,
        frames_total=len(per_t),
        frames_range=[min(per_t), max(per_t)] if per_t else None,
        summary=summarize(per),
        summary_before_click=summarize(before),
    )


@step("MF_two_frame_clicks_same_cell")
def two_frames():
    """Clicks on frame 0 and frame 20 for the same cells, before one propagation."""
    t2 = 20
    c40 = clicks_in(win, t2)
    both = {g: p for g, p in C0.items() if g in c40 and life[g][1] > t2 + 5}
    both = dict(list(both.items())[:8])
    s = fresh(pils)
    add_clicks(s, 0, both)
    m40 = add_clicks(s, t2, {g: c40[g] for g in both})
    per_t = {}
    for f, out in demo.propagate_in_video(
        s, start_frame_idx=0, max_frame_num_to_track=T
    ):
        per_t[int(f)] = to_np(out)
    per = {
        gid: score(
            gid,
            lambda t, g=gid: per_t.get(t, {}).get(g),
            range(life[gid][0], life[gid][1] + 1),
        )
        for gid in both
    }
    return dict(
        clicks=len(both),
        masks_after_second_click=len(m40),
        median_iou_f0=frame_iou(per_t.get(0, {}), both, 0),
        median_iou_f40=frame_iou(per_t.get(t2, {}), both, t2),
        summary=summarize(per),
    )


@step("BW2_middle_click_reversed_frame_list")
def middle_reversed():
    """The design's reverse sweep: a forward pass on pils[::-1] from the click frame."""
    tm = 45
    Cm = {
        g: p
        for g, p in clicks_in(win, tm).items()
        if life[g][0] < tm - 10 and life[g][1] > tm + 10
    }
    Cm = dict(list(Cm.items())[:12])
    s = fresh(pils[::-1])
    r0 = T - 1 - tm
    add_clicks(s, r0, Cm)
    per_t = {}
    for f, out in demo.propagate_in_video(
        s, start_frame_idx=r0, max_frame_num_to_track=T - r0
    ):
        per_t[T - 1 - int(f)] = to_np(out)
    before = {
        gid: score(
            gid, lambda t, g=gid: per_t.get(t, {}).get(g), range(life[gid][0], tm)
        )
        for gid in Cm
    }
    return dict(
        clicks=len(Cm),
        frames_total=len(per_t),
        frames_range=[min(per_t), max(per_t)] if per_t else None,
        summary_before_click=summarize(before),
    )


@step("Q_text_mode_same_cells")
def text_mode():
    sh = track_window(
        demo,
        prepared,
        win,
        "nuclear",
        best,
        chunk_frames=0,
        reseed_every=cfg.reseed_every,
        verbose=False,
    )
    lab = sh.labels
    per = {}
    for gid in C0:
        mk = tra_w[0] == gid
        v = lab[0][mk]
        v = v[v > 0]
        if not v.size:
            per[gid] = score(gid, lambda t: None, range(life[gid][0], life[gid][1] + 1))
            continue
        loc = int(np.bincount(v).argmax())
        per[gid] = score(
            gid, lambda t, lc=loc: lab[t] == lc, range(life[gid][0], life[gid][1] + 1)
        )
    TRACKS["text_per"] = per
    return dict(n_local=sh.n_local, summary=summarize(per), per_cell=per)


def overlay(t, masks, name):
    img = np.asarray(pils[t]).copy()
    for g, m in masks.items():
        edge = m & ~ndimage.binary_erosion(m)
        img[edge] = (255, 0, 0)
    gt = tra_w[t] > 0
    st_edge = (st_w[t] > 0) & ~ndimage.binary_erosion(st_w[t] > 0)
    img[st_edge & ~gt] = (0, 255, 0)
    Image.fromarray(img).resize((side * 2, side * 2), Image.NEAREST).save(OUT / name)


xy_order()
forward_all()
middle()
middle_reversed()
two_frames()
text_mode()
if "fwd" in TRACKS:
    for t in (0, 30, 60, T - 1):
        if t in TRACKS["fwd"]:
            overlay(t, TRACKS["fwd"][t], f"fwd_t{t:03d}.png")
if "fwd_per" in TRACKS and "text_per" in TRACKS:
    pairs = [
        (g, TRACKS["fwd_per"][g], TRACKS["text_per"][g])
        for g in C0
        if TRACKS["fwd_per"][g]["alive"]
    ]
    R["head_to_head"] = dict(
        clicks_better=sum(a["correct"] > b["correct"] for _, a, b in pairs),
        text_better=sum(a["correct"] < b["correct"] for _, a, b in pairs),
        tie=sum(a["correct"] == b["correct"] for _, a, b in pairs),
    )
save()
print("done", flush=True)
