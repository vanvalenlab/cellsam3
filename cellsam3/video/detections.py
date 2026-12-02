"""Detection recording during tracking, and one detection map per frame.

Port of the v6 reference (`cellsam3-training` at `4b413174`):

- the recorder: `detrecord.py` (`install`, `paint`, `set_window`, `drain`). The
  reference keeps its state in module globals; here it is one `DetRecorder` per model, stored
  on the model (`install` is idempotent, so a model tracks many sequences).
- the shard file: `track.py:save_shards` (`write_shard_npz`) and
  `div_detvsres.py:load_det_windows` (`load_det_windows`).
- the detection maps: `l141_challenge.py:det_maps` (`detection_maps`), with
  `div_detvsres._crop`, `detassemble.assemble`, `window.interiority` and
  `l54_trackastra.relabel_consecutive` / `same_partition`. Arrays in, arrays out: no TIFF files.

What is recorded: for every detector call on a frame of the window that is being tracked, the
KEPT detections (`pos[0]`) of `det_out["mask"][0]` (low-res mask logits), binarised at 0,
nearest-upsampled to the window's `side x side`, labels 1..K in detection order, a later
detection wins on overlap. The last call on a frame wins. Frames that the detector did not see
are all zero. The recorder only reads the detector's outputs: the tracks do not change.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cellsam3.video.window import Window, interiority

# ---------------------------------------------------------------------------------------
# recorder (port of detrecord.py)
# ---------------------------------------------------------------------------------------

_KEYS = ("calls", "frames", "kept_in", "painted", "out_of_range", "no_window")

#: object id in the assembled canvas = window position * OBJ + label (`div_detvsres.OBJ`)
OBJ = 1 << 20
#: two detections of different windows with IoM >= this are one cell (`detassemble.IOM_MIN`)
IOM_MIN = 0.5
#: a kept detection that keeps < this fraction of its pixels after painting is dropped
PAINT_MIN_FRACTION = 0.5


def _to_np(x):
    """torch tensor -> ndarray, ndarray -> itself."""
    if hasattr(x, "detach"):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def paint(masks, keep, side: int) -> np.ndarray:
    """Low-res detector masks -> one uint16 `side x side` label map for one frame.

    `masks` `(N, h, w)` float logits (torch tensor or ndarray), `keep` `(N,)` bool. Only kept
    detections are painted; labels are 1..K in detection-index order, so a later detection
    overwrites an earlier one where they overlap. Nearest-neighbour upsampling.
    """
    side = int(side)
    out = np.zeros((side, side), dtype="uint16")
    kept = np.asarray(_to_np(keep)).astype(bool).ravel()
    idx = np.nonzero(kept)[0]
    if idx.size == 0:
        return out
    if idx.size > 65535:
        raise RuntimeError(
            f"detection recorder: {idx.size} kept detections in one frame exceeds "
            f"the uint16 label space"
        )
    bins = np.asarray(_to_np(masks[idx.tolist()])) > 0
    h, w = bins.shape[-2], bins.shape[-1]
    ys = (np.arange(side) * h) // side
    xs = (np.arange(side) * w) // side
    for j in range(idx.size):
        up = bins[j][ys][:, xs]
        out[up] = j + 1
    return out


class DetRecorder:
    """Per-model recording state: the buffer of the window being tracked and the counters.

    `set_window` arms the recorder for one window and resets its buffer (the capped re-track
    and the out-of-memory retry track a window again, and the pass that is kept is the last
    one). `drain` returns the window's `[T, side, side]` uint16 maps and disarms the recorder:
    a detector call outside a window (the diameter probe, the click windows) is counted as
    `no_window` and dropped.
    """

    def __init__(self):
        self._buf: dict = {}
        self._win = {"index": None, "side": None, "T": None}
        self._total = {k: 0 for k in _KEYS}
        self._window = {k: 0 for k in _KEYS}

    def set_window(self, index: int, side: int, T: int) -> None:
        self.frame_offset = 0
        self._buf.clear()
        self._win["index"], self._win["side"], self._win["T"] = (
            int(index),
            int(side),
            int(T),
        )
        for k in _KEYS:
            self._window[k] = 0

    @property
    def armed(self) -> bool:
        return self._win["side"] is not None

    def frame_map(self, frame_idx: int) -> np.ndarray:
        m = self._buf.get(int(frame_idx))
        if m is None:
            return np.zeros((self._win["side"], self._win["side"]), dtype="uint16")
        return m

    def window_stats(self) -> dict:
        return dict(self._window)

    def report(self) -> dict:
        return dict(self._total)

    def _bump(self, k: str, n: int = 1) -> None:
        self._total[k] += n
        self._window[k] += n

    def drain(self) -> np.ndarray:
        """`[T, side, side]` uint16 for the window just tracked; zeros for frames never scored."""
        if self._win["side"] is None:
            raise RuntimeError("detection recorder: drain() before set_window()")
        T, side = self._win["T"], self._win["side"]
        out = np.zeros((T, side, side), dtype="uint16")
        for f, m in self._buf.items():
            out[f] = m
        self.disarm()
        return out

    def disarm(self) -> None:
        """Release the active recording, including a partially failed window."""
        self._buf.clear()
        self._win.update(index=None, side=None, T=None)
        self.frame_offset = 0

    def observe(self, a, k, det_out, pos) -> None:
        """Record one `run_backbone_and_detection` result (the body of the reference wrapper)."""
        if self._win["side"] is None:
            self._bump("no_window")
            return
        if "frame_idx" in k:
            f = int(k["frame_idx"])
        elif a:
            f = int(a[0])
        else:
            raise RuntimeError(
                "detection recorder: `run_backbone_and_detection` was called with no frame "
                "index (neither kwarg `frame_idx` nor a positional) -- the hook point moved"
            )
        if pos.shape[0] != 1 or det_out["mask"].shape[0] != 1:
            raise RuntimeError(
                f"detection recorder: expected a batch of 1, got keep "
                f"{tuple(pos.shape)} / mask {tuple(det_out['mask'].shape)}"
            )
        f += self.frame_offset
        self._bump("calls")
        if not (0 <= f < self._win["T"]):
            self._bump("out_of_range")
            return
        kept = pos[0]
        m = paint(det_out["mask"][0], kept, self._win["side"])
        if f not in self._buf:
            self._bump("frames")
        self._buf[f] = m  # last write wins
        self._bump("kept_in", int(_to_np(kept).astype(bool).sum()))
        self._bump("painted", int(np.unique(m[m != 0]).size))


def install(demo) -> DetRecorder:
    """Wrap `demo.run_backbone_and_detection` to record the kept detections of every frame.

    Idempotent: the recorder is stored on the model as `demo._det_recorder`. It records only
    while armed (`DetRecorder.set_window`). The reference installs it after the admission
    filter so that it sees the keep mask that filter narrowed; this package has no admission
    filter, and the only other wrapper (`windowtrack.install_chunk_bound_fix`) changes only the
    prefetch bound in `feature_cache` before the call, so the wrapper order does not change
    what is recorded.
    """
    rec = getattr(demo, "_det_recorder", None)
    if rec is not None:
        return rec
    if not hasattr(demo, "run_backbone_and_detection"):
        raise RuntimeError(
            "detection recorder: the model has no `run_backbone_and_detection` -- the hook "
            "point moved; refusing rather than recording empty detections"
        )
    rec = DetRecorder()
    orig = demo.run_backbone_and_detection

    def wrapped(*a, **k):
        det_out, pos = orig(*a, **k)
        rec.observe(a, k, det_out, pos)
        return det_out, pos

    demo.run_backbone_and_detection = wrapped
    demo._det_recorder = rec
    return rec


# ---------------------------------------------------------------------------------------
# shard file (port of track.save_shards and div_detvsres.load_det_windows)
# ---------------------------------------------------------------------------------------


def write_shard_npz(path, shards: list, plan, stems: list, meta: dict | None) -> str:
    """Write the reference shard file (`track.save_shards` schema) -> `str(path)`.

    Keys: `w<index>` tracker labels, `d<index>` detections (only for shards with `dets`),
    `_meta` uint8 json bytes `{"plan", "stems", "meta", "shards"}`. `plan` is a `SeqPlan` or its
    dict. `meta["save_detections"]` is set to True when every shard has detections and the
    caller did not set it (the reference reads it to refuse a shard written without them).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd = plan.to_dict() if hasattr(plan, "to_dict") else dict(plan)
    # the reference's SeqPlan.to_dict also writes `tiled`
    pd.setdefault("tiled", int(pd.get("n_windows", len(pd["windows"]))) > 1)
    meta = dict(meta or {})
    if (
        "save_detections" not in meta
        and shards
        and all(s.dets is not None for s in shards)
    ):
        meta["save_detections"] = True
    arrays = {f"w{s.index}": s.labels for s in shards}
    arrays.update({f"d{s.index}": s.dets for s in shards if s.dets is not None})
    arrays["_meta"] = np.frombuffer(
        json.dumps(
            {
                "plan": pd,
                "stems": list(stems),
                "meta": meta,
                "shards": [
                    {
                        "index": s.index,
                        "window": s.window.to_dict(),
                        "local_to_obj": s.local_to_obj,
                        "n_objects_per_frame": s.n_objects_per_frame,
                        "overlap_pixels": s.overlap_pixels,
                        "linked": getattr(s, "linked", True),
                        "init_frame": s.init_frame,
                        "restarts": s.restarts,
                        "truncated_at": s.truncated_at,
                        "init_trail": s.init_trail,
                        "split_events": getattr(s, "split_events", []),
                    }
                    for s in shards
                ],
            }
        ).encode(),
        dtype="uint8",
    )
    np.savez_compressed(path, **arrays)
    return str(path)


def load_det_windows(path):
    """`([(Window, [T, side, side] uint16 dets)], plan dict, meta dict)` from a shard file, in
    the order of `_meta["shards"]`. Refuses a shard written without detections."""
    with np.load(path, allow_pickle=False) as z:
        m = json.loads(bytes(z["_meta"]).decode())
        if not m["meta"].get("save_detections"):
            raise ValueError(f"{path}: shard written without detections")
        wins = []
        for s in m["shards"]:
            key = f"d{s['index']}"
            if key not in z.files:
                raise ValueError(f"{path}: window {s['index']} has no detection volume")
            wins.append((Window(**s["window"]), z[key]))
    return wins, m["plan"], m["meta"]


# ---------------------------------------------------------------------------------------
# detection maps (port of l141_challenge.det_maps and its helpers)
# ---------------------------------------------------------------------------------------


def _crop(w: Window, H: int, W: int):
    y0, x0 = max(0, w.y), max(0, w.x)
    y1, x1 = min(H, w.y + w.side), min(W, w.x + w.side)
    if y1 <= y0 or x1 <= x0:
        return None
    return (slice(y0, y1), slice(x0, x1)), (
        slice(y0 - w.y, y1 - w.y),
        slice(x0 - w.x, x1 - w.x),
    )


def assemble(
    maps, H: int, W: int, iom_min: float = IOM_MIN, keep_min: float = PAINT_MIN_FRACTION
):
    """`maps`: `[(Window, side x side label map)]` in window order -> (full-frame int64 canvas
    with object id `window position * OBJ + label`, info dict). Port of
    `detassemble.assemble`: cross-window duplicates (IoM >= `iom_min`) are dropped greedily in
    decreasing interiority, the kept ones painted whole (more interior wins a pixel), and a
    detection that keeps < `keep_min` of its pixels is dropped."""
    from scipy import ndimage

    objs = []  # (id, window position, label, interiority, in-frame area)
    subs = []  # (position, dst slices, in-frame label crop)
    for si, (w, lab) in enumerate(maps):
        lab = np.asarray(lab)
        n = int(lab.max()) if lab.size else 0
        if n == 0:
            continue
        cr = _crop(w, H, W)
        if cr is None:
            continue
        dst, src = cr
        sub = lab[src].astype(np.int64)
        area = np.bincount(sub.ravel(), minlength=n + 1)
        if not area[1:].any():
            continue
        subs.append((si, dst, sub))
        for loc, sl in enumerate(ndimage.find_objects(lab, max_label=n), start=1):
            if sl is None or area[loc] == 0:
                continue
            inter = interiority(
                (sl[0].start, sl[1].start, sl[0].stop, sl[1].stop), w, H, W
            )
            objs.append((si * OBJ + loc, si, loc, float(inter), int(area[loc])))
    info = {"detections": len(objs), "dup_dropped": 0, "paint_dropped": 0, "kept": 0}
    canvas = np.zeros((H, W), np.int64)
    if not objs:
        return canvas, info
    area_of = {o[0]: o[4] for o in objs}
    dup: dict[int, set] = {}
    for i in range(len(subs)):
        si, di, li = subs[i]
        for j in range(i + 1, len(subs)):
            sj, dj, lj = subs[j]
            y0, y1 = max(di[0].start, dj[0].start), min(di[0].stop, dj[0].stop)
            x0, x1 = max(di[1].start, dj[1].start), min(di[1].stop, dj[1].stop)
            if y1 <= y0 or x1 <= x0:
                continue
            a = li[
                y0 - di[0].start : y1 - di[0].start, x0 - di[1].start : x1 - di[1].start
            ].ravel()
            b = lj[
                y0 - dj[0].start : y1 - dj[0].start, x0 - dj[1].start : x1 - dj[1].start
            ].ravel()
            both = (a > 0) & (b > 0)
            if not both.any():
                continue
            pairs, cnt = np.unique(
                np.stack([a[both] + si * OBJ, b[both] + sj * OBJ]),
                axis=1,
                return_counts=True,
            )
            for (oa, ob), c in zip(pairs.T.tolist(), cnt.tolist()):
                if c / min(area_of[oa], area_of[ob]) >= iom_min:
                    dup.setdefault(oa, set()).add(ob)
                    dup.setdefault(ob, set()).add(oa)
    order = sorted(objs, key=lambda o: (-o[3], o[1], o[2]))
    kept: list[int] = []
    kset: set = set()
    for o in order:
        if dup.get(o[0], set()) & kset:
            info["dup_dropped"] += 1
            continue
        kept.append(o[0])
        kset.add(o[0])
    prio = {oid: len(kept) - r for r, oid in enumerate(kept)}
    best = np.zeros((H, W), np.int64)
    for si, dst, sub in subs:
        n = int(sub.max())
        pr = np.zeros(n + 1, np.int64)
        for loc in range(1, n + 1):
            pr[loc] = prio.get(si * OBJ + loc, 0)
        ps = pr[sub]
        db, dc = best[dst], canvas[dst]
        win = ps > db
        dc[win] = si * OBJ + sub[win]
        db[win] = ps[win]
    ids, cnt = np.unique(canvas[canvas > 0], return_counts=True)
    got = dict(zip(ids.tolist(), cnt.tolist()))
    drop = [oid for oid in kept if got.get(oid, 0) < keep_min * area_of[oid]]
    if drop:
        canvas[np.isin(canvas, np.asarray(drop, np.int64))] = 0
    info["paint_dropped"] = len(drop)
    info["kept"] = len(kept) - len(drop)
    return canvas, info


def relabel_consecutive(canvas: np.ndarray) -> np.ndarray:
    """Any int label map -> 1..n (0 stays 0), uint16 when n < 65536 else uint32."""
    c = np.asarray(canvas)
    if c.size == 0:
        return c.astype(np.uint16)
    ids, inv = np.unique(c, return_inverse=True)
    inv = inv.reshape(c.shape)
    if ids[0] == 0:
        out = inv
    else:
        out = inv + 1
    n = int(out.max()) if out.size else 0
    return out.astype(np.uint16 if n < 65536 else np.uint32)


def same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """True iff two label maps have the same foreground and the same pixel partition."""
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if a.shape != b.shape or not np.array_equal(a > 0, b > 0):
        return False
    fg = a > 0
    if not fg.any():
        return True
    pairs = np.unique(np.stack([a[fg], b[fg]]), axis=1)
    return len(np.unique(pairs[0])) == pairs.shape[1] == len(np.unique(pairs[1]))


def detection_map(maps, H: int, W: int) -> tuple[np.ndarray, dict]:
    """One frame: `[(Window, side x side dets)]` in window order -> `(labels, info)`.

    `labels` is the frame the reference writes as `mask*.tif`: 1..n, uint16 (uint32 when the
    frame has 65536 or more detections)."""
    canv, info = assemble(maps, H, W)
    lab = relabel_consecutive(canv)
    if not same_partition(canv, lab):
        raise RuntimeError("detection map: relabel changed the partition")
    return lab, info


def detection_maps(windows_dets, H: int, W: int, T: int) -> np.ndarray:
    """`[(Window, [T, side, side] dets)]` in shard order -> `(T, H, W)` detection maps.

    Each frame is `detection_map` of the windows' maps on that frame (`l141_challenge.det_maps`).
    The stack is uint16, or uint32 when some frame has 65536 or more detections (the reference
    writes every frame with its own dtype; the values are the same). The frames go straight
    into one preallocated volume; only a uint32 frame makes one widened copy.
    """
    wins = [(w, np.asarray(v)) for w, v in windows_dets]
    if any(v.shape[0] != T for _w, v in wins):
        raise ValueError(
            f"detection volumes have {[v.shape[0] for _w, v in wins]} frames, expected {T}"
        )
    # one volume, filled frame by frame: uint16 until a frame needs uint32, then widened once
    out = np.zeros((T, H, W), np.uint16)
    for t in range(T):
        f = detection_map([(w, v[t]) for w, v in wins], H, W)[0]
        if f.dtype == np.uint32 and out.dtype != np.uint32:
            out = out.astype(np.uint32)
        out[t] = f
    return out


__all__ = [
    "DetRecorder",
    "install",
    "paint",
    "write_shard_npz",
    "load_det_windows",
    "assemble",
    "relabel_consecutive",
    "same_partition",
    "detection_map",
    "detection_maps",
]
