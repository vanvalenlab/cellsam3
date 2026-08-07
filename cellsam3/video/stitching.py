"""Cross-window identity: the ONE part of tracking that is not SAM 3's own tracker.

Numpy + scipy only -- no torch, no GPU, no weights.

Within a window, identity comes entirely from SAM 3.1's memory tracker, untouched: the window
is handed to `propagate_in_video` as a video and the ids that come back are its own. This
module exists solely because **tiling makes each window a separate video with a separate
memory bank**, so a cell crossing a seam is tracked twice and the model has no mechanism to
know they are the same cell. Nothing here runs when a sequence fits in one window.

Two tracklets are judged the same cell by AGREEMENT where they can be compared, and there are
three conditions, each of which was added because dropping it produced a measurable failure:

* **Restricted to the shared rect.** Outside it the windows look at different parts of the
  frame and any agreement is an artefact of the crop.
* **Restricted to CO-OBSERVED FRAMES.** Summing each tracklet's area over the whole sequence
  and dividing the intersection by that means a pair with different lifespans can never clear
  the threshold however perfectly they agree — a tracklet alive on frames 0-30 and one on
  0-92, the same cell, tops out at IoU 30/92 = 0.33. That is exactly the fragmented case the
  stitcher exists to fix, so the metric was blindest where it was needed most.
* **Mutual best, plus a minimum of co-observation.** In a dense field a tracklet overlaps
  several of its neighbour's tracklets a little, and a plain threshold chains them into one
  blob through union-find's transitive closure. Mutual-best makes a merge a statement about a
  PAIR. The co-observation floor then rejects the one-frame coincidence that two cells brushing
  past each other produce — capped by the shorter tracklet's own lifetime, because a flat
  requirement is unsatisfiable for a tracklet that only exists for two frames.
"""

from __future__ import annotations

import numpy as np

from cellsam3.video.windows import Window, WindowPlan, interiority, overlap_rect, paste

#: IoU floor for merging two tracklets across a seam.
DEFAULT_STITCH_IOU = 0.5
#: Frames a pair must be seen together on before a merge is allowed.
DEFAULT_MIN_COOBS = 3


class UnionFind:
    """Disjoint sets over ``(window_index, local_id)`` keys."""

    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


class WindowTracks:
    """One window's tracking result: a label volume of the ids SAM 3's tracker assigned.

    ``labels[t]`` holds local ids ``1..n_local`` rather than raw SAM 3 object ids, so the
    volume stays uint16 however many objects the sequence creates. ``local_to_obj`` keeps the
    correspondence so a merge decision can be traced back to the object the model emitted.
    """

    def __init__(self, index: int, window: Window, labels: np.ndarray, local_to_obj: list):
        self.index = index
        self.window = window
        self.labels = labels
        self.local_to_obj = local_to_obj

    @property
    def n_local(self) -> int:
        return len(self.local_to_obj)


def _pair_agreement(a: WindowTracks, b: WindowTracks, frame_stride: int = 1):
    """Per-pair ``(intersection, area_a, area_b, n_co_observed_frames)`` inside the shared rect."""
    rect = overlap_rect(a.window, b.window)
    if rect is None:
        return None
    y0, x0, y1, x1 = rect
    a_sl = (slice(y0 - a.window.y, y1 - a.window.y), slice(x0 - a.window.x, x1 - a.window.x))
    b_sl = (slice(y0 - b.window.y, y1 - b.window.y), slice(x0 - b.window.x, x1 - b.window.x))

    nb = b.n_local + 1
    acc = {}
    for t in range(0, len(a.labels), frame_stride):
        ta, tb = a.labels[t][a_sl], b.labels[t][b_sl]
        both = (ta != 0) & (tb != 0)
        if not both.any():
            continue
        af = np.bincount(ta.ravel(), minlength=a.n_local + 1)
        bf = np.bincount(tb.ravel(), minlength=b.n_local + 1)
        key = ta[both].astype("int64") * nb + tb[both].astype("int64")
        keys, counts = np.unique(key, return_counts=True)
        for k, c in zip(keys.tolist(), counts.tolist()):
            la, lb = divmod(k, nb)
            if la == 0 or lb == 0:
                continue
            prev = acc.get((la, lb))
            if prev is None:
                acc[(la, lb)] = [c, int(af[la]), int(bf[lb]), 1]
            else:
                prev[0] += c
                prev[1] += int(af[la])
                prev[2] += int(bf[lb])
                prev[3] += 1
    return acc


def _lifetimes(w: WindowTracks) -> np.ndarray:
    life = np.zeros(w.n_local + 1, "int32")
    for t in range(len(w.labels)):
        u = np.unique(w.labels[t])
        life[u[u > 0]] += 1
    return life


def stitch_windows(windows, iou_thresh: float = DEFAULT_STITCH_IOU,
                   min_coobs: int = DEFAULT_MIN_COOBS, frame_stride: int = 1):
    """Merge tracklets that agree across seams. -> ``({(window, local): global_id}, audit)``."""
    uf = UnionFind()
    for w in windows:
        for loc in range(1, w.n_local + 1):
            uf.find((w.index, loc))
    lifetimes = [_lifetimes(w) for w in windows]

    audit = {"seams": 0, "merges": 0, "iou_thresh": iou_thresh, "min_coobs": min_coobs}
    for i in range(len(windows)):
        for j in range(i + 1, len(windows)):
            acc = _pair_agreement(windows[i], windows[j], frame_stride)
            if acc is None:
                continue
            audit["seams"] += 1
            life_a, life_b = lifetimes[i], lifetimes[j]
            best_a, best_b = {}, {}
            for (la, lb), (inter, aa, ab, n_frames) in acc.items():
                if n_frames < min(min_coobs, int(life_a[la]), int(life_b[lb])):
                    continue
                union = aa + ab - inter
                iou = inter / union if union else 0.0
                if iou > best_a.get(la, (0.0, None))[0]:
                    best_a[la] = (iou, lb)
                if iou > best_b.get(lb, (0.0, None))[0]:
                    best_b[lb] = (iou, la)
            for la, (iou, lb) in best_a.items():
                if iou < iou_thresh or best_b.get(lb, (0.0, None))[1] != la:
                    continue
                uf.union((windows[i].index, la), (windows[j].index, lb))
                audit["merges"] += 1

    roots, mapping = {}, {}
    for w in windows:
        for loc in range(1, w.n_local + 1):
            r = uf.find((w.index, loc))
            if r not in roots:
                roots[r] = len(roots) + 1
            mapping[(w.index, loc)] = roots[r]
    audit.update(tracklets=sum(w.n_local for w in windows), tracks=len(roots))
    return mapping, audit


def _bbox_interiority(lab: np.ndarray, n_local: int, win: Window, h: int, w: int):
    from scipy import ndimage

    inter = np.full(n_local + 1, -1.0, "float32")
    area = np.bincount(lab.ravel(), minlength=n_local + 1).astype("int64")
    for loc, sl in enumerate(ndimage.find_objects(lab, max_label=n_local), start=1):
        if sl is None:
            continue
        inter[loc] = interiority((sl[0].start, sl[1].start, sl[0].stop, sl[1].stop), win, h, w)
    return inter, area


def assemble_frames(windows, mapping: dict, plan: WindowPlan, n_frames: int,
                    owner_hysteresis: float = 0.05):
    """Yield ``(t, labels)``: one frame-resolution instance map per frame, global track ids.

    Where two windows both saw a cell the mask kept is the one from the window that saw it more
    interior, ties broken by the larger mask. ``owner_hysteresis`` keeps the previous frame's
    window as owner unless another beats it by that margin -- without it the owner flips
    between two near-equally-interior windows from frame to frame, and since each window's
    tracker segments the cell slightly differently the mask would jitter for a reason that has
    nothing to do with the cell.
    """
    h, w = plan.frame_h, plan.frame_w
    prev_owner = {}
    for t in range(n_frames):
        interior = [_bbox_interiority(s.labels[t], s.n_local, s.window, h, w) for s in windows]
        owner = {}
        for si, s in enumerate(windows):
            iv, av = interior[si]
            for loc in np.nonzero(iv >= 0)[0].tolist():
                g = mapping[(s.index, loc)]
                score = (float(iv[loc]), int(av[loc]))
                if prev_owner.get(g) == si:
                    score = (score[0] + owner_hysteresis, score[1])
                cur = owner.get(g)
                if cur is None or score > cur[2]:
                    owner[g] = (si, loc, score)
        prev_owner = {g: v[0] for g, v in owner.items()}

        canvas = np.zeros((h, w), np.int32)
        for si, s in enumerate(windows):
            remap = np.zeros(s.n_local + 1, np.int32)
            for g, (osi, loc, _) in owner.items():
                if osi == si:
                    remap[loc] = g
            if not remap.any():
                continue
            tile = remap[s.labels[t]]
            paste(canvas, tile, s.window, mask=tile > 0)
        yield t, canvas
