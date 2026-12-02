"""Merge tracklets from overlapping windows into global tracks.

Each window is tracked as an independent video, so a cell that crosses a seam is tracked
twice. Two tracklets are judged to be the same cell from co-observation alone: where both are
present, do they cover the same pixels?
"""

from __future__ import annotations

import numpy as np

from cellsam3.video.windowtrack import Shard
from cellsam3.video.window import overlap_rect


class UnionFind:
    """Union-find whose representative is always the smallest member."""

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


def pair_agreement(sa: Shard, sb: Shard):
    """Pixel agreement between every tracklet of `sa` and every tracklet of `sb`.

    Only the rectangle shared by the two windows is compared, and areas accumulate per pair
    only on frames where both tracklets are present there. Returns
    `{(la, lb): [intersection, area_a, area_b, n_coobserved_frames]}`, or None when the windows
    do not overlap. Candidate pairs are those that intersect on at least one frame.
    """
    rect = overlap_rect(sa.window, sb.window)
    if rect is None:
        return None
    y0, x0, y1, x1 = rect
    a_sl = (
        slice(y0 - sa.window.y, y1 - sa.window.y),
        slice(x0 - sa.window.x, x1 - sa.window.x),
    )
    b_sl = (
        slice(y0 - sb.window.y, y1 - sb.window.y),
        slice(x0 - sb.window.x, x1 - sb.window.x),
    )

    nb = sb.n_local + 1
    T = len(sa.labels)
    area_a = np.zeros((sa.n_local + 1, T), "int64")
    area_b = np.zeros((sb.n_local + 1, T), "int64")
    inter = {}
    for t in range(T):
        ta = sa.labels[t][a_sl]
        tb = sb.labels[t][b_sl]
        area_a[:, t] = np.bincount(ta.ravel(), minlength=sa.n_local + 1)
        area_b[:, t] = np.bincount(tb.ravel(), minlength=sb.n_local + 1)
        both = (ta != 0) & (tb != 0)
        if not both.any():
            continue
        key = ta[both].astype("int64") * nb + tb[both].astype("int64")
        k, c = np.unique(key, return_counts=True)
        for kk, cc in zip(k.tolist(), c.tolist()):
            la, lb = divmod(kk, nb)
            if la == 0 or lb == 0:
                continue
            inter[(la, lb)] = inter.get((la, lb), 0) + cc

    acc = {}
    pres_a = area_a > 0
    pres_b = area_b > 0
    for (la, lb), c in inter.items():
        co = pres_a[la] & pres_b[lb]  # frames where both are present in the rect
        nf = int(co.sum())
        if nf == 0:
            continue
        acc[(la, lb)] = [c, int(area_a[la][co].sum()), int(area_b[lb][co].sum()), nf]
    return acc


def stitch(
    shards: list, iou_thresh: float = 0.35, min_coobs: int = 3, verbose: bool = True
):
    """Merge tracklets that agree across window seams. Returns `(labels_map, audit)`.

    `labels_map[(shard.index, local_id)]` is the global track id (1-based).

    A merge needs each tracklet to be the other's best match (mutual best), an IoU over the
    co-observed frames of at least `iou_thresh`, and co-observation on `min_coobs` frames (or
    the lifetime of the shorter tracklet if that is less). Edges are accepted best-first, and
    an edge is refused if it would put two tracklets that are present on the same frame in one
    window into one track.
    """
    uf = UnionFind()
    for s in shards:
        for loc in range(1, s.n_local + 1):
            uf.find((s.index, loc))

    # frames on which each tracklet is present
    presence = []
    for s in shards:
        pres = np.zeros((s.n_local + 1, len(s.labels)), dtype=bool)
        for t in range(len(s.labels)):
            u = np.unique(s.labels[t])
            pres[u[u > 0], t] = True
        presence.append(pres)
    lifetimes = [p.sum(1).astype("int32") for p in presence]

    audit = {
        "pairs": 0,
        "merges": 0,
        "rejected_coexist": 0,
        "seams": [],
        "iou_thresh": iou_thresh,
        "min_coobs": min_coobs,
    }

    # Pass 1: collect every mutual-best edge from every seam, without merging.
    edges = []
    for i in range(len(shards)):
        for j in range(i + 1, len(shards)):
            acc = pair_agreement(shards[i], shards[j])
            if acc is None:
                continue
            audit["pairs"] += 1
            life_a, life_b = lifetimes[i], lifetimes[j]
            best_a, best_b = {}, {}
            for (la, lb), (c, aa, ab, nf) in acc.items():
                if nf < min(min_coobs, int(life_a[la]), int(life_b[lb])):
                    continue
                union = aa + ab - c
                iou = c / union if union else 0.0
                if iou > best_a.get(la, (0.0, None))[0]:
                    best_a[la] = (iou, lb)
                if iou > best_b.get(lb, (0.0, None))[0]:
                    best_b[lb] = (iou, la)
            seam = {
                "a": shards[i].index,
                "b": shards[j].index,
                "candidates": len(best_a),
                "merged": 0,
                "rejected_coexist": 0,
            }
            audit["seams"].append(seam)
            for la, (iou, lb) in best_a.items():
                if iou < iou_thresh:
                    continue
                if best_b.get(lb, (0.0, None))[1] != la:
                    continue  # not mutual
                edges.append((iou, i, la, j, lb, seam))

    # Pass 2: accept edges best-first, refusing any that would merge co-existing tracklets.
    edges.sort(key=lambda e: (-e[0], e[1], e[2], e[3], e[4]))
    comp = {}  # root -> {shard position: presence bitmap}
    for idx, s in enumerate(shards):
        for loc in range(1, s.n_local + 1):
            comp[uf.find((s.index, loc))] = {idx: presence[idx][loc]}

    for iou, i, la, j, lb, seam in edges:
        ka, kb = (shards[i].index, la), (shards[j].index, lb)
        ra, rb = uf.find(ka), uf.find(kb)
        if ra == rb:
            continue
        pa, pb = comp[ra], comp[rb]
        if any(sh in pa and bool((pa[sh] & m).any()) for sh, m in pb.items()):
            seam["rejected_coexist"] += 1
            audit["rejected_coexist"] += 1
            continue
        merged_pres = dict(pa)
        for sh, m in pb.items():
            merged_pres[sh] = (merged_pres[sh] | m) if sh in merged_pres else m
        uf.union(ka, kb)
        r = uf.find(ka)
        comp.pop(ra, None)
        comp.pop(rb, None)
        comp[r] = merged_pres
        seam["merged"] += 1
        audit["merges"] += 1

    roots = {}
    labels_map = {}
    for s in shards:
        for loc in range(1, s.n_local + 1):
            r = uf.find((s.index, loc))
            if r not in roots:
                roots[r] = len(roots) + 1
            labels_map[(s.index, loc)] = roots[r]

    total = sum(s.n_local for s in shards)
    audit.update(
        tracklets=total,
        global_tracks=len(roots),
        merge_ratio=round(1 - len(roots) / total, 4) if total else 0.0,
    )
    if verbose:
        rej = audit["rejected_coexist"]
        print(
            f"  stitch: {total} tracklets over {audit['pairs']} seams -> "
            f"{len(roots)} global tracks ({audit['merges']} merges"
            + (f", {rej} refused as co-existing)" if rej else ")")
        )
    return labels_map, audit
