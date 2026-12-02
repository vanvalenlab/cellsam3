"""Per-track geometry of a label stack and the segment lineage (P5 lineage, step 4 "stats").

Port of `div_frontier.py` (training repo `4b413174`): `load_stats` 96-142 (in memory,
no pickle cache), `A`, `C`, `diam` and `Lineage`. Arithmetic, dtypes and dict insertion order are
the reference's.

The reference reads `mask*.tif` in lexicographic `sorted(glob)` order and takes the list index as
the frame `t`; here frame `t` is `labels[t]`. The two agree for the CTC names `mask%03d.tif`
(and `mask%04d.tif` beyond 999 frames).
"""

# ruff: noqa: E741  (the reference names labels `l`; the bodies are kept verbatim)
from __future__ import annotations

import numpy as np


def stats_from_labels(labels) -> tuple[dict, int]:
    """`({label: {'b','e','a','cy','cx'}}, n_frames)` of a `(T, H, W)` label stack.

    `a[i]` is the area at frame `b + i` (float64), `cy`/`cx` the pixel-index centroid. Insertion
    order: by first frame, then by label. Raises `ValueError` when a label is not contiguous in
    time (the reference raises `SystemExit`).
    """
    n_frames = len(labels)
    if n_frames == 0:
        raise ValueError("empty label stack")
    acc: dict[int, dict] = {}
    for t in range(n_frames):
        lab = _as_label_frame(labels[t])
        flat = lab.ravel()
        n = int(flat.max()) + 1 if flat.size else 1
        if n <= 1:
            continue
        counts = np.bincount(flat, minlength=n).astype(np.float64)
        yy, xx = np.indices(lab.shape)
        sy = np.bincount(flat, weights=yy.ravel(), minlength=n)
        sx = np.bincount(flat, weights=xx.ravel(), minlength=n)
        ids = np.nonzero(counts)[0]
        for i in ids[ids > 0].tolist():
            r = acc.setdefault(i, {"b": t, "frames": []})
            r["frames"].append((t, float(counts[i]), float(sy[i] / counts[i]),
                                float(sx[i] / counts[i])))
    stats = {}
    for lab, r in acc.items():
        fr = r["frames"]
        ts = [x[0] for x in fr]
        if ts != list(range(ts[0], ts[-1] + 1)):
            raise ValueError(f"label {lab} is NOT contiguous: {ts[:5]}..{ts[-5:]}. "
                             "Every downstream array index assumes contiguity.")
        stats[lab] = {"b": ts[0], "e": ts[-1],
                      "a": np.array([x[1] for x in fr]),
                      "cy": np.array([x[2] for x in fr]),
                      "cx": np.array([x[3] for x in fr])}
    return stats, n_frames


def _as_label_frame(frame) -> np.ndarray:
    """One label frame as a non-negative integer array that `np.bincount` accepts."""
    lab = np.asarray(frame)
    if lab.ndim != 2:
        raise ValueError(f"label frame of shape {lab.shape}")
    if lab.dtype.kind not in "ui":
        raise ValueError(f"label frame of dtype {lab.dtype}")
    if lab.dtype == np.uint64:
        lab = lab.astype(np.int64)
    return lab


def A(stats, lab, t):
    return float(stats[lab]["a"][t - stats[lab]["b"]])


def C(stats, lab, t):
    s = stats[lab]
    i = t - s["b"]
    return float(s["cy"][i]), float(s["cx"][i])


def diam(area):
    return 2.0 * np.sqrt(max(float(area), 1.0) / np.pi)


class Lineage:
    """Segments of base tracks.  A split only ever CUTS a segment; pixels never move.

    `segs[sid] = {'base', 'b', 'e', 'parent'}`.  The first segment of a base label keeps that
    label as its id so an unedited result is byte-identical to the input.
    """

    def __init__(self, stats):
        self.stats = stats
        self.segs = {int(l): {"base": int(l), "b": int(r["b"]), "e": int(r["e"]), "parent": 0}
                     for l, r in stats.items()}
        self._next = (max(self.segs) + 1) if self.segs else 1

    def copy(self):
        n = Lineage.__new__(Lineage)
        n.stats = self.stats
        n.segs = {k: dict(v) for k, v in self.segs.items()}
        n._next = self._next
        return n

    def cut(self, sid: int, t: int) -> int:
        """Cut segment `sid` so it ends at `t-1`; the tail `[t, e]` becomes a new segment."""
        s = self.segs[sid]
        assert s["b"] < t <= s["e"], (sid, t, s)
        nid = self._next
        if nid >= 65536:
            raise ValueError(
                f"Lineage.cut: segment id {nid} exceeds uint16 CTC limit (65535)"
            )
        self._next += 1
        self.segs[nid] = {"base": s["base"], "b": t, "e": s["e"], "parent": 0}
        s["e"] = t - 1
        return nid

    def by_birth(self):
        d: dict[int, list[int]] = {}
        for sid, s in self.segs.items():
            d.setdefault(s["b"], []).append(sid)
        return d

    def frame_map(self, n_frames: int):
        """`mapf[t][base_label] -> segment id`; the relabelling this configuration applies."""
        mapf = [dict() for _ in range(n_frames)]
        for sid, s in self.segs.items():
            for t in range(s["b"], s["e"] + 1):
                mapf[t][s["base"]] = sid
        return mapf

    def comp_tracks(self):
        rows = [[sid, s["b"], s["e"], s["parent"]] for sid, s in sorted(self.segs.items())]
        return np.array(rows, dtype=int) if rows else np.empty((0, 4), dtype=int)

    def n_divisions(self):
        par = [s["parent"] for s in self.segs.values() if s["parent"]]
        c = {}
        for p in par:
            c[p] = c.get(p, 0) + 1
        return sum(1 for v in c.values() if v > 1)
