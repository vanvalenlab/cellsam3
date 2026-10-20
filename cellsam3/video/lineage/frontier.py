"""Track statistics and the editable lineage over a RES directory.

A lineage is a set of segments, each a contiguous frame range of one base label. A division
only ever cuts a segment; mask pixels never move.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np


def load_stats(res_dir: Path):
    """`({label: {'b','e','a','cy','cx'}}, n_frames)` from the `mask*.tif` files of a RES.

    `a[i]`, `cy[i]`, `cx[i]` are the area and centroid at frame `b + i`. Tracks must be
    contiguous in time; a hole raises, because every array index downstream assumes it.
    """
    import tifffile

    tifs = sorted(Path(res_dir).glob("mask*.tif"))
    if not tifs:
        raise FileNotFoundError(f"no mask*.tif in {res_dir}")
    acc: dict[int, dict] = {}
    for t, p in enumerate(tifs):
        lab = tifffile.imread(str(p))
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
            r["frames"].append(
                (
                    t,
                    float(counts[i]),
                    float(sy[i] / counts[i]),
                    float(sx[i] / counts[i]),
                )
            )
    stats = {}
    for lab, r in acc.items():
        fr = r["frames"]
        ts = [x[0] for x in fr]
        if ts != list(range(ts[0], ts[-1] + 1)):
            raise ValueError(
                f"label {lab} is not contiguous in {res_dir}: {ts[:5]}..{ts[-5:]}"
            )
        stats[lab] = {
            "b": ts[0],
            "e": ts[-1],
            "a": np.array([x[1] for x in fr]),
            "cy": np.array([x[2] for x in fr]),
            "cx": np.array([x[3] for x in fr]),
        }
    return stats, len(tifs)


def A(stats, lab, t):
    """Area of `lab` at frame `t`."""
    return float(stats[lab]["a"][t - stats[lab]["b"]])


def C(stats, lab, t):
    """Centroid `(cy, cx)` of `lab` at frame `t`."""
    s = stats[lab]
    i = t - s["b"]
    return float(s["cy"][i]), float(s["cx"][i])


def diam(area):
    """Equivalent circular diameter of an area."""
    return 2.0 * np.sqrt(max(float(area), 1.0) / np.pi)


class Lineage:
    """Segments of base tracks: `segs[sid] = {'base', 'b', 'e', 'parent'}`.

    The first segment of a base label keeps that label as its id, so an unedited lineage
    reproduces the input track table.
    """

    def __init__(self, stats):
        self.stats = stats
        self.segs = {
            int(label): {
                "base": int(label),
                "b": int(r["b"]),
                "e": int(r["e"]),
                "parent": 0,
            }
            for label, r in stats.items()
        }
        self._next = max(self.segs) + 1 if self.segs else 1

    def cut(self, sid: int, t: int) -> int:
        """Cut segment `sid` so it ends at `t-1`; the tail `[t, e]` becomes a new segment."""
        s = self.segs[sid]
        assert s["b"] < t <= s["e"], (sid, t, s)
        nid = self._next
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
        """`mapf[t][base_label] -> segment id`: the relabelling this lineage applies."""
        mapf = [dict() for _ in range(n_frames)]
        for sid, s in self.segs.items():
            for t in range(s["b"], s["e"] + 1):
                mapf[t][s["base"]] = sid
        return mapf

    def comp_tracks(self):
        rows = [
            [sid, s["b"], s["e"], s["parent"]] for sid, s in sorted(self.segs.items())
        ]
        return np.array(rows, dtype=int)


def emit(res_dir: Path, out_dir: Path, lin: Lineage, n_frames: int) -> Path:
    """Write the RES that `lin` describes: relabelled masks and the track table."""
    import tifffile

    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    tifs = sorted(Path(res_dir).glob("mask*.tif"))
    mapf = lin.frame_map(n_frames)
    for t, p in enumerate(tifs):
        lab = tifffile.imread(str(p))
        mt = mapf[t]
        changed = {k: v for k, v in mt.items() if k != v}
        if changed:
            lut = np.arange(int(lab.max()) + 1, dtype=np.int64)
            for k, v in changed.items():
                if k < len(lut):
                    lut[k] = v
            lab = lut[lab]
        tifffile.imwrite(
            str(out_dir / p.name), lab.astype(np.uint16), compression="zlib"
        )
    with open(out_dir / "res_track.txt", "w") as fh:
        for label, b, e, par in lin.comp_tracks().tolist():
            fh.write(f"{label} {b} {e} {par}\n")
    return out_dir
