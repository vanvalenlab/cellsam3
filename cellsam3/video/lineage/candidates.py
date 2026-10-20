"""Candidate division events per (mother track, frame).

A group is one mother track M at one frame t where at least one track is born near M. Its
options are M's own continuation ("self", only if M is alive at t) and the tracks born at t
within `adj_diam` mother-diameters (the K nearest are kept). Candidate events are the pairs of
options. The scorer later chooses between "no division" and one of these pairs.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from cellsam3.video.lineage.features import N_FEATURES, node_features
from cellsam3.video.lineage.frontier import A, C, Lineage, diam

MOTHER_DIM = N_FEATURES + 2
OPT_DIM = N_FEATURES + 6
PAIR_DIM = 5
SELF, NEW = 0, 1


def params_key(p: dict) -> str:
    """Hash of the candidate parameters; the scorer checkpoint records the same key."""
    return hashlib.sha1(json.dumps(p, sort_keys=True).encode()).hexdigest()[:12]


def pair_feats(o1, o2, m) -> np.ndarray:
    """Symmetric features of an option pair relative to its mother."""
    a_m, cy_m, cx_m, dm = m
    a1, a2 = o1[2], o2[2]
    sib = np.hypot(o1[3] - o2[3], o1[4] - o2[4]) / dm
    mid = np.hypot((o1[3] + o2[3]) / 2 - cy_m, (o1[4] + o2[4]) / 2 - cx_m) / dm
    return np.array(
        [
            sib,
            min(a1, a2) / max(a1, a2),
            (a1 + a2) / a_m,
            abs(a1 + a2 - a_m) / a_m,
            mid,
        ],
        np.float32,
    )


def _mother_x(stats, m, tm, node_row, dm):
    s = stats[m]
    t0 = max(s["b"], tm - 2)
    a_ratio = A(stats, m, tm) / max(A(stats, m, t0), 1.0)
    (y1, x1), (y0, x0) = C(stats, m, tm), C(stats, m, t0)
    return np.concatenate([node_row(tm, m), [a_ratio, np.hypot(y1 - y0, x1 - x0) / dm]])


def build_groups(lin: Lineage, stats, n_frames, node_row, p) -> dict:
    """All candidate groups of a sequence as flat arrays.

    `node_row(t, label)` returns the feature row of a label at a frame; `p` holds the
    candidate parameters (`K`, `adj_diam`, `gap`, `max_pairs`, `min_area`, `orphan`).
    """
    births = lin.by_birth()
    mx, gmeta, ox, ometa, pidx, pgrp, px = [], [], [], [], [], [], []
    for m, s in sorted(lin.segs.items()):
        for t in range(s["b"] + 1, min(s["e"] + 1 + p["gap"], n_frames - 1) + 1):
            tm = min(t - 1, s["e"])
            a_m = A(stats, m, tm)
            if a_m < p["min_area"]:
                continue
            cy_m, cx_m = C(stats, m, tm)
            dm = diam(a_m)
            news = []
            for n in births.get(t, ()):
                if n == m or A(stats, n, t) < p["min_area"]:
                    continue
                cy, cx = C(stats, n, t)
                d = float(np.hypot(cy - cy_m, cx - cx_m))
                if d <= p["adj_diam"] * dm:
                    news.append((NEW, n, A(stats, n, t), cy, cx, d))
            if not news:
                continue
            opts = []
            alive = t <= s["e"]
            if alive:
                cy, cx = C(stats, m, t)
                opts.append(
                    (
                        SELF,
                        m,
                        A(stats, m, t),
                        cy,
                        cx,
                        float(np.hypot(cy - cy_m, cx - cx_m)),
                    )
                )
            news.sort(key=lambda o: o[5])
            opts += news[: max(p["K"] - len(opts), 0)]
            mt = (a_m, cy_m, cx_m, dm)
            pairs = []
            for i in range(len(opts)):
                for j in range(i + 1, len(opts)):
                    o1, o2 = opts[i], opts[j]
                    if o1[0] == NEW and o2[0] == NEW and alive and not p["orphan"]:
                        continue
                    f = pair_feats(o1, o2, mt)
                    cost = f[3] + 0.5 * (o1[5] + o2[5]) / dm
                    pairs.append((cost, i, j, f))
            if not pairs:
                continue
            pairs.sort(key=lambda z: z[0])
            pairs = pairs[: p["max_pairs"]]
            g = len(gmeta)
            gmeta.append((m, t, tm))
            mx.append(_mother_x(stats, m, tm, node_row, dm))
            base = len(ometa)
            for o in opts:
                ometa.append((g, o[0], o[1]))
                ox.append(
                    np.concatenate(
                        [
                            node_row(t, o[1]),
                            [
                                (o[3] - cy_m) / dm,
                                (o[4] - cx_m) / dm,
                                o[5] / dm,
                                o[2] / a_m,
                                float(o[0] == SELF),
                                float(t - tm),
                            ],
                        ]
                    )
                )
            for _cost, i, j, f in pairs:
                pidx.append((base + i, base + j))
                pgrp.append(g)
                px.append(f)

    def arr(x, shape, dt):
        return np.asarray(x, dt).reshape(shape)

    return {
        "mother_x": arr(mx, (-1, MOTHER_DIM), np.float32),
        "group_meta": arr(gmeta, (-1, 3), np.int64),
        "opt_x": arr(ox, (-1, OPT_DIM), np.float32),
        "opt_meta": arr(ometa, (-1, 3), np.int64),
        "pair_idx": arr(pidx, (-1, 2), np.int64),
        "pair_group": arr(pgrp, (-1,), np.int64),
        "pair_x": arr(px, (-1, PAIR_DIM), np.float32),
    }


def _norm_img(img: np.ndarray) -> np.ndarray:
    """Gray image stretched between its 1st and 99th percentile onto [0, 255]."""
    g = img.astype(np.float32)
    if g.ndim == 3:
        g = g.mean(-1)
    lo, hi = np.percentile(g, (1, 99))
    return np.clip((g - lo) / max(hi - lo, 1e-6), 0.0, 1.0) * 255.0


def _num(path: Path) -> int:
    """Integer in the file name (mask012.tif -> 12), so 't10' sorts after 't9'."""
    return int(re.findall(r"\d+", path.name)[-1])


def _read_image(path: Path) -> np.ndarray:
    import tifffile

    try:
        return tifffile.imread(str(path))
    except Exception:  # e.g. LZW-compressed input without the imagecodecs package
        from PIL import Image

        return np.asarray(Image.open(str(path)))


class FrameRows:
    """`node_row(t, label)` over a RES directory and its raw images; one feature pass per frame."""

    def __init__(self, res_dir: Path, img_dir: Path, limit: int | None = None):
        self.masks = sorted(Path(res_dir).glob("mask*.tif"), key=_num)
        imgs = sorted(Path(img_dir).glob("t*.tif"), key=_num)
        self.imgs = imgs or sorted(Path(img_dir).glob("*.tif"), key=_num)
        if limit:  # the RES covers only the first `limit` frames (debug runs)
            self.imgs = self.imgs[:limit]
        if len(self.masks) != len(self.imgs):
            raise ValueError(
                f"{res_dir}: {len(self.masks)} masks vs {len(self.imgs)} images"
            )
        self._cache: dict[int, np.ndarray] = {}

    def __call__(self, t: int, label: int) -> np.ndarray:
        import tifffile

        if t not in self._cache:
            lab = tifffile.imread(str(self.masks[t]))
            img = _norm_img(_read_image(self.imgs[t]))
            self._cache[t] = node_features(lab, img, n_rows=int(lab.max()))
        return self._cache[t][label - 1]
