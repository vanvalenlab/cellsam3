"""P5 lineage candidates: the GT-free Track-Event DAG hypergraph and its visual crops.

Port of step 4 "cands" of `l141_challenge.lineage` (training repo `4b413174`):
`linchallenge.p4_cands` 48-66, `dag_cand.FrameWindowCache` 256-454,
`dag_cand.compute_constellation_kinematics` 461-499, `dag_cand.build_unit_hypergraph` 707-1161
(the GT branch, `sc is not None`, is dropped), `lincand.params_key / pair_feats / _mother_x /
_alive_index / _cut_opts / _norm_img`, `nodefeat.node_features`; the stats and the crops are in
`p5_stats` and `p5_crops`. Function bodies are copied: every float op, dtype cast, sort order and
dict insertion order is the reference's. Only the I/O changed: in-memory arrays in, arrays out.

Public entry: `build_cands(term_labels, term_rows, raw_frames, cand_cfg)`. The returned dict holds
exactly what `linchallenge._load(cands.npz)` gives in the reference after `l141_challenge.lineage`
wrote `cands.npz`, plus the two non-array inputs the reference predict / decode read from the same
step (`stats`, `n_frames`); see `build_cands`.
"""

# ruff: noqa: E741  (the reference names labels `l`; the bodies are kept verbatim)
from __future__ import annotations

from collections import OrderedDict, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from cellsam3.video.lineage.p5_crops import extract_vis_arrays
from cellsam3.video.lineage.p5_stats import A, C, Lineage, diam, stats_from_labels

P4_KIND = "p4_vis_dag_milp"
P4_BUNDLE_KIND = "p4_vis_dag_milp_bundle"
CONFIG_PATH = Path(__file__).with_name("lineage_p5.json")

# nodefeat
FEATURE_NAMES = (
    "area",
    "cy", "cx",
    "eq_diam",
    "i_yy", "i_xx", "i_yx",
    "int_min", "int_max", "int_mean", "int_std",
    "border_dist",
)
N_FEATURES = len(FEATURE_NAMES)

# lincand
MOTHER_DIM = N_FEATURES + 2
OPT_DIM = N_FEATURES + 6
OPT_DIM_CUT = OPT_DIM + 2
PAIR_DIM = 5
NULL, DIV, MISS, AMBIG = 0, 1, 2, 3
SELF, NEW, CUT = 0, 1, 2

# dag_cand
MOTHER_DAG_DIM = 8
PAIR_DAG_DIM = 14
MERGE_DIM = 14
CLUMP_DIM = 10
KYMO_T = 5
KYMO_L = 32


def load_config(path: Path | str | None = None) -> dict:
    """The lineage config (`lineage_p5.json` shipped with the package by default)."""
    return json.loads(Path(path or CONFIG_PATH).read_text())


# ================================================================================================ lincand

def params_key(p: dict) -> str:
    return hashlib.sha1(json.dumps(p, sort_keys=True).encode()).hexdigest()[:12]


def pair_feats(o1, o2, m) -> np.ndarray:
    a_m, cy_m, cx_m, dm = m
    a1, a2 = o1[2], o2[2]
    sib = np.hypot(o1[3] - o2[3], o1[4] - o2[4]) / dm
    mid = np.hypot((o1[3] + o2[3]) / 2 - cy_m, (o1[4] + o2[4]) / 2 - cx_m) / dm
    return np.array([sib, min(a1, a2) / max(a1, a2), (a1 + a2) / a_m,
                     abs(a1 + a2 - a_m) / a_m, mid], np.float32)


def _mother_x(stats, m, tm, node_row, dm):
    s = stats[m]
    t0 = max(s["b"], tm - 2)
    a_ratio = A(stats, m, tm) / max(A(stats, m, t0), 1.0)
    (y1, x1), (y0, x0) = C(stats, m, tm), C(stats, m, t0)
    return np.concatenate([node_row(tm, m), [a_ratio, np.hypot(y1 - y0, x1 - x0) / dm]])


def _alive_index(stats, n_frames):
    """`{t: (labels, cy, cx)}` of labels alive at t-1 AND t (b < t <= e), for cut options."""
    acc: dict[int, list] = {}
    for lab, s in stats.items():
        for t in range(int(s["b"]) + 1, int(s["e"]) + 1):
            acc.setdefault(t, []).append(lab)
    out = {}
    for t, labs in acc.items():
        labs = np.asarray(sorted(labs), np.int64)
        cy = np.array([C(stats, int(l), t)[0] for l in labs])
        cx = np.array([C(stats, int(l), t)[1] for l in labs])
        out[t] = (labs, cy, cx)
    return out


def _cut_opts(stats, alive, m, t, cy_m, cx_m, dm, p):
    """Cut options of group (m, t), nearest first, at most `K_cut`."""
    if t not in alive:
        return []
    labs, cy, cx = alive[t]
    d = np.hypot(cy - cy_m, cx - cx_m)
    out = []
    for i in np.flatnonzero(d <= p["adj_diam"] * dm):
        s = int(labs[i])
        if s == m:
            continue
        a = A(stats, s, t)
        if a < p["min_area"]:
            continue
        y0, x0 = C(stats, s, t - 1)
        jump = float(np.hypot(cy[i] - y0, cx[i] - x0)) / diam(A(stats, s, t - 1))
        if jump < p["cut_jump_min"]:
            continue
        out.append((CUT, s, a, float(cy[i]), float(cx[i]), float(d[i]), jump))
    out.sort(key=lambda o: (o[5], o[1]))
    return out[: int(p["K_cut"])]



def _to_2d_float(img: np.ndarray) -> np.ndarray:
    g = np.asarray(img)
    if g.ndim == 3:
        g = (
            g.mean(0)
            if g.shape[0] in (1, 2, 3, 4) and g.shape[0] < min(g.shape[1], g.shape[2]) and g.shape[-1] > 4
            else g.mean(-1)
        )
    g = g.astype(np.float32, copy=False)
    if not np.isfinite(g).all():
        g = np.nan_to_num(g, nan=0.0, posinf=65535.0, neginf=0.0)
    return g


def _norm_img(img: np.ndarray) -> np.ndarray:
    g = _to_2d_float(img)
    lo, hi = np.percentile(g, (1, 99))
    return np.clip((g - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0) * 255.0



# ================================================================================================ nodefeat

def node_features(labels: np.ndarray, image: np.ndarray | None = None,
                  n_rows: int | None = None) -> np.ndarray:
    """`labels (H,W) uint16` (0 = background, value = row+1) -> `[R, N_FEATURES] float32`.

    Rows absent from this frame are all-zero, so row `label - 1` stays aligned with the label.
    One grouped pass: non-zero pixels are sorted by label once and every statistic is a
    segmented reduction.
    """
    if labels.ndim != 2:
        raise ValueError(f"expected a 2D label frame, got shape {labels.shape}")
    H, W = labels.shape
    S = float(max(H, W))
    R = int(n_rows if n_rows is not None else (labels.max() if labels.size else 0))
    out = np.zeros((R, N_FEATURES), np.float32)
    if R == 0:
        return out

    flat = np.ascontiguousarray(labels).ravel()
    idx = np.flatnonzero(flat)
    if idx.size == 0:
        return out
    vals = flat[idx]
    order = np.argsort(vals, kind="stable")
    idx, vals = idx[order], vals[order]
    starts = np.concatenate(([0], np.flatnonzero(np.diff(vals)) + 1))
    ends = np.concatenate((starts[1:], [vals.size]))
    ys, xs = np.divmod(idx, W)

    gray = None
    if image is not None:
        g = np.asarray(image)
        gray = (g.mean(-1) if g.ndim == 3 else g).astype(np.float32).ravel() / 255.0

    for s, e in zip(starts, ends):
        r = int(vals[s]) - 1                      # label value is row+1
        if not (0 <= r < R):
            continue
        y, x = ys[s:e].astype(np.float64), xs[s:e].astype(np.float64)
        a = float(e - s)
        cy, cx = y.mean(), x.mean()
        dy, dx = y - cy, x - cx
        # normalise the second moments by area so they describe SHAPE, not size -- size is
        # already carried by `area`, and leaving it in would make the two features collinear.
        f = [a / (S * S), cy / S, cx / S, 2.0 * np.sqrt(a / np.pi) / S,
             float((dy * dy).mean()) / (S * S), float((dx * dx).mean()) / (S * S),
             float((dy * dx).mean()) / (S * S)]
        if gray is not None:
            v = gray[idx[s:e]]
            f += [float(v.min()), float(v.max()), float(v.mean()), float(v.std())]
        else:
            f += [0.0, 0.0, 0.0, 0.0]
        f.append(float(min(cy, cx, H - 1 - cy, W - 1 - cx)) / S)
        out[r] = f
    return out


# ================================================================================================ dag_cand

class FrameWindowCache:
    """Sliding LRU frame cache providing `node_row(t, lab)`, raw SNR, bboxes, containment, and kymographs."""

    def __init__(self, masks, imgs, max_cached: int = 2048):
        self.masks = masks
        self.imgs = imgs
        if len(self.masks) != len(self.imgs):
            raise ValueError(f"{len(self.masks)} masks vs {len(self.imgs)} images")
        self.n_frames = len(self.masks)
        self.max_cached = max_cached
        self._frames: OrderedDict[int, dict] = OrderedDict()
        self._nf_cache: dict[int, np.ndarray] = {}
        self._raw_stats_cache: dict[int, dict[int, tuple]] = {}
        self._cont_cache: dict[tuple[int, int, int, int, int], tuple[float, float]] = {}

    def _load_frame(self, t: int) -> dict:
        t = int(np.clip(t, 0, self.n_frames - 1))
        if t in self._frames:
            self._frames.move_to_end(t)
            return self._frames[t]

        lab = self.masks[t].astype(np.int32)
        raw = self.imgs[t]
        if raw.ndim == 3 or not np.isfinite(raw).all():
            raw = _to_2d_float(raw)
        H, W = lab.shape

        if t not in self._nf_cache or t not in self._raw_stats_cache:
            norm = _norm_img(raw)
            max_lab = int(lab.max()) if lab.size else 0
            if t not in self._nf_cache:
                self._nf_cache[t] = node_features(lab, norm, n_rows=max_lab)

            if t not in self._raw_stats_cache:
                rstats: dict[int, tuple] = {}
                if max_lab > 0:
                    slices = ndi.find_objects(lab)
                    for idx0, sl in enumerate(slices):
                        if sl is None:
                            continue
                        l_id = idx0 + 1
                        sy, sx = sl
                        y0, y1 = int(sy.start), int(sy.stop) - 1
                        x0, x1 = int(sx.start), int(sx.stop) - 1
                        py0, py1 = max(0, y0 - 5), min(H, y1 + 6)
                        px0, px1 = max(0, x0 - 5), min(W, x1 + 6)
                        sub_l = lab[py0:py1, px0:px1]
                        sub_r = raw[py0:py1, px0:px1]
                        m_in = sub_l == l_id
                        m_bg = sub_l == 0
                        vals_in = sub_r[m_in]
                        mu_in = float(vals_in.mean()) if vals_in.size else 0.0
                        sd_in = float(vals_in.std()) if vals_in.size else 0.0
                        if m_bg.any():
                            vals_bg = sub_r[m_bg]
                            mu_bg = float(vals_bg.mean())
                            sd_bg = float(vals_bg.std()) + 1e-3
                        else:
                            mu_bg = float(sub_r.mean())
                            sd_bg = float(sub_r.std()) + 1e-3
                        signed_snr = float(np.clip((mu_in - mu_bg) / sd_bg, -50.0, 50.0))
                        abs_snr = float(np.log1p(abs(signed_snr)))
                        tex_ratio = float(np.clip(sd_in / sd_bg, 0.0, 20.0))
                        rstats[l_id] = (y0, y1, x0, x1, abs_snr, signed_snr, tex_ratio, float( np.log1p(sd_bg) ))
                self._raw_stats_cache[t] = rstats

        rec = {"lab": lab, "raw": raw}
        self._frames[t] = rec
        while len(self._frames) > self.max_cached:
            self._frames.popitem(last=False)
        return rec

    def node_row(self, t: int, label: int) -> np.ndarray:
        if t not in self._nf_cache:
            self._load_frame(t)
        return self._nf_cache[t][label - 1]

    def raw_info(self, t: int, label: int) -> tuple:
        """`(y0, y1, x0, x1, log_abs_snr, signed_snr, tex_ratio, log_bg_sd)`."""
        if t not in self._raw_stats_cache:
            self._load_frame(t)
        return self._raw_stats_cache[t].get(int(label), (0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0))

    def directional_containment(
        self, t_parent: int, parent_lab: int, d_parent: float, t_child: int, child_lab: int
    ) -> tuple[float, float]:
        """Return `(dilated_containment, exact_iom)` of `child_lab@t_child` inside `parent_lab@t_parent`."""
        rad = int(min(24, max(3, np.ceil(0.35 * d_parent))))
        ckey = (int(t_parent), int(parent_lab), rad, int(t_child), int(child_lab))
        cached = self._cont_cache.get(ckey)
        if cached is not None:
            return cached
        bp = self.raw_info(t_parent, parent_lab)
        bc = self.raw_info(t_child, child_lab)
        # Quick bounding-box disjointness check before touching pixel arrays
        if bc[1] < bp[0] - rad or bc[0] > bp[1] + rad or bc[3] < bp[2] - rad or bc[2] > bp[3] + rad:
            self._cont_cache[ckey] = (0.0, 0.0)
            return 0.0, 0.0

        fp = self._load_frame(t_parent)["lab"]
        fc = self._load_frame(t_child)["lab"]
        H, W = fp.shape
        wy0 = max(0, min(bp[0], bc[0]) - rad)
        wy1 = min(H, max(bp[1], bc[1]) + rad + 1)
        wx0 = max(0, min(bp[2], bc[2]) - rad)
        wx1 = min(W, max(bp[3], bc[3]) + rad + 1)

        mp = fp[wy0:wy1, wx0:wx1] == int(parent_lab)
        mc = fc[wy0:wy1, wx0:wx1] == int(child_lab)
        area_c = int(mc.sum())
        if area_c == 0:
            self._cont_cache[ckey] = (0.0, 0.0)
            return 0.0, 0.0
        area_p = int(mp.sum())
        exact_inter = int((mp & mc).sum())
        iom = exact_inter / max(min(area_c, area_p), 1)
        dil_p = ndi.maximum_filter(mp, size=2 * rad + 1)
        dil_inter = int((dil_p & mc).sum())
        res = (float(dil_inter / area_c), float(iom))
        self._cont_cache[ckey] = res
        return res

    def extract_axial_kymo(
        self,
        t_center: int,
        parent_lab: int,
        t_parent: int,
        c1_lab: int,
        c2_lab: int,
        t_children: int,
        cy1: float,
        cx1: float,
        cy2: float,
        cx2: float,
        d_scale: float,
    ) -> np.ndarray:
        """Extract swap-covariant `(3, 5, 32)` `uint8` (`[0..254]`) enclosing axial kymograph.

        Under `(c1, c2) -> (c2, c1)`, `ch0` and `ch1` reverse along axis `-1`, and `ch2` maps to
        `254 - ch2[..., ::-1]` with zero rounding asymmetry (`127 + round(127 * diff)`).
        """
        bp = self.raw_info(t_parent, parent_lab)
        b1 = self.raw_info(t_children, c1_lab)
        b2 = self.raw_info(t_children, c2_lab)
        y0 = min(bp[0], b1[0], b2[0])
        y1 = max(bp[1], b1[1], b2[1])
        x0 = min(bp[2], b1[2], b2[2])
        x1 = max(bp[3], b1[3], b2[3])

        span = max(float(y1 - y0 + 1), float(x1 - x0 + 1), 2.0 * float(d_scale), 8.0) * 1.25
        half_L = 0.5 * span
        half_W = max(2.0, 0.5 * float(d_scale))

        mid_y = 0.5 * (cy1 + cy2)
        mid_x = 0.5 * (cx1 + cx2)
        dy = cy2 - cy1
        dx = cx2 - cx1
        norm = float(np.hypot(dy, dx))
        if norm > 1e-6:
            uy, ux = dy / norm, dx / norm
        else:
            uy, ux = 0.0, 1.0
        py, px = -ux, uy

        s_ax = np.linspace(-half_L, half_L, KYMO_L, dtype=np.float64)[:, None]     # (32, 1)
        s_tr = np.linspace(-half_W, half_W, 7, dtype=np.float64)[None, :]          # (1, 7)
        gy = np.rint(mid_y + s_ax * uy + s_tr * py).astype(np.int64)               # (32, 7)
        gx = np.rint(mid_x + s_ax * ux + s_tr * px).astype(np.int64)               # (32, 7)

        f0 = self._load_frame(t_center)
        H, W = f0["lab"].shape
        valid = (gy >= 0) & (gy < H) & (gx >= 0) & (gx < W)
        gy_c = np.clip(gy, 0, H - 1)
        gx_c = np.clip(gx, 0, W - 1)
        v_f = valid.astype(np.float32)
        denom = np.maximum(v_f.sum(axis=1), 1.0)                                   # (32,)

        raw_prof = np.zeros((KYMO_T, KYMO_L), np.float32)
        par_prof = np.zeros((KYMO_T, KYMO_L), np.float32)
        kid_diff = np.zeros((KYMO_T, KYMO_L), np.float32)

        for ti, dt in enumerate((-2, -1, 0, 1, 2)):
            fq = self._load_frame(t_center + dt)
            im_s = fq["raw"][gy_c, gx_c] * v_f
            lb_s = fq["lab"][gy_c, gx_c]
            raw_prof[ti] = im_s.sum(axis=1) / denom
            par_prof[ti] = (((lb_s == int(parent_lab)) & valid).astype(np.float32).sum(axis=1)) / denom
            m1 = ((lb_s == int(c1_lab)) & valid).astype(np.float32)
            m2 = ((lb_s == int(c2_lab)) & valid).astype(np.float32)
            kid_diff[ti] = (m1 - m2).sum(axis=1) / denom

        in_cov = valid.mean(axis=1) >= 0.5
        vals = raw_prof[:, in_cov] if in_cov.any() else raw_prof
        lo, hi = np.percentile(vals, [1, 99])
        raw_norm = np.clip((raw_prof - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
        raw_norm[:, ~valid.any(axis=1)] = 0.0

        ch0 = np.rint(raw_norm * 254.0).astype(np.uint8)
        ch1 = np.rint(np.clip(par_prof, 0.0, 1.0) * 254.0).astype(np.uint8)
        ch2 = (127 + np.rint(np.clip(kid_diff, -1.0, 1.0) * 127.0).astype(np.int32)).astype(np.uint8)
        return np.stack([ch0, ch1, ch2], axis=0)


def compute_constellation_kinematics(stats: dict, n_frames: int, k_nn: int = 6) -> dict[tuple[int, int], tuple]:
    """Per `(label, t)` with `b < t <= e`: `(raw_jump, rel_jump, rel_dy, rel_dx, area_ratio)`."""
    by_t: dict[int, list[int]] = defaultdict(list)
    for lab, s in stats.items():
        for t in range(int(s["b"]) + 1, int(s["e"]) + 1):
            by_t[t].append(int(lab))

    out: dict[tuple[int, int], tuple] = {}
    for t, labs in by_t.items():
        n = len(labs)
        y0 = np.array([C(stats, l, t - 1)[0] for l in labs], np.float64)
        x0 = np.array([C(stats, l, t - 1)[1] for l in labs], np.float64)
        y1 = np.array([C(stats, l, t)[0] for l in labs], np.float64)
        x1 = np.array([C(stats, l, t)[1] for l in labs], np.float64)
        a0 = np.array([A(stats, l, t - 1) for l in labs], np.float64)
        a1 = np.array([A(stats, l, t) for l in labs], np.float64)
        dy = y1 - y0
        dx = x1 - x0

        if n > 1:
            dist2 = (y0[:, None] - y0[None, :]) ** 2 + (x0[:, None] - x0[None, :]) ** 2
            np.fill_diagonal(dist2, np.inf)
            k_use = min(k_nn, n - 1)
            nn_idx = np.argpartition(dist2, k_use - 1, axis=1)[:, :k_use]
            med_dy = np.median(dy[nn_idx], axis=1)
            med_dx = np.median(dx[nn_idx], axis=1)
        else:
            med_dy = np.zeros(n, np.float64)
            med_dx = np.zeros(n, np.float64)

        for i, l in enumerate(labs):
            d0 = max(diam(a0[i]), 1.0)
            raw_j = float(np.hypot(dy[i], dx[i]) / d0)
            rdy = float((dy[i] - med_dy[i]) / d0)
            rdx = float((dx[i] - med_dx[i]) / d0)
            rel_j = float(np.hypot(rdy, rdx))
            ar = float(a1[i] / max(a0[i], 1.0))
            out[(l, t)] = (raw_j, rel_j, rdy, rdx, ar)
    return out


def build_unit_hypergraph(
    lin: Lineage,
    stats: dict,
    n_frames: int,
    fw: FrameWindowCache,
    p: dict,
) -> tuple[dict, dict]:
    """Build general-purpose DAG hypergraph (`SPLIT`, `MERGE`, `CLUMP`) for one unit."""
    births = lin.by_birth()
    ends: dict[int, list[int]] = defaultdict(list)
    for sid, s in lin.segs.items():
        ends[int(s["e"])].append(int(sid))

    alive_ix = _alive_index(stats, n_frames)
    kin = compute_constellation_kinematics(stats, n_frames)

    # Frame-level crowd index (`n2, n4, nn`) + median cell area per frame
    by_frame: dict[int, tuple] = {}
    acc_f: dict[int, list[int]] = defaultdict(list)
    for lab, s in stats.items():
        for t in range(int(s["b"]), int(s["e"]) + 1):
            acc_f[t].append(int(lab))
    med_area_by_t: dict[int, float] = {}
    for t, labs in acc_f.items():
        la = np.asarray(sorted(labs), np.int64)
        cy = np.array([C(stats, int(l), t)[0] for l in la], np.float64)
        cx = np.array([C(stats, int(l), t)[1] for l in la], np.float64)
        aa = np.array([A(stats, int(l), t) for l in la], np.float64)
        by_frame[t] = (la, cy, cx, aa)
        med_area_by_t[t] = float(np.median(aa)) if aa.size else 100.0

    # ------------------------------------------------------------------
    # 1. Build 2->1 `MERGE` candidates first so `SPLIT` & `CLUMP` see incoming merges!
    # ------------------------------------------------------------------
    merge_meta_list = []   # (c_lab, t, p1_lab, tm1, p2_lab, tm2)
    merge_x_list = []
    merge_kymo_list = []
    merges_into: dict[int, list[int]] = defaultdict(list)  # c_lab -> [merge_idx, ...]

    for c_lab, sc_seg in sorted(lin.segs.items()):
        cb, ce = int(sc_seg["b"]), int(sc_seg["e"])
        t_start = max(1, cb)
        for t in range(t_start, min(ce, n_frames - 1) + 1):
            a_c = A(stats, c_lab, t)
            if a_c < p["min_area"]:
                continue
            cy_c, cx_c = C(stats, c_lab, t)
            dc = diam(a_c)

            # Collect terminating neighbor tracks `p2 != c_lab` ending at `tm in [max(0, t-2), t-1]`
            term_cands = []
            for tm in range(max(0, t - int(p["gap"])), t):
                for p2 in ends.get(tm, ()):
                    if p2 == c_lab:
                        continue
                    a2 = A(stats, p2, tm)
                    if a2 < 8.0:  # allow small specks >= 8px so speck absorption is represented
                        continue
                    y2, x2 = C(stats, p2, tm)
                    dist = float(np.hypot(y2 - cy_c, x2 - cx_c))
                    if dist > 2.5 * dc:
                        continue
                    cont2, iom2 = fw.directional_containment(t, c_lab, dc, tm, p2)
                    if cont2 < 0.35 and dist > 1.2 * dc:
                        continue
                    term_cands.append((dist, p2, tm, a2, y2, x2, cont2, iom2))

            if not term_cands:
                continue
            term_cands.sort(key=lambda z: z[0])
            term_cands = term_cands[:4]

            c_alive_prev = cb <= t - 1 <= ce
            c_raw = fw.raw_info(t, c_lab)

            pairs_m = []
            if c_alive_prev:
                tm1 = t - 1
                a1 = A(stats, c_lab, tm1)
                y1, x1 = C(stats, c_lab, tm1)
                cont1, iom1 = fw.directional_containment(t, c_lab, dc, tm1, c_lab)
                for _dist2, p2, tm2, a2, y2, x2, cont2, iom2 in term_cands:
                    pairs_m.append((c_lab, tm1, a1, y1, x1, cont1, iom1, p2, tm2, a2, y2, x2, cont2, iom2))
            elif cb == t and len(term_cands) >= 2:
                # Newborn merged blob formed by two terminating tracks `(p1, p2)`
                for i in range(min(len(term_cands), 3)):
                    for j in range(i + 1, min(len(term_cands), 3)):
                        _, p1, tm1, a1, y1, x1, cont1, iom1 = term_cands[i]
                        _, p2, tm2, a2, y2, x2, cont2, iom2 = term_cands[j]
                        pairs_m.append((p1, tm1, a1, y1, x1, cont1, iom1, p2, tm2, a2, y2, x2, cont2, iom2))

            for p1, tm1, a1, y1, x1, cont1, iom1, p2, tm2, a2, y2, x2, cont2, iom2 in pairs_m[:3]:
                r1_raw = fw.raw_info(tm1, p1)
                r2_raw = fw.raw_info(tm2, p2)
                sep_p = float(np.hypot(y2 - y1, x2 - x1)) / dc
                mid_d = float(np.hypot(0.5 * (y1 + y2) - cy_c, 0.5 * (x1 + x2) - cx_c)) / dc
                sum_ratio = float((a1 + a2) / max(a_c, 1.0))
                cons_err = abs(sum_ratio - 1.0)
                sym_area = float(min(a1, a2) / max(a1, a2, 1.0))
                a_swell = float(a_c / max(a1, 1.0)) if p1 == c_lab else sum_ratio

                mf = np.array([
                    sep_p,
                    mid_d,
                    sum_ratio,
                    cons_err,
                    sym_area,
                    a_swell,
                    min(cont1, cont2),
                    max(cont1, cont2),
                    min(iom1, iom2),
                    float(t - min(tm1, tm2)),
                    c_raw[4],                      # merged raw log_snr
                    min(r1_raw[4], r2_raw[4]),     # min parent raw log_snr (speck detector!)
                    abs(r1_raw[4] - r2_raw[4]),
                    float(p1 == c_lab),
                ], dtype=np.float32)

                mk = fw.extract_axial_kymo(
                    t_center=t,
                    parent_lab=c_lab,
                    t_parent=t,
                    c1_lab=p1,
                    c2_lab=p2,
                    t_children=min(tm1, tm2),
                    cy1=y1,
                    cx1=x1,
                    cy2=y2,
                    cx2=x2,
                    d_scale=dc,
                )
                mi = len(merge_meta_list)
                merge_meta_list.append((c_lab, t, p1, tm1, p2, tm2))
                merge_x_list.append(mf)
                merge_kymo_list.append(mk)
                merges_into[c_lab].append(mi)

    # ------------------------------------------------------------------
    # 2. Build 1->2 `SPLIT` groups (100% B84 superset + physics-gated extra cuts) & `CLUMP` bridges
    # ------------------------------------------------------------------
    mx, m_dag_x, gmeta, g_is_base = [], [], [], []
    ox, ometa = [], []
    pidx, pgrp, px, p_dag_x, pkymo, p_is_base = [], [], [], [], [], []
    clump_meta_list, clump_x_list = [], []

    clump_window = 8

    for m, s in sorted(lin.segs.items()):
        sb, se = int(s["b"]), int(s["e"])
        for t in range(sb + 1, min(se + 1 + int(p["gap"]), n_frames - 1) + 1):
            tm = min(t - 1, se)
            a_m = A(stats, m, tm)
            if a_m < p["min_area"]:
                continue
            cy_m, cx_m = C(stats, m, tm)
            dm = diam(a_m)
            alive = t <= se

            # Exact B84 `news` and `base_cuts`
            news = []
            for n in births.get(t, ()):
                if n == m or A(stats, n, t) < p["min_area"]:
                    continue
                cy, cx = C(stats, n, t)
                d = float(np.hypot(cy - cy_m, cx - cx_m))
                if d <= p["adj_diam"] * dm:
                    news.append((NEW, int(n), A(stats, n, t), cy, cx, d, 0.0))
            base_cuts = _cut_opts(stats, alive_ix, m, t, cy_m, cx_m, dm, p)
            base_cut_labs = {int(o[1]) for o in base_cuts}

            # Physics-gated extra `cut` options (`0 <= jump < cut_jump_min` or extra nearby `cut` for `cut+cut`)
            extra_cuts = []
            if t in alive_ix:
                labs_a, cy_a, cx_a = alive_ix[t]
                d_a = np.hypot(cy_a - cy_m, cx_a - cx_m)
                m_shrink = (A(stats, m, t) / a_m) if alive else 0.0
                for idx_a in np.flatnonzero(d_a <= 2.2 * dm):
                    s_lab = int(labs_a[idx_a])
                    if s_lab == m or s_lab in base_cut_labs:
                        continue
                    a_s = A(stats, s_lab, t)
                    if a_s < p["min_area"]:
                        continue
                    raw_j, rel_j, _rdy, _rdx, ar_s = kin.get((s_lab, t), (0.0, 0.0, 0.0, 0.0, 1.0))
                    cont_s, _iom_s = fw.directional_containment(tm, m, dm, t, s_lab)
                    if cont_s < 0.45:
                        continue
                    cue_speck = ar_s >= 2.2
                    cue_rel = rel_j >= 0.55
                    cue_shrink = alive and (m_shrink <= 0.72) and (abs(A(stats, m, t) + a_s - a_m) / a_m <= 0.35)
                    cue_dead = (not alive) and (t == se + 1) and (cont_s >= 0.55)
                    if cue_speck or cue_rel or cue_shrink or cue_dead:
                        extra_cuts.append((CUT, s_lab, a_s, float(cy_a[idx_a]), float(cx_a[idx_a]),
                                           float(d_a[idx_a]), raw_j))
                extra_cuts.sort(key=lambda o: (o[5], o[1]))
                extra_cuts = extra_cuts[:3]

            if not news and not base_cuts and not extra_cuts:
                continue

            # Assemble exact B84 option list FIRST so `base_pairs` match `lincand.py` 100%
            opts = []
            if alive:
                cy_s, cx_s = C(stats, m, t)
                opts.append((SELF, int(m), A(stats, m, t), cy_s, cx_s,
                             float(np.hypot(cy_s - cy_m, cx_s - cx_m)), 0.0))
            news.sort(key=lambda o: o[5])
            opts += news[: max(int(p["K"]) - len(opts), 0)]
            opts += base_cuts
            n_base_opts = len(opts)
            opts += extra_cuts

            mt = (a_m, cy_m, cx_m, dm)
            base_pairs = []
            for i in range(n_base_opts):
                for j in range(i + 1, n_base_opts):
                    o1, o2 = opts[i], opts[j]
                    if o1[0] == NEW and o2[0] == NEW and alive and not p["orphan"]:
                        continue
                    if o1[0] == CUT and o2[0] == CUT:
                        continue
                    f = pair_feats(o1, o2, mt)
                    cost = float(f[3] + 0.5 * (o1[5] + o2[5]) / dm)
                    base_pairs.append((cost, i, j, f, True))
            base_pairs.sort(key=lambda z: z[0])
            base_pairs = base_pairs[: int(p["max_pairs"])]

            # Physics-gated extra pairs (`cut+cut` among `base_cuts + extra_cuts`, or pairs using `extra_cuts`)
            extra_pairs = []
            for i in range(len(opts)):
                for j in range(i + 1, len(opts)):
                    uses_extra_opt = (i >= n_base_opts) or (j >= n_base_opts)
                    o1, o2 = opts[i], opts[j]
                    is_cc = (o1[0] == CUT) and (o2[0] == CUT)
                    if not uses_extra_opt and not is_cc:
                        continue
                    if o1[0] == NEW and o2[0] == NEW and alive and not p["orphan"]:
                        continue
                    f = pair_feats(o1, o2, mt)
                    # Strict physical admissibility on extra pairs to keep burden low
                    if f[0] > 2.8 or f[3] > 0.50:
                        continue
                    c1_cont, _ = fw.directional_containment(tm, m, dm, t, int(o1[1]))
                    c2_cont, _ = fw.directional_containment(tm, m, dm, t, int(o2[1]))
                    if min(c1_cont, c2_cont) < 0.45:
                        continue
                    if is_cc:
                        # For `cut+cut`, require either mother ended / shrank OR at least one speck-takeover / rel-jump
                        _, rj1, _, _, ar1 = kin.get((int(o1[1]), t), (0.0, 0.0, 0.0, 0.0, 1.0))
                        _, rj2, _, _, ar2 = kin.get((int(o2[1]), t), (0.0, 0.0, 0.0, 0.0, 1.0))
                        m_ended_or_shrank = (not alive) or (A(stats, m, t) / a_m <= 0.78)
                        if not (m_ended_or_shrank or max(ar1, ar2) >= 2.2 or max(rj1, rj2) >= 0.65):
                            continue
                    cost = float(f[3] + 0.5 * (o1[5] + o2[5]) / dm - 0.25 * min(c1_cont, c2_cont))
                    extra_pairs.append((cost, i, j, f, False))

            extra_pairs.sort(key=lambda z: z[0])
            extra_pairs = extra_pairs[:4]

            all_pairs = base_pairs + extra_pairs
            if not all_pairs:
                continue

            # Trim unused options if some `extra_cuts` didn't enter any pair
            used_opt_local = sorted({idx for _c, i, j, _f, _b in all_pairs for idx in (i, j)})
            remap_opt = {old_i: new_i for new_i, old_i in enumerate(used_opt_local)}
            opts_kept = [opts[old_i] for old_i in used_opt_local]

            g = len(gmeta)
            gmeta.append((m, t, tm))
            g_is_base.append(len(base_pairs) > 0)
            mx.append(_mother_x(stats, m, tm, fw.node_row, dm))

            # Mother DAG physics + clump context features (`MOTHER_DAG_DIM = 8`)
            m_raw = fw.raw_info(tm, m)
            la_f, cy_f, cx_f, _aa_f = by_frame.get(tm, (np.zeros(0, np.int64), np.zeros(0), np.zeros(0), np.zeros(0)))
            other_m = la_f != m
            d_crowd = np.hypot(cy_f[other_m] - cy_m, cx_f[other_m] - cx_m) / dm if other_m.any() else np.zeros(0)
            crowd_n2 = float(np.log1p((d_crowd <= 2.0).sum()))
            nn_dist = float(min(d_crowd.min(), 5.0)) if d_crowd.size else 5.0

            recent_merges = [
                mi for mi in merges_into.get(m, ())
                if 0 <= t - int(merge_meta_list[mi][1]) <= clump_window
            ]
            has_recent_m = float(bool(recent_merges))
            best_m_dt = (
                float(min(t - int(merge_meta_list[mi][1]) for mi in recent_merges)) / clump_window
                if recent_merges else 1.0
            )
            best_m_cons = (  # noqa: F841  (unused in the reference too)
                float(min(merge_x_list[mi][3] for mi in recent_merges))
                if recent_merges else 1.0
            )
            rel_med_area = float(a_m / max(med_area_by_t.get(tm, a_m), 1.0))

            m_dag_x.append(np.array([
                m_raw[4],          # log1p(|SNR_raw|)
                m_raw[5] / 10.0,   # signed SNR_raw / 10
                m_raw[6],          # texture ratio sd_in / sd_bg
                crowd_n2,
                nn_dist,
                has_recent_m,
                best_m_dt,
                min(rel_med_area, 5.0),
            ], dtype=np.float32))

            base_opt_offset = len(ometa)
            opt_aux = []
            for o in opts_kept:
                okind, olab, oarea, ocy, ocx, odist, ojump = o
                ometa.append((g, okind, olab))
                row = np.concatenate([
                    fw.node_row(t, olab),
                    [(ocy - cy_m) / dm, (ocx - cx_m) / dm, odist / dm,
                     oarea / a_m, float(okind == SELF), float(t - tm)],
                    [float(okind == CUT), ojump if okind == CUT else 0.0],
                ]).astype(np.float32)
                ox.append(row)

                oraw = fw.raw_info(t, olab)
                ocont, oiom = fw.directional_containment(tm, m, dm, t, olab)
                if okind == CUT:
                    _rj0, rel_j, rdy, rdx, ar_o = kin.get((olab, t), (0.0, 0.0, 0.0, 0.0, 1.0))
                elif okind == SELF:
                    _rj0, rel_j, rdy, rdx, ar_o = kin.get((olab, t), (0.0, 0.0, 0.0, 0.0, oarea / a_m))
                else:
                    rel_j = float(odist / dm)
                    rdy, rdx = float((ocy - cy_m) / dm), float((ocx - cx_m) / dm)
                    ar_o = 1.0
                life_o = min(int(lin.segs[olab]["e"]) - t + 1, 10) / 10.0
                age_o = min(t - int(lin.segs[olab]["b"]), 10) / 10.0
                opt_aux.append((ocont, oiom, rel_j, rdy, rdx, min(ar_o, 10.0), oraw[4], life_o, age_o))

            for _cost, old_i, old_j, f_base, is_bp in all_pairs:
                li, lj = remap_opt[old_i], remap_opt[old_j]
                o1, o2 = opts_kept[li], opts_kept[lj]
                a1_aux, a2_aux = opt_aux[li], opt_aux[lj]

                pi = len(pgrp)
                pidx.append((base_opt_offset + li, base_opt_offset + lj))
                pgrp.append(g)
                px.append(f_base)
                p_is_base.append(bool(is_bp))

                # Symmetric pair physics features (`PAIR_DAG_DIM = 14`, exact invariant to `o1 <-> o2`!)
                rel_div = float(np.hypot(a1_aux[3] - a2_aux[3], a1_aux[4] - a2_aux[4]))
                p_dag_x.append(np.array([
                    min(a1_aux[0], a2_aux[0]),           # min directional containment
                    max(a1_aux[0], a2_aux[0]),           # max directional containment
                    min(a1_aux[1], a2_aux[1]),           # min exact IoM with mother
                    min(a1_aux[2], a2_aux[2]),           # min constellation relative jump
                    max(a1_aux[2], a2_aux[2]),           # max constellation relative jump
                    rel_div,                             # daughter constellation divergence
                    max(a1_aux[5], a2_aux[5]),           # max speck-growth area ratio
                    min(a1_aux[6], a2_aux[6]),           # min daughter raw log_snr (CLAHE noise guard!)
                    abs(a1_aux[6] - a2_aux[6]),           # daughter SNR asymmetry
                    min(a1_aux[7], a2_aux[7]),           # min daughter future life
                    max(a1_aux[8], a2_aux[8]),           # max pre-existing track age
                    float(is_bp),                        # is B84 base pair
                    float(o1[0] == CUT and o2[0] == CUT),# is cut+cut
                    float(t >= n_frames - 2),            # terminal frame indicator
                ], dtype=np.float32))

                pkymo.append(fw.extract_axial_kymo(
                    t_center=t,
                    parent_lab=m,
                    t_parent=tm,
                    c1_lab=int(o1[1]),
                    c2_lab=int(o2[1]),
                    t_children=t,
                    cy1=float(o1[3]),
                    cx1=float(o1[4]),
                    cy2=float(o2[3]),
                    cx2=float(o2[4]),
                    d_scale=dm,
                ))

                # Build competing `2->1->2` `CLUMP` hyperedges when `m` had an incoming `MERGE`
                # OR was born abnormally large (`>= 1.45x` median local area) within `clump_window` frames!
                if recent_merges:
                    # Pick best incoming merge by area conservation
                    best_mi = min(recent_merges, key=lambda mi: merge_x_list[mi][3])
                    m_meta = merge_meta_list[best_mi]
                    m_feat = merge_x_list[best_mi]
                    dt_clump = int(t - int(m_meta[1]))
                    clump_meta_list.append((g, pi, best_mi, dt_clump))
                    clump_x_list.append(np.array([
                        float(dt_clump) / clump_window,
                        m_feat[2],                       # incoming (a_p1+a_p2)/a_m
                        m_feat[3],                       # incoming conservation error
                        m_feat[4],                       # incoming parent symmetry
                        f_base[2],                       # outgoing (a_c1+a_c2)/a_m
                        f_base[3],                       # outgoing conservation error
                        f_base[1],                       # outgoing child symmetry
                        abs(f_base[1] - m_feat[4]),      # symmetry match between entry & exit!
                        float(o1[0] == SELF or o2[0] == SELF),
                        rel_med_area,
                    ], dtype=np.float32))
                elif (t - sb <= clump_window) and (rel_med_area >= 1.45) and (f_base[3] <= 0.35):
                    dt_clump = int(t - sb)
                    clump_meta_list.append((g, pi, -1, dt_clump))
                    clump_x_list.append(np.array([
                        float(dt_clump) / clump_window,
                        1.0,
                        0.25,
                        f_base[1],
                        f_base[2],
                        f_base[3],
                        f_base[1],
                        0.0,
                        float(o1[0] == SELF or o2[0] == SELF),
                        min(rel_med_area, 5.0),
                    ], dtype=np.float32))

    def arr(x, shape, dt):
        return np.asarray(x, dtype=dt).reshape(shape)

    cand = {
        "mother_x": arr(mx, (-1, MOTHER_DIM), np.float32),
        "mother_dag_x": arr(m_dag_x, (-1, MOTHER_DAG_DIM), np.float32),
        "group_meta": arr(gmeta, (-1, 3), np.int64),
        "group_is_base": arr(g_is_base, (-1,), bool),
        "opt_x": arr(ox, (-1, OPT_DIM_CUT), np.float32),
        "opt_meta": arr(ometa, (-1, 3), np.int64),
        "pair_idx": arr(pidx, (-1, 2), np.int64),
        "pair_group": arr(pgrp, (-1,), np.int64),
        "pair_x": arr(px, (-1, PAIR_DIM), np.float32),
        "pair_dag_x": arr(p_dag_x, (-1, PAIR_DAG_DIM), np.float32),
        "pair_kymo": arr(pkymo, (-1, 3, KYMO_T, KYMO_L), np.uint8),
        "pair_is_base": arr(p_is_base, (-1,), bool),
        "merge_meta": arr(merge_meta_list, (-1, 6), np.int64),
        "merge_x": arr(merge_x_list, (-1, MERGE_DIM), np.float32),
        "merge_kymo": arr(merge_kymo_list, (-1, 3, KYMO_T, KYMO_L), np.uint8),
        "clump_meta": arr(clump_meta_list, (-1, 4), np.int64),
        "clump_x": arr(clump_x_list, (-1, CLUMP_DIM), np.float32),
        "track_meta": arr([(int(l), int(s["b"]), int(s["e"])) for l, s in sorted(stats.items())], (-1, 3), np.int64),
    }

    G_n = len(cand["group_meta"])
    P_n = len(cand["pair_group"])
    summary_gtfree = {
        "gt_divisions": None,
        "groups_total": int(G_n),
        "groups_base": int(cand["group_is_base"].sum()),
        "pairs_total": int(P_n),
        "pairs_base": int(cand["pair_is_base"].sum()),
        "pairs_extra": int((~cand["pair_is_base"]).sum()),
        "merges_total": int(len(cand["merge_meta"])),
        "clumps_total": int(len(cand["clump_meta"])),
    }
    return cand, summary_gtfree


# ================================================================================================ entry

def p4_cands(stats: dict, n_frames: int, masks, imgs, p: dict):
    """`linchallenge.p4_cands`: (cand, summary, group_img, opt_mask) from in-memory frames."""
    fw = FrameWindowCache(masks, imgs)
    cand, summary = build_unit_hypergraph(Lineage(stats), stats, n_frames, fw=fw, p=p)
    group_img, opt_mask = extract_vis_arrays(
        imgs,
        masks,
        n_frames=n_frames,
        group_meta=cand["group_meta"],
        opt_meta=cand["opt_meta"],
    )
    return cand, summary, group_img, opt_mask


def _frames_of(term_labels, raw_frames) -> tuple[list, list]:
    """Per-frame label / raw arrays with the values (and, where it fits, the dtypes) the reference
    reads from `mask%03d.tif` (uint16) and `l81_mit.read_gray` (float32)."""
    T = len(term_labels)
    if len(raw_frames) != T:
        raise ValueError(f"{T} label frames vs {len(raw_frames)} raw frames")
    masks, imgs = [], []
    for t in range(T):
        lab = np.asarray(term_labels[t])
        raw = np.asarray(raw_frames[t])
        if lab.ndim != 2 or raw.shape != lab.shape:
            raise ValueError(f"frame {t}: labels {lab.shape} vs raw {raw.shape}")
        if lab.dtype.kind not in "ui" or (lab.size and int(lab.min()) < 0):
            raise ValueError(f"frame {t}: labels must be non-negative integers, got {lab.dtype}")
        if lab.dtype != np.uint16 and (not lab.size or int(lab.max()) < 65536):
            lab = lab.astype(np.uint16)
        masks.append(np.ascontiguousarray(lab))
        raw_f = np.ascontiguousarray(raw, dtype=np.float32)
        if not np.isfinite(raw_f).all():
            raw_f = np.nan_to_num(raw_f, nan=0.0, posinf=65535.0, neginf=0.0)
        imgs.append(raw_f)
    return masks, imgs


def build_cands(term_labels, term_rows, raw_frames, cand_cfg: dict, *,
                family: str = "trk", source: str = "CTC") -> dict:
    """P5 candidates of the term stack = the reference `cands.npz` (as `linchallenge._load` reads it).

    Inputs: `term_labels` `(T, H, W)` integer term stack (0 = background); `term_rows` the
    `(N, 4)` `(label, first, last, parent)` table of it (NOT read: the reference derives every
    track from the masks, `div_frontier.load_stats` ignores `res_track.txt`; kept for the
    interface); `raw_frames` `(T, H, W)` float32 raw frames (as `l81_mit.read_gray`); `cand_cfg`
    the `"cand"` dict of `lineage_p5.json`. `family` is the admission family (`"trk"` or
    `"trk_term"`, `l141 rep["family"]`), `source` the config's `default_source` (`"CTC"`).

    Returns a dict with:
      - the `build_unit_hypergraph` arrays: `mother_x` f32 (G,14), `mother_dag_x` f32 (G,8),
        `group_meta` i64 (G,3) `(mother, t, tm)`, `group_is_base` bool (G,), `opt_x` f32 (O,20),
        `opt_meta` i64 (O,3) `(group, kind, label)`, `pair_idx` i64 (P,2), `pair_group` i64 (P,),
        `pair_x` f32 (P,5), `pair_dag_x` f32 (P,14), `pair_kymo` u8 (P,3,5,32), `pair_is_base` bool
        (P,), `merge_meta` i64 (M,6), `merge_x` f32 (M,14), `merge_kymo` u8 (M,3,5,32), `clump_meta`
        i64 (C,4), `clump_x` f32 (C,10), `track_meta` i64 (N,3);
      - `group_img` u8 (G,5,48,48), `opt_mask` u8 (O,2,24,24);
      - `meta`: dict, the reference's json meta (`kind`, `note`, `params_key`, `params`, `source`,
        `obj_family`, `res`, `img`, `n_frames`, `summary`); `res` / `img` are `""` (no files);
      - `stats`: `{label: {'b','e','a','cy','cx'}}` (= `div_frontier.load_stats` of the term stack,
        which the reference `p4_decode` and `check_lineage` take), and `n_frames`: int.
    Everything except `stats` and `n_frames` is the reference `cands.npz` content; `cands_view`
    drops those two.
    """
    p = dict(cand_cfg)
    masks, imgs = _frames_of(term_labels, raw_frames)
    stats, n_frames = stats_from_labels(masks)
    cand, summary, group_img, opt_mask = p4_cands(stats, n_frames, masks, imgs, p)
    meta = {"kind": P4_KIND, "note": "l141 challenge P4 DAG+vis on the term stack (no GT, no labels)",
            "params_key": params_key(p), "params": p, "source": str(source),
            "obj_family": family, "res": "", "img": "", "n_frames": int(n_frames),
            "summary": summary}
    out = dict(cand)
    out["group_img"] = group_img
    out["opt_mask"] = opt_mask
    out["meta"] = json.loads(json.dumps(meta))       # the npz json round trip
    out["stats"] = stats
    out["n_frames"] = int(n_frames)
    return out


def cands_view(c: dict) -> dict:
    """The `cands.npz` part of a `build_cands` result (without `stats` / `n_frames`)."""
    return {k: v for k, v in c.items() if k not in ("stats", "n_frames")}
