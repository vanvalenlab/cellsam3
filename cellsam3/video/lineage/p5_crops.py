"""Visual crops of the P5 candidate groups (P5 lineage, step 4 "crops").

Port of `l136_vis_data.py` (training repo `4b413174`): `frame_bboxes`,
`enclosing_group_window`, `frame_quad`, `extract_group_and_opt_patches`, `_FrameWindowLRU` and
`extract_vis_arrays` 226-295; and the `l81_mit.py` helpers `eq_diam`, `frame_geoms`,
`axis_weights`, `quantize`. The only change: frames come from in-memory arrays
(`labels[t]`, `raw[t]`) instead of `mask*.tif` / `t*.tif` files. Float64 matmuls, linear
`np.percentile` and the group order are the reference's.
"""

# ruff: noqa: E741  (the reference names labels `l`; the bodies are kept verbatim)
from __future__ import annotations

from collections import OrderedDict

import numpy as np
from scipy import ndimage as ndi

IMG_OUT = 48
MASK_OUT = 24
MIN_SIDE = 24.0
SIDE_MULT_VIS = 4.5
PAD_MULT_VIS = 1.25
FLAT_IQR_FRAC = 0.20


# ------------------------------------------------------------------ l81_mit helpers (crop geometry)

def eq_diam(area: float) -> float:
    return float(np.sqrt(4.0 * float(area) / np.pi))


def frame_geoms(mask: np.ndarray) -> dict:
    """{label: (area, cy, cx)} of every label of a frame, one grouped pass (bincount)."""
    flat = mask.ravel().astype(np.int64)
    n = int(flat.max()) + 1 if flat.size else 1
    W = mask.shape[1]
    idx = np.arange(flat.size, dtype=np.int64)
    a = np.bincount(flat, minlength=n).astype(np.float64)
    sy = np.bincount(flat, weights=(idx // W).astype(np.float64), minlength=n)
    sx = np.bincount(flat, weights=(idx % W).astype(np.float64), minlength=n)
    labs = np.flatnonzero(a)
    return {int(l): (float(a[l]), float(sy[l] / a[l]), float(sx[l] / a[l])) for l in labs if l != 0}


def axis_weights(c: float, side: float, n: int, out: int = 64):
    """Area resampling of the window [c - side/2, c + side/2) onto `out` pixels along one axis.

    Returns (idx, w, inside): the input pixels j touched (clamped to [0, n-1] in `idx`), the `out x len(j)` overlap
    weights (each row sums to 1), and whether each j lies inside [0, n)."""
    lo = c - side / 2.0
    edges = lo + side * np.arange(out + 1, dtype=np.float64) / out
    j0, j1 = int(np.floor(edges[0] + 0.5)), int(np.floor(edges[-1] + 0.5))
    js = np.arange(j0, j1 + 1)
    a = np.maximum(edges[:-1, None], js[None, :] - 0.5)
    b = np.minimum(edges[1:, None], js[None, :] + 0.5)
    w = np.clip(b - a, 0.0, None) / (side / out)
    return np.clip(js, 0, n - 1), w, (js >= 0) & (js < n)


def quantize(x: np.ndarray) -> np.ndarray:
    return np.round(np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)


# ------------------------------------------------------------------ l136_vis_data

def frame_bboxes(mask: np.ndarray) -> dict[int, tuple[int, int, int, int]]:
    """Return `{label: (y0, y1, x0, x1)}` tight slice bounds for all positive labels in `mask` in one C pass."""
    if mask.size == 0:
        return {}
    slices = ndi.find_objects(mask)
    out: dict[int, tuple[int, int, int, int]] = {}
    for idx, sl in enumerate(slices):
        if sl is not None:
            ys, xs = sl
            out[idx + 1] = (int(ys.start), int(ys.stop), int(xs.start), int(xs.stop))
    return out


def enclosing_group_window(
    m_bbox: tuple[int, int, int, int],
    m_area: float,
    opt_bboxes: list[tuple[int, int, int, int]],
    pad_mult: float = PAD_MULT_VIS,
    side_mult: float = SIDE_MULT_VIS,
    min_side: float = MIN_SIDE,
) -> tuple[float, float, float]:
    """Compute `(cy, cx, side)` enclosing mother + all group options with full pixel-edge containment."""
    y0, y1, x0, x1 = m_bbox
    for oy0, oy1, ox0, ox1 in opt_bboxes:
        if oy0 < y0:
            y0 = oy0
        if oy1 > y1:
            y1 = oy1
        if ox0 < x0:
            x0 = ox0
        if ox1 > x1:
            x1 = ox1

    cy = 0.5 * (y0 + y1) - 0.5
    cx = 0.5 * (x0 + x1) - 0.5
    span = float(max(y1 - y0, x1 - x0))
    side = float(max(span * pad_mult, side_mult * eq_diam(m_area), min_side))

    eps = 1e-6
    assert (y0 - 0.5) >= (cy - 0.5 * side - eps) and (y1 - 0.5) <= (cy + 0.5 * side + eps)
    assert (x0 - 0.5) >= (cx - 0.5 * side - eps) and (x1 - 0.5) <= (cx + 0.5 * side + eps)
    return cy, cx, side


def frame_quad(t: int, n_frames: int) -> tuple[int, int, int, int]:
    """Frames `(t-2, t-1, t, t+1)` clamped to `[0, n_frames - 1]`."""
    c = lambda f: int(min(max(f, 0), n_frames - 1))  # noqa: E731
    return c(t - 2), c(t - 1), c(t), c(t + 1)


def extract_group_and_opt_patches(
    imgs4,
    frame_iqr: float,
    mask_tm: np.ndarray,
    mother_id: int,
    m_bbox: tuple[int, int, int, int],
    m_area: float,
    mask_t: np.ndarray,
    mask_t1: np.ndarray | None,
    opt_ids: list[int],
    opt_bboxes: list[tuple[int, int, int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract `group_img uint8 (5, 48, 48)` and `opt_mask uint8 (K, 2, 24, 24)` in a shared square frame."""
    H, W = mask_tm.shape
    cy, cx, side = enclosing_group_window(m_bbox, m_area, opt_bboxes)

    iy48, wy48, iny48 = axis_weights(cy, side, H, out=IMG_OUT)
    ix48, wx48, inx48 = axis_weights(cx, side, W, out=IMG_OUT)
    cov48 = np.outer(wy48 @ iny48.astype(np.float64), wx48 @ inx48.astype(np.float64))

    raw = np.stack([wy48 @ im[np.ix_(iy48, ix48)].astype(np.float64) @ wx48.T for im in imgs4])
    ins = cov48 >= 0.5
    vals = raw[:, ins] if ins.any() else raw.reshape(4, -1)
    lo, hi = np.percentile(vals, (1.0, 99.0))
    denom = max(float(hi - lo), FLAT_IQR_FRAC * float(frame_iqr), 1e-6)
    norm = np.clip((raw - lo) / denom, 0.0, 1.0) * cov48[None]

    m_sub = (mask_tm[np.ix_(iy48, ix48)] == int(mother_id)) & iny48[:, None] & inx48[None, :]
    m_ch = wy48 @ m_sub.astype(np.float64) @ wx48.T
    g_uint8 = quantize(np.concatenate([norm, m_ch[None]], axis=0))

    K = len(opt_ids)
    if K == 0:
        return g_uint8, np.zeros((0, 2, MASK_OUT, MASK_OUT), dtype=np.uint8)

    iy24, wy24, iny24 = axis_weights(cy, side, H, out=MASK_OUT)
    ix24, wx24, inx24 = axis_weights(cx, side, W, out=MASK_OUT)
    valid24 = iny24[:, None] & inx24[None, :]
    sub_t = mask_t[np.ix_(iy24, ix24)]
    sub_t1 = mask_t1[np.ix_(iy24, ix24)] if mask_t1 is not None else None

    o_float = np.zeros((K, 2, MASK_OUT, MASK_OUT), dtype=np.float32)
    for k_i, cid in enumerate(opt_ids):
        cid_i = int(cid)
        mt = (sub_t == cid_i) & valid24
        o_float[k_i, 0] = wy24 @ mt.astype(np.float64) @ wx24.T
        if sub_t1 is not None:
            mt1 = (sub_t1 == cid_i) & valid24
            o_float[k_i, 1] = wy24 @ mt1.astype(np.float64) @ wx24.T
    return g_uint8, quantize(o_float)


class _FrameWindowLRU:
    """LRU cache of grayscale frames, frame IQRs (`p95 - p5`), masks, bboxes, and areas.

    `imgs[t]` / `masks[t]` are the in-memory frames (the reference reads `t*.tif` / `mask*.tif`
    through `read_gray` / `read_mask`).
    """

    def __init__(self, imgs, masks, max_items: int = 48):
        self.imgs = imgs
        self.masks = masks
        self.max_items = int(max_items)
        self._imgs: OrderedDict[int, tuple[np.ndarray, float]] = OrderedDict()
        self._masks: OrderedDict[int, tuple[np.ndarray, dict, dict]] = OrderedDict()

    def get_img(self, t: int) -> tuple[np.ndarray, float]:
        t = int(t)
        if t in self._imgs:
            self._imgs.move_to_end(t)
            return self._imgs[t]
        im = np.asarray(self.imgs[t])
        if im.ndim == 3:
            im = (
                im.mean(0)
                if im.shape[0] in (1, 2, 3, 4) and im.shape[0] < min(im.shape[1], im.shape[2]) and im.shape[-1] > 4
                else im.mean(-1)
            )
        if not np.isfinite(im).all():
            im = np.nan_to_num(im.astype(np.float32), nan=0.0, posinf=65535.0, neginf=0.0)
        sub = im[::4, ::4]
        p5, p95 = np.percentile(sub if sub.size else im, (5.0, 95.0))
        iqr = max(float(p95 - p5), 1.0)
        self._imgs[t] = (im, iqr)
        if len(self._imgs) > self.max_items:
            self._imgs.popitem(last=False)
        return im, iqr

    def get_mask_info(self, t: int) -> tuple[np.ndarray, dict, dict]:
        t = int(t)
        if t in self._masks:
            self._masks.move_to_end(t)
            return self._masks[t]
        mk = self.masks[t]
        bbs = frame_bboxes(mk)
        gms = frame_geoms(mk)
        self._masks[t] = (mk, bbs, gms)
        if len(self._masks) > self.max_items:
            self._masks.popitem(last=False)
        return mk, bbs, gms


def extract_vis_arrays(
    imgs,
    masks,
    n_frames: int,
    group_meta: np.ndarray,
    opt_meta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """`group_img uint8 (G, 5, 48, 48)` and `opt_mask uint8 (O, 2, 24, 24)`.

    `imgs[t]`: the `(H, W)` float32 raw frame (as `l81_mit.read_gray`); `masks[t]`: the `(H, W)`
    label frame of the term stack.
    """
    group_meta = np.asarray(group_meta, dtype=np.int64)
    opt_meta = np.asarray(opt_meta, dtype=np.int64)
    G_n = int(group_meta.shape[0])
    O_n = int(opt_meta.shape[0])
    assert len(imgs) == n_frames and len(masks) == n_frames, (len(imgs), len(masks), n_frames)

    group_img = np.zeros((G_n, 5, IMG_OUT, IMG_OUT), dtype=np.uint8)
    opt_mask = np.zeros((O_n, 2, MASK_OUT, MASK_OUT), dtype=np.uint8)

    if G_n > 0:
        opts_by_g: list[list[int]] = [[] for _ in range(G_n)]
        for oi in range(O_n):
            opts_by_g[int(opt_meta[oi, 0])].append(oi)

        lru = _FrameWindowLRU(imgs, masks, max_items=48)
        order_g = np.argsort(group_meta[:, 1], kind="mergesort")
        for g_idx in order_g.tolist():
            m_id, t, tm = (int(x) for x in group_meta[g_idx])
            f0, f1, f2, f3 = frame_quad(t, n_frames)
            im0, iqr0 = lru.get_img(f0)
            im1, iqr1 = lru.get_img(f1)
            im2, iqr2 = lru.get_img(f2)
            im3, iqr3 = lru.get_img(f3)
            frame_iqr = float(np.median([iqr0, iqr1, iqr2, iqr3]))

            mk_tm, bbs_tm, gms_tm = lru.get_mask_info(tm)
            mk_t, bbs_t, _ = lru.get_mask_info(t)
            mk_t1 = lru.get_mask_info(t + 1)[0] if (t + 1) < n_frames else None

            m_bbox = bbs_tm[m_id]
            m_area = float(gms_tm[m_id][0])

            ois = opts_by_g[g_idx]
            opt_ids = [int(opt_meta[oi, 2]) for oi in ois]
            opt_bboxes = [bbs_t[cid] for cid in opt_ids]

            g_patch, o_patches = extract_group_and_opt_patches(
                imgs4=(im0, im1, im2, im3),
                frame_iqr=frame_iqr,
                mask_tm=mk_tm,
                mother_id=m_id,
                m_bbox=m_bbox,
                m_area=m_area,
                mask_t=mk_t,
                mask_t1=mk_t1,
                opt_ids=opt_ids,
                opt_bboxes=opt_bboxes,
            )
            group_img[g_idx] = g_patch
            for local_k, oi in enumerate(ois):
                opt_mask[oi] = o_patches[local_k]

    return group_img, opt_mask
