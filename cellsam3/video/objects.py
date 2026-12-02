"""Objects and output after tracking: terminal-frame admission, plain detection fusion, the hybrid.

This is an in-memory port of steps 2, 3 and 5 of the v6 GT-free path (`l141_challenge.py`,
training repo `cellsam3-training` at `4b413174`):

- `admit_terminal` = `l141_challenge.admit_term` + `l135_cand_eval.fuse_terminal_2f` (rule `term`).
- `plain_df` = `l141_challenge.plain_df` (`dffuse.fuse_frame` + `dffuse.Stack`).
- `build_hybrid` = `l138_val_data.build_trk_term_hybrid` with `precompute_df_provenance`,
  `l67_sites.record`, `l59_hybrid.*` and `l56_tonly.build_t`.
- `validate_ctc` = `res_validate.validate_dir` on arrays.
- `empty_det` = `l141_challenge.empty_det` (the `--df-no-det` option).

The function bodies are copies of the reference: every float op, dtype cast, sort order and dict
insertion order is kept. Only the I/O changed: arrays in, arrays out. The reference writes each
mask as a uint16 zlib TIFF and reads it back; this module applies the same uint16 cast (and the
same `>= 65536` refusal) where the reference writes a frame.

Shared types:
- a label volume is a `(T, H, W)` integer array, 0 = background;
- a track table `rows` is an `(N, 4)` int64 array of `(label, first, last, parent)`
  (the lines of `res_track.txt`);
- raw frames are `(T, H, W)` float32 as `l81_mit.read_gray` returns them (raw values).
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from scipy import ndimage as ndi

# dffuse.py:98-102
MATCH_IOU = 0.5
SPLIT_IN = 0.5
SPLIT_COVER = 0.5
RETAIN_MIN = 0.5
LINK_IOU = 0.3
# l135_cand_eval.py:74-75
MIN_TERM_AREA = 20
MIN_TERM_LOG_SNR = 0.50
# l59_hybrid.py
HYB_W = 2
RETAIN_FRAC = 0.5
OFF_P = 70000
OFF_D = 140000
# l141_challenge.py
FAMILY_MODIFIED, FAMILY_PLAIN = "trk_term", "trk"
# res_validate.py
FATAL = ["bad_columns", "dup_label", "neg_parent", "end_before_birth", "parent_overlaps",
         "missing_parent", "label_not_in_mask", "mask_not_in_track"]
ADVISORY = ["gap_parent", "self_parent", "one_child", "many_child", "empty_frame",
            "label_zero"]


# ================================================================================================ helpers

def _to_rows(rows) -> np.ndarray:
    """Any `[(label, b, e, parent)]` -> `(N, 4)` int64."""
    a = np.asarray(rows, dtype=np.int64)
    if a.size == 0:
        return a.reshape(0, 4)
    if a.ndim != 2 or a.shape[1] != 4:
        raise ValueError(f"expected (N, 4) track rows, got shape {a.shape}")
    return a


def _uint16(lab: np.ndarray, what: str) -> np.ndarray:
    """The cast of `dffuse.write_frame`: refuse a label >= 65536, else uint16."""
    if lab.size and lab.max() >= 65536:
        raise ValueError(f"{what}: label {lab.max()} does not fit uint16")
    return lab.astype(np.uint16)


def _check_volume(
    name: str, v, T: int | None = None, shape=None, *, integer: bool = False
) -> np.ndarray:
    v = np.asarray(v)
    if v.ndim != 3:
        raise ValueError(f"{name}: expected a (T, H, W) volume, got shape {v.shape}")
    if T is not None and v.shape[0] != T:
        raise ValueError(f"{name}: {v.shape[0]} frames, expected {T}")
    if shape is not None and v.shape[1:] != tuple(shape):
        raise ValueError(f"{name}: frame shape {v.shape[1:]}, expected {tuple(shape)}")
    if integer:
        if v.dtype.kind not in "ui":
            raise ValueError(f"{name}: expected integer labels, got {v.dtype}")
        if v.size and int(v.min()) < 0:
            raise ValueError(f"{name}: labels must be >= 0, got min {int(v.min())}")
    return v


def diam(area):
    """= `div_frontier.diam`."""
    return 2.0 * np.sqrt(max(float(area), 1.0) / np.pi)


def _pairs(a: np.ndarray, b: np.ndarray):
    """= `dffuse._pairs`: (labels of a, labels of b, pixel counts) over pixels where both are > 0."""
    a, b = np.asarray(a).ravel().astype(np.int64), np.asarray(b).ravel().astype(np.int64)
    both = (a > 0) & (b > 0)
    if not both.any():
        z = np.zeros(0, np.int64)
        return z, z, z
    p, c = np.unique(np.stack([a[both], b[both]]), axis=1, return_counts=True)
    return p[0], p[1], c


def _areas(lab: np.ndarray) -> dict:
    """= `dffuse._areas`."""
    v, c = np.unique(np.asarray(lab)[np.asarray(lab) > 0], return_counts=True)
    return dict(zip(v.tolist(), c.tolist()))


def hungarian_iou(a: np.ndarray, b: np.ndarray, thr: float, a_ids=None, b_ids=None) -> dict:
    """= `dffuse.hungarian_iou`: one-to-one {a label: b label} maximising total IoU over pairs with
    IoU >= thr (labels restricted to `a_ids` / `b_ids` when given)."""
    from scipy.optimize import linear_sum_assignment
    la, lb, c = _pairs(a, b)
    if not len(c):
        return {}
    aa, ab = _areas(a), _areas(b)
    keep = [(x, y, n / (aa[x] + ab[y] - n)) for x, y, n in zip(la.tolist(), lb.tolist(), c.tolist())
            if (a_ids is None or x in a_ids) and (b_ids is None or y in b_ids)]
    keep = [k for k in keep if k[2] >= thr]
    if not keep:
        return {}
    ra = sorted({k[0] for k in keep})
    rb = sorted({k[1] for k in keep})
    ia, ib = {x: i for i, x in enumerate(ra)}, {y: j for j, y in enumerate(rb)}
    m = np.zeros((len(ra), len(rb)))
    for x, y, v in keep:
        m[ia[x], ib[y]] = v
    r, cidx = linear_sum_assignment(-m)
    return {ra[i]: rb[j] for i, j in zip(r, cidx) if m[i, j] >= thr}


def same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """= `l54_trackastra.same_partition`."""
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if a.shape != b.shape or not np.array_equal(a > 0, b > 0):
        return False
    fg = a > 0
    if not fg.any():
        return True
    pairs = np.unique(np.stack([a[fg], b[fg]]), axis=1)
    return len(np.unique(pairs[0])) == pairs.shape[1] == len(np.unique(pairs[1]))


def lineage_violations(rows) -> list[str]:
    """= `l54_trackastra.lineage_violations`: <= 2 children, parent ends before the child starts,
    parent exists, no label used twice."""
    v, seen, ends, kids = [], set(), {}, {}
    for lab, b, e, par in rows:
        if lab in seen:
            v.append(f"label {lab} used twice")
        seen.add(lab)
        ends[lab] = e
        if b > e:
            v.append(f"label {lab}: begin {b} > end {e}")
    for lab, b, _e, par in rows:
        if par:
            kids[par] = kids.get(par, 0) + 1
            if par not in ends:
                v.append(f"label {lab}: parent {par} missing")
            elif ends[par] >= b:
                v.append(f"label {lab} starts at {b} but parent {par} ends at {ends[par]}")
    v += [f"label {p}: {n} children" for p, n in kids.items() if n > 2]
    return v


def empty_det(det) -> np.ndarray:
    """= `l141_challenge.empty_det`: all-zero DET maps (same shape and dtype), for `df_no_det`."""
    return np.zeros_like(np.asarray(det))


# ================================================================================================ 2. admission

def _raw_log_abs_snr(raw: np.ndarray, obj_mask: np.ndarray, bg_mask: np.ndarray,
                     bbox: tuple[int, int, int, int]) -> float:
    """= `l135_cand_eval._raw_log_abs_snr`."""
    H, W = raw.shape
    y0, y1, x0, x1 = bbox
    py0, py1 = max(0, y0 - 5), min(H, y1 + 6)
    px0, px1 = max(0, x0 - 5), min(W, x1 + 6)
    sub_r = raw[py0:py1, px0:px1].astype(np.float64)
    m_in = obj_mask[py0:py1, px0:px1]
    m_bg = bg_mask[py0:py1, px0:px1]
    vals_in = sub_r[m_in]
    if vals_in.size == 0:
        return 0.0
    mu_in = float(vals_in.mean())
    if m_bg.sum() >= 8:
        vals_bg = sub_r[m_bg]
        mu_bg = float(vals_bg.mean())
        sd_bg = float(vals_bg.std()) + 1e-3
    else:
        mu_bg = float(sub_r.mean())
        sd_bg = float(sub_r.std()) + 1e-3
    signed_snr = float(np.clip((mu_in - mu_bg) / sd_bg, -50.0, 50.0))
    return float(np.log1p(abs(signed_snr)))


def _parent_proximity_mask(prev_lab: np.ndarray) -> np.ndarray:
    """= `l135_cand_eval._parent_proximity_mask` (`rad = clip(ceil(0.85 * diam), 5, 40)`)."""
    prev_lab = np.asarray(prev_lab, dtype=np.int32)
    H, W = prev_lab.shape
    prox = np.zeros((H, W), dtype=bool)
    max_l = int(prev_lab.max()) if prev_lab.size else 0
    if max_l <= 0:
        return prox
    slices = ndi.find_objects(prev_lab)
    for idx0, sl in enumerate(slices):
        if sl is None:
            continue
        lab_id = idx0 + 1
        sy, sx = sl
        m_sub = prev_lab[sy, sx] == lab_id
        area_p = int(m_sub.sum())
        if area_p <= 0:
            continue
        rad = int(np.clip(np.ceil(0.85 * diam(float(area_p))), 5, 40))
        y0, y1 = max(0, int(sy.start) - rad), min(H, int(sy.stop) + rad)
        x0, x1 = max(0, int(sx.start) - rad), min(W, int(sx.stop) + rad)
        win = prev_lab[y0:y1, x0:x1] == lab_id
        prox[y0:y1, x0:x1] |= ndi.maximum_filter(win, size=2 * rad + 1)
    return prox


def _count_det_inside_trk(trk_map: np.ndarray, det_map: np.ndarray, r_lab: int) -> int:
    """= `l135_cand_eval._count_det_inside_trk`."""
    da = _areas(det_map)
    if not da:
        return 0
    lt, ld, cnt = _pairs(trk_map, det_map)
    n_in = 0
    for r, d, k in zip(lt.tolist(), ld.tolist(), cnt.tolist()):
        if r == r_lab and da.get(d, 0) >= MIN_TERM_AREA and 2 * k >= da[d]:
            n_in += 1
    return n_in


def _terminal_step_frame(prev_out, trk_cur, det_cur, raw_cur, trk_next=None, det_next=None,
                         min_area: int = MIN_TERM_AREA, min_log_snr: float = MIN_TERM_LOG_SNR):
    """= `l135_cand_eval._terminal_step_frame`: one terminal frame (`T-2` or `T-1`).
    Returns `(temp_map, new_temp_ids, step_counts)`."""
    trk_cur = np.asarray(trk_cur, dtype=np.int64)
    det_cur = np.asarray(det_cur, dtype=np.int64)
    out_map = trk_cur.copy()

    ta = _areas(trk_cur)
    da = _areas(det_cur)
    counts = {
        "trk_objs": len(ta),
        "det_objs": len(da),
        "trk_split": 0,
        "split_new_sisters": 0,
        "free_admitted": 0,
        "rejected_no_parent": 0,
        "rejected_low_snr": 0,
        "skipped_bump_t2": 0,
    }
    if not da:
        return out_map, [], counts

    temp_base = int(max(max(ta, default=0), max(da, default=0))) + 1000
    next_temp = temp_base + 1
    new_temp_ids: list[int] = []

    match = hungarian_iou(trk_cur, det_cur, 0.5)
    used_det = set(match.values())
    lt, ld, c_ov = _pairs(trk_cur, det_cur)
    ov: dict[int, dict[int, int]] = {}
    for x, y, k in zip(lt.tolist(), ld.tolist(), c_ov.tolist()):
        ov.setdefault(x, {})[y] = k

    # 1. terminal blob split
    for r in sorted(ta):
        if r in match:
            continue
        ds = [
            d for d, k in sorted(ov.get(r, {}).items())
            if d not in used_det and da[d] >= min_area and 2 * k >= da[d]
        ]
        if len(ds) >= 2 and 2 * sum(ov[r][d] for d in ds) >= ta[r]:
            # at T-2, guard against a 1-frame flicker split if `r` continues unsplit at T-1
            if trk_next is not None and det_next is not None and bool((trk_next == r).any()):
                if _count_det_inside_trk(trk_next, det_next, r) < 2:
                    counts["skipped_bump_t2"] += 1
                    continue
            d_big = max(ds, key=lambda d: (ov[r][d], -d))
            sisters = [d for d in ds if d != d_big]
            allowed = (out_map == r) | (out_map == 0)
            m_big = allowed & (det_cur == d_big)
            sister_masks = [(d_s, allowed & (det_cur == d_s)) for d_s in sisters]
            sister_masks = [(d_s, ms) for d_s, ms in sister_masks if int(ms.sum()) >= min_area]
            if int(m_big.sum()) >= min_area and sister_masks:
                out_map[out_map == r] = 0
                out_map[m_big] = r
                for _d_s, ms in sister_masks:
                    tid = next_temp
                    next_temp += 1
                    out_map[ms] = tid
                    new_temp_ids.append(tid)
                used_det.update(ds)
                counts["trk_split"] += 1
                counts["split_new_sisters"] += len(sister_masks)

    # 2. free-pixel DET admission (>= 50 % free, parent-proximal, raw-SNR gated)
    prox = _parent_proximity_mask(prev_out)
    bg_global = (out_map == 0) & (det_cur == 0)
    det_slices = ndi.find_objects(det_cur.astype(np.int32))
    free_now = out_map == 0
    fa = _areas(np.where(free_now, det_cur, 0))

    for d in sorted(da):
        if d in used_det:
            continue
        n_free = fa.get(d, 0)
        if n_free < min_area or 2 * n_free < da[d]:
            continue
        sl = det_slices[d - 1] if (d - 1) < len(det_slices) else None
        if sl is None:
            continue
        sy, sx = sl
        y0, y1, x0, x1 = int(sy.start), int(sy.stop) - 1, int(sx.start), int(sx.stop) - 1
        m_d_free = (out_map[sy, sx] == 0) & (det_cur[sy, sx] == d)
        if int(m_d_free.sum()) < min_area:
            continue
        if not bool(prox[sy, sx][m_d_free].any()):
            counts["rejected_no_parent"] += 1
            continue
        full_m_free = np.zeros(out_map.shape, dtype=bool)
        full_m_free[sy, sx] = m_d_free
        lsnr = _raw_log_abs_snr(raw_cur, full_m_free, bg_global, (y0, y1, x0, x1))
        if not (lsnr >= min_log_snr):
            counts["rejected_low_snr"] += 1
            continue
        tid = next_temp
        next_temp += 1
        out_map[sy, sx][m_d_free] = tid
        new_temp_ids.append(tid)
        counts["free_admitted"] += 1

    return out_map, new_temp_ids, counts


def admit_terminal(trk, trk_rows, det, raw, *, min_area: int = MIN_TERM_AREA,
                   min_log_snr: float = MIN_TERM_LOG_SNR, info: dict | None = None):
    """Terminal-frame admission of DET objects into the tracker labels (rule `term`).

    Port of `l141_challenge.admit_term` + `l135_cand_eval.fuse_terminal_2f`. The reference takes
    no diameter input: the proximity radius comes from each object's own area (`diam`).

    Args:
        trk: `(T, H, W)` tracker labels (TRK).
        trk_rows: the TRK track table (`(N, 4)`, only `label, first, last` are read).
        det: `(T, H, W)` detection maps (DET).
        raw: `(T, H, W)` raw frames (float32 as `read_gray`); only frames T-2 and T-1 are read.
        info: optional dict; filled with the reference report keys (`family`, `modified`,
            `n_new_tracks`, `t_minus_2`, `t_minus_1`).

    Returns:
        `(term, term_rows, changed)`: the term stack (dtype of `trk`; frames 0..T-3 are `trk`),
        its track table (every parent 0, sorted by label) and the list of the frames
        (of T-2, T-1) that differ from `trk`.
    """
    trk = _check_volume("trk", trk, integer=True)
    T = trk.shape[0]
    _check_volume("det", det, T, trk.shape[1:], integer=True)
    _check_volume("raw", raw, T, trk.shape[1:])

    trk_intervals: dict[int, list[int]] = {}
    for lab, b, e, _p in _to_rows(trk_rows).tolist():
        trk_intervals[int(lab)] = [int(b), int(e)]

    term = trk.copy()
    rep = {"n_frames": T, "modified": False, "n_new_tracks": 0, "t_minus_2": {}, "t_minus_1": {}}
    if T < 3:
        rows = [(lab, b, e, 0) for lab, (b, e) in sorted(trk_intervals.items())]
        v3 = lineage_violations(rows)
        if v3:
            raise RuntimeError(f"term admission V3 FAIL: {v3[:2]}")
        if info is not None:
            info.update(rep, family=FAMILY_PLAIN)
        return term, _to_rows(rows), []

    trk_t3 = trk[T - 3].astype(np.int64)
    trk_t2 = trk[T - 2].astype(np.int64)
    trk_t1 = trk[T - 1].astype(np.int64)
    det_t2 = np.asarray(det[T - 2]).astype(np.int64)
    det_t1 = np.asarray(det[T - 1]).astype(np.int64)
    raw_t2 = np.asarray(raw[T - 2]).astype(np.float32)
    raw_t1 = np.asarray(raw[T - 1]).astype(np.float32)
    if not np.isfinite(raw_t2).all():
        raw_t2 = np.nan_to_num(raw_t2, nan=0.0, posinf=65535.0, neginf=0.0)
    if not np.isfinite(raw_t1).all():
        raw_t1 = np.nan_to_num(raw_t1, nan=0.0, posinf=65535.0, neginf=0.0)

    max_trk_id = max(
        max(trk_intervals.keys(), default=0),
        int(trk_t3.max()) if trk_t3.size else 0,
        int(trk_t2.max()) if trk_t2.size else 0,
        int(trk_t1.max()) if trk_t1.size else 0,
    )

    # frame T-2
    tmp_t2, tids_t2, cnt_t2 = _terminal_step_frame(
        prev_out=trk_t3, trk_cur=trk_t2, det_cur=det_t2, raw_cur=raw_t2,
        trk_next=trk_t1, det_next=det_t1, min_area=min_area, min_log_snr=min_log_snr)
    next_track_id = max_trk_id + 1
    map_t2: dict[int, int] = {}
    new_rows: dict[int, list[int]] = {}
    out_t2 = tmp_t2.copy()
    for tid in tids_t2:
        lab = next_track_id
        next_track_id += 1
        map_t2[tid] = lab
        new_rows[lab] = [T - 2, T - 2]
        out_t2[tmp_t2 == tid] = lab

    # frame T-1 (prev_out = out_t2: daughters admitted at T-2 link and serve as proximity anchors)
    tmp_t1, tids_t1, cnt_t1 = _terminal_step_frame(
        prev_out=out_t2, trk_cur=trk_t1, det_cur=det_t1, raw_cur=raw_t1,
        trk_next=None, det_next=None, min_area=min_area, min_log_snr=min_log_snr)
    out_t1 = tmp_t1.copy()
    if tids_t1:
        link_21 = {}
        if map_t2:
            link_21 = hungarian_iou(tmp_t1, out_t2, 0.3, a_ids=set(tids_t1), b_ids=set(map_t2.values()))
        for tid in tids_t1:
            if tid in link_21:
                lab = int(link_21[tid])
                new_rows[lab][1] = T - 1
            else:
                lab = next_track_id
                next_track_id += 1
                new_rows[lab] = [T - 1, T - 1]
            out_t1[tmp_t1 == tid] = lab

    modified = bool(not np.array_equal(out_t2, trk_t2) or not np.array_equal(out_t1, trk_t1))
    if modified:
        # the reference writes both frames (uint16 zlib); the file is read back as uint16
        u_t2 = _uint16(out_t2, f"term t={T - 2}")
        u_t1 = _uint16(out_t1, f"term t={T - 1}")
        if term.dtype.itemsize < 2 or np.issubdtype(term.dtype, np.signedinteger) and term.dtype.itemsize == 2:
            term = term.astype(np.uint16)
        term[T - 2] = u_t2
        term[T - 1] = u_t1

    # V1: TRK labels preserved on T-2 and T-1 (frames 0..T-3 are `trk` by construction)
    v1_errs = []
    for fn_name, orig_m, new_m in (("T-2", trk_t2, out_t2), ("T-1", trk_t1, out_t1)):
        orig_labs = set(np.unique(orig_m[(orig_m > 0) & (orig_m <= max_trk_id)]).tolist())
        new_labs = set(np.unique(new_m[(new_m > 0) & (new_m <= max_trk_id)]).tolist())
        if orig_labs != new_labs:
            v1_errs.append(f"{fn_name}: TRK labels changed {sorted(orig_labs ^ new_labs)[:5]}")

    all_intervals = dict(trk_intervals)
    for lab, be in new_rows.items():
        all_intervals[lab] = be
    rows = [(lab, b, e, 0) for lab, (b, e) in sorted(all_intervals.items())]
    v3_errs = lineage_violations(rows)
    if v1_errs or v3_errs:
        raise RuntimeError(f"term admission V1 / V3 FAIL: {v1_errs[:2]} {v3_errs[:2]}")

    changed = [t for t in range(max(0, T - 2), T) if not np.array_equal(trk[t], term[t])]
    if info is not None:
        info.update(n_frames=T, modified=modified, n_new_tracks=len(new_rows), t_minus_2=cnt_t2,
                    t_minus_1=cnt_t1, family=FAMILY_MODIFIED if modified else FAMILY_PLAIN,
                    frames_modified=changed)
    return term, _to_rows(rows), changed


# ================================================================================================ 3. plain DF

def fuse_frame(trk: np.ndarray, det: np.ndarray):
    """= `dffuse.fuse_frame` -> (obj map int64: DET objects keep their DET label 1..n, TRK leftovers
    get n + 1 ..., {obj id: TRK label or 0}, counts dict)."""
    trk = np.asarray(trk).astype(np.int64)
    det = np.asarray(det).astype(np.int64)
    ta, da = _areas(trk), _areas(det)
    n = max(da) if da else 0
    match = hungarian_iou(trk, det, MATCH_IOU)                 # {trk: det}
    used_det = set(match.values())
    lt, ld, c = _pairs(trk, det)
    ov: dict[int, dict] = {}
    for x, y, k in zip(lt.tolist(), ld.tolist(), c.tolist()):
        ov.setdefault(x, {})[y] = k
    ident = {d: 0 for d in da}                                # DET object -> TRK label (0 = none)
    for r, d in match.items():
        ident[d] = r
    split = {}
    for r in sorted(ta):
        if r in match:
            continue
        ds = [d for d, k in sorted(ov.get(r, {}).items()) if d not in used_det and k / da[d] >= SPLIT_IN]
        if len(ds) >= 2 and sum(ov[r][d] for d in ds) >= SPLIT_COVER * ta[r]:
            big = max(ds, key=lambda d: (ov[r][d], -d))
            ident[big] = r
            used_det.update(ds)
            split[r] = ds
    obj = det.copy()
    rest = [r for r in sorted(ta) if r not in match and r not in split]
    dropped = 0
    if rest:
        free = (det == 0) & (trk > 0)
        fr = _areas(np.where(free, trk, 0))
        keep = [r for r in rest if fr.get(r, 0) >= RETAIN_MIN * ta[r]]
        dropped = len(rest) - len(keep)
        if keep:
            lut = np.zeros(int(trk.max()) + 1, np.int64)
            for i, r in enumerate(keep, start=1):
                lut[r] = n + i
                ident[n + i] = r
            m = free & (lut[trk] > 0)
            obj[m] = lut[trk[m]]
    counts = {"trk": len(ta), "det": len(da), "matched": len(match), "split_trk": len(split),
              "split_det": sum(len(v) for v in split.values()), "trk_kept": len(rest) - dropped,
              "trk_dropped": dropped, "new": sum(1 for d in da if ident[d] == 0)}
    return obj, ident, counts


class Stack:
    """= `dffuse.Stack`: identities -> contiguous CTC tracks (DF steps 5 + 6)."""

    def __init__(self):
        self.next_new = 1
        self.next_track = 1
        self.prev_obj = None          # previous frame's obj map
        self.prev_key = {}            # previous frame: obj id -> identity key
        self.track_of = {}            # identity key alive at t-1 -> track label
        self.rows = {}                # track label -> [b, e]

    def step(self, t: int, obj: np.ndarray, ident: dict):
        key = {o: ("t", r) for o, r in ident.items() if r}
        unl = [o for o, r in ident.items() if not r]
        if unl:
            prev_new = {o for o, k in self.prev_key.items() if k[0] == "n"}
            link = {}
            if self.prev_obj is not None and prev_new:
                link = hungarian_iou(obj, self.prev_obj, LINK_IOU, a_ids=set(unl), b_ids=prev_new)
            for o in unl:
                if o in link:
                    key[o] = self.prev_key[link[o]]
                else:
                    key[o] = ("n", self.next_new)
                    self.next_new += 1
        track = {}
        for o in sorted(key):
            k = key[o]
            if k in self.track_of:
                lab = self.track_of[k]
                self.rows[lab][1] = t
            else:
                lab = self.next_track
                self.next_track += 1
                self.rows[lab] = [t, t]
            track[k] = lab
        self.track_of = track                 # identities absent at t end their track here (step 6)
        lut = np.zeros(int(obj.max()) + 1 if obj.size else 1, np.int64)
        for o, k in key.items():
            lut[o] = track[k]
        out = lut[obj]
        self.prev_obj, self.prev_key = obj, key
        return out


def plain_df(trk, det, *, df_no_det: bool = False):
    """Plain detection fusion of (TRK, DET): port of `l141_challenge.plain_df`.

    Args:
        trk: `(T, H, W)` tracker labels.
        det: `(T, H, W)` detection maps.
        df_no_det: `--df-no-det`: fuse with all-zero DET maps (`empty_det`), so DF = TRK.

    Returns:
        `(df, df_rows)`: the DF labels (`(T, H, W)` uint16) and the track table (parents 0).
        Raises RuntimeError on a V2 / V3 failure, as the reference does.
    """
    trk = _check_volume("trk", trk, integer=True)
    T = trk.shape[0]
    if df_no_det:
        det = np.zeros(trk.shape, np.uint16)
    else:
        det = _check_volume("det", det, T, trk.shape[1:], integer=True)
    df = np.zeros(trk.shape, np.uint16)
    st = Stack()
    v2_differ: list[int] = []
    seen: dict[int, int] = {}
    v3: list[str] = []
    for t in range(T):
        tr = trk[t]
        dm = det[t]
        obj, ident, _cnt = fuse_frame(tr, dm)
        out = st.step(t, obj, ident)
        if not same_partition(obj, out):
            v3.append(f"t={t}: track relabel changed the partition")
        df[t] = _uint16(out, f"DF t={t}")
        if not dm.any():
            if not same_partition(tr, out):
                v2_differ.append(t)
        for lab in np.unique(out[out > 0]).tolist():
            if lab in seen and seen[lab] != t - 1:
                v3.append(f"label {lab} re-used at {t} (last {seen[lab]})")
            seen[lab] = t
    rows = [(lab, b, en, 0) for lab, (b, en) in sorted(st.rows.items())]
    for lab, (_b, en) in st.rows.items():
        if seen.get(lab) != en:
            v3.append(f"label {lab}: res_track e {en} vs last frame {seen.get(lab)}")
    v3 += lineage_violations(rows)
    if v2_differ or v3:
        raise RuntimeError(f"plain DF V2 {v2_differ[:3]} V3 {v3[:3]}")
    return df, _to_rows(rows)


# ================================================================================================ 5. hybrid

def df_frame_record(obj: np.ndarray, out: np.ndarray, ident: dict, n_det: int) -> dict:
    """= `l67_sites.record`: {out label: (TRK label or 0, DET origin label or 0)} of one frame."""
    lo, ld, _c = _pairs(obj, out)
    m = {}
    for o, d in zip(lo.tolist(), ld.tolist()):
        v = (int(ident[o]), int(o) if o <= n_det else 0)
        if d in m and m[d] != v:
            raise ValueError(f"label {d} holds two objects")
        m[d] = v
    return m


def relabel(lab: np.ndarray, lut: dict) -> np.ndarray:
    """= `l56_tonly.relabel`."""
    lab = np.asarray(lab).astype(np.int64)
    n = int(lab.max()) + 1 if lab.size else 1
    arr = np.zeros(n, np.int64)
    for k, v in lut.items():
        if k >= n:
            raise ValueError(f"lut key {k} not in map (max {n - 1})")
        arr[k] = v
    out = arr[lab]
    if np.any((lab > 0) & (out == 0)):
        raise ValueError("a labelled pixel got no new label")
    return out


def _runs(frames: list[int]) -> list[tuple[int, int]]:
    """= `l56_tonly._runs`: contiguous runs of a sorted frame list."""
    out = []
    for t in frames:
        if out and t == out[-1][1] + 1:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [tuple(r) for r in out]


def build_t(frames: list[dict], bmap: list[dict], bpar: dict):
    """= `l56_tonly.build_t`. `frames[t]` = {DF label: TRK base label (0 = none)}; `bmap[t]` =
    {TRK base label: B track id}; `bpar` = {B track id: B parent (0 = none)}.
    Returns (`luts[t]` = {DF label: T label}, `rows`, counts)."""
    seen: dict[tuple, list[int]] = {}
    key_at: list[dict] = []
    for t, fr in enumerate(frames):
        k = {}
        for lab, base in fr.items():
            if base:
                if base not in bmap[t]:
                    raise ValueError(f"t={t}: TRK base label {base} has no B track id")
                k[lab] = ("B", bmap[t][base])
            else:
                k[lab] = ("D", lab)
        if len(set(k.values())) != len(k):
            raise ValueError(f"t={t}: two DF objects map to one track key")
        for lab, kk in k.items():
            seen.setdefault(kk, []).append(t)
        key_at.append(k)
    pieces = {kk: _runs(ts) for kk, ts in seen.items()}
    for kk, ps in pieces.items():
        if kk[0] == "D" and len(ps) != 1:
            raise ValueError(f"DF track {kk[1]} is not contiguous: {ps}")
    b_ids = set(bpar) | {s for m in bmap for s in m.values()}
    nxt = max(b_ids | {0}) + 1
    label: dict[tuple, int] = {}                        # (key, piece index) -> T label
    todo = []
    for kk, ps in pieces.items():
        for i, (b, e) in enumerate(ps):
            if kk[0] == "B" and i == 0:
                label[(kk, i)] = kk[1]                  # first piece keeps B's track id
            else:
                todo.append((b, kk[0], kk[1], i))
    for b, kind, ident, i in sorted(todo):              # deterministic: by start frame, then key
        label[((kind, ident), i)] = nxt
        nxt += 1
    last = {kk[1]: label[(kk, len(ps) - 1)] for kk, ps in pieces.items() if kk[0] == "B"}
    rows, n_reatt, n_lost = [], 0, 0
    for kk, ps in pieces.items():
        for i, (b, e) in enumerate(ps):
            par = 0
            if kk[0] == "B" and i == 0 and bpar.get(kk[1], 0):
                p = bpar[kk[1]]
                if p in last:
                    par = last[p]
                    n_reatt += int(par != p)
                else:
                    n_lost += 1                         # the B parent has no DF object at all
            rows.append((label[(kk, i)], b, e, par))
    rows.sort()
    pidx = {kk: {t: i for i, (b, e) in enumerate(ps) for t in range(b, e + 1)} for kk, ps in pieces.items()}
    luts = [{lab: label[(kk, pidx[kk][t])] for lab, kk in key_at[t].items()} for t in range(len(frames))]

    def ndiv(par_of):
        c = {}
        for p in par_of:
            if p:
                c[p] = c.get(p, 0) + 1
        return sum(1 for v in c.values() if v >= 2), sum(c.values())

    bd, bl = ndiv(bpar.values())
    td, tl = ndiv(r[3] for r in rows)
    counts = {"b_divisions": bd, "b_parent_links": bl, "t_divisions": td, "t_parent_links": tl,
              "reattached": n_reatt, "parent_lost": n_lost,
              "b_tracks_absent": sum(1 for s in b_ids if ("B", s) not in pieces),
              "b_tracks_cut": sum(1 for kk, ps in pieces.items() if kk[0] == "B" and len(ps) > 1),
              "extra_pieces": sum(len(ps) - 1 for kk, ps in pieces.items() if kk[0] == "B"),
              "df_only_tracks": sum(1 for kk in pieces if kk[0] == "D"), "t_tracks": len(rows)}
    return luts, rows, counts


def protected_sets(brows, n_frames: int, w: int = HYB_W):
    """= `l59_hybrid.protected_sets`. Returns (`prot[t]` = protected B ids at t, info)."""
    span = {s: (b, e) for s, b, e, _p in brows}
    kids: dict[int, list[int]] = {}
    for s, _b, _e, p in brows:
        if p:
            kids.setdefault(p, []).append(s)
    prot = [set() for _ in range(n_frames)]
    n_div = n_single = 0
    for m, ds in kids.items():
        if len(ds) < 2:
            n_single += 1                               # a parent link that is not a division
            continue
        n_div += 1
        bm, te = span[m]
        for t in range(max(bm, te - w), te + 1):
            prot[t].add(m)
        for d in ds:
            bd, ed = span[d]
            for t in range(bd, min(ed, bd + w) + 1):
                prot[t].add(d)
    return prot, {"b_divisions_protected": n_div, "b_single_child_parents": n_single,
                  "protected_objects": sum(len(p) for p in prot),
                  "protected_tracks": len(set().union(*prot)) if prot else 0}


def hybrid_frame(bm: np.ndarray, dfm: np.ndarray, carry: dict, prot_t: set, keep_frac: float = RETAIN_FRAC):
    """= `l59_hybrid.hybrid_frame`. Returns (`hid`, `objs`, `pm`, counts)."""
    bm = np.asarray(bm).astype(np.int64)
    dfm = np.asarray(dfm).astype(np.int64)
    present = set(np.unique(bm[bm > 0]).tolist())
    if not prot_t <= present:
        raise ValueError(f"protected B ids {sorted(prot_t - present)} have no B object in this frame")
    pm = np.isin(bm, list(prot_t)) if prot_t else np.zeros(bm.shape, bool)
    hid = np.where(pm, bm + OFF_P, 0)
    objs = {OFF_P + m: m for m in prot_t}
    n = int(dfm.max()) + 1 if dfm.size else 1
    area = np.bincount(dfm.ravel(), minlength=n)
    lost = np.bincount(dfm[pm].ravel(), minlength=n)
    keep, c = [], {"t_objects": 0, "skipped_shared_id": 0, "dropped_lt50": 0, "clipped": 0, "kept": 0}
    for lab in np.unique(dfm[dfm > 0]).tolist():
        c["t_objects"] += 1
        b = carry[lab]
        if b and b in prot_t:
            c["skipped_shared_id"] += 1
            continue
        kept = area[lab] - lost[lab]
        if kept < keep_frac * area[lab]:
            c["dropped_lt50"] += 1
            continue
        c["kept"] += 1
        c["clipped"] += int(lost[lab] > 0)
        keep.append(lab)
        objs[lab] = b
    tsel = np.isin(dfm, keep) & ~pm
    hid[tsel] = dfm[tsel]
    return hid, objs, pm, c


def build_h(objs_per_frame: list[dict], bmap: list[dict], bpar: dict):
    """= `l59_hybrid.build_h`. Returns (`luts[t]` = {object id: H label}, rows, counts)."""
    seen: dict[int, list[int]] = {}
    for t, o in enumerate(objs_per_frame):
        for oid, b in o.items():
            if not b:
                seen.setdefault(oid, []).append(t)
    ren, nxt, n_dcut = {}, OFF_D, 0                    # (t, oid) -> renamed oid
    for oid, ts in sorted(seen.items()):
        runs = _runs(ts)
        if len(runs) > 1:
            n_dcut += 1
        for r in runs[1:]:
            for t in range(r[0], r[1] + 1):
                ren[(t, oid)] = nxt
            nxt += 1
    frames = [{ren.get((t, oid), oid): b for oid, b in o.items()} for t, o in enumerate(objs_per_frame)]
    bmap_h = [{s: s for s in m.values()} for m in bmap]
    luts_r, rows, counts = build_t(frames, bmap_h, bpar)
    luts = [{oid: luts_r[t][ren.get((t, oid), oid)] for oid in o} for t, o in enumerate(objs_per_frame)]
    counts = dict(counts, df_only_tracks_cut=n_dcut, h_divisions=counts["t_divisions"],
                  h_parent_links=counts["t_parent_links"])
    return luts, rows, counts


def v2_frame(h: np.ndarray, bm: np.ndarray, dfm: np.ndarray, pm: np.ndarray, prot_t: set, hl_of_b: dict) -> list:
    """= `l59_hybrid.v2_frame` (V2 on one frame of the H mask)."""
    bad = []
    for m in prot_t:
        if not np.array_equal(h == hl_of_b[m], bm == m):
            bad.append(f"protected B {m}: H mask != B mask")
    if np.any(h[pm] == 0):
        bad.append("a protected pixel is background in H")
    q = ~pm & (h > 0)
    if np.any(dfm[q] == 0):
        bad.append("an unprotected H pixel lies outside every DF object")
    if q.any():
        pr = np.unique(np.stack([h[q], dfm[q]]), axis=1)
        if not (len(np.unique(pr[0])) == pr.shape[1] == len(np.unique(pr[1]))):
            bad.append("unprotected H objects are not one-to-one with T objects")
        for hl, lab in pr.T.tolist():
            if not np.array_equal((h == hl), (dfm == lab) & ~pm):
                bad.append(f"H {hl} != T object (DF {lab}) minus protected pixels")
        if set(pr[0].tolist()) & set(hl_of_b.get(m) for m in prot_t):
            bad.append("a protected H label also holds T pixels")
    return bad


def _df_provenance(trk, det, df, term, n_frames: int):
    """= `l138_val_data.precompute_df_provenance`: re-run `fuse_frame` + `Stack` (asserted equal to
    `df`) -> (`dr_tr_list`, `xt_labs_list`)."""
    st = Stack()
    dr_tr_list: list[dict[int, int]] = []
    xt_labs_list: list[set[int]] = []
    for t in range(n_frames):
        tr = np.asarray(trk[t]).astype(np.int64)
        dm = np.asarray(det[t]).astype(np.int64)
        obj, ident, _ = fuse_frame(tr, dm)
        out_df = st.step(t, obj, ident)
        saved_df = np.asarray(df[t]).astype(np.int64)
        if not np.array_equal(out_df, saved_df):
            raise ValueError(f"t={t}: recomputed DF != the given DF (DF must come from the same TRK / DET)")
        dr = df_frame_record(obj, out_df, ident, int(dm.max()) if dm.size else 0)
        dr_tr_list.append({int(df_lab): int(tr_lab) for df_lab, (tr_lab, _det_id) in dr.items()})
        xt_m = np.asarray(term[t]).astype(np.int64)
        xt_labs_list.append(set(np.unique(xt_m[xt_m > 0]).tolist()))
    return dr_tr_list, xt_labs_list


def build_hybrid(trk, det, df, term, lineage, *, df_no_det: bool = False, w: int = HYB_W,
                 info: dict | None = None):
    """The v6 output: DF objects everywhere, term objects + decoded lineage at division sites.

    Port of `l138_val_data.build_trk_term_hybrid` (with `precompute_df_provenance`).

    Args:
        trk: `(T, H, W)` tracker labels (TRK).
        det: `(T, H, W)` DET maps; the ones `plain_df` used (with `df_no_det=True`, give the real
            DET and the flag, or zeros).
        df: `(T, H, W)` plain DF labels from `plain_df(trk, det)`; recomputed and checked.
        term: `(T, H, W)` term stack from `admit_terminal`.
        lineage: the decoded lineage of the term stack, exactly the object that
            `linchallenge.p4_decode(...)["lin"]` returns and `l141_challenge.run_sequence` hands to
            `build_trk_term_hybrid` as `lin_bstar`: a `div_frontier.Lineage` of the training repo, or the
            port of that class in `cellsam3.video.lineage`. Only two methods are used: `lineage.frame_map(T)` -> list of
            `{term label: segment id}` per frame, and `lineage.comp_tracks()` -> int array of rows
            `[segment id, first, last, parent]` sorted by segment id.
        df_no_det: replace `det` by all-zero maps (`--df-no-det`).
        info: optional dict; filled with `protected`, `frame_counts`, `h_counts`.

    Returns:
        `(labels, rows)`: the hybrid labels (`(T, H, W)` uint16) and the CTC track table
        (sorted by label). Raises RuntimeError on a V2 / V3 failure, as the reference does.
    """
    trk = _check_volume("trk", trk, integer=True)
    n_frames = trk.shape[0]
    shape = trk.shape[1:]
    df = _check_volume("df", df, n_frames, shape, integer=True)
    term = _check_volume("term", term, n_frames, shape, integer=True)
    if df_no_det:
        det = np.zeros(trk.shape, np.uint16)
    else:
        det = _check_volume("det", det, n_frames, shape, integer=True)

    dr_tr_list, xt_labs_list = _df_provenance(trk, det, df, term, n_frames)

    bmap = [{int(k): int(v) for k, v in fm.items()} for fm in lineage.frame_map(n_frames)]
    brows = [(int(lab), int(b), int(e), int(par)) for lab, b, e, par in np.asarray(lineage.comp_tracks()).tolist()]
    bpar = {s: p for s, _b, _e, p in brows}

    carry: list[dict[int, int]] = []
    for t in range(n_frames):
        if xt_labs_list[t] != set(bmap[t]):
            raise ValueError(f"t={t}: lineage frame_map != term stack labels")
        c_t: dict[int, int] = {}
        for df_lab, tr_lab in dr_tr_list[t].items():
            if tr_lab > 0:
                if tr_lab not in bmap[t]:
                    raise ValueError(f"t={t}: TRK label {tr_lab} missing from the term lineage map")
                c_t[df_lab] = int(bmap[t][tr_lab])
            else:
                c_t[df_lab] = 0
        carry.append(c_t)

    prot, pinfo = protected_sets(brows, n_frames, w=w)

    objs_all = []
    cnt: dict[str, int] = {}
    for t in range(n_frames):
        df_m = np.asarray(df[t]).astype(np.int64)
        b_m = relabel(np.asarray(term[t]).astype(np.int64), bmap[t])
        _hid, objs, _pm, c = hybrid_frame(b_m, df_m, carry[t], prot[t])
        objs_all.append(objs)
        for k, v in c.items():
            cnt[k] = cnt.get(k, 0) + int(v)

    luts, rows, hc = build_h(objs_all, bmap, bpar)

    out = np.zeros(df.shape, np.uint16)
    v2_errs, v3_errs = [], []
    first_f, last_f = {}, {}
    for t in range(n_frames):
        df_m = np.asarray(df[t]).astype(np.int64)
        b_m = relabel(np.asarray(term[t]).astype(np.int64), bmap[t])
        hid, _objs, pm, _c = hybrid_frame(b_m, df_m, carry[t], prot[t])
        h_m = relabel(hid, luts[t])
        out[t] = _uint16(h_m, f"hybrid t={t}")
        hl_of_b = {m: luts[t][OFF_P + m] for m in prot[t]}
        v2_errs += [f"t={t}: {x}" for x in v2_frame(h_m, b_m, df_m, pm, prot[t], hl_of_b)]
        for lab in np.unique(h_m[h_m > 0]).tolist():
            lab_i = int(lab)
            if lab_i in last_f and last_f[lab_i] != t - 1:
                v3_errs.append(f"H label {lab_i} re-used at {t}")
            first_f.setdefault(lab_i, t)
            last_f[lab_i] = t

    for lab, b, en, _p in rows:
        if (first_f.get(lab), last_f.get(lab)) != (b, en):
            v3_errs.append(f"H label {lab}: res_track ({b}, {en}) vs masks ({first_f.get(lab)}, {last_f.get(lab)})")
    if set(first_f) != {r[0] for r in rows}:
        v3_errs.append("H: mask labels != res_track labels")
    if max([r[0] for r in rows] + [0]) >= 65536:
        v3_errs.append("H label >= 65536")
    v3_errs += lineage_violations(rows)
    if v2_errs or v3_errs:
        raise RuntimeError(f"hybrid V2/V3 FAIL: v2={v2_errs[:3]} v3={v3_errs[:3]}")
    if info is not None:
        info.update(n_frames=n_frames, protected=pinfo, frame_counts=cnt, h_counts=hc)
    return out, _to_rows(rows)


# ================================================================================================ CTC checks

def validate_counts(labels, rows, mask_stride: int = 1):
    """= `res_validate.validate_dir(d, check_masks=True)` on arrays -> (violation Counter, examples, stats).

    `labels[t]` plays `mask%03d.tif` of frame t and `rows` the lines of `res_track.txt`."""
    v = Counter()
    ex = defaultdict(list)
    rows = [tuple(int(x) for x in r) for r in _to_rows(rows).tolist()]
    labels = np.asarray(labels)
    if not rows:
        v["empty_res_track"] += 1
        for idx in range(0, len(labels), mask_stride):
            present = sorted(int(x) for x in np.unique(labels[idx]) if x)
            if present:
                v["mask_not_in_track"] += len(present)
                if len(ex["mask_not_in_track"]) < 5:
                    ex["mask_not_in_track"].append(f"mask{idx:03d}: {present[:6]}")
        return v, ex, {"n_tracks": 0, "n_parent_edges": 0, "n_division_events": 0, "n_mask_files": len(labels)}

    by_label = {}
    for (lab, b, e, p) in rows:
        if lab in by_label:
            v["dup_label"] += 1
            ex["dup_label"].append(f"label {lab}")
        by_label[lab] = (b, e, p)
        if lab <= 0:
            v["label_zero"] += 1
        if p < 0:
            v["neg_parent"] += 1
        if e < b or b < 0:
            v["end_before_birth"] += 1
            ex["end_before_birth"].append(f"{lab} {b} {e} {p}")

    children = defaultdict(list)
    for (lab, b, e, p) in rows:
        if p == 0:
            continue
        if p == lab:
            v["self_parent"] += 1
            continue
        if p not in by_label:
            v["missing_parent"] += 1
            ex["missing_parent"].append(f"track {lab} claims parent {p}, which is not a label")
            continue
        pb, pe, _ = by_label[p]
        children[p].append(lab)
        if pe >= b:
            v["parent_overlaps"] += 1
            ex["parent_overlaps"].append(f"parent {p} ends {pe}, child {lab} born {b}")
        elif b != pe + 1:
            v["gap_parent"] += 1
            ex["gap_parent"].append(f"parent {p} ends {pe}, child {lab} born {b} (gap {b - pe - 1})")
    for p, cs in children.items():
        if len(cs) == 1:
            v["one_child"] += 1
        elif len(cs) > 2:
            v["many_child"] += 1
    v["n_tracks"] = len(rows)
    v["n_parent_edges"] = sum(1 for r in rows if r[3] != 0)
    v["n_division_events"] = sum(1 for p, cs in children.items() if len(cs) > 1)

    stats = {"n_tracks": len(rows), "n_parent_edges": int(v["n_parent_edges"]),
             "n_division_events": int(v["n_division_events"])}

    labels = np.asarray(labels)
    stats["n_mask_files"] = len(labels)
    declared = defaultdict(set)
    for (lab, b, e, p) in rows:
        for t in range(b, e + 1):
            declared[t].add(lab)
    n_declared_frames = (max(declared) + 1) if declared else 0
    if len(labels) < n_declared_frames:
        v["fewer_masks_than_frames"] += 1
    for idx in range(len(labels)):
        if idx % mask_stride:
            continue
        present = set(int(x) for x in np.unique(labels[idx]) if x)
        want = declared.get(idx, set())
        miss = want - present
        extra = present - want
        name = f"mask{idx:03d}"
        if not present:
            v["empty_frame"] += 1
        if miss:
            v["label_not_in_mask"] += len(miss)
            if len(ex["label_not_in_mask"]) < 5:
                ex["label_not_in_mask"].append(f"{name}: {sorted(miss)[:6]}")
        if extra:
            v["mask_not_in_track"] += len(extra)
            if len(ex["mask_not_in_track"]) < 5:
                ex["mask_not_in_track"].append(f"{name}: {sorted(extra)[:6]}")
    return v, ex, stats


def validate_ctc(labels, rows) -> list[str]:
    """CTC submission checks of (labels, rows): the `res_validate.validate_dir` logic in memory.

    Returns one string per violation class found, `"<tier> <class> (<count>): <examples>"`, with
    tier `FATAL` or `ADVISORY` (the `res_validate` lists, in that order). A FATAL class means
    `py-ctcmetrics` rejects the result (l141 raises on it). `empty_res_track` and
    `fewer_masks_than_frames` are in neither reference list; they come first with tier `OTHER`.
    """
    v, ex, _st = validate_counts(labels, rows)
    out = []
    if v.get("empty_res_track"):
        out.append("OTHER empty_res_track (1): no track rows")
    if v.get("fewer_masks_than_frames"):
        out.append("OTHER fewer_masks_than_frames (1): a track ends after the last frame")
    for tier, kinds in (("FATAL", FATAL), ("ADVISORY", ADVISORY)):
        for k in kinds:
            if v.get(k):
                out.append(f"{tier} {k} ({int(v[k])}): {'; '.join(ex.get(k, [])[:5])}")
    return out
