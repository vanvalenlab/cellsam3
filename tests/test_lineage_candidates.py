"""Lineage candidates and crops (`candidates.build_cands`) on synthetic label stacks."""

from __future__ import annotations

import numpy as np
import pytest

from cellsam3.video.lineage import candidates
from cellsam3.video.lineage.candidates import (
    build_cands,
    cands_view,
    load_config,
    params_key,
)

# ------------------------------------------------------------------ synthetic sequences

def _paint(T, H, W, tracks, seed):
    """`tracks`: {label: {t: (cy, cx, r)}}; painted in label order (a later label wins)."""
    rng = np.random.default_rng(seed)
    lab = np.zeros((T, H, W), np.uint16)
    yy, xx = np.mgrid[:H, :W]
    for lb in sorted(tracks):
        for t, (cy, cx, r) in tracks[lb].items():
            lab[t][(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = lb
    bright = rng.uniform(600, 1400, size=max(tracks) + 1)
    raw = rng.normal(200.0, 25.0, size=(T, H, W))
    raw += bright[lab] * (lab > 0)
    raw = np.clip(raw, 0, 65535).astype(np.uint16)
    rows = []
    for lb in sorted(tracks):
        ts = [t for t in range(T) if (lab[t] == lb).any()]
        assert ts == list(range(ts[0], ts[-1] + 1)), (lb, ts)
        rows.append((lb, ts[0], ts[-1], 0))
    return lab, np.array(rows, np.int64), raw


def _seq_events(T=14, H=160, W=160, seed=0):
    """Moving discs with: a birth-pair division, a carry division (mother continues), an appearing
    and a vanishing cell, a 2->1 merge followed by a split (clump), a touching pair, and divisions
    in the last two frames (daughters born at T-2 and at T-1)."""
    tr: dict[int, dict] = {}

    def mv(lb, t0, t1, y0, x0, vy, vx, r, dr=0.0):
        tr.setdefault(lb, {})
        for t in range(t0, t1 + 1):
            k = t - t0
            tr[lb][t] = (y0 + vy * k, x0 + vx * k, r + dr * k)

    # 1 -> (2, 3) at t=6 (mother ends at 5)
    mv(1, 0, 5, 20, 20, 0.5, 1.5, 7.0, 0.3)
    mv(2, 6, T - 1, 14, 29, -0.4, 1.0, 5.5)
    mv(3, 6, T - 1, 27, 31, 0.6, 1.2, 5.5)
    # 4 continues and shrinks; 5 is born next to it at t=5 (carry)
    mv(4, 0, 4, 60, 30, 0.0, 0.8, 8.0)
    mv(4, 5, T - 1, 58, 33, 0.0, 0.8, 5.5)
    mv(5, 5, T - 1, 66, 37, 0.3, 0.8, 5.5)
    # 6 appears at 3, 7 vanishes after 9
    mv(6, 3, T - 1, 120, 25, -0.5, 0.5, 6.0)
    mv(7, 0, 9, 135, 130, -1.0, -0.5, 6.0)
    # 8 + 9 merge into newborn 10 at t=4, 10 splits into 11, 12 at t=9 (clump)
    mv(8, 0, 3, 90, 80, 0.0, 1.5, 5.0)
    mv(9, 0, 3, 90, 102, 0.0, -1.5, 5.0)
    mv(10, 4, 8, 90, 91, 0.0, 0.2, 8.5)
    mv(11, 9, T - 1, 84, 88, -0.5, -0.3, 5.5)
    mv(12, 9, T - 1, 96, 95, 0.5, 0.3, 5.5)
    # touching pair 13 | 14 (shared edge), 13 continues while 14 grows into it
    mv(13, 0, T - 1, 30, 120, 0.3, 0.0, 6.0)
    mv(14, 0, T - 1, 30, 131, 0.3, 0.0, 5.0, 0.15)
    # 15 -> (16, 17) at T-2;  18 -> (19, 20) at T-1
    mv(15, 0, T - 3, 130, 60, -0.3, 0.6, 7.0, 0.2)
    mv(16, T - 2, T - 1, 125, 66, -0.5, 0.3, 5.0)
    mv(17, T - 2, T - 1, 136, 70, 0.5, 0.3, 5.0)
    mv(18, 0, T - 2, 60, 130, 0.8, 0.0, 7.0, 0.1)
    mv(19, T - 1, T - 1, 74, 124, 0.0, 0.0, 5.0)
    mv(20, T - 1, T - 1, 74, 138, 0.0, 0.0, 5.0)
    # 21 continues past a merge: 22 ends at 6 inside 21's grown disc at t=7 (merge into a live track)
    mv(21, 0, 6, 150, 100, 0.0, 0.5, 5.0)
    mv(21, 7, T - 1, 150, 106, 0.0, 0.3, 8.0)
    mv(22, 0, 6, 150, 114, 0.0, -0.7, 5.0)
    return _paint(T, H, W, tr, seed)


def test_events_sequence_covers_every_candidate_kind():
    lab, rows, raw = _seq_events()
    ours = build_cands(lab, rows, raw.astype(np.float32), load_config()["cand"])
    # the sequence must exercise every candidate kind, including the last two frames
    assert len(ours["group_meta"]) > 0 and len(ours["pair_group"]) > 0
    assert len(ours["merge_meta"]) > 0 and len(ours["clump_meta"]) > 0
    T = ours["n_frames"]
    assert {T - 2, T - 1} <= set(ours["group_meta"][:, 1].tolist())
    assert ours["group_img"].any() and ours["opt_mask"].any()


def test_label_dtype_free_and_float_rejected():
    lab, rows, raw = _seq_events()
    a = build_cands(lab.astype(np.uint16), rows, raw.astype(np.float32), load_config()["cand"])
    b = build_cands(lab.astype(np.int64), rows, raw.astype(np.float32), load_config()["cand"])
    for k in cands_view(a):
        if k != "meta":
            assert a[k].tobytes() == b[k].tobytes(), k
    with pytest.raises(ValueError):
        build_cands(lab.astype(np.float32), rows, raw.astype(np.float32), load_config()["cand"])


def test_config_and_params_key():
    cfg = load_config()
    assert cfg["kind"] == candidates.CONFIG_KIND
    assert params_key(cfg["cand"]) == "a33373fa51cb"
