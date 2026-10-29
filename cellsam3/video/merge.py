"""Clicked cells merged into the text-prompt result, one frame at a time (`detect=True`)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

#: A clicked mask is clipped on an auto mask that it did not match only when it covers at least
#: this fraction of that auto mask: the clicked mask has grown over another cell.
CLIP_COVER = 0.5

#: ... and only when the auto id was present on at least this many earlier frames: a detected
#: cell, not a new fragment of the clicked cell.
CLIP_MIN_FRAMES = 3

_INT32_MAX = int(np.iinfo(np.int32).max)


def merge_click_volume(
    auto: np.ndarray, clicks: np.ndarray, *, iou_thresh: float, n_cells: int = 0
) -> tuple[Iterator[tuple[int, np.ndarray, int]], dict]:
    """Clicked cells merged into the text path's canvases -> `(canvases, stats)`.

    `auto` holds the text path's ids (the `assemble` canvases) and `clicks` the click path's
    cell numbers 1..N, both `(T, H, W)` int32. `canvases` yields `(t, canvas, conflicts)` for
    `assemble_labels`, one frame at a time; `conflicts` counts the auto pixels that a clicked
    cell took. The rules, per frame (spec Part 2, step 3):

    - An auto mask with IoU >= `iou_thresh` with a clicked mask is the same cell: it is dropped
      on that frame.
    - The clicked masks are pasted on top, except where a clicked mask covers at least
      `CLIP_COVER` of an auto mask that it did not match and that auto id was present on at
      least `CLIP_MIN_FRAMES` earlier frames. That auto mask is a detected cell that the clicked
      mask grew over, so its pixels stay and the clicked mask is clipped there. A hand-over
      track (below) is an auto mask too.
    - An auto id that is kept again after a drop gets a new id from that frame, so one auto id
      never holds two cells.
    - When a cell is lost (its last frame `e`), the auto id that matched it on `e` continues
      under the cell number after `e`, until that auto id ends or is dropped for another cell.

    Cells keep their numbers. Auto id `a` becomes `a + offset`, where `offset` is the largest
    cell number (at least `n_cells`, so a cell with no mask on any frame still owns its number),
    and new ids continue above `offset + auto.max()`.

    `stats` has `offset` at once; the counters are filled as the canvases are consumed and are
    complete after the last frame: `auto_dropped` (frame, auto id) drops, `auto_split` new ids,
    `clipped` (frame, cell, auto id) clips, `handed_over` `{cell: auto id}` for each hand-over
    that reached a frame, `cells_added` the cells that matched no auto id on any frame.
    """
    if auto.ndim != 3 or auto.shape != clicks.shape:
        raise ValueError(
            f"auto {auto.shape} and clicks {clicks.shape} must be one (T, H, W) shape"
        )
    offset = max(int(clicks.max(initial=0)), int(n_cells))
    auto_max = int(auto.max(initial=0))
    if offset + auto_max >= _INT32_MAX:
        raise ValueError(f"ids overflow int32: {offset} cells + auto ids to {auto_max}")
    # the hand-over on frame e + 1 must know that e was the cell's last frame
    last = {}
    for t in range(clicks.shape[0]):
        for c in np.flatnonzero(np.bincount(clicks[t].ravel())).tolist():
            if c:
                last[c] = t
    stats = {
        "auto_dropped": 0,
        "auto_split": 0,
        "clipped": 0,
        "handed_over": {},
        "cells_added": sorted(last),
        "offset": offset,
    }
    return _merge(auto, clicks, iou_thresh, offset, auto_max, last, stats), stats


def _merge(auto, clicks, iou_thresh, offset, auto_max, last, stats):
    """The per-frame loop of `merge_click_volume`; updates `stats` before each yield."""
    # per auto id: the earlier frames on which it was present, and its id on its next kept
    # frame (absent: id + offset; None: a new id)
    seen = np.zeros(auto_max + 1, "int64")
    out_id = {}
    next_id = offset + auto_max + 1
    unmatched = set(last)
    for t in range(auto.shape[0]):
        a_t, c_t = auto[t], clicks[t]
        pos = np.flatnonzero((a_t != 0) & (c_t != 0))
        key = a_t.ravel()[pos].astype("int64") * (offset + 1) + c_t.ravel()[pos]
        keys, inter = np.unique(key, return_counts=True)
        pa, pc = np.divmod(keys, offset + 1)
        area_a = np.bincount(a_t.ravel(), minlength=auto_max + 1)
        area_c = np.bincount(c_t.ravel(), minlength=offset + 1)
        iou = inter / (area_a[pa] + area_c[pc] - inter)
        hit = iou >= iou_thresh
        drop = np.zeros(auto_max + 1, bool)
        drop[pa[hit]] = True
        unmatched.difference_update(pc[hit].tolist())

        # one partner per cell and per auto id, best IoU first: the auto id a lost cell hands
        # over to. Every auto id with a hit is dropped, partner or not.
        partner, taken = {}, set()
        for i in sorted(np.flatnonzero(hit).tolist(), key=lambda i: -iou[i]):
            a, c = int(pa[i]), int(pc[i])
            if c not in partner and a not in taken:
                partner[c] = a
                taken.add(a)

        present = np.flatnonzero(area_a[1:]) + 1
        lut = np.zeros(auto_max + 1, "int32")
        for a in present.tolist():
            if drop[a]:
                out_id[a] = None
                continue
            oid = out_id.get(a, a + offset)
            if oid is None:
                if next_id > _INT32_MAX:
                    raise ValueError("new auto ids overflow int32")
                oid = out_id[a] = next_id
                next_id += 1
                stats["auto_split"] += 1
            elif oid <= offset:
                stats["handed_over"].setdefault(oid, a)
            lut[a] = oid
        canvas = lut[a_t]

        paste = c_t != 0
        clip = (
            ~drop[pa]
            & (inter >= CLIP_COVER * area_a[pa])
            & (seen[pa] >= CLIP_MIN_FRAMES)
        )
        if clip.any():
            paste.flat[pos[np.isin(key, keys[clip])]] = False
            stats["clipped"] += int(clip.sum())
        conflicts = int(np.count_nonzero(canvas[paste]))
        canvas[paste] = c_t[paste]

        for c, a in partner.items():
            if last[c] == t:
                out_id[a] = c
        seen[present] += 1
        stats["auto_dropped"] += int(drop.sum())
        stats["cells_added"] = sorted(unmatched)
        yield t, canvas, conflicts
