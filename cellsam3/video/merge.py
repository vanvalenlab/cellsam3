"""Clicked cells merged into the text-prompt result, one frame at a time (`detect=True`)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

#: A cell keeps its auto match of the previous frame while its clicked mask covers at least
#: this fraction of that auto mask. A clicked mask is clipped on an auto mask that it did not
#: match only when it covers at least this fraction of it: the mask has grown over another cell.
CLIP_COVER = 0.5

#: ... and only when the auto id was present on at least this many earlier frames: a detected
#: cell, not a new fragment of the clicked cell.
CLIP_MIN_FRAMES = 3

#: ... and only when the auto mask is at least this fraction of the cell's size (the larger of
#: the area of the cell's matched auto mask on that frame and half the clicked mask's area): a
#: detected cell, not a fragment of the clicked cell. Half the clicked area, not all of it, so
#: a leak several times the cell's size still protects a neighbour; and not only the match, so
#: a match that is a small part of the cell does not let a small fragment cut the cell.
CLIP_MIN_AREA = 0.25

_INT32_MAX = int(np.iinfo(np.int32).max)


def merge_click_volume(
    auto: np.ndarray, clicks: np.ndarray, *, iou_thresh: float, n_cells: int
) -> tuple[Iterator[tuple[int, np.ndarray, int]], dict]:
    """Clicked cells merged into the text path's canvases -> `(canvases, stats)`.

    `auto` holds the text path's ids (the `assemble` canvases) and `clicks` the click path's
    cell numbers 1..`n_cells`, both `(T, H, W)` int32. `canvases` yields `(t, canvas,
    conflicts)` for `assemble_labels`, one frame at a time; `conflicts` counts the pixels of
    kept auto masks that a clicked cell took. The rules, per frame (spec Part 2, step 3):

    - Match, one to one: each cell has at most one matched auto id and each auto id matches at
      most one cell. The order fixes who wins: (1) a cell keeps its match of the previous frame
      while its clicked mask covers at least `CLIP_COVER` of it, also when the IoU falls
      because the clicked mask grew over a neighbour; (2) the other cells take the auto ids
      with IoU >= `iou_thresh` that no cell matched, best IoU first, ties to the lower cell
      number, then to the lower auto id. A track handed over to a lost cell (below) is that
      cell's match while the hand-over holds. It was no other cell's match on the previous
      frame, so (1) does not take it, but (2) can: then the track has switched to that other
      cell. A matched auto mask is the same cell: it is dropped on that frame. Other auto masks
      that a clicked mask touches are kept.
    - The clicked masks are pasted on top, except where a clicked mask covers at least
      `CLIP_COVER` of a kept auto mask, that auto id was present on at least `CLIP_MIN_FRAMES`
      earlier frames, and that auto mask is at least `CLIP_MIN_AREA` of the cell's size (the
      larger of the area of the cell's matched auto mask and half the clicked mask's area).
      That auto mask is a detected cell that the clicked mask grew over, so its pixels stay
      and the clicked mask is clipped there. A hand-over track is a kept auto mask too.
    - An auto id that is kept again after a drop gets a new id from that frame, so one auto id
      never holds two cells.
    - Hand-over: when a cell is present on `t` and absent on `t + 1`, its match on `t`
      continues under the cell number until the click track comes back, the auto id ends, or
      another clicked cell takes the track as its match by (2) (the track has switched to that
      cell, and the click wins). A cell that keeps its own match by (1) and only grows over
      the track does not end the hand-over. This is done at the start of each gap. On the
      frame where a hand-over ends, the normal match applies: the track is dropped if a cell
      matches it, else it gets a new id.
    - Adoption: the auto track that a cell matches first (its first match on any frame) is
      the cell before that frame too, so its frames before the match go to the cell
      (`join_ids`): a cell that the text path already followed stays one track. Only a track
      that was never dropped before, that has earlier frames, and that ends before the cell's
      first frame: on a frame that holds both the track and the cell, the track is not known
      to be the cell, and one id would hold both masks.

    Cells keep their numbers. Auto id `a` becomes `a + offset`, where `offset` is the largest
    cell number (at least `n_cells`, so a cell with no mask on any frame still owns its number),
    and new ids continue above `offset + auto.max()`.

    `stats` has `offset` at once; the counters are filled as the canvases are consumed and are
    complete after the last frame: `auto_dropped` (frame, auto id) drops, `auto_split` new ids,
    `clipped` (frame, cell, auto id) clips, `hand_overs` the hand-overs (one per gap) that
    reached a frame, `handed_over` `{cell: auto id}` of each cell's first such hand-over,
    `cells_added` the cells that matched no auto id on any frame. Also filled as the canvases
    are consumed, for `assemble_labels`: `join_ids` `{a + offset: cell}` of the adoptions and
    `dropped_ids`, the set of ids `a + offset` that a drop ended (the piece of a track before a
    cell took it, never to be bridged to another track); and `adopted` `{cell: [first, last]}`,
    the frames of each adopted track.
    """
    if auto.ndim != 3 or auto.shape != clicks.shape:
        raise ValueError(
            f"auto {auto.shape} and clicks {clicks.shape} must be one (T, H, W) shape"
        )
    offset = max(int(clicks.max(initial=0)), int(n_cells))
    auto_max = int(auto.max(initial=0))
    if offset + auto_max >= _INT32_MAX:
        raise ValueError(f"ids overflow int32: {offset} cells + auto ids to {auto_max}")
    stats = {
        "auto_dropped": 0,
        "auto_split": 0,
        "clipped": 0,
        "hand_overs": 0,
        "handed_over": {},
        "cells_added": [],
        "offset": offset,
        "join_ids": {},
        "dropped_ids": set(),
        "adopted": {},
    }
    return _merge(auto, clicks, iou_thresh, offset, auto_max, stats), stats


def _merge(auto, clicks, iou_thresh, offset, auto_max, stats):
    """The per-frame loop of `merge_click_volume`; updates `stats` before each yield."""
    n_frames = auto.shape[0]
    # per auto id: the number of earlier frames on which it was present, the first and the
    # last of them (-1: none), and its id on its next kept frame (absent: id + offset; None: a
    # new id; a cell number: a hand-over)
    seen = np.zeros(auto_max + 1, "int64")
    first_t = np.full(auto_max + 1, -1, "int64")
    last_t = np.full(auto_max + 1, -1, "int64")
    out_id = {}
    next_id = offset + auto_max + 1
    prev = {}  # cell -> its match on the previous frame
    handed = {}  # cell in a gap -> the auto id that carries its number
    painted = set()  # cells whose current hand-over has reached a frame
    first_frame, found = {}, set()  # cell -> its first frame; the cells matched so far
    area_next = None
    if n_frames:
        area_next = np.bincount(clicks[0].ravel(), minlength=offset + 1)
    for t in range(n_frames):
        a_t, c_t = auto[t], clicks[t]
        area_c = area_next
        # one frame ahead: a cell present on t and absent on t + 1 starts a gap
        area_next = None
        if t + 1 < n_frames:
            area_next = np.bincount(clicks[t + 1].ravel(), minlength=offset + 1)
        pos = np.flatnonzero((a_t != 0) & (c_t != 0))
        key = a_t.ravel()[pos].astype("int64") * (offset + 1) + c_t.ravel()[pos]
        keys, inter = np.unique(key, return_counts=True)
        pa, pc = np.divmod(keys, offset + 1)
        area_a = np.bincount(a_t.ravel(), minlength=auto_max + 1)
        iou = inter / (area_a[pa] + area_c[pc] - inter)
        cover = inter >= CLIP_COVER * area_a[pa]
        covered = set(zip(pa[cover].tolist(), pc[cover].tolist()))
        cells = (np.flatnonzero(area_c[1:]) + 1).tolist()

        for c in cells:
            first_frame.setdefault(c, t)
            if c in handed:  # the click track is back: the hand-over ends
                out_id[handed.pop(c)] = None
        taken = {}
        match = {}
        for c in cells:
            if (prev.get(c), c) in covered:
                match[c] = prev[c]
                taken[prev[c]] = c
        best = sorted(
            np.flatnonzero(iou >= iou_thresh).tolist(),
            key=lambda i: (-iou[i], pc[i], pa[i]),
        )
        for i in best:
            a, c = int(pa[i]), int(pc[i])
            if c not in match and a not in taken:
                match[c] = a
                taken[a] = c
        # a handed-over track that another cell matched has switched to that cell: the
        # hand-over ends (the track is dropped below)
        for c in [c for c, a in handed.items() if a in taken]:
            del handed[c]
        # adoption: a cell's first match, on its original id, with no frame shared with the cell
        for c, a in match.items():
            if (
                c not in found
                and a not in out_id
                and seen[a]
                and last_t[a] < first_frame[c]
            ):
                stats["join_ids"][a + offset] = c
                stats["adopted"][c] = [int(first_t[a]), int(last_t[a])]
        m_cell = np.fromiter(match, np.intp, len(match))
        m_auto = np.fromiter(match.values(), np.intp, len(match))
        drop = np.zeros(auto_max + 1, bool)
        drop[m_auto] = True
        # a cell's size: the larger of its matched auto mask's area and half its clicked area
        size = area_c / 2
        size[m_cell] = np.maximum(size[m_cell], area_a[m_auto])

        present = np.flatnonzero(area_a[1:]) + 1
        lut = np.zeros(auto_max + 1, "int32")
        for a in present.tolist():
            if drop[a]:
                if a not in out_id:  # the piece under the original id ends here
                    stats["dropped_ids"].add(a + offset)
                out_id[a] = None
                continue
            oid = out_id.get(a, a + offset)
            if oid is None:
                if next_id > _INT32_MAX:
                    raise ValueError("new auto ids overflow int32")
                oid = out_id[a] = next_id
                next_id += 1
                stats["auto_split"] += 1
            elif oid <= offset and oid not in painted:
                painted.add(oid)
                stats["hand_overs"] += 1
                stats["handed_over"].setdefault(oid, a)
            lut[a] = oid
        canvas = lut[a_t]

        paste = c_t != 0
        clip = (
            cover
            & ~drop[pa]
            & (seen[pa] >= CLIP_MIN_FRAMES)
            & (area_a[pa] >= CLIP_MIN_AREA * size[pc])
        )
        if clip.any():
            paste.flat[pos[np.isin(key, keys[clip])]] = False
            stats["clipped"] += int(clip.sum())
        conflicts = int(np.count_nonzero(canvas[paste]))
        canvas[paste] = c_t[paste]

        if area_next is not None:
            for c, a in match.items():
                if not area_next[c]:  # the cell's gap starts on t + 1
                    handed[c] = a
                    out_id[a] = c
                    painted.discard(c)
        prev = {**match, **handed}
        seen[present] += 1
        first_t[present[first_t[present] < 0]] = t
        last_t[present] = t
        stats["auto_dropped"] += len(match)
        found.update(match)
        stats["cells_added"] = sorted(first_frame.keys() - found)
        yield t, canvas, conflicts
