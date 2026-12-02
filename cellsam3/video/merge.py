"""Clicked cells merged onto the text-prompt result, one frame at a time (`detect=True`)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import numpy as np

#: A cell keeps its auto match of the previous frame while its clicked mask covers at least
#: this fraction of that auto mask. A clicked mask is clipped on an auto mask that it did not
#: match only when it covers at least this fraction of it: the mask has grown over another cell.
CLIP_COVER = 0.5

#: ... and only when the auto id's whole run (first to last frame) is at least this many frames
#: long: a detected cell, not a short fragment of the clicked cell. The merge reads finished
#: text labels, so the run is known on its first frame: a new text label that a leak hides
#: from that frame on is protected from that frame (ruling 2026-10-29, PR 2 final review #2).
CLIP_MIN_FRAMES = 3

#: ... and only when the auto mask is at least this fraction of the cell's size (the larger of
#: the area of the cell's matched auto mask on that frame and half the clicked mask's area): a
#: detected cell, not a fragment of the clicked cell. Half the clicked area, not all of it, so
#: a leak several times the cell's size still protects a neighbour; and not only the match, so
#: a match that is a small part of the cell does not let a small fragment cut the cell.
CLIP_MIN_AREA = 0.25

#: Why a clicked cell adopted no text label (`stats["not_adopted"]`, and the report's
#: `per_cell[cell]["why_not_adopted"]`).
NOT_ADOPTED_NO_MATCH = "the cell matched no text label"
NOT_ADOPTED_TAKEN = "another clicked cell took the first matched text label before"
NOT_ADOPTED_NO_FRAMES = "the first matched text label has no frames before the match"
NOT_ADOPTED_LATE = (
    "the first matched text label does not end before the first frame of the cell"
)

_INT32_MAX = int(np.iinfo(np.int32).max)


def merge_click_volume(
    auto: np.ndarray,
    clicks: np.ndarray,
    *,
    iou_thresh: float,
    n_cells: int,
    runs: Mapping[int, tuple[int, int]] | None = None,
    points: np.ndarray | None = None,
) -> tuple[Iterator[tuple[int, np.ndarray, int]], dict]:
    """Clicked cells merged onto the text path's final labels -> `(canvases, stats)`.

    `auto` holds the text path's final labels (`sequence._text_labels`: bridged and filled,
    each label one run of frames) and `clicks` the click path's cell numbers 1..`n_cells`,
    both `(T, H, W)` int32. An "auto id" below is one such text label. `runs` maps each text
    label to its `(first, last)` frame (the text path's track table; a label that it does not
    hold is never protected by the clip rule); None reads the runs from `auto`, with one more
    pass over it. `points` are the clicks as `(N, 5)` rows `(cell number, frame, y, x,
    label)` in native pixels (`prompts.validate_points`, with the cells renumbered as in
    `clicks`); None gives no click points to rule (2) below. `canvases`
    yields `(t, canvas, conflicts)` for `assemble_labels`, one frame at a time; `conflicts`
    counts the pixels of kept auto masks that a clicked cell took. The rules, per frame (spec
    Part 2, step 3):

    - Match, one to one: each cell has at most one matched auto id and each auto id matches at
      most one cell. The order fixes who wins: (1) a cell keeps its match of the previous frame
      while its clicked mask covers at least `CLIP_COVER` of it, also when the IoU falls
      because the clicked mask grew over a neighbour; (2) a cell with a positive click on the
      frame takes the auto id under one of its positive click points that no cell matched (the
      user pointed at it: a text mask that is too small for the clicked mask is still that
      cell), in cell-number order, and the auto id with the most pixels in the clicked mask
      when the points are on more than one, ties to the lower auto id; (3) the other cells take
      the auto ids with IoU >= `iou_thresh` that no cell matched, best IoU first, ties to the
      lower cell number, then to the lower auto id. A track handed over to a lost cell (below)
      is that cell's match while the hand-over holds. It was no other cell's match on the
      previous frame, so (1) does not take it, but (2) and (3) can: then the track has
      switched to that other cell. A matched auto mask is the same cell: it is dropped on that
      frame. Other auto masks that a clicked mask touches are kept.
    - The clicked masks are pasted on top, except where a clicked mask covers at least
      `CLIP_COVER` of a kept auto mask, that auto id's run is at least `CLIP_MIN_FRAMES` frames
      long, and that auto mask is at least `CLIP_MIN_AREA` of the cell's size (the larger of
      the area of the cell's matched auto mask and half the clicked mask's area). That auto
      mask is a detected cell that the clicked mask grew over, so its pixels stay and the
      clicked mask is clipped there. A hand-over track is a kept auto mask too. The same rule
      clips a cell that has a match of its own out of an auto mask that another cell matched
      (second PR 2 fix wave: on the c48d7ac gate's run B, merged offline with the click point
      rule, a leak of one clicked cell over the matched text mask of a clicked neighbour
      painted one label over both): that mask is the other cell, so the clipped pixels (the
      clipping cell's own clicked pixels) stay empty: the other cell's clicked mask does not
      hold them, and its match is dropped. A cell with no match is not clipped there: it can
      be a cell that the detector merged into the other cell's text mask.
    - An auto id that is kept again after a drop gets a new id from that frame, so one auto id
      never holds two cells.
    - Hand-over: when a cell is present on `t` and absent on `t + 1`, its match on `t`
      continues under the cell number until the click track comes back, the auto id ends, or
      another clicked cell takes the track as its match by (2) or (3) (the track has switched to
      that cell, and the click wins). A cell that keeps its own match by (1) and only grows over
      the track does not end the hand-over. This is done at the start of each gap. On the
      frame where a hand-over ends, the normal match applies: the track is dropped if a cell
      matches it, else it gets a new id.
    - Adoption: the text label that a cell matches first (its first match on any frame) gives
      its frames before that match to the cell (`join_ids`), when that text label ends before
      the cell's first frame and no other cell took it before: a cell that the text path
      already followed stays one track. A text label is one run of frames, so it ends before
      the cell's first frame only when the cell matches it on the cell's first frame. Else the
      text label and the cell are both on a frame before the match, where the label is not
      known to be the cell, and one id would hold both masks: the cell stays split, and
      `not_adopted` says why.

    Cells keep their numbers. Auto id `a` becomes `a + offset`, where `offset` is the largest
    cell number (at least `n_cells`, so a cell with no mask on any frame still owns its number),
    and new ids continue above `offset + auto.max()`.

    `stats` has `offset` at once; the counters are filled as the canvases are consumed and are
    complete after the last frame: `auto_dropped` (frame, auto id) drops, `auto_split` new ids,
    `clipped` (frame, cell, auto id) clips and `clipped_per_cell` `{cell: clips}` the same
    per cell, `hand_overs` the hand-overs (one per gap) that reached a frame, `handed_over`
    `{cell: auto id}` of each cell's first such hand-over, `cells_added` the cells that
    matched no auto id on any frame. Also filled as the canvases
    are consumed: `join_ids` `{a + offset: cell}` of the adoptions, for `assemble_labels`;
    `adopted` `{cell: [first, last]}`, the frames that each cell adopted; and `not_adopted`
    `{cell: reason}` (a `NOT_ADOPTED_*` text) for each cell whose first match adopted nothing.
    A cell that matched nothing is in no entry of these (`NOT_ADOPTED_NO_MATCH`).
    """
    if auto.ndim != 3 or auto.shape != clicks.shape:
        raise ValueError(
            f"auto {auto.shape} and clicks {clicks.shape} must be one (T, H, W) shape"
        )
    offset = max(int(clicks.max(initial=0)), int(n_cells))
    auto_max = int(auto.max(initial=0))
    if offset + auto_max >= _INT32_MAX:
        raise ValueError(f"ids overflow int32: {offset} cells + auto ids to {auto_max}")
    run_len = np.zeros(auto_max + 1, "int64")
    if runs is None:
        first = np.full(auto_max + 1, -1, "int64")
        for t, a_t in enumerate(auto):
            ids = np.flatnonzero(np.bincount(a_t.ravel(), minlength=auto_max + 1))
            first[ids[first[ids] < 0]] = t
            run_len[ids] = t - first[ids] + 1
        run_len[0] = 0
    else:
        for a, (b, e) in runs.items():
            if 0 < a <= auto_max:
                run_len[a] = e - b + 1
    stats = {
        "auto_dropped": 0,
        "auto_split": 0,
        "clipped": 0,
        "clipped_per_cell": {},
        "hand_overs": 0,
        "handed_over": {},
        "cells_added": [],
        "offset": offset,
        "join_ids": {},
        "adopted": {},
        "not_adopted": {},
    }
    pointed = _positive_points(points, auto.shape, offset)
    return (
        _merge(auto, clicks, iou_thresh, offset, auto_max, run_len, pointed, stats),
        stats,
    )


def _positive_points(points, shape, n_cells) -> dict:
    """`{frame: {cell: flat pixel indices}}` of the positive clicks in `points` (see
    `merge_click_volume`). A float position is on the pixel that holds it (`y` in `[i, i +
    1)` is row `i`), as in `prompts.seam_distance`."""
    if points is None:
        return {}
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 5:
        raise ValueError(
            f"points must be (N, 5) rows (cell, frame, y, x, label), got {pts.shape}"
        )
    n_frames, h, w = shape
    out = {}
    for c, t, y, x, lab in pts[pts[:, 4] == 1].tolist():
        if not (1 <= c <= n_cells and 0 <= t < n_frames and 0 <= y < h and 0 <= x < w):
            raise ValueError(
                f"click (cell {c:g}, frame {t:g}, y {y:g}, x {x:g}) is outside the {n_cells} "
                f"cells or the {n_frames}x{h}x{w} volume"
            )
        out.setdefault(int(t), {}).setdefault(int(c), []).append(int(y) * w + int(x))
    return out


def _merge(auto, clicks, iou_thresh, offset, auto_max, run_len, pointed, stats):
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
        if t in pointed:
            inter_of = dict(zip(zip(pa.tolist(), pc.tolist()), inter.tolist()))
            for c, flat in sorted(pointed[t].items()):
                if c in match or not area_c[c]:
                    continue
                free = {a for a in a_t.ravel()[flat].tolist() if a and a not in taken}
                if free:
                    a = min(free, key=lambda a: (-inter_of.get((a, c), 0), a))
                    match[c] = a
                    taken[a] = c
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
        # adoption, on a cell's first match: `a not in out_id` is a label that no cell took
        # before (it still has its own id), and `last_t[a]` the last of its earlier frames
        for c, a in match.items():
            if c in found:
                continue
            if a in out_id:
                stats["not_adopted"][c] = NOT_ADOPTED_TAKEN
            elif not seen[a]:
                stats["not_adopted"][c] = NOT_ADOPTED_NO_FRAMES
            elif last_t[a] >= first_frame[c]:
                stats["not_adopted"][c] = NOT_ADOPTED_LATE
            else:
                stats["join_ids"][a + offset] = c
                stats["adopted"][c] = [int(first_t[a]), int(last_t[a])]
        m_cell = np.fromiter(match, np.intp, len(match))
        m_auto = np.fromiter(match.values(), np.intp, len(match))
        drop = np.zeros(auto_max + 1, bool)
        drop[m_auto] = True
        owner = np.zeros(auto_max + 1, np.intp)  # the cell that matched each auto id
        owner[m_auto] = m_cell
        has_match = np.zeros(offset + 1, bool)
        has_match[m_cell] = True
        # a cell's size: the larger of its matched auto mask's area and half its clicked area
        size = area_c / 2
        size[m_cell] = np.maximum(size[m_cell], area_a[m_auto])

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
            elif oid <= offset and oid not in painted:
                painted.add(oid)
                stats["hand_overs"] += 1
                stats["handed_over"].setdefault(oid, a)
            lut[a] = oid
        canvas = lut[a_t]

        paste = c_t != 0
        clip = (
            cover
            & ((owner[pa] == 0) | ((owner[pa] != pc) & has_match[pc]))
            & (run_len[pa] >= CLIP_MIN_FRAMES)
            & (area_a[pa] >= CLIP_MIN_AREA * size[pc])
        )
        if clip.any():
            paste.flat[pos[np.isin(key, keys[clip])]] = False
            stats["clipped"] += int(clip.sum())
            per_cell = stats["clipped_per_cell"]
            for c in pc[clip].tolist():
                per_cell[c] = per_cell.get(c, 0) + 1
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
