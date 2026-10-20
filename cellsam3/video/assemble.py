"""Per-frame canvases from stitched windows, and the CTC RES writer."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np

from cellsam3.video.stitch import UnionFind
from cellsam3.video.window import SeqPlan, Window, interiority


def _bbox_interiority(lab: np.ndarray, n_local: int, win: Window, H: int, W: int):
    """Per-local-id (seam interiority, area) on one frame."""
    from scipy import ndimage

    inter = np.full(n_local + 1, -1.0, dtype="float32")
    area = np.bincount(lab.ravel(), minlength=n_local + 1).astype("int64")
    for loc, sl in enumerate(ndimage.find_objects(lab, max_label=n_local), start=1):
        if sl is None:
            continue
        inter[loc] = interiority(
            (sl[0].start, sl[1].start, sl[0].stop, sl[1].stop), win, H, W
        )
    return inter, area


def assemble(
    shards: list,
    labels_map: dict,
    plan: SeqPlan,
    n_frames: int,
    min_area: int = 0,
    owner_hysteresis: float = 0.05,
    min_area_canvas: int = 0,
):
    """Yield `(t, canvas, conflicts)`: one native-resolution instance canvas per frame.

    Where two windows both saw a cell, the mask from the window where the cell is more
    interior wins, ties going to the larger mask. This is decided per global id (the owner) and
    again per pixel where two different ids overlap. `owner_hysteresis` keeps the previous
    frame's owner unless another window beats it by that margin, so masks do not jitter.
    `min_area` drops objects smaller than that in a window; `min_area_canvas` drops objects
    smaller than that on the merged canvas.
    """
    H, W = plan.native_h, plan.native_w
    prev_owner = {}
    for t in range(n_frames):
        interior = [
            _bbox_interiority(s.labels[t], s.n_local, s.window, H, W) for s in shards
        ]
        # per global id: which window owns it on this frame
        owner = {}
        for si, s in enumerate(shards):
            iv, av = interior[si]
            for loc in np.nonzero(iv >= 0)[0].tolist():
                g = labels_map[(s.index, loc)]
                score = (float(iv[loc]), int(av[loc]))
                if prev_owner.get(g) == si:
                    score = (score[0] + owner_hysteresis, score[1])
                cur = owner.get(g)
                if cur is None or score > cur[2]:
                    owner[g] = (si, loc, score)
        prev_owner = {g: v[0] for g, v in owner.items()}

        owned = {}  # window position -> [(local id, global id, score)]
        for g, (osi, loc, sc) in owner.items():
            owned.setdefault(osi, []).append((loc, g, sc[0]))

        canvas = np.zeros((H, W), "int32")
        # interiority of whatever currently occupies each pixel; -inf = empty
        best = np.full((H, W), -np.inf, "float32")
        conflicts = 0
        for si, s in enumerate(shards):
            remap = np.zeros(s.n_local + 1, "int32")
            score_of = np.full(s.n_local + 1, -np.inf, "float32")
            for loc, g, sc in owned.get(si, ()):
                remap[loc] = g
                score_of[loc] = sc
            if not remap.any():
                continue
            tile = remap[s.labels[t]]
            m = tile > 0
            if min_area:
                counts = np.bincount(tile[m].ravel())
                small = np.nonzero(counts < min_area)[0]
                if small.size:
                    m &= ~np.isin(tile, small)
            w = s.window
            y0, x0 = max(0, w.y), max(0, w.x)
            y1, x1 = min(H, w.y + w.side), min(W, w.x + w.side)
            if y1 <= y0 or x1 <= x0:
                continue
            sl = (slice(y0 - w.y, y1 - w.y), slice(x0 - w.x, x1 - w.x))
            sub_t, sub_m = tile[sl], m[sl]
            dst_c = canvas[y0:y1, x0:x1]
            conflicts += int((dst_c[sub_m] != 0).sum())
            dst_b = best[y0:y1, x0:x1]
            sub_s = score_of[s.labels[t]][sl]
            win = sub_m & (sub_s > dst_b)
            dst_c[win] = sub_t[win]
            dst_b[win] = sub_s[win]
        if min_area_canvas:
            cnt = np.bincount(canvas.ravel())
            small = np.nonzero(cnt < min_area_canvas)[0]
            small = small[small != 0]
            if small.size:
                canvas[np.isin(canvas, small)] = 0
        yield t, canvas, conflicts


def _frame_stats(canvas: np.ndarray):
    """`{id: (cy, cx, area)}` for one frame."""
    flat = canvas.ravel()
    n = int(flat.max()) + 1 if flat.size else 1
    if n <= 1:
        return {}
    cnt = np.bincount(flat, minlength=n)
    nz = np.flatnonzero(flat)  # background pixels carry no statistics
    ys, xs = np.divmod(nz, canvas.shape[1])
    sy = np.bincount(flat[nz], weights=ys, minlength=n)
    sx = np.bincount(flat[nz], weights=xs, minlength=n)
    return {
        int(i): (sy[i] / cnt[i], sx[i] / cnt[i], int(cnt[i]))
        for i in np.nonzero(cnt)[0]
        if i
    }


def bridge_gaps(spans: dict, max_gap: int, max_move: float, area_ratio: float = 2.5):
    """Join a track that ends to one that starts shortly after, nearby. -> (`{id: root}`, n).

    `spans[g]` is `{first_t, last_t, first_c, last_c}` with centroids as `(cy, cx, area)`. A
    pair is a candidate if the gap is 1..`max_gap` frames, the centroid moved at most
    `max_move` pixels per frame of gap, and the areas agree within `area_ratio`. Candidates
    are accepted best-first, one successor per track and one predecessor per track.
    """
    ends = sorted(spans.items(), key=lambda kv: kv[1]["last_t"])
    starts = sorted(spans.items(), key=lambda kv: kv[1]["first_t"])
    cand = []
    for a, sa in ends:
        for b, sb in starts:
            if b == a:
                continue
            gap = sb["first_t"] - sa["last_t"]
            if gap < 1 or gap > max_gap:
                continue
            dy = sb["first_c"][0] - sa["last_c"][0]
            dx = sb["first_c"][1] - sa["last_c"][1]
            dist = math.hypot(dy, dx)
            if dist > max_move * gap:
                continue
            ar = sa["last_c"][2] / max(sb["first_c"][2], 1)
            if ar > area_ratio or ar < 1 / area_ratio:
                continue
            cand.append((dist / max(max_move * gap, 1e-6), a, b))
    cand.sort()
    used_a, used_b, uf = set(), set(), UnionFind()
    n_bridged = 0
    for _, a, b in cand:
        if a in used_a or b in used_b:
            continue
        if uf.find(a) == uf.find(b):
            continue
        used_a.add(a)
        used_b.add(b)
        uf.union(a, b)
        n_bridged += 1
    return {g: uf.find(g) for g in spans}, n_bridged


def _relabelled(make_canvases, remap_arr, active_by_frame):
    """Canvases with bridged ids; a gap inside a bridged track is filled with the previous mask.

    The fill never overwrites a pixel another cell claims on that frame.
    """
    prev = None
    for t, canvas, conflicts in make_canvases():
        out = remap_arr[canvas]
        n_filled = 0
        if prev is not None:
            missing = active_by_frame.get(t, set()) - set(np.unique(out).tolist())
            missing.discard(0)
            if missing:
                m = np.isin(prev, list(missing)) & (out == 0)
                n_filled = int(m.sum())
                out[m] = prev[m]
        yield t, out, conflicts, n_filled
        prev = out


def _segments(ts):
    """Sorted frame list -> list of contiguous `(first, last)` runs."""
    ts = sorted(int(t) for t in ts)
    if not ts:
        return []
    segs, start, prev = [], ts[0], ts[0]
    for t in ts[1:]:
        if t != prev + 1:
            segs.append((start, prev))
            start = t
        prev = t
    segs.append((start, prev))
    return segs


def write_res(
    out_dir: Path,
    make_canvases,
    names: list,
    digits: int,
    bridge_max_gap: int = 0,
    bridge_max_move: float = 0.0,
    verbose: bool = True,
):
    """Write `mask<NNN>.tif` and `res_track.txt` (parent column 0 on every track).

    A CTC track must be one unbroken run of frames. Fragments that agree across a short gap
    (`bridge_max_gap` frames, `bridge_max_move` pixels per frame) are joined and the gap is
    filled by holding the last mask; any remaining gap splits the track into two labels.
    The track table is built from the masks actually emitted, never from what was intended.

    `make_canvases` is a callable returning a fresh generator: holding every canvas would cost
    gigabytes on long sequences, and assembly is cheap to recompute.
    """
    import tifffile

    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    # pass 1: where each global id lives
    frames_of, first_c, last_c = {}, {}, {}
    total_conflicts, n_written, max_id = 0, 0, 0
    for t, canvas, conflicts in make_canvases():
        for g, c in _frame_stats(canvas).items():
            frames_of.setdefault(g, []).append(t)
            first_c.setdefault(g, c)
            last_c[g] = c
            max_id = max(max_id, g)
        total_conflicts += conflicts
        n_written += 1

    # bridge fragments across short gaps
    n_bridged = 0
    remap = {g: g for g in frames_of}
    if bridge_max_gap > 0 and bridge_max_move > 0 and frames_of:
        spans = {
            g: {
                "first_t": ts[0],
                "last_t": ts[-1],
                "first_c": first_c[g],
                "last_c": last_c[g],
            }
            for g, ts in frames_of.items()
        }
        remap, n_bridged = bridge_gaps(spans, bridge_max_gap, bridge_max_move)
        merged = {}
        for g, ts in frames_of.items():
            merged.setdefault(remap[g], []).extend(ts)
        frames_of = {g: sorted(set(ts)) for g, ts in merged.items()}

    remap_arr = np.zeros(max_id + 1, "int32")
    for g, r in remap.items():
        remap_arr[g] = r

    # ids whose bridged span covers each frame: what the fill may hold open
    active_by_frame = {}
    for g, ts in frames_of.items():
        for t in range(ts[0], ts[-1] + 1):
            active_by_frame.setdefault(t, set()).add(g)

    # pass 2 (dry): the occupancy the fill actually produces
    emitted, n_filled = {}, 0
    for t, out, _, nf in _relabelled(make_canvases, remap_arr, active_by_frame):
        n_filled += nf
        for g in np.unique(out).tolist():
            if g:
                emitted.setdefault(int(g), []).append(t)

    # labels from real occupancy; any residual gap splits the track
    runs, next_label = {}, 1
    for g, ts in sorted(emitted.items()):
        for b, e in _segments(ts):
            runs.setdefault(g, []).append((next_label, b, e))
            next_label += 1
    lookup = {
        (g, t): lab
        for g, segs in runs.items()
        for (lab, b, e) in segs
        for t in range(b, e + 1)
    }

    # pass 3: write, reproducing pass 2 exactly
    n_dropped = 0
    for t, out, _, _ in _relabelled(make_canvases, remap_arr, active_by_frame):
        lut = np.zeros(int(out.max()) + 1, "uint16")
        for g in np.unique(out).tolist():
            if not g:
                continue
            lab = lookup.get((int(g), t))
            if lab is None:
                n_dropped += 1
                continue
            lut[g] = lab
        final = lut[out]
        tifffile.imwrite(out_dir / f"mask{t:0{digits}d}.tif", final, compression="zlib")

    lines = [f"{lab} {b} {e} 0" for segs in runs.values() for (lab, b, e) in segs]
    lines.sort(key=lambda s: int(s.split()[0]))
    (out_dir / "res_track.txt").write_text("\n".join(lines) + "\n")

    stats = {
        "tracks_written": next_label - 1,
        "global_ids_before_bridge": len(remap),
        "global_ids_after_bridge": len(frames_of),
        "bridged": n_bridged,
        "fragments_from_gaps": (next_label - 1) - len(runs),
        "filled_px": int(n_filled),
        "instances_dropped_short": n_dropped,
        "total_conflict_px": int(total_conflicts),
    }
    if verbose:
        print(
            f"  wrote {n_written} masks, {stats['tracks_written']} tracks "
            f"({len(remap)} ids -> {len(frames_of)} after {n_bridged} bridges, "
            f"{stats['fragments_from_gaps']} residual gap fragments, "
            f"{stats['total_conflict_px']} seam-conflict px) -> {out_dir}"
        )
    return stats
