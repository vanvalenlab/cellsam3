"""Track one window as a single SAM 3.1 video and return it as a compact label volume."""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field

import numpy as np

from cellsam3.video.window import Window, read

#: Frames kept in the predictor's per-frame mask cache before release. It only has to exceed the
#: reordering depth of the hotstart buffer.
CACHE_LOOKBACK = 32

#: Frames tried, in order, as the tracker's initialisation.
INIT_CANDIDATES = (0, 1, 2, 3, 5, 8, 12, 20)


@dataclass
class Shard:
    """One window's tracking result.

    `labels[t]` holds local ids (1..n_local), not SAM 3 object ids, so the volume stays uint16
    however many objects the tracker creates. `local_to_obj` maps local id i to the tracker
    object id at index i-1. `obj_to_local` is keyed by `(segment, object id)` because SAM 3
    re-uses object ids after every re-initialisation.
    """

    index: int
    window: Window
    labels: np.ndarray  # [T, side, side] uint16
    local_to_obj: list
    n_objects_per_frame: list
    overlap_pixels: int  # pixels claimed by more than one object before resolution
    init_frame: int | None = 0  # frame the tracker was initialised on; None = never
    restarts: int = 0  # times the tracker lost every object and re-detected
    truncated_at: int | None = None  # last frame with masks if the window ended early
    init_trail: list = field(default_factory=list)
    obj_to_local: dict = field(default_factory=dict)
    # [T, side, side] uint16 kept detections per frame (`detections.DetRecorder`); None = not
    # recorded (not "the detector found nothing")
    dets: np.ndarray | None = None

    @property
    def n_local(self) -> int:
        return len(self.local_to_obj)


def _gpu_peak_gib() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 2**30


def _reset_gpu_peak() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _empty_cache() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _n_prompt_objects(prompt_out) -> int:
    """How many objects `add_prompt` accepted on the frame it was given.

    Handles the `(frame_idx, outputs)` tuple of the multiplex predictor and a bare dict.
    Returns -1 for an unrecognised shape: callers treat that as "unknown", never as zero.
    """
    o = prompt_out
    if isinstance(o, tuple) and len(o) == 2:
        o = o[1]
    if isinstance(o, dict):
        for k in ("out_obj_ids", "obj_ids"):
            if k in o and o[k] is not None:
                try:
                    return int(len(o[k]))
                except TypeError:
                    return int(getattr(o[k], "numel", lambda: 0)())
        if o and all(isinstance(k, (int, np.integer)) for k in o):
            return len(o)
        return 0
    if o is None:
        return 0
    return -1


class _CapCounter:
    """Counts SAM 3's "cannot add a new object" warnings (the object pool refused an admission)."""

    def __init__(self):
        self.n = 0

    def filter(self, record):
        if (
            not getattr(record, "_cap_seen", False)
            and "cannot add a new object" in record.getMessage()
        ):
            record._cap_seen = True
            self.n += 1
        return True

    def drain(self) -> int:
        n, self.n = self.n, 0
        return n


_CAP: list = [None]


def install_cap_counter() -> str:
    """Attach the pool-cap counter to SAM 3's logger (once per process)."""
    if _CAP[0] is not None:
        return "pool-cap counter on"
    c = _CapCounter()
    logging.getLogger("sam3.model.sam3_multiplex_tracking").addFilter(c)
    for h in logging.getLogger().handlers:
        h.addFilter(c)
    _CAP[0] = c
    return "pool-cap counter on"


def drain_cap_counter() -> int:
    return _CAP[0].drain() if _CAP[0] is not None else 0


def install_chunk_bound_fix(demo) -> str:
    """Widen SAM 3's detector prefetch window by one frame.

    The tracker's frame range for a bounded propagation is inclusive while the detector's
    prefetch window is exclusive, so the last frame of any range that ends before the video
    does has no backbone features. The bound handed to the detector is widened by one frame,
    clipped to the video length. Needed whenever propagation is chunked.
    """
    if getattr(demo, "_chunk_bound_fixed", False):
        return "chunk bound fix on"
    orig = demo.run_backbone_and_detection

    def wrapped(*a, **k):
        fc = k.get("feature_cache")
        tb = fc.get("tracking_bounds") if fc is not None else None
        if (
            tb
            and tb.get("max_frame_num_to_track") is not None
            and not tb.get("_widened")
        ):
            n = int(tb["max_frame_num_to_track"]) + 1
            nf, st = k.get("num_frames"), tb.get("propagate_in_video_start_frame_idx")
            if nf is not None and st is not None:
                n = min(n, int(nf) - int(st))
            tb["max_frame_num_to_track"] = n
            tb["_widened"] = True
        return orig(*a, **k)

    demo.run_backbone_and_detection = wrapped
    demo._chunk_bound_fixed = True
    return "chunk bound fix on"


def link_iou(
    prev: np.ndarray, cur: np.ndarray, n_prev: int, n_cur: int, thresh: float
) -> dict:
    """Greedy one-to-one IoU matching between two label maps. -> {cur_local: prev_local}."""
    both = (prev != 0) & (cur != 0)
    if not both.any():
        return {}
    ap = np.bincount(prev.ravel(), minlength=n_prev + 1).astype("int64")
    ac = np.bincount(cur.ravel(), minlength=n_cur + 1).astype("int64")
    key = prev[both].astype("int64") * (n_cur + 1) + cur[both].astype("int64")
    k, c = np.unique(key, return_counts=True)
    cand = []
    for kk, cc in zip(k.tolist(), c.tolist()):
        p, q = divmod(kk, n_cur + 1)
        if p == 0 or q == 0:
            continue
        union = ap[p] + ac[q] - cc
        iou = cc / union if union else 0.0
        if iou >= thresh:
            cand.append((iou, p, q))
    cand.sort(reverse=True)
    used_p, used_c, out = set(), set(), {}
    for iou, p, q in cand:
        if p in used_p or q in used_c:
            continue
        used_p.add(p)
        used_c.add(q)
        out[q] = p
    return out


def track_window(
    demo,
    frames,
    win: Window,
    prompt: str,
    index: int,
    *,
    offload_video: bool = False,
    offload_state: bool = False,
    chunk_frames: int = 0,
    seam_iou: float = 0.1,
    reseed_every: int = 0,
    verbose: bool = True,
    record_detections: bool = False,
) -> Shard:
    """Track one window across the whole sequence as one SAM 3.1 video, under `torch.no_grad()`.

    `record_detections` installs the detection recorder on `demo` (once, `detections.install`)
    and stores the window's kept detections in `Shard.dets`. It only reads the detector's
    outputs: the labels are the same with and without it.
    """
    import torch

    with torch.no_grad():
        return _track_window(
            demo,
            frames,
            win,
            prompt,
            index,
            offload_video,
            offload_state,
            chunk_frames,
            seam_iou,
            reseed_every,
            verbose,
            record_detections,
        )


def _track_window(
    demo,
    frames,
    win,
    prompt,
    index,
    offload_video,
    offload_state,
    chunk_frames,
    seam_iou,
    reseed_every,
    verbose,
    record_detections=False,
) -> Shard:
    """Implementation of `track_window`.

    `chunk_frames` > 0 propagates in segments of at most N frames, each from a fresh tracker
    state. Identities are carried across each seam by a one-frame greedy IoU match
    (`link_iou` at `seam_iou`) between the last emitted frame of a segment and the first frame
    of the next: a matched object inherits the local id, an unmatched one gets a new one.

    The window is handed to the predictor as a list of PIL images, so the masks come back at
    `side x side`, native window pixels, and no label map is ever resampled.

    The tracker is initialised on the first candidate frame of `INIT_CANDIDATES` that yields an
    object. If none does, a re-seed scan probes every `reseed_every` frames (and every chunk
    boundary) and seeds at the first frame with a detection. If the tracker later loses every
    object it re-detects on the next frame that yields one.
    """
    import torch
    from PIL import Image

    pils = [Image.fromarray(read(f, win)) for f in frames]
    T = len(frames)

    # Arm the detection recorder for THIS pass: a re-track of the window (capped re-track, OOM
    # retry) calls this function again, and `set_window` resets the buffer, so the recorded
    # detections belong to the pass that produced `labels` (reference `track.py:408-415`).
    rec = None
    if record_detections:
        from cellsam3.video.detections import install as _install_recorder

        rec = _install_recorder(demo)
        rec.set_window(index, win.side, T)

    gen = first_out = None
    init_frame = 0
    _span = (
        (lambda start: min(T - start, chunk_frames))
        if chunk_frames
        else (lambda start: T - start)
    )
    init_trail = []
    state = None

    def _attempt(cand, tag=""):
        """One seeding attempt at frame `cand` on a fresh state.

        Returns `(generator, first output, state)` on success, `(None, None, state)` on failure,
        and records the outcome in `init_trail`. The failed state is returned so the caller can
        keep it alive until the next `init_state`.
        """
        st = demo.init_state(resource_path=pils, offload_video_to_cpu=offload_video)
        if offload_state:
            for s in st.get("sam2_inference_states", []):
                s["storage_device"] = torch.device("cpu")
        # The first `next(g)` runs inference on a span of frames after `cand` (the hotstart
        # buffer), so a failure there can be a total object loss rather than a failed seed.
        # `add_prompt` returns the seeded frame's own output, which answers the real question.
        prompt_out = demo.add_prompt(st, frame_idx=cand, text_str=prompt)
        n_init = _n_prompt_objects(prompt_out)
        extra = {"phase": tag} if tag else {}
        if n_init == 0:
            init_trail.append(
                {"frame": cand, "outcome": "no objects detected on this frame", **extra}
            )
            if verbose:
                print(
                    f"    window {index}: frame {cand} detected nothing, trying the next "
                    f"candidate",
                    flush=True,
                )
            return None, None, st
        try:
            g = demo.propagate_in_video(
                st, start_frame_idx=cand, max_frame_num_to_track=_span(cand)
            )
            first = next(g)
        except RuntimeError as e:
            if "No points are provided" not in str(e):
                raise
            init_trail.append(
                {
                    "frame": cand,
                    "objects": int(n_init),
                    "outcome": "initialized, then lost every object within ~30 frames",
                    **extra,
                }
            )
            if verbose:
                print(
                    f"    window {index}: frame {cand} initialized {n_init} objects but the "
                    f"tracker lost all of them within ~30 frames; trying the next candidate",
                    flush=True,
                )
            return None, None, st
        except StopIteration:
            init_trail.append(
                {
                    "frame": cand,
                    "objects": int(n_init),
                    "outcome": "generator ended immediately",
                    **extra,
                }
            )
            return None, None, st
        init_trail.append(
            {"frame": cand, "objects": int(n_init), "outcome": "ok", **extra}
        )
        return g, first, st

    for cand in INIT_CANDIDATES:
        if cand >= T:
            break
        g_, f_, state = _attempt(cand)
        if g_ is None:
            continue
        gen, first_out = g_, f_
        init_frame = cand
        break

    # Re-seed scan: only for a window that is still empty. A cheap detection probe every K
    # frames (plus every chunk boundary) on one reused state; at the first frame that detects
    # anything the seed is made by `_attempt`, and tracking runs forward from there.
    _K = int(reseed_every or 0)
    _n_cand_fail = len(init_trail)
    if gen is None and _K > 0 and T > INIT_CANDIDATES[-1] + 1:
        _scan = set(range(INIT_CANDIDATES[-1] + _K, T, _K))
        if chunk_frames:
            _scan |= set(range(chunk_frames, T, chunk_frames))
        _scan = sorted(f for f in _scan if f not in INIT_CANDIDATES and 0 <= f < T)
        if verbose:
            print(
                f"    window {index}: re-seed scan, probing {len(_scan)} later frames "
                f"(every {_K}"
                + (f", + chunk boundaries every {chunk_frames}" if chunk_frames else "")
                + ")",
                flush=True,
            )
        state = None
        _empty_cache()
        _probe = None
        _n_probe, _hit_frames, _why_stop = 0, [], "scan exhausted"
        for f in _scan:
            if _probe is None:
                _probe = demo.init_state(
                    resource_path=pils, offload_video_to_cpu=offload_video
                )
            # restore the fields a previous probe wrote to their `init_state` values
            _probe["sam2_inference_states"] = []
            _probe["tracker_metadata"] = {}
            _probe["feature_cache"] = {}
            _probe["cached_frame_outputs"] = {}
            _n = _n_prompt_objects(
                demo.add_prompt(_probe, frame_idx=f, text_str=prompt)
            )
            _n_probe += 1
            if _n == 0:
                continue
            _hit_frames.append(int(f))
            _probe = None  # free its video copy before the confirm loads one
            _empty_cache()
            g_, f_, state = _attempt(f, tag="reseed")
            if g_ is None:
                state = None
                continue
            gen, first_out = g_, f_
            init_frame = f
            _why_stop = "seeded"
            break
        _probe = None
        init_trail.append(
            {
                "frame": None,
                "phase": "reseed",
                "outcome": (
                    f"re-seed scan every {_K}: {_n_probe} probes, detector hits "
                    f"at {_hit_frames[:8]}{'...' if len(_hit_frames) > 8 else ''}"
                    f" -> {_why_stop}"
                ),
            }
        )
        _empty_cache()
        if gen is not None and verbose:
            print(
                f"    window {index}: re-seeded at frame {init_frame} after {_n_probe} probes; "
                f"frames 0-{init_frame - 1} of this window have no masks",
                flush=True,
            )

    if gen is None:
        # No frame initialised: report an empty shard rather than failing the other windows.
        if verbose:
            why = (
                "; ".join(f"f{d['frame']}: {d['outcome']}" for d in init_trail)
                or "no candidates"
            )
            print(
                f"    window {index}: NO frame in {list(INIT_CANDIDATES)}"
                + (" or the re-seed scan" if len(init_trail) > _n_cand_fail else "")
                + f" produced an initialization -- empty shard [{why}]",
                flush=True,
            )
        return Shard(
            index=index,
            window=win,
            labels=np.zeros((T, win.side, win.side), "uint16"),
            local_to_obj=[],
            n_objects_per_frame=[0] * T,
            overlap_pixels=0,
            init_frame=None,
            init_trail=init_trail,
            # the init candidates did run the detector on their own frames: keep what it saw
            dets=rec.drain() if rec is not None else None,
        )

    labels = np.zeros((T, win.side, win.side), "uint16")
    obj_to_local, local_to_obj = {}, []
    per_frame, overlap_px = [0] * T, 0
    _reset_gpu_peak()

    restarts = 0
    chunks = 0
    _seams = {}  # first frame of a planned segment -> frame to link to
    _seam_log = []  # (frame, objects at the seam, inherited ids)
    truncated = [None]
    _last_seen = [None]
    _live_state = [state]

    def _reinit_from(nxt):
        """Walk forward from frame `nxt` to the first frame that re-initialises the tracker.

        Returns `(generator, first output, state, frame)` or `(None, None, None, None)`.
        """
        while nxt < T:
            st = demo.init_state(resource_path=pils, offload_video_to_cpu=offload_video)
            if offload_state:
                for s_ in st.get("sam2_inference_states", []):
                    s_["storage_device"] = torch.device("cpu")
            _live_state[0] = st
            demo.add_prompt(st, frame_idx=nxt, text_str=prompt)
            try:
                cand_g = demo.propagate_in_video(
                    st, start_frame_idx=nxt, max_frame_num_to_track=_span(nxt)
                )
                first = next(cand_g)
            except StopIteration:
                _last_seen[0] = nxt  # nothing to re-detect here; step past it
                nxt += 1
                continue
            except RuntimeError as e:
                # Only "no objects" means step past. Anything else (e.g. CUDA OOM) must surface.
                if "No points are provided" not in str(e):
                    raise
                _last_seen[0] = nxt
                nxt += 1
                continue
            return cand_g, first, st, nxt
        return None, None, None, None

    def _frames(g0, first0, start0):
        """Yield `(frame_idx, output, segment)`.

        Starts a planned new segment when a chunk is exhausted with frames left, and restarts
        the tracker if it loses every object.
        """
        nonlocal restarts, state, chunks
        g, first, start, seg = g0, first0, start0, 0
        while True:
            try:
                for item in itertools.chain([first] if first is not None else [], g):
                    yield item[0], item[1], seg
                # The generator ended. Without chunking, or at the last frame, we are done.
                last = _last_seen[0]
                if not chunk_frames or last is None or last >= T - 1:
                    return
                nxt = last + 1
                # Release the finished chunk's state before building the next one.
                g = None
                first = None
                _live_state[0] = None
                state = None
                _empty_cache()
                g, first, st, nxt = _reinit_from(nxt)
                if g is None:
                    truncated[0] = last
                    if verbose:
                        print(
                            f"    window {index}: chunk ended after frame {last} and NO later "
                            f"frame re-initialized -- window TRUNCATED at {last}",
                            flush=True,
                        )
                    return
                state = st
                chunks += 1
                seg += 1
                _seams[nxt] = last  # link frame `nxt` (new segment) to `last`
                if verbose:
                    print(
                        f"    window {index}: chunk seam {last} -> {nxt} (segment {seg})",
                        flush=True,
                    )
                start = nxt
                continue
            except RuntimeError as e:
                if "No points are provided" not in str(e):
                    raise
                last = _last_seen[0]
                nxt = (last + 1) if last is not None else start + 1
                g, first, st, nxt = _reinit_from(nxt)
                if g is None:
                    truncated[0] = last
                    if verbose:
                        print(
                            f"    window {index}: lost every object after frame {last} and NO "
                            f"later frame re-initialized -- window TRUNCATED at {last} "
                            f"({T - 1 - (last or 0)} frames have no masks)",
                            flush=True,
                        )
                    return
                restarts += 1
                seg += 1
                if verbose:
                    print(
                        f"    window {index}: lost every object after frame {last}; "
                        f"re-detected at frame {nxt} (restart {restarts})",
                        flush=True,
                    )
                start = nxt

    for frame_idx, out, _seg in _frames(gen, first_out, init_frame):
        _last_seen[0] = frame_idx
        # `cached_frame_outputs` holds a bool mask per object per frame and is never pruned; in
        # this code path nothing reads it, so consumed frames are released.
        _st = _live_state[0]
        for old in [
            k
            for k in _st.get("cached_frame_outputs", {})
            if k < frame_idx - CACHE_LOOKBACK
        ]:
            _st["cached_frame_outputs"].pop(old, None)
        ids = np.asarray(out["out_obj_ids"]).astype("int64").ravel()
        masks = np.asarray(out["out_binary_masks"])
        if masks.ndim == 4:
            masks = masks[:, 0]
        canvas = labels[frame_idx]
        canvas[...] = 0
        if frame_idx in _seams:
            # One-frame identity seam: match this segment's objects to the previous segment's
            # last emitted frame, one-to-one, so a matched object inherits the local id.
            _cur = np.zeros_like(canvas)
            for k in range(len(ids)):
                _cur[masks[k] & (_cur == 0)] = k + 1
            _assign = link_iou(
                labels[_seams[frame_idx]], _cur, len(local_to_obj), len(ids), seam_iou
            )
            _n_inh = 0
            for q, p in _assign.items():
                key = (_seg, int(ids[q - 1]))
                if key not in obj_to_local:
                    obj_to_local[key] = int(p)
                    _n_inh += 1
            _seam_log.append((int(frame_idx), int(len(ids)), _n_inh))
        for k, oid in enumerate(ids):
            m = masks[k]
            if not m.any():
                continue
            loc = obj_to_local.get((_seg, int(oid)))
            if loc is None:
                local_to_obj.append(int(oid))
                loc = len(local_to_obj)
                obj_to_local[(_seg, int(oid))] = loc
                if loc > 65535:
                    raise RuntimeError(
                        f"window {index}: more than 65535 distinct objects; the uint16 label "
                        f"volume cannot represent them"
                    )
            overlap_px += int(((canvas != 0) & m).sum())
            canvas[m] = loc
        per_frame[frame_idx] = int((ids.size if ids is not None else 0))

    peak = _gpu_peak_gib()
    del state
    _empty_cache()

    if verbose:
        print(
            f"    win {index:3d} @({win.y:5d},{win.x:5d}) side={win.side:4d}  "
            f"objects={len(local_to_obj):5d}  per-frame med="
            f"{int(np.median(per_frame)):4d}  overlap_px={overlap_px}  "
            f"peak={peak:.1f}GiB"
            + (
                f"  init at frame {init_frame} (frames 0-{init_frame - 1} have no masks)"
                if init_frame
                else ""
            )
            + (
                f"  {restarts} re-detection(s) after total object loss"
                if restarts
                else ""
            )
            + (
                f"  {chunks} chunk seam(s), inherited "
                f"{sum(x[2] for x in _seam_log)}/{sum(x[1] for x in _seam_log)} ids at the seams"
                if chunks
                else ""
            )
            + (
                f"  truncated at frame {truncated[0]} (no masks after it)"
                if truncated[0] is not None
                else ""
            ),
            flush=True,
        )
    return Shard(
        index=index,
        window=win,
        labels=labels,
        local_to_obj=local_to_obj,
        n_objects_per_frame=per_frame,
        overlap_pixels=overlap_px,
        init_frame=init_frame,
        restarts=restarts,
        truncated_at=truncated[0],
        init_trail=init_trail,
        obj_to_local=dict(obj_to_local),
        dets=rec.drain() if rec is not None else None,
    )


def interior_point(mask: np.ndarray) -> tuple[int, int]:
    """`(y, x)` of the mask pixel farthest from the mask edge (the first one on a tie).

    A click there is the least ambiguous point prompt for the cell: a click near the edge can
    select a neighbour or the background. The array border counts as an edge, so a cell cut by
    the window edge is clicked inside its visible part. `mask` must not be empty.
    """
    from scipy import ndimage

    d = ndimage.distance_transform_edt(np.pad(np.asarray(mask, bool), 1))[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    return int(y), int(x)


def _masks_by_obj(out) -> dict:
    """`{object id: bool mask}` of one SAM 3.1 output; `{}` for a frame without output."""
    if not out:
        return {}
    ids = np.asarray(out["out_obj_ids"]).astype("int64").ravel()
    masks = np.asarray(out["out_binary_masks"])
    if masks.ndim == 4:
        masks = masks[:, 0]
    return {int(o): masks[k].astype(bool, copy=False) for k, o in enumerate(ids)}


def track_window_points(
    demo,
    frames,
    win: Window,
    clicks: dict[int, list[tuple[int, float, float, int]]],
    index: int,
    *,
    offload_video: bool = False,
    offload_state: bool = False,
    chunk_frames: int = 0,
    verbose: bool = True,
    user_ids: dict[int, int] | None = None,
    reverse: bool = True,
) -> Shard:
    """Track the clicked cells of one window, under `torch.no_grad()`.

    `clicks` is `{cell: [(t, wy, wx, label), ...]}` in window pixels (`Routing.per_window`).
    The positional order is that of `track_window`, so one out-of-memory retry calls either.
    `user_ids` maps a cell to the id that the printed lines show: `run_sequence` tracks the
    cells as 1..N, and the user knows them by their own ids. `reverse=False` runs the forward
    sweep only, so nothing is written before a cell's first click: `detect=True` takes those
    frames from the text path, because a backward sweep from a cell clicked just after its
    birth follows it into its mother.
    """
    import torch

    with torch.no_grad():
        return _track_window_points(
            demo,
            frames,
            win,
            clicks,
            index,
            offload_video,
            offload_state,
            chunk_frames,
            verbose,
            user_ids or {},
            reverse,
        )


def _track_window_points(
    demo,
    frames,
    win,
    clicks,
    index,
    offload_video,
    offload_state,
    chunk_frames,
    verbose,
    user_ids,
    reverse_sweep,
) -> Shard:
    """Implementation of `track_window_points`.

    Two sweeps run the same routine. The forward sweep seeds every click and keeps each cell
    on the frames at or after its first click. The reverse sweep runs forward on the
    time-reversed frame list, seeds each cell's clicks on its first click frame (only cells
    first clicked after frame 0), and keeps the frames before that frame. It runs only when
    `reverse_sweep` is true.

    A sweep runs in segments of `chunk_frames` frames (the whole sweep when 0); consecutive
    segments share one frame. A segment's seeds are the clicks in it, plus a carried seed on
    its first frame for each cell that the previous segment had on its last frame: one
    positive click at `interior_point` of that mask. A cell with no mask there is lost and
    gets no carried seed; a later click starts it again. On the shared frame a carried cell
    keeps the previous segment's mask.

    The seeds of a segment are grouped by each cell's first seed frame. Each group gets a
    fresh state and one pass from that frame to the segment end, with all the group's seeds
    added first. A fresh state per group keeps the passes clear of SAM 3.1's action-history
    rules and holds only the group's objects. Each state gets an empty `cached_frame_outputs`
    entry per frame before the first click: SAM 3.1 drops the masks of a frame without one,
    and only its own text pass makes them.

    Local id `k + 1` is the `k`-th clicked cell by id, and the SAM 3 object id is the cell id.
    Where masks overlap, the higher cell id wins whatever the order of the passes; the pixels
    are counted in `overlap_pixels`. Each pass is recorded in `init_trail`, frames in
    original time and segments half-open; its `lost` holds, per cell, the first frame of the
    pass on which the cell had no mask.
    """
    import torch
    from PIL import Image

    T = len(frames)
    side = win.side
    seeds = {}  # cell -> {frame: [(y, x, label), ...]}
    for c, rows in clicks.items():
        for t, y, x, lab in rows:
            seeds.setdefault(int(c), {}).setdefault(int(t), []).append(
                (float(y), float(x), int(lab))
            )
    cells = sorted(seeds)
    pool = int(demo.max_num_objects)
    if len(cells) > pool:
        raise ValueError(
            f"window {index}: {len(cells)} clicked cells exceed the object pool "
            f"max_num_objects={pool}"
        )
    seg_len = min(chunk_frames or T, T)
    if seg_len < 2 and T > 1:
        raise ValueError(
            f"window {index}: chunk_frames={chunk_frames} is too short; consecutive "
            f"segments share one frame, so a segment needs at least 2 frames"
        )
    first = {c: min(seeds[c]) for c in cells}
    local = {c: k + 1 for k, c in enumerate(cells)}
    labels = np.zeros((T, side, side), "uint16")
    per_frame, overlap_px, trail = [0] * T, 0, []
    if not cells:
        return Shard(
            index=index,
            window=win,
            labels=labels,
            local_to_obj=[],
            n_objects_per_frame=per_frame,
            overlap_pixels=0,
            init_frame=None,
        )
    pils = [Image.fromarray(read(f, win)) for f in frames]
    _reset_gpu_peak()

    def _pass(reverse, seq, a, b, g, group, seg, carried):
        """One fresh state on sweep frames `[a, b)`, run from sweep frame `g`.

        Writes the group's kept masks and returns `{cell: (y, x)}`, the seeds to carry to
        frame `b - 1` (the next segment's first frame).
        """
        nonlocal overlap_px
        orig = (lambda f: T - 1 - f) if reverse else (lambda f: f)
        st = demo.init_state(resource_path=seq[a:b], offload_video_to_cpu=offload_video)
        if offload_state:
            for s in st.get("sam2_inference_states", []):
                s["storage_device"] = torch.device("cpu")
        for f in range(b - a):
            st["cached_frame_outputs"].setdefault(f, {})
        for f in sorted({f for c in group for f in seg[c]}):
            for c in group:
                pts = seg[c].get(f)
                if not pts:
                    continue
                demo.add_prompt(
                    st,
                    frame_idx=f - a,
                    points=torch.tensor(
                        [[x / side, y / side] for y, x, _ in pts], dtype=torch.float32
                    ),
                    point_labels=torch.tensor(
                        [lab for _, _, lab in pts], dtype=torch.int32
                    ),
                    obj_id=c,
                )
        lost, carry, last = {}, {}, None  # lost: cell -> first sweep frame with no mask
        try:
            for f_state, out in demo.propagate_in_video(
                st, start_frame_idx=g - a, max_frame_num_to_track=b - g
            ):
                for old in [
                    k
                    for k in st["cached_frame_outputs"]
                    if k < f_state - CACHE_LOOKBACK
                ]:
                    st["cached_frame_outputs"].pop(old, None)
                f = a + int(f_state)
                last = f if last is None else max(last, f)
                t = orig(f)
                got = _masks_by_obj(out)
                for c in group:
                    m = got.get(c)
                    if m is None or not m.any():
                        lost[c] = min(lost.get(c, f), f)
                        continue
                    if f == b - 1:
                        carry[c] = interior_point(m)
                    keep = t < first[c] if reverse else t >= first[c]
                    if not keep or (f == a and c in carried):
                        continue
                    canvas = labels[t]
                    overlap_px += int(((canvas != 0) & m).sum())
                    canvas[m] = np.maximum(canvas[m], local[c])
                    per_frame[t] += 1
        except RuntimeError as e:
            # The tracker lost every object: the pass ends, and the group's cells that still
            # had a mask are lost from the next frame. Anything else (e.g. CUDA OOM) surfaces.
            if "No points are provided" not in str(e):
                raise
            stop = g if last is None else last + 1
            if stop < b:
                for c in group:
                    lost[c] = min(lost.get(c, stop), stop)
        st = None
        _empty_cache()
        trail.append(
            {
                "sweep": "reverse" if reverse else "forward",
                "segment": [T - b, T - a] if reverse else [a, b],
                "group_frame": orig(g),
                "cells": list(group),
                "lost": {c: orig(f) for c, f in sorted(lost.items())},
            }
        )
        if verbose and lost:
            print(
                f"    window {index}: {'reverse' if reverse else 'forward'} pass from "
                f"frame {orig(g)} lost "
                + ", ".join(
                    f"cell {user_ids.get(c, c)} at frame {orig(f)}"
                    for c, f in sorted(lost.items())
                ),
                flush=True,
            )
        return carry

    def _sweep(reverse, sweep_seeds):
        """Run one sweep segment by segment; `sweep_seeds` are in sweep frames."""
        seq = pils[::-1] if reverse else pils
        carry, a = {}, 0
        while True:
            b = min(a + seg_len, T)
            seg = {}
            for c, by_frame in sweep_seeds.items():
                for f, pts in by_frame.items():
                    if a <= f < b:
                        seg.setdefault(c, {})[f] = list(pts)
            for c, (y, x) in carry.items():
                seg.setdefault(c, {}).setdefault(a, []).append((y, x, 1))
            carried, carry, groups = set(carry), {}, {}
            for c in sorted(seg):
                groups.setdefault(min(seg[c]), []).append(c)
            for g in sorted(groups):
                carry.update(_pass(reverse, seq, a, b, g, groups[g], seg, carried))
            if b >= T:
                return
            a = b - 1

    _sweep(False, seeds)
    late = {c: {T - 1 - first[c]: seeds[c][first[c]]} for c in cells if first[c] > 0}
    if late and reverse_sweep:
        _sweep(True, late)

    peak = _gpu_peak_gib()
    if verbose:
        n_lost = len({c for p in trail for c in p["lost"]})
        print(
            f"    win {index:3d} @({win.y:5d},{win.x:5d}) side={side:4d}  "
            f"cells={len(cells):4d}  passes={len(trail):3d}  lost={n_lost}  "
            f"overlap_px={overlap_px}  peak={peak:.1f}GiB",
            flush=True,
        )
    return Shard(
        index=index,
        window=win,
        labels=labels,
        local_to_obj=list(cells),
        n_objects_per_frame=per_frame,
        overlap_pixels=overlap_px,
        init_frame=min(first.values()),
        init_trail=trail,
        obj_to_local={(0, c): local[c] for c in cells},
    )
