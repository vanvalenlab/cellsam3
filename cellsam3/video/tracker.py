"""``track_video`` — segment and track a sequence, end to end.

    frames -> frozen contrast + frozen scale -> window plan
           -> ONE SAM 3.1 video per window (its own memory tracker carries identity)
           -> cross-window identity where windows overlap
           -> one instance map per frame, with ids persistent through the sequence

**Identity within a window is SAM 3.1's, untouched.** Each window is handed to
``propagate_in_video`` as a video and the object ids that come back are the tracker's own. The
only thing this package adds is (a) reading the right window so cells arrive at the scale the
detector was trained for, and (b) reconciling identity across window seams, which is needed
only because tiling makes each window a separate video with a separate memory bank. A sequence
that fits in one window runs the stock tracker and nothing else.
"""

from __future__ import annotations

import numpy as np

from cellsam3.video.frames import prepare_sequence
from cellsam3.video.scale import estimate_diameter
from cellsam3.video.stitching import (DEFAULT_MIN_COOBS, DEFAULT_STITCH_IOU, WindowTracks,
                                      assemble_frames, stitch_windows)
from cellsam3.video.windows import TARGET_DIAMETER, Window, plan_windows, read

#: Prompt -> corpus channel. The frame goes in the slot that matches what you are asking for;
#: see `video.frames.to_corpus_layout`.
PROMPT_CHANNEL = {"wholecell": 2, "nuclear": 1}


class TrackedVideo:
    """Result of ``track_video``.

    Attributes
    ----------
    labels : (T, H, W) int32
        One instance map per frame at the ORIGINAL frame resolution. A given id is the same
        cell on every frame it appears on.
    tracks : dict
        ``{track_id: (first_frame, last_frame)}``. A track may have GAPS inside that span --
        that is the truth about what was detected, and filling it is the caller's decision.
    plan, scale, stitch : dict
        Provenance: the window geometry, how the diameter was arrived at, and how many
        tracklets were merged across how many seams.
    """

    def __init__(self, labels, tracks, plan, scale, stitch):
        self.labels = labels
        self.tracks = tracks
        self.plan = plan
        self.scale = scale
        self.stitch = stitch

    @property
    def n_tracks(self) -> int:
        return len(self.tracks)

    @property
    def n_frames(self) -> int:
        return len(self.labels)

    def __repr__(self):
        return (f"TrackedVideo({self.n_frames} frames, {self.n_tracks} tracks, "
                f"{self.plan['n_windows']} window(s) of {self.plan['side']}px, "
                f"diameter {self.plan['diameter']:.1f}px)")


def _track_one_window(demo, prepared, win: Window, prompt: str, index: int, verbose: bool):
    """Hand one window to SAM 3.1 as a video and keep the ids its tracker assigns.

    The window is passed as a list of PIL images, which the loader accepts directly. That
    matters: for a PIL list the predictor reports the video resolution as the size of the
    images it was given, so masks come back at ``side x side`` -- window pixels, 1:1. There is
    no inverse transform to get wrong and no label map is ever resampled.
    """
    import torch
    from PIL import Image

    pils = [Image.fromarray(read(f, win)) for f in prepared]
    state = demo.init_state(resource_path=pils)
    demo.add_prompt(state, frame_idx=0, text_str=prompt)

    T = len(prepared)
    labels = np.zeros((T, win.side, win.side), np.uint16)
    obj_to_local, local_to_obj = {}, []

    for frame_idx, out in demo.propagate_in_video(
            state, start_frame_idx=0, max_frame_num_to_track=T):
        # The predictor caches a bool mask per object per frame at window resolution and never
        # prunes it -- tens of GiB over a long sequence. It is dead on this path (its only
        # readers are the interactive-refinement branches), so consumed frames are released.
        for old in [k for k in state.get("cached_frame_outputs", {}) if k < frame_idx - 32]:
            state["cached_frame_outputs"].pop(old, None)

        ids = np.asarray(out["out_obj_ids"]).astype("int64").ravel()
        masks = np.asarray(out["out_binary_masks"])
        if masks.ndim == 4:
            masks = masks[:, 0]
        canvas = labels[frame_idx]
        canvas[...] = 0
        for k, oid in enumerate(ids):
            m = masks[k]
            if not m.any():
                continue
            loc = obj_to_local.get(int(oid))
            if loc is None:
                local_to_obj.append(int(oid))
                loc = len(local_to_obj)
                obj_to_local[int(oid)] = loc
                if loc > 65535:
                    raise RuntimeError(
                        f"window {index}: more than 65535 distinct objects, which the uint16 "
                        f"label volume cannot represent")
            canvas[m] = loc

    del state
    torch.cuda.empty_cache()
    if verbose:
        print(f"    window {index:3d} @({win.y},{win.x}) side={win.side}: "
              f"{len(local_to_obj)} tracklets", flush=True)
    return WindowTracks(index=index, window=win, labels=labels, local_to_obj=local_to_obj)


def track_video(demo, frames, text_prompt: str = "wholecell",
                cell_diameter: float | None = None,
                target_diameter: float = TARGET_DIAMETER,
                overlap: float = 0.25,
                stitch_iou: float = DEFAULT_STITCH_IOU,
                min_coobs: int = DEFAULT_MIN_COOBS,
                preprocess: bool = True, apply_clahe: bool = True,
                stretch=(0.0, 100.0), probe_frames: int = 2,
                verbose: bool = False) -> TrackedVideo:
    """Segment and track a sequence of frames.

    Parameters
    ----------
    demo
        The video model from ``cellsam3.video.load_video_model``.
    frames : sequence of (H, W) or (H, W, 3) arrays
        The sequence, in order, all the same size.
    text_prompt : {"wholecell", "nuclear"}
        What to find. Also selects the corpus channel the frame is placed in -- these two must
        agree, so they are set together rather than exposed separately.
    cell_diameter : float, optional
        Approximate cell diameter in native pixels. **Estimated from a coarse detector pass
        when omitted**, which is usually what you want; pass it when you know it, and pass it
        when the estimate is visibly wrong (compare ``result.plan['diameter']`` against a cell
        you can measure). Frozen for the whole sequence either way.
    overlap : float
        Window overlap when tiling. Must exceed roughly one cell diameter as a fraction of the
        window or cross-window identity cannot be recovered; asserted in ``plan_windows``.
    stitch_iou, min_coobs
        Cross-window merge criteria. See ``video.stitching``.
    preprocess, apply_clahe, stretch
        Contrast handling, applied ONCE over the sequence. See ``video.frames``.

    Returns
    -------
    TrackedVideo
    """
    if text_prompt not in PROMPT_CHANNEL:
        raise ValueError(
            f"text_prompt must be one of {sorted(PROMPT_CHANNEL)}, not {text_prompt!r}. "
            f"These are the strings the model was fine-tuned on; an out-of-vocabulary prompt "
            f"does not error, it silently detects nothing on some modalities.")
    frames = list(frames)
    if not frames:
        raise ValueError("no frames")
    channel = PROMPT_CHANNEL[text_prompt]

    prepared = (prepare_sequence(frames, channel=channel, apply_clahe=apply_clahe,
                                 stretch=stretch)
                if preprocess else [np.asarray(f, dtype=np.uint8) for f in frames])
    h, w = prepared[0].shape[:2]

    # --- scale, frozen for the sequence ---------------------------------------------------
    if cell_diameter:
        scale_info = {"ok": True, "diameter": float(cell_diameter), "source": "caller"}
    else:
        idx = np.unique(np.linspace(0, len(prepared) - 1, probe_frames).round().astype(int))
        scale_info = estimate_diameter(
            _make_detect_window(demo, text_prompt), [prepared[i] for i in idx.tolist()],
            target=target_diameter, verbose=verbose)
        scale_info["source"] = "estimated"
        if not scale_info.get("ok"):
            raise RuntimeError(
                f"could not estimate a cell diameter for this sequence "
                f"({scale_info.get('reason')}). Pass `cell_diameter` explicitly. Refusing to "
                f"guess: a wrong scale still produces masks, and masks look like answers.")

    plan = plan_windows(h, w, scale_info["diameter"], target=target_diameter, overlap=overlap)
    if verbose:
        print(f"  {h}x{w}  diameter {plan.diameter:.1f}px  ->  {plan.n_windows} window(s) of "
              f"{plan.side}px, cells at {plan.apparent_diameter:.1f}px", flush=True)

    # --- one SAM 3.1 video per window -----------------------------------------------------
    tracked = [_track_one_window(demo, prepared, win, text_prompt, i, verbose)
               for i, win in enumerate(plan.windows)]

    mapping, audit = stitch_windows(tracked, iou_thresh=stitch_iou, min_coobs=min_coobs)
    if verbose:
        print(f"  {audit['tracklets']} tracklets over {audit['seams']} seam(s) -> "
              f"{audit['tracks']} tracks", flush=True)

    labels = np.zeros((len(prepared), h, w), np.int32)
    spans: dict = {}
    for t, canvas in assemble_frames(tracked, mapping, plan, len(prepared)):
        labels[t] = canvas
        for g in np.unique(canvas):
            if not g:
                continue
            g = int(g)
            spans[g] = (spans[g][0], t) if g in spans else (t, t)
    return TrackedVideo(labels, spans, plan.to_dict(), scale_info, audit)


def _make_detect_window(demo, prompt: str):
    """A ``(frame, window) -> masks`` probe that runs the DETECTOR only.

    A one-frame video is an image to the model, so this never engages the memory bank. That is
    deliberate: scale has to be settled before any tracking state exists, and a tracker's
    opinion about a still frame would only add association noise to the measurement.
    """
    def detect(frame, win: Window):
        import torch
        from PIL import Image

        pil = Image.fromarray(read(frame, win))
        state = demo.init_state(resource_path=[pil])
        try:
            _, out = demo.add_prompt(state, frame_idx=0, text_str=prompt)
            return np.asarray(out["out_binary_masks"])
        finally:
            del state
            torch.cuda.empty_cache()
    return detect
