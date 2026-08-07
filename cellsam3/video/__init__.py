"""Video inference and tracking: segment a time series and keep cell identities across it.

    from cellsam3.video import load_video_model, track_video

    demo, report = load_video_model(weights=None, base_weights="path/to/sam3.1_multiplex.pt")
    result = track_video(demo, frames, text_prompt="nuclear")

    result.labels      # (T, H, W) int32 -- one instance map per frame, ids persistent
    result.tracks      # {track_id: (first_frame, last_frame)}

**Identity comes from SAM 3.1's own memory tracker.** Each read window is handed to
``propagate_in_video`` as a video and the object ids that come back are the tracker's; nothing
here re-associates them. What this package adds around that is the two things the video path
does not do for itself:

1. **Reading the right window.** SAM 3's video path resizes every frame to 1008x1008 and
   exposes no diameter argument, so apparent cell size is pinned by frame dimensions and no
   zoom can move it (the scale cancels algebraically). Cells far from the trained ~80 px band
   are simply not detected. ``video.windows`` sizes a read window to the cells instead, and
   ``video.scale`` gets the diameter from the model rather than from you.
2. **Identity across window seams**, which is needed only *because* of (1): tiling makes each
   window a separate video with a separate memory bank. ``video.stitching`` reconciles them.
   A sequence that fits in one window never touches it.

**Two checkpoints are required** — Meta's SAM 3.1 multiplex composite for the video pathway,
and a CellSAM3 checkpoint for the detector. Either CellSAM3 flavour works (SAM 3's Dual neck
or SAM 3.1's Tri neck); see ``video.predictor.overlay_detector``.

The geometry, stitching and frame-preparation modules are numpy/scipy only and import without
torch, SAM 3, or a GPU. Only ``predictor`` and ``tracker`` need the model.
"""

from cellsam3.video.frames import prepare_sequence, read_tiff_sequence, to_corpus_layout
from cellsam3.video.stitching import (WindowTracks, assemble_frames, stitch_windows,
                                      UnionFind)
from cellsam3.video.windows import (MODEL_INPUT, TARGET_DIAMETER, Window, WindowPlan,
                                    plan_windows, read, paste, uncovered_pixels)

__all__ = [
    # geometry (numpy only)
    "Window",
    "WindowPlan",
    "plan_windows",
    "read",
    "paste",
    "uncovered_pixels",
    "MODEL_INPUT",
    "TARGET_DIAMETER",
    # frames (numpy only)
    "prepare_sequence",
    "read_tiff_sequence",
    "to_corpus_layout",
    # cross-window identity (numpy/scipy only)
    "WindowTracks",
    "stitch_windows",
    "assemble_frames",
    "UnionFind",
    # model-dependent, imported lazily below
    "load_video_model",
    "overlay_detector",
    "checkpoint_flavour",
    "estimate_diameter",
    "track_video",
    "TrackedVideo",
]


def __getattr__(name):
    """Import the torch/SAM3-dependent half lazily.

    Keeps ``from cellsam3.video import plan_windows`` working on a machine with no GPU and no
    SAM 3, which is where the geometry and stitching are most useful to test.
    """
    if name in ("load_video_model", "overlay_detector", "checkpoint_flavour"):
        from cellsam3.video import predictor
        return getattr(predictor, name)
    if name == "estimate_diameter":
        from cellsam3.video.scale import estimate_diameter
        return estimate_diameter
    if name in ("track_video", "TrackedVideo"):
        from cellsam3.video import tracker
        return getattr(tracker, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
