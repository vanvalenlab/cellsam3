"""Video tracking for CellSAM3: 2D frames -> label volume with persistent ids (and lineage).

    from cellsam3.video import load_video_model, track_video, write_ctc

    demo = load_video_model(detector=..., backbone=..., tracker=..., lineage=None)
    result = track_video(demo, frames, cell_diameter=30, text_prompt="nuclear")
    write_ctc(result, "01_RES")

For a CTC folder of `t*.tif` frames: `cellsam3 track ...`, `python -m cellsam3.video.run` or
`cellsam3.video.track(...)`. The functions are imported lazily, so that `import cellsam3.video`
needs no GPU stack.
"""

from cellsam3.video.config import (
    PRESETS,
    LineageConfig,
    TrackingConfig,
    Weights,
    preset,
)

_LAZY = {
    "track": "cellsam3.video.run",
    "TrackedVideo": "cellsam3.video.api",
    "load_video_model": "cellsam3.video.api",
    "track_video": "cellsam3.video.api",
    "write_ctc": "cellsam3.video.api",
}


def __getattr__(name):
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_LAZY))


__all__ = [
    "load_video_model",
    "track_video",
    "write_ctc",
    "TrackedVideo",
    "track",
    "TrackingConfig",
    "LineageConfig",
    "Weights",
    "PRESETS",
    "preset",
]
