"""Video tracking for CellSAM3: 2D frames -> label volume with persistent ids (and lineage).

    from cellsam3.video import load_video_model, track_video, write_ctc

    demo = load_video_model(weights="ckpt_l140_graft_Ffinal.pt", tracker="sam3.1_multiplex.pt",
                            lineage="lineage_p5_final_vis_milp.pt")  # lineage optional
    result = track_video(demo, frames, text_prompt="nuclear")  # diameter estimated
    write_ctc(result, "01_RES")

`track_video` tracks (and records the detections), then runs the object stages: detection
fusion, the P5 lineage (with a lineage bundle) and the hybrid output (`objects=False` skips
them). Without `cell_diameter` (and no CTC preset) the diameter is measured from the frames by the
detector (`estimate_diameter`); pass `cell_diameter=` when that fails, e.g. on a sparse field.
`track_video(demo, frames, points=P, cell_diameter=d)` tracks only the cells clicked in `P`;
with `detect=True` (and a text prompt) it also tracks the cells that the text prompt finds.

For a CTC folder of `t*.tif` frames: `cellsam3 track ...`, `python -m cellsam3.video.run` or
`cellsam3.video.track(...)`. For one TIFF or `.npy` movie: `cellsam3 track-movie ...`, or
`cellsam3.read_movie` then `track_video`. `write_overlay(frames, result, "overlay.mp4")` draws
the tracks on the frames; `write_labels_tif(result, "labels.tif")` writes one label stack. The
functions are imported lazily, so that `import cellsam3.video` needs no GPU stack.
"""

from cellsam3.video.config import (
    PRESETS,
    TrackingConfig,
    Weights,
    preset,
)

_LAZY = {
    "track": "cellsam3.video.run",
    "track_movie": "cellsam3.video.run",
    "write_overlay": "cellsam3.video.overlay",
    "write_labels_tif": "cellsam3.video.overlay",
    "TrackedVideo": "cellsam3.video.api",
    "load_video_model": "cellsam3.video.api",
    "track_video": "cellsam3.video.api",
    "write_ctc": "cellsam3.video.api",
    "objects_and_lineage": "cellsam3.video.pipeline",
    "estimate_diameter": "cellsam3.video.scale",
    "ScaleEstimate": "cellsam3.video.scale",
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
    "track_movie",
    "write_overlay",
    "write_labels_tif",
    "objects_and_lineage",
    "estimate_diameter",
    "ScaleEstimate",
    "TrackingConfig",
    "Weights",
    "PRESETS",
    "preset",
]
