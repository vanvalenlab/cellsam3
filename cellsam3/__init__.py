"""CellSAM3: SAM 3 fine-tuned for cell segmentation and tracking.

    import cellsam3

    model = cellsam3.load_model()  # downloads cellsam3.pt from vanvalenlab/cellsam3
    labels = cellsam3.segment(model, image, cell_diameter="auto")  # (H, W) int32

    frames = cellsam3.read_movie("fov1.tiff", channel=0)  # (T, H, W), for track_video

Video tracking is in `cellsam3.video`. The model functions are imported lazily, so that
`import cellsam3` needs no torch.
"""

__version__ = "0.1.0"

_LAZY = {
    "load_model": "cellsam3.model",
    "segment": "cellsam3.model",
    "read_movie": "cellsam3.io",
    "read_points": "cellsam3.io",
    "resolve_weights": "cellsam3._weights",
}


def __getattr__(name):
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_LAZY))


__all__ = [
    "__version__",
    "load_model",
    "read_movie",
    "read_points",
    "resolve_weights",
    "segment",
]
