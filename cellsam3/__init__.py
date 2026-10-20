"""CellSAM3: SAM 3 fine-tuned for cell segmentation and tracking.

    import cellsam3

    model = cellsam3.load_model("soup_15_34.pt")
    labels = cellsam3.segment(model, image, cell_diameter=30)  # (H, W) int32

Video tracking is in `cellsam3.video`. The model functions are imported lazily, so that
`import cellsam3` needs no torch.
"""

__version__ = "0.1.0"

_LAZY = {"load_model": "cellsam3.model", "segment": "cellsam3.model"}


def __getattr__(name):
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_LAZY))


__all__ = ["__version__", "load_model", "segment"]
