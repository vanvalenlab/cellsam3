"""
CellSAM3 — Meta's SAM3 fine-tuned for cell segmentation in microscopy.

Public inference API::

    from cellsam3 import load_model, segment, segment_large

    model = load_model("cellsam3_flagship.pt", device="cuda")
    masks = segment(model, image, text_prompt="wholecell")          # one tile
    masks = segment_large(model, big_image, text_prompt="wholecell") # tiled + stitched

For large images, see ``cellsam3.tiling``.
"""

__version__ = "0.1.0"

# Tiling is dependency-light (numpy/scipy) and always importable.
from cellsam3.tiling import (
    TiledPredictor,
    HaloTiledPredictor,
    stitch_tile_masks,
)

# The model API needs torch + SAM3 at call time; keep the import lazy so that
# `import cellsam3` and the tiling utilities work without a GPU.
from cellsam3.model import load_model, segment, segment_large  # noqa: E402

__all__ = [
    "__version__",
    "load_model",
    "segment",
    "segment_large",
    "TiledPredictor",
    "HaloTiledPredictor",
    "stitch_tile_masks",
]
