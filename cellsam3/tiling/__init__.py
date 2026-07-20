"""
Tiling and stitching for whole-slide / large-image inference.

CellSAM3 runs at a fixed input resolution (1008x1008). Images larger than a
single tile are split into overlapping tiles, segmented independently, then
stitched back into one instance-labeled mask. Two stitchers are provided:

    TiledPredictor      overlap tiles + IoU matching across seams
    HaloTiledPredictor  halo tiles + interior-centroid ownership (no double-counting)

These modules depend only on numpy and scipy, so they import without a GPU or
the SAM3 weights. You supply a ``predict_fn`` (see ``cellsam3.model``) that maps
an image batch + text prompt to per-tile masks.
"""

from .tile_generator import TileGenerator, TileInfo, OverlapRegion
from .stitcher import MaskStitcher, TileResult, UnionFind, stitch_tile_masks
from .tiled_predictor import TiledPredictor, create_sam3_predict_fn
from .halo_tiled_predictor import (
    HaloTiledPredictor,
    HaloTileGenerator,
    HaloTile,
    interior_centroid,
)

__all__ = [
    "TileGenerator",
    "TileInfo",
    "OverlapRegion",
    "MaskStitcher",
    "TileResult",
    "UnionFind",
    "stitch_tile_masks",
    "TiledPredictor",
    "create_sam3_predict_fn",
    "HaloTiledPredictor",
    "HaloTileGenerator",
    "HaloTile",
    "interior_centroid",
]
