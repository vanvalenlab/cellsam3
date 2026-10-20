"""Tiled inference for images larger than one model window.

Main components:
    HaloTiledPredictor - halo tiles, every cell is claimed by the tile that holds its centroid
    TiledPredictor - overlapping tiles stitched by IoU matching
    TileGenerator - tile coordinates for large images
    MaskStitcher - stitch tile predictions using IoU matching
"""

from .tile_generator import OverlapRegion, TileGenerator, TileInfo
from .stitcher import MaskStitcher, TileResult, UnionFind, stitch_tile_masks
from .tiled_predictor import TiledPredictor, create_sam3_predict_fn
from .halo_tiled_predictor import (
    HaloTile,
    HaloTiledPredictor,
    HaloTileGenerator,
    interior_centroid,
)

__all__ = [
    # Tile generation
    "TileGenerator",
    "TileInfo",
    "OverlapRegion",
    # Stitching
    "MaskStitcher",
    "TileResult",
    "UnionFind",
    "stitch_tile_masks",
    # Tiled inference (overlap + IoU stitching)
    "TiledPredictor",
    "create_sam3_predict_fn",
    # Tiled inference (halo + centroid ownership)
    "HaloTiledPredictor",
    "HaloTileGenerator",
    "HaloTile",
    "interior_centroid",
]
