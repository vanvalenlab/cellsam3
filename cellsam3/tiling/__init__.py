"""Tiled inference for images larger than one model window.

Main component:
    HaloTiledPredictor - halo tiles, every cell is claimed by the tile that holds its centroid
"""

from .halo_tiled_predictor import (
    HaloTile,
    HaloTiledPredictor,
    HaloTileGenerator,
    interior_centroid,
)

__all__ = [
    "HaloTiledPredictor",
    "HaloTileGenerator",
    "HaloTile",
    "interior_centroid",
]
