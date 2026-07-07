"""
CellSAM3 Inference Module.

This module provides tools for running inference with CellSAM3 models,
including support for large images via tiling and stitching.

Main Components:
    TileGenerator - Generate tile coordinates for large images
    TiledPredictor - Run inference on large images with automatic tiling
    MaskStitcher - Stitch tile predictions using IoU matching

Example usage:
    >>> from inference import TiledPredictor, create_sam3_predict_fn
    >>>
    >>> # Create prediction function from your model
    >>> predict_fn = create_sam3_predict_fn(model)
    >>>
    >>> # Create tiled predictor
    >>> predictor = TiledPredictor(
    ...     predict_fn,
    ...     tile_size=1008,
    ...     overlap=200,
    ...     batch_size=4,
    ... )
    >>>
    >>> # Run inference on large image
    >>> labeled_mask = predictor.predict(large_image, text_prompt="wholecell")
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
