"""
Tile generator for large image processing.

Generates tile coordinates with configurable overlap for processing
images larger than the model's native input size (1008x1008 for SAM3).
"""

from dataclasses import dataclass
from typing import List, Tuple, Iterator


@dataclass
class TileInfo:
    """Information about a single tile in the grid."""

    tile_idx: int  # Linear index in tile grid
    row: int       # Row in tile grid
    col: int       # Column in tile grid
    x1: int        # Global x start (inclusive)
    y1: int        # Global y start (inclusive)
    x2: int        # Global x end (exclusive)
    y2: int        # Global y end (exclusive)

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def slice(self) -> Tuple[slice, slice]:
        """Return (row_slice, col_slice) for extracting this tile from image."""
        return (slice(self.y1, self.y2), slice(self.x1, self.x2))

    @property
    def center(self) -> Tuple[int, int]:
        """Return (x, y) center of tile in global coordinates."""
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)


@dataclass
class OverlapRegion:
    """Information about overlap between two adjacent tiles."""

    tile_a_idx: int
    tile_b_idx: int
    direction: str  # 'horizontal' (left-right) or 'vertical' (top-bottom)

    # Coordinates in tile A's local space
    a_x1: int
    a_y1: int
    a_x2: int
    a_y2: int

    # Coordinates in tile B's local space
    b_x1: int
    b_y1: int
    b_x2: int
    b_y2: int

    # Global coordinates
    global_x1: int
    global_y1: int
    global_x2: int
    global_y2: int

    # Blend boundary position (in global coordinates)
    blend_x: int  # For horizontal overlaps
    blend_y: int  # For vertical overlaps

    @property
    def a_slice(self) -> Tuple[slice, slice]:
        """Slice for extracting overlap region from tile A."""
        return (slice(self.a_y1, self.a_y2), slice(self.a_x1, self.a_x2))

    @property
    def b_slice(self) -> Tuple[slice, slice]:
        """Slice for extracting overlap region from tile B."""
        return (slice(self.b_y1, self.b_y2), slice(self.b_x1, self.b_x2))


class TileGenerator:
    """
    Generate tiles with overlap for large image processing.

    The generator creates a grid of tiles that cover the image with
    specified overlap. For stitching, adjacent tiles share an overlap
    region where predictions are matched and blended.

    Args:
        tile_size: Size of each tile (square). Default 1008 for SAM3.
        overlap: Overlap between adjacent tiles in pixels. Default 200.

    Example:
        >>> gen = TileGenerator(tile_size=1008, overlap=200)
        >>> tiles = gen.get_tiles(image_height=2500, image_width=3000)
        >>> print(f"Generated {len(tiles)} tiles")
        >>> for tile in tiles:
        ...     patch = image[tile.slice]
    """

    def __init__(
        self,
        tile_size: int = 1008,
        overlap: int = 200,
    ):
        if overlap >= tile_size:
            raise ValueError(f"Overlap ({overlap}) must be less than tile_size ({tile_size})")

        self.tile_size = tile_size
        self.overlap = overlap
        self.stride = tile_size - overlap

    def get_tiles(
        self,
        image_height: int,
        image_width: int,
    ) -> List[TileInfo]:
        """
        Generate tile grid for an image.

        Tiles are generated left-to-right, top-to-bottom. The last tile
        in each row/column may be smaller than tile_size if the image
        doesn't divide evenly.

        Args:
            image_height: Height of the image in pixels
            image_width: Width of the image in pixels

        Returns:
            List of TileInfo objects describing each tile
        """
        tiles = []
        tile_idx = 0

        # Calculate number of tiles in each dimension
        n_rows = max(1, (image_height - self.overlap + self.stride - 1) // self.stride)
        n_cols = max(1, (image_width - self.overlap + self.stride - 1) // self.stride)

        for row in range(n_rows):
            for col in range(n_cols):
                # Calculate tile boundaries
                y1 = row * self.stride
                x1 = col * self.stride

                # Clamp to image boundaries
                y2 = min(y1 + self.tile_size, image_height)
                x2 = min(x1 + self.tile_size, image_width)

                # For the last row/column, adjust start to maintain tile_size if possible
                if y2 - y1 < self.tile_size and y1 > 0:
                    y1 = max(0, y2 - self.tile_size)
                if x2 - x1 < self.tile_size and x1 > 0:
                    x1 = max(0, x2 - self.tile_size)

                tiles.append(TileInfo(
                    tile_idx=tile_idx,
                    row=row,
                    col=col,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                ))
                tile_idx += 1

        return tiles

    def get_tile_grid_size(
        self,
        image_height: int,
        image_width: int,
    ) -> Tuple[int, int]:
        """
        Get the number of tiles in each dimension.

        Args:
            image_height: Height of the image
            image_width: Width of the image

        Returns:
            (n_rows, n_cols) tuple
        """
        n_rows = max(1, (image_height - self.overlap + self.stride - 1) // self.stride)
        n_cols = max(1, (image_width - self.overlap + self.stride - 1) // self.stride)
        return n_rows, n_cols

    def get_overlap_regions(
        self,
        tiles: List[TileInfo],
        n_rows: int,
        n_cols: int,
    ) -> List[OverlapRegion]:
        """
        Get overlap regions between adjacent tiles.

        Returns overlap information for horizontally and vertically
        adjacent tile pairs. The blend boundary is placed at the
        center of each overlap region.

        Args:
            tiles: List of tiles from get_tiles()
            n_rows: Number of tile rows
            n_cols: Number of tile columns

        Returns:
            List of OverlapRegion objects
        """
        # Build tile lookup by (row, col)
        tile_map = {(t.row, t.col): t for t in tiles}

        overlaps = []

        for tile in tiles:
            row, col = tile.row, tile.col

            # Check right neighbor (horizontal overlap)
            if col + 1 < n_cols and (row, col + 1) in tile_map:
                neighbor = tile_map[(row, col + 1)]
                overlap = self._compute_horizontal_overlap(tile, neighbor)
                if overlap is not None:
                    overlaps.append(overlap)

            # Check bottom neighbor (vertical overlap)
            if row + 1 < n_rows and (row + 1, col) in tile_map:
                neighbor = tile_map[(row + 1, col)]
                overlap = self._compute_vertical_overlap(tile, neighbor)
                if overlap is not None:
                    overlaps.append(overlap)

        return overlaps

    def _compute_horizontal_overlap(
        self,
        tile_a: TileInfo,
        tile_b: TileInfo,
    ) -> OverlapRegion:
        """Compute overlap region for horizontally adjacent tiles (a | b)."""
        # Global overlap region
        global_x1 = tile_b.x1
        global_x2 = tile_a.x2
        global_y1 = max(tile_a.y1, tile_b.y1)
        global_y2 = min(tile_a.y2, tile_b.y2)

        if global_x2 <= global_x1 or global_y2 <= global_y1:
            return None

        # Local coordinates in each tile
        a_x1 = global_x1 - tile_a.x1
        a_x2 = global_x2 - tile_a.x1
        a_y1 = global_y1 - tile_a.y1
        a_y2 = global_y2 - tile_a.y1

        b_x1 = global_x1 - tile_b.x1
        b_x2 = global_x2 - tile_b.x1
        b_y1 = global_y1 - tile_b.y1
        b_y2 = global_y2 - tile_b.y1

        # Blend at center of overlap
        blend_x = (global_x1 + global_x2) // 2

        return OverlapRegion(
            tile_a_idx=tile_a.tile_idx,
            tile_b_idx=tile_b.tile_idx,
            direction='horizontal',
            a_x1=a_x1, a_y1=a_y1, a_x2=a_x2, a_y2=a_y2,
            b_x1=b_x1, b_y1=b_y1, b_x2=b_x2, b_y2=b_y2,
            global_x1=global_x1, global_y1=global_y1,
            global_x2=global_x2, global_y2=global_y2,
            blend_x=blend_x, blend_y=0,
        )

    def _compute_vertical_overlap(
        self,
        tile_a: TileInfo,
        tile_b: TileInfo,
    ) -> OverlapRegion:
        """Compute overlap region for vertically adjacent tiles (a over b)."""
        # Global overlap region
        global_x1 = max(tile_a.x1, tile_b.x1)
        global_x2 = min(tile_a.x2, tile_b.x2)
        global_y1 = tile_b.y1
        global_y2 = tile_a.y2

        if global_x2 <= global_x1 or global_y2 <= global_y1:
            return None

        # Local coordinates in each tile
        a_x1 = global_x1 - tile_a.x1
        a_x2 = global_x2 - tile_a.x1
        a_y1 = global_y1 - tile_a.y1
        a_y2 = global_y2 - tile_a.y1

        b_x1 = global_x1 - tile_b.x1
        b_x2 = global_x2 - tile_b.x1
        b_y1 = global_y1 - tile_b.y1
        b_y2 = global_y2 - tile_b.y1

        # Blend at center of overlap
        blend_y = (global_y1 + global_y2) // 2

        return OverlapRegion(
            tile_a_idx=tile_a.tile_idx,
            tile_b_idx=tile_b.tile_idx,
            direction='vertical',
            a_x1=a_x1, a_y1=a_y1, a_x2=a_x2, a_y2=a_y2,
            b_x1=b_x1, b_y1=b_y1, b_x2=b_x2, b_y2=b_y2,
            global_x1=global_x1, global_y1=global_y1,
            global_x2=global_x2, global_y2=global_y2,
            blend_x=0, blend_y=blend_y,
        )

    def get_owned_region(
        self,
        tile: TileInfo,
        overlaps: List[OverlapRegion],
    ) -> Tuple[int, int, int, int]:
        """
        Get the region that a tile "owns" after blending.

        The owned region is the portion of the tile that will be kept
        in the final stitched output. It excludes the parts that will
        come from neighboring tiles.

        Args:
            tile: The tile to get owned region for
            overlaps: All overlap regions in the grid

        Returns:
            (x1, y1, x2, y2) in global coordinates
        """
        x1, y1, x2, y2 = tile.x1, tile.y1, tile.x2, tile.y2

        for overlap in overlaps:
            if overlap.tile_a_idx == tile.tile_idx:
                # This tile is on the left/top - give up right/bottom part
                if overlap.direction == 'horizontal':
                    x2 = min(x2, overlap.blend_x)
                else:
                    y2 = min(y2, overlap.blend_y)
            elif overlap.tile_b_idx == tile.tile_idx:
                # This tile is on the right/bottom - give up left/top part
                if overlap.direction == 'horizontal':
                    x1 = max(x1, overlap.blend_x)
                else:
                    y1 = max(y1, overlap.blend_y)

        return (x1, y1, x2, y2)
