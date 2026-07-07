# Inference Module Implementation Plan

## Overview

Create a unified inference module with:
1. **Core operations (`ops/`)** - Consolidated box/mask ops used by metrics, postprocessing, and inference
2. **Tiled inference (`inference/`)** - Large image processing with stitching

## Current Code Audit

### Duplicated Functions (to consolidate)

| Function | `metrics.py` | `postprocessing.py` | Action |
|----------|--------------|---------------------|--------|
| `get_bbox_from_mask()` | L107-115 | L25-33 | Move to `ops/box_ops.py` |
| `compute_box_overlap()` | L134-138 | L36-40 | Move to `ops/box_ops.py` |
| `compute_mask_iou()` | L69-75 | L43-49 | Move to `ops/mask_ops.py` |
| `compute_box_iou()` | L87-104 | - | Move to `ops/box_ops.py` |

### Unique Functions (keep in place, import from ops)

- `metrics.py`: `match_masks_all_thresholds()`, `CellMetrics` class
- `postprocessing.py`: `remove_overlapping_masks()`, `fill_mask_holes()`

## Proposed Structure

```
cellsam3/
├── ops/                              # NEW: Core operations
│   ├── __init__.py                   # Re-export all ops
│   ├── box_ops.py                    # Box IoU, overlap, extraction
│   └── mask_ops.py                   # Mask IoU, Dice, fill holes
│
├── inference/                        # ENHANCED: Add tiling
│   ├── __init__.py
│   ├── tile_generator.py             # Tile coordinate generation
│   ├── tiled_predictor.py            # Batched tile inference
│   └── stitcher.py                   # Mask stitching with IoU matching
│
├── metrics.py                        # REFACTOR: Import from ops/
├── postprocessing.py                 # REFACTOR: Import from ops/
└── ...
```

## Implementation Details

### 1. `ops/box_ops.py`

```python
"""Box operations for CellSAM3."""

import numpy as np
from typing import Tuple, List, Union

def get_bbox_from_mask(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Get bounding box [x1, y1, x2, y2] from binary mask."""
    ...

def compute_box_overlap(box1: Tuple, box2: Tuple) -> bool:
    """Check if two boxes overlap (boolean)."""
    ...

def compute_box_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute IoU between two boxes."""
    ...

def compute_box_iou_matrix(
    boxes1: np.ndarray,  # (N, 4)
    boxes2: np.ndarray,  # (M, 4)
) -> np.ndarray:         # (N, M)
    """
    Compute pairwise box IoU matrix (vectorized).

    ~10x faster than nested loops for N,M > 100.
    """
    ...

def extract_boxes_from_masks(
    masks: List[np.ndarray],
    image_size: Tuple[int, int],
    normalized: bool = True,
) -> np.ndarray:
    """Extract [x1, y1, x2, y2] boxes from list of binary masks."""
    ...
```

### 2. `ops/mask_ops.py`

```python
"""Mask operations for CellSAM3."""

import numpy as np
from scipy.ndimage import binary_fill_holes
from typing import List, Tuple

def compute_mask_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """Compute IoU between two binary masks."""
    ...

def compute_mask_dice(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """Compute Dice score between two binary masks."""
    ...

def compute_mask_iou_matrix(
    masks1: List[np.ndarray],
    masks2: List[np.ndarray],
    boxes1: np.ndarray = None,  # Optional pre-computed boxes for filtering
    boxes2: np.ndarray = None,
) -> np.ndarray:
    """
    Compute pairwise mask IoU matrix.

    If boxes provided, skips pairs with non-overlapping boxes.
    """
    ...

def fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """Fill holes in a binary mask."""
    ...

def labeled_mask_iou_matrix(
    labeled1: np.ndarray,  # (H, W) with instance IDs
    labeled2: np.ndarray,  # (H, W) with instance IDs
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute IoU matrix between two labeled masks using confusion matrix.

    Returns:
        iou_matrix: (N1, N2) IoU values
        labels1: (N1,) label IDs from labeled1
        labels2: (N2,) label IDs from labeled2

    From CellSAM wsi.py - efficient for labeled regions.
    """
    from sklearn.metrics import confusion_matrix
    ...
```

### 3. `inference/tile_generator.py`

```python
"""Generate tile coordinates for large image processing."""

from dataclasses import dataclass
from typing import List, Tuple, Iterator

@dataclass
class TileInfo:
    """Information about a single tile."""
    tile_idx: int
    row: int
    col: int
    x1: int  # Global coordinates
    y1: int
    x2: int
    y2: int

    @property
    def slice(self) -> Tuple[slice, slice]:
        """Return slice for extracting this tile from image."""
        return (slice(self.y1, self.y2), slice(self.x1, self.x2))

class TileGenerator:
    """Generate tiles with overlap for large image processing."""

    def __init__(
        self,
        tile_size: int = 1008,
        overlap: int = 200,
    ):
        self.tile_size = tile_size
        self.overlap = overlap
        self.stride = tile_size - overlap

    def get_tiles(
        self,
        image_height: int,
        image_width: int,
    ) -> List[TileInfo]:
        """Generate tile grid for an image."""
        ...

    def get_neighbor_pairs(
        self,
        tiles: List[TileInfo],
    ) -> List[Tuple[int, int, str]]:
        """
        Get pairs of adjacent tiles with overlap direction.

        Returns:
            List of (tile_i, tile_j, direction) where direction is 'horizontal' or 'vertical'
        """
        ...
```

### 4. `inference/stitcher.py`

```python
"""Stitch tile predictions into full image segmentation."""

import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass

from ..ops.mask_ops import labeled_mask_iou_matrix
from .tile_generator import TileInfo

@dataclass
class TileResult:
    """Prediction results for a single tile."""
    tile_info: TileInfo
    masks: List[np.ndarray]  # Binary masks in tile coordinates
    scores: np.ndarray

class UnionFind:
    """Union-Find data structure for label merging."""
    ...

class MaskStitcher:
    """Stitch tile predictions using IoU matching in overlap regions."""

    def __init__(
        self,
        iou_threshold: float = 0.5,
        blend_at_center: bool = True,
    ):
        self.iou_threshold = iou_threshold
        self.blend_at_center = blend_at_center

    def stitch(
        self,
        tile_results: List[TileResult],
        image_shape: Tuple[int, int],
    ) -> np.ndarray:
        """
        Stitch tile predictions into full labeled mask.

        Algorithm:
        1. For each tile, create local labeled mask
        2. For adjacent tile pairs:
           a. Extract overlap regions
           b. Compute IoU matrix using confusion matrix
           c. Match labels with IoU > threshold
           d. Add matches to Union-Find
        3. Apply Union-Find to get global label mapping
        4. Blend at center of overlap regions
        5. Return final labeled mask
        """
        ...
```

### 5. `inference/tiled_predictor.py`

```python
"""Batched tiled inference for large images."""

import numpy as np
import torch
from typing import List, Optional, Union
from pathlib import Path

from .tile_generator import TileGenerator, TileInfo
from .stitcher import MaskStitcher, TileResult

class TiledPredictor:
    """Run CellSAM3 inference on large images using tiling."""

    def __init__(
        self,
        model,
        tile_size: int = 1008,
        overlap: int = 200,
        batch_size: int = 4,
        device: str = "cuda",
        score_threshold: float = 0.5,
    ):
        self.model = model
        self.tile_generator = TileGenerator(tile_size, overlap)
        self.stitcher = MaskStitcher()
        self.batch_size = batch_size
        self.device = device
        self.score_threshold = score_threshold

    def predict(
        self,
        image: np.ndarray,  # (H, W, C) or (C, H, W)
        text_prompt: str = "wholecell",
        return_tiles: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, List[TileResult]]]:
        """
        Run inference on a large image.

        Returns:
            labeled_mask: (H, W) instance segmentation
            tile_results: Optional list of per-tile results
        """
        ...

    def _run_batch(
        self,
        tiles: List[np.ndarray],
        text_prompt: str,
    ) -> List[TileResult]:
        """Run model inference on a batch of tiles."""
        ...
```

## Migration Plan

### Phase 1: Create ops/ module
1. Create `ops/__init__.py`, `ops/box_ops.py`, `ops/mask_ops.py`
2. Move shared functions from metrics.py and postprocessing.py
3. Add vectorized `compute_box_iou_matrix()` and `labeled_mask_iou_matrix()`
4. Update metrics.py and postprocessing.py to import from ops/

### Phase 2: Create inference/ tiling module
1. Create `tile_generator.py`
2. Create `stitcher.py` with Union-Find
3. Create `tiled_predictor.py`
4. Add tests

### Phase 3: Optional Cython acceleration
If needed for performance:
1. Add `ops/compute_overlap.pyx` from deepcell-toolbox
2. Add Cython build to setup.py
3. Add Python fallback for environments without Cython

## Performance Considerations

### Box IoU Matrix (N×M)
- **Python loops**: O(N×M) operations, each with overhead
- **NumPy vectorized**: ~10x faster for N,M > 100
- **Cython**: ~50-100x faster (from deepcell benchmarks)

For typical tile stitching (N,M ~ 100-500 objects), vectorized NumPy should suffice.

### Mask IoU with Box Pre-filtering
Current approach in `metrics.py:match_masks_all_thresholds()`:
1. Compute box IoU matrix (fast)
2. Only compute mask IoU where box IoU > 0

This is already efficient. The confusion matrix approach is better for labeled overlap regions.

## References

- [CellSAM wsi.py](https://github.com/vanvalenlab/cellSAM/blob/master/cellSAM/wsi.py)
- [deepcell-toolbox compute_overlap.pyx](https://github.com/vanvalenlab/deepcell-toolbox)
- [dask-image label stitching](https://image.dask.org/)
