# Tiled Inference Plan for CellSAM3

## Overview

Two-phase architecture for handling large images (up to 50K×50K):
1. **Phase 1: Inference (GPU)** - Batched tile processing
2. **Phase 2: Stitching (CPU)** - Dask-parallel mask merging

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    PHASE 1: INFERENCE (GPU)                 │
│                                                             │
│  Large Image → Tile Generator → Batch Queue → SAM3 GPU     │
│                                      ↓                      │
│                            Tile Results (zarr/npz)          │
│                            - masks per tile                 │
│                            - global coordinates             │
│                            - scores                         │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   PHASE 2: STITCHING (CPU)                  │
│                                                             │
│  Tile Results → Dask Graph → IoU Matching → Merge → Output │
│                                                             │
│  - Parallel pairwise IoU computation                        │
│  - Union-Find for connected components                      │
│  - Final relabeling                                         │
└─────────────────────────────────────────────────────────────┘
```

## Requirements

- Image sizes: Variable, up to 50K×50K
- Memory: Single GPU to multi-GPU support
- Output: Instance masks (not polygons)
- Processing: Batch mode (not real-time)

## Overlap Region Handling

### The Problem

```
Tile A                    Tile B
┌────────────┬──────┐┌──────┬────────────┐
│            │OVER- ││OVER- │            │
│   Cell 1   │LAP   ││LAP   │   Cell 3   │
│            │      ││      │            │
│      ┌─────┼──────┼┼──────┼─────┐      │
│      │Cell │  2a  ││  2b  │Cell │      │
│      │  2  │      ││      │  2  │      │
│      └─────┼──────┼┼──────┼─────┘      │
│            │      ││      │            │
└────────────┴──────┘└──────┴────────────┘
```

Cell 2 spans the boundary - need to merge "Cell 2a" and "Cell 2b" into single instance.

### Solution: IoU Matching + Blend Boundary

1. **Extract overlap region masks** from adjacent tiles
2. **Compute pairwise IoU** using confusion matrix (efficient)
3. **Match masks** using Hungarian algorithm with IoU threshold
4. **Blend at center** of overlap - hard boundary, not averaging
5. **Remap IDs** so matched masks have same ID

### Blend Boundary Concept

```
                    overlap region (200px)
                    ├────────────────────┤

Tile A:  [.........|████████████████████|
Tile B:            |████████████████████|.......]

                    ↓ blend at center ↓

                    |←─ 100px ─→|←─ 100px ─→|

Final:   [.........|██████████|██████████|.......]
                      ↑              ↑
                  from Tile A    from Tile B
```

Why center? Both tiles see this region well (100px from either edge).

## Comparison with CellSAM (wsi.py)

| Aspect | CellSAM | CellSAM3 Plan |
|--------|---------|---------------|
| **Dask Usage** | `da.overlap.overlap()` | Manual tile generation |
| **Inference** | Sequential loop | Batched inference |
| **Overlap Handling** | Two-step trim | Single blend boundary |
| **Label Matching** | Confusion matrix + IoU | Same (reuse this) |
| **Stitching** | `dask_image._label` connected components | Union-Find or same |
| **Multi-GPU** | No | Yes |
| **Batching** | No | Yes |

### Key CellSAM Code to Reuse

```python
# Efficient IoU via confusion matrix
def _across_block_label_iou(face, axis, iou_threshold):
    face0, face1 = np.split(face, 2, axis)
    intersection = sk_metrics.confusion_matrix(face0.flat, face1.flat)
    sum0 = intersection.sum(axis=0, keepdims=True)
    sum1 = intersection.sum(axis=1, keepdims=True)
    union = sum0 + sum1 - intersection
    iou = np.where(intersection > 0, intersection / union, 0)
    labels0, labels1 = np.nonzero(iou >= iou_threshold)
    return np.stack([labels0, labels1])
```

## Proposed File Structure

```
cellsam3/
├── inference/
│   ├── __init__.py
│   ├── tiled_predictor.py    # Main inference class
│   ├── tile_generator.py     # Tile coordinate generation
│   ├── multi_gpu.py          # Multi-GPU support
│   └── batch_utils.py        # Batching helpers
├── stitching/
│   ├── __init__.py
│   ├── mask_stitcher.py      # Main stitching class
│   ├── dask_stitcher.py      # Dask parallel implementation
│   ├── iou_utils.py          # Fast IoU computation (from CellSAM)
│   └── union_find.py         # Union-Find data structure
└── scripts/
    └── run_tiled_inference.py  # CLI script
```

## API Design

### Phase 1: Inference

```python
from cellsam3.inference import TiledPredictor

predictor = TiledPredictor(
    model=model,
    tile_size=1008,
    overlap=200,
    batch_size=8,
    device="cuda"  # or ["cuda:0", "cuda:1"] for multi-GPU
)

tile_results_path = predictor.predict_image(
    large_image,  # Can be memory-mapped numpy array
    save_intermediate=True,
    output_dir="./tile_results"
)
```

### Phase 2: Stitching

```python
from cellsam3.stitching import MaskStitcher

stitcher = MaskStitcher(
    iou_threshold=0.5,
    n_workers=32  # CPU parallelism
)

final_mask = stitcher.stitch(tile_results_path)
np.save("segmentation.npy", final_mask)
```

## Intermediate Storage Format

```
tile_results/
├── metadata.json          # Image size, tile grid, overlap
├── tiles/
│   ├── tile_0000.npz     # {masks, boxes, scores, global_offset}
│   ├── tile_0001.npz
│   └── ...
└── tile_index.json        # Quick lookup: tile_id -> neighbors
```

## Edge Cases

### 1. Partial detection in one tile only
Keep if centroid is in "owned" region (before blend boundary).

### 2. Different mask shapes across tiles
Use mask from tile where cell is more interior (further from edge).

### 3. Multi-tile spanning cells (very large)
Union-Find handles this - all pairwise matches form connected components.

## Implementation Priority

1. `tile_generator.py` - Tile coordinate generation
2. `tiled_predictor.py` - Batched inference
3. `iou_utils.py` - Reuse CellSAM's confusion matrix approach
4. `union_find.py` - Simple data structure
5. `mask_stitcher.py` - Main stitching logic
6. `dask_stitcher.py` - Parallel wrapper
7. `multi_gpu.py` - Multi-GPU support (last)

## References

- [CellSAM GitHub](https://github.com/vanvalenlab/cellSAM)
- [CellSAM wsi.py](https://github.com/vanvalenlab/cellSAM/blob/master/cellSAM/wsi.py) - Existing tiling implementation
- [dask-image](https://image.dask.org/) - Dask image processing utilities
