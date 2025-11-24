# SAM3 Data Structures Reference

## Overview

SAM3 uses a pipeline of data structures that flow from individual samples to batched training data:

```
Single Sample → Datapoint → [collate_fn_api] → BatchedDatapoint → Model
```

---

## 1. TorchDataset (Wrapper Class)

**Location**: `sam3/train/data/torch_dataset.py`

**Purpose**: Wraps a PyTorch Dataset and creates DataLoaders with distributed sampling

```python
class TorchDataset:
    def __init__(
        self,
        dataset: Dataset,        # Your custom PyTorch Dataset
        batch_size: int,
        num_workers: int,
        shuffle: bool,
        collate_fn: Callable,    # Usually collate_fn_api
        ...
    ):
        self.dataset = dataset
        self.sampler = DistributedSampler(dataset, shuffle=shuffle)

    def get_loader(self, epoch) -> DataLoader:
        """Called by trainer to get dataloader for each epoch"""
        self.sampler.set_epoch(epoch)
        return DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            collate_fn=self.collate_fn,
            sampler=self.sampler,
            ...
        )
```

**Usage in config**:
```yaml
data:
  train:
    _target_: sam3.train.data.torch_dataset.TorchDataset
    dataset:
      _target_: your.custom.Dataset  # Must return Datapoint
    batch_size: 2
    collate_fn:
      _target_: sam3.train.data.collator.collate_fn_api
    ...
```

---

## 2. Datapoint (Single Sample)

**Location**: `sam3/train/data/sam3_image_dataset.py`

**Purpose**: Container for a single image and all its annotations/queries

```python
@dataclass
class Datapoint:
    """What your Dataset.__getitem__() should return"""

    find_queries: List[FindQueryLoaded]  # One query per object
    images: List[Image]                  # Usually just 1 image
    raw_images: Optional[List[PIL.Image]] = None
```

### Components of Datapoint:

#### FindQueryLoaded
```python
@dataclass
class FindQueryLoaded:
    """Represents one object to find (e.g., one cell)"""

    # Text prompt
    query_text: str                      # e.g., "nucleus" or "wholecell"

    # Image reference
    image_id: int                        # Index in the dataset

    # Ground truth
    object_ids_output: List[int]         # IDs of objects this query should find

    # Annotation quality
    is_exhaustive: bool                  # Are all instances annotated?

    # Optional input prompts (for interactive segmentation)
    input_bbox: Optional[torch.Tensor]   # Shape: (4,) [x, y, w, h] in XYXY format
    input_bbox_label: Optional[torch.Tensor]  # 1 for positive, 0 for negative
    input_points: Optional[torch.Tensor] # Point prompts

    # Metadata for evaluation
    inference_metadata: Optional[InferenceMetadata] = None

    # For video/multi-stage
    query_processing_order: int = 0
```

#### Image
```python
@dataclass
class Image:
    """Container for image data and its objects"""

    data: Union[torch.Tensor, PIL.Image]  # Image data (C, H, W) or PIL
    objects: List[Object]                 # All ground truth objects in image
    size: Tuple[int, int]                 # (height, width)
```

#### Object
```python
@dataclass
class Object:
    """Ground truth annotation for one object"""

    bbox: torch.Tensor              # Shape: (4,) in XYXY format [x1, y1, x2, y2]
    area: float                     # Area in pixels
    segment: Optional[torch.Tensor] # Binary mask (H, W) or RLE dict
    object_id: int                  # Unique ID for this object
    is_crowd: bool = False          # Is this a crowd annotation?
    frame_index: int = -1           # For video (0 for images)
```

#### InferenceMetadata
```python
@dataclass
class InferenceMetadata:
    """Metadata for evaluation (COCO metrics, etc.)"""

    coco_image_id: int           # COCO-style image ID
    original_image_id: int       # Original dataset image ID
    original_category_id: int    # Category ID (e.g., 1 for "nucleus")
    original_size: Tuple[int, int]  # Original image size before resizing
    object_id: int               # Object ID within the image
    frame_index: int             # Frame index (0 for images)
```

---

## 3. BatchedDatapoint (Batched for Model)

**Location**: `sam3/model/data_misc.py`

**Purpose**: Batched version created by `collate_fn_api`, fed to the model

```python
@dataclass
class BatchedDatapoint:
    """What the model receives as input"""

    img_batch: torch.Tensor              # (B, C, H, W) - batched images
    find_text_batch: List[str]           # List of text prompts per query
    find_inputs: List[FindStage]         # Input prompts for each stage
    find_targets: List[BatchedFindTarget]  # Ground truth targets
    find_metadatas: List[BatchedInferenceMetadata]  # Evaluation metadata
    raw_images: Optional[List[Any]] = None
```

### Components of BatchedDatapoint:

#### FindStage
```python
@dataclass
class FindStage:
    """Input prompts for one stage"""

    img_ids: Tensor          # Which images each query belongs to
    text_ids: Tensor         # Which text prompt each query uses

    input_boxes: Tensor      # Input box prompts (if provided)
    input_boxes_mask: Tensor # Which boxes are valid
    input_boxes_label: Tensor # Positive/negative labels

    input_points: Tensor     # Input point prompts (if provided)
    input_points_mask: Tensor # Which points are valid

    object_ids: List[List]   # Object IDs for tracking
```

#### BatchedFindTarget
```python
@dataclass
class BatchedFindTarget:
    """Ground truth targets for one stage"""

    num_boxes: Tensor        # Number of GT boxes per query
    boxes: Tensor            # GT boxes in CxCyWH format (packed)
    boxes_padded: Tensor     # GT boxes (padded to max)
    segments: Tensor         # GT segmentation masks (B, H, W)
    is_exhaustive: Tensor    # Whether annotations are complete
    object_ids: Tensor       # Object IDs (packed)
    object_ids_padded: Tensor  # Object IDs (padded)
```

---

## Example: Cell Segmentation Dataset

Here's how you'd structure a cell segmentation sample:

```python
from sam3.train.data.sam3_image_dataset import (
    Datapoint, FindQueryLoaded, Image, Object, InferenceMetadata
)
import torch

class CellDataset(torch.utils.data.Dataset):
    def __getitem__(self, idx):
        # Load data
        image = self.images[idx]  # (3, 1024, 1024) numpy array
        mask = self.masks[idx]    # (1024, 1024) instance seg

        # Find all cell instances
        instance_ids = np.unique(mask)[1:]  # Skip background (0)

        find_queries = []
        objects = []

        for inst_id in instance_ids:
            # Extract instance mask
            inst_mask = (mask == inst_id)

            # Determine text prompt based on channel signal
            channel_1 = (image[1] * inst_mask).sum()  # Nuclear
            channel_2 = (image[2] * inst_mask).sum()  # Wholecell
            text = "nucleus" if channel_1 > channel_2 else "wholecell"

            # Extract bounding box [x1, y1, x2, y2]
            coords = np.argwhere(inst_mask)
            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0)
            bbox = torch.tensor([x_min, y_min, x_max, y_max], dtype=torch.float32)

            # Create query
            query = FindQueryLoaded(
                query_text=text,
                image_id=idx,
                object_ids_output=[inst_id],
                is_exhaustive=True,
                input_bbox=None,  # Could provide as prompt
                inference_metadata=InferenceMetadata(
                    coco_image_id=idx,
                    original_image_id=idx,
                    original_category_id=1 if text == "nucleus" else 2,
                    original_size=(1024, 1024),
                    object_id=inst_id,
                    frame_index=0
                )
            )
            find_queries.append(query)

            # Create object
            obj = Object(
                bbox=bbox,
                area=float(inst_mask.sum()),
                segment=torch.from_numpy(inst_mask),  # Binary mask
                object_id=inst_id,
                is_crowd=False,
                frame_index=0
            )
            objects.append(obj)

        # Create datapoint
        return Datapoint(
            find_queries=find_queries,
            images=[Image(
                data=torch.from_numpy(image),  # (3, 1024, 1024)
                objects=objects,
                size=(1024, 1024)
            )]
        )
```

---

## Flow Summary

1. **Your Dataset** returns `Datapoint` (one image, multiple queries/objects)
2. **TorchDataset** wraps it and creates `DataLoader`
3. **collate_fn_api** batches multiple `Datapoint`s → `BatchedDatapoint`
4. **Model** receives `BatchedDatapoint`
5. **Trainer** extracts losses from model outputs

---

## Key Takeaways

✅ **Your Dataset must return `Datapoint` objects**
✅ **Use `TorchDataset` wrapper in config**
✅ **Use their `collate_fn_api` to batch correctly**
✅ **No need for COCO JSON files** - build `Datapoint` programmatically
✅ **Text prompts** go in `FindQueryLoaded.query_text`
✅ **Instance masks** go in `Object.segment`
✅ **Bboxes** in XYXY format initially (transforms convert to CxCyWH)
