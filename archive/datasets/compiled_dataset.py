"""
CompiledCellDataset: Load cell segmentation data in SAM3 format

Loads memory-mapped .npy files from cellsam-data-utils and converts them
to SAM3's Datapoint format with text prompts.
"""

import numpy as np
import torch
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
from scipy import ndimage

# SAM3 imports
from sam3.train.data.sam3_image_dataset import (
    Datapoint,
    FindQueryLoaded,
    Image,
    Object,
    InferenceMetadata,
)


@dataclass
class CompiledCellDatasetConfig:
    """Configuration for CompiledCellDataset"""
    data_dir: str
    split: str = "train"  # "train", "val", or "test"
    text_prompt: str = "wholecell"  # Fallback if not using per-sample label_types
    max_objects_per_image: int = 50  # Max cells per image
    min_mask_area: int = 100  # Minimum pixels for valid mask
    image_size: Tuple[int, int] = (1024, 1024)
    # Augmentation settings
    apply_augmentation: bool = False  # Enable data augmentation
    augmentation_type: str = "advanced"  # "simple" or "advanced"
    # File naming: if None, uses text_prompt as prefix
    # Files are named: {data_prefix}_{split}_images.npy, etc.
    data_prefix: Optional[str] = None
    # If True, load label_types.npy for per-sample text prompts
    # Files expected: {prefix}_{split}_label_types.npy
    use_label_types: bool = False
    # Image normalization: SAM3 expects images normalized with mean=0.5, std=0.5
    # This maps [0,1] -> [-1,1]. Set to None to disable normalization.
    norm_mean: Optional[Tuple[float, float, float]] = (0.5, 0.5, 0.5)
    norm_std: Optional[Tuple[float, float, float]] = (0.5, 0.5, 0.5)


class CompiledCellDataset:
    """
    Dataset for loading compiled cell segmentation data in SAM3 format.

    Loads from memory-mapped .npy files:
    - Images: (N, 3, 1024, 1024) float32 [0, 1]
    - Masks: (N, 1024, 1024) int64 (instance segmentation)
    - Labels: (N,) str (dataset source names for tracking per-dataset metrics)
    - Label Types (optional): (N,) str (per-sample text prompts, e.g., "wholecell", "nucleus")

    Returns SAM3 Datapoint objects with:
    - Text prompt (from label_types if use_label_types=True, else from config)
    - Image tensor
    - Object instances with bboxes and masks
    """

    def __init__(self, config: CompiledCellDatasetConfig):
        self.config = config
        self.data_dir = Path(config.data_dir)

        # Initialize augmentation if requested
        self.augmentation = None
        if config.apply_augmentation:
            from augmentation import CellAugmentation, SimpleAugmentation
            if config.augmentation_type == "advanced":
                self.augmentation = CellAugmentation(image_size=config.image_size[0])
                print("✓ Using advanced augmentation (albumentations)")
            else:
                self.augmentation = SimpleAugmentation()
                print("✓ Using simple augmentation (rotations + flips)")

        # Construct file paths
        # Use data_prefix if provided, otherwise fall back to text_prompt
        file_prefix = config.data_prefix if config.data_prefix else config.text_prompt
        prefix = f"{file_prefix}_{config.split}"
        self.images_path = self.data_dir / f"{prefix}_images.npy"
        self.masks_path = self.data_dir / f"{prefix}_masks.npy"
        self.labels_path = self.data_dir / f"{prefix}_dataset_labels.npy"
        self.label_types_path = self.data_dir / f"{prefix}_label_types.npy"

        # Verify required files exist
        for path in [self.images_path, self.masks_path, self.labels_path]:
            if not path.exists():
                raise FileNotFoundError(f"Required file not found: {path}")

        # Load with memory mapping (zero RAM overhead)
        print(f"Loading {config.split} dataset with memory mapping...")
        self.images = np.load(self.images_path, mmap_mode='r')
        self.masks = np.load(self.masks_path, mmap_mode='r')
        self.labels = np.load(self.labels_path, mmap_mode='r')

        # Load label_types if requested (per-sample text prompts)
        self.label_types = None
        if config.use_label_types:
            if not self.label_types_path.exists():
                raise FileNotFoundError(
                    f"label_types file not found: {self.label_types_path}\n"
                    f"Set use_label_types=False to use fixed text_prompt instead"
                )
            self.label_types = np.load(self.label_types_path, mmap_mode='r')
            print(f"✓ Using per-sample text prompts from label_types")
            # Show unique label types
            unique_types = np.unique(self.label_types)
            print(f"  Label types: {list(unique_types)}")

        # Verify shapes
        assert self.images.shape[0] == self.masks.shape[0] == self.labels.shape[0], \
            "Images, masks, and labels must have same length"
        if self.label_types is not None:
            assert self.images.shape[0] == self.label_types.shape[0], \
                "label_types must have same length as images"

        # Check if resizing is needed
        self.source_size = self.images.shape[2:]  # (H, W) from (N, C, H, W)
        self.target_size = config.image_size
        self.needs_resize = self.source_size != tuple(self.target_size)

        if self.needs_resize:
            print(f"⚠ Will resize images from {self.source_size} to {self.target_size}")

        self.num_samples = self.images.shape[0]
        print(f"✓ Loaded {self.num_samples} samples from {config.split} split")
        print(f"  Images: {self.images.shape}, dtype: {self.images.dtype}")
        print(f"  Masks: {self.masks.shape}, dtype: {self.masks.dtype}")

        # Setup normalization tensors for SAM3
        # SAM3 expects images normalized with mean=0.5, std=0.5 -> maps [0,1] to [-1,1]
        self.normalize = config.norm_mean is not None and config.norm_std is not None
        if self.normalize:
            # Store as tensors with shape (3, 1, 1) for broadcasting over (C, H, W)
            self.norm_mean = torch.tensor(config.norm_mean, dtype=torch.float32).view(3, 1, 1)
            self.norm_std = torch.tensor(config.norm_std, dtype=torch.float32).view(3, 1, 1)
            print(f"✓ Normalizing images: mean={config.norm_mean}, std={config.norm_std}")
            print(f"  Input range [0,1] -> Output range [{-0.5/0.5:.1f},{0.5/0.5:.1f}]")
        else:
            self.norm_mean = None
            self.norm_std = None
            print("⚠ Image normalization disabled")

    def __len__(self) -> int:
        return self.num_samples

    def extract_bboxes_and_masks(
        self,
        instance_mask: np.ndarray
    ) -> List[Tuple[np.ndarray, np.ndarray, int]]:
        """
        Extract bounding boxes and individual masks from instance segmentation.

        Uses connected component analysis to handle disconnected regions:
        - Splits each object ID into connected components
        - Keeps only the largest component per object ID
        - Filters out noise and small regions

        Args:
            instance_mask: (H, W) int64, where 0=background, 1,2,3...=object IDs

        Returns:
            List of (bbox, binary_mask, object_id) tuples
            - bbox: [x1, y1, x2, y2] in pixels
            - binary_mask: (H, W) bool (only largest connected component)
            - object_id: unique instance ID
        """
        objects = []
        unique_ids = np.unique(instance_mask)

        # Skip background (0)
        object_ids = [oid for oid in unique_ids if oid > 0]

        for obj_id in object_ids:
            # Create binary mask for this instance
            binary_mask = (instance_mask == obj_id)

            # Skip if too small initially
            if binary_mask.sum() < self.config.min_mask_area:
                continue

            # Find connected components within this object
            labeled, num_features = ndimage.label(binary_mask)

            if num_features == 0:
                continue

            # Find the largest connected component
            component_sizes = [(labeled == i).sum() for i in range(1, num_features + 1)]
            largest_component_idx = np.argmax(component_sizes) + 1
            largest_size = component_sizes[largest_component_idx - 1]

            # Skip if largest component is too small
            if largest_size < self.config.min_mask_area:
                continue

            # Use only the largest connected component
            binary_mask = (labeled == largest_component_idx)

            # Extract bounding box
            rows, cols = np.where(binary_mask)
            if len(rows) == 0:
                continue

            # Get bbox coordinates in pixels
            x1, y1 = cols.min(), rows.min()
            x2, y2 = cols.max(), rows.max()

            # Normalize to [0, 1] range (SAM3 expects normalized coords like DETR)
            H, W = binary_mask.shape
            bbox = np.array([x1/W, y1/H, x2/W, y2/H], dtype=np.float32)

            objects.append((bbox, binary_mask, int(obj_id)))

            # Stop if we've reached the max
            if len(objects) >= self.config.max_objects_per_image:
                break

        return objects

    def __getitem__(self, idx: int) -> Datapoint:
        """
        Load a single sample and convert to SAM3 Datapoint format.

        Args:
            idx: Sample index

        Returns:
            SAM3 Datapoint with text prompt, image, and objects
        """
        # Load data (memory-mapped, so this is fast)
        image_np = np.array(self.images[idx])  # (3, H, W)
        mask_np = np.array(self.masks[idx])    # (H, W) int64

        # Ensure image is float32 (compiled_v2 data may be uint8)
        # If uint8 with values 0-1, convert to float32
        # If uint8 with values 0-255, scale to 0-1
        if image_np.dtype == np.uint8:
            if image_np.max() > 1:
                # Standard uint8 (0-255) -> scale to float32 (0-1)
                image_np = image_np.astype(np.float32) / 255.0
            else:
                # uint8 with 0-1 values -> just convert type
                image_np = image_np.astype(np.float32)
        elif image_np.dtype != np.float32:
            image_np = image_np.astype(np.float32)

        dataset_label = str(self.labels[idx])  # Source dataset name (for per-dataset metrics)

        # Get text prompt: from label_types if available, else from config
        if self.label_types is not None:
            text_prompt = str(self.label_types[idx])
        else:
            text_prompt = self.config.text_prompt

        # Resize if needed (e.g., 1024x1024 -> 1008x1008 for SAM3)
        if self.needs_resize:
            import cv2
            # Resize image: (3, H, W) -> (3, H_new, W_new)
            image_hwc = np.transpose(image_np, (1, 2, 0))  # (H, W, 3)
            image_hwc = cv2.resize(image_hwc, self.target_size[::-1], interpolation=cv2.INTER_LINEAR)
            image_np = np.transpose(image_hwc, (2, 0, 1))  # (3, H_new, W_new)

            # Resize mask with nearest neighbor to preserve integer labels
            mask_np = cv2.resize(mask_np, self.target_size[::-1], interpolation=cv2.INTER_NEAREST)

        # Apply augmentation if enabled
        if self.augmentation is not None:
            # Convert image to (H, W, C) for augmentation
            image_hwc = np.transpose(image_np, (1, 2, 0))  # (H, W, 3)

            # Apply augmentation
            image_hwc, mask_np = self.augmentation(image_hwc, mask_np)

            # Convert back to (C, H, W)
            image_np = np.transpose(image_hwc, (2, 0, 1))  # (3, H, W)

        # Convert image to torch tensor
        image_tensor = torch.from_numpy(image_np)  # (3, H, W)

        # Apply normalization for SAM3: maps [0,1] -> [-1,1]
        if self.normalize:
            image_tensor = (image_tensor - self.norm_mean) / self.norm_std

        # Extract objects (bboxes + masks)
        objects_data = self.extract_bboxes_and_masks(mask_np)

        # Create SAM3 Object instances
        # Use sequential indices (0, 1, 2, ...) for object_id since objects is a List
        sam3_objects = []
        for list_idx, (bbox, binary_mask, orig_obj_id) in enumerate(objects_data):
            # Convert mask to torch tensor
            mask_tensor = torch.from_numpy(binary_mask)  # (H, W) bool

            # Calculate area
            area = float(binary_mask.sum())

            sam3_obj = Object(
                bbox=torch.from_numpy(bbox),  # (4,) float32
                area=area,                      # Required field
                segment=mask_tensor,           # (H, W) bool
                object_id=list_idx,            # Sequential index in objects list (0, 1, 2, ...)
                frame_index=0,                 # Single image (not video)
                is_crowd=False,
            )
            sam3_objects.append(sam3_obj)

        # Get image size (height, width)
        H, W = image_tensor.shape[1:]

        # Create SAM3 Image
        sam3_image = Image(
            data=image_tensor,     # (3, H, W)
            objects=sam3_objects,  # List[Object]
            size=(H, W),           # Required field (height, width)
        )

        # Create FindQuery with text prompt
        # SAM3 expects object_ids_output to list which objects match the query
        # Since all objects in our data match the text prompt, we include all IDs
        # object_ids are sequential indices (0, 1, 2, ...) matching the objects list
        object_ids_in_image = list(range(len(sam3_objects)))

        find_query = FindQueryLoaded(
            query_text=text_prompt,  # Per-sample from label_types, or fixed from config
            image_id=0,              # Index within this Datapoint's images list (always 0 for single-image)
            object_ids_output=object_ids_in_image,  # All objects match the query
            is_exhaustive=True,  # We've labeled all instances
            inference_metadata=InferenceMetadata(
                coco_image_id=idx,
                original_image_id=idx,
                original_category_id=1,  # Single category (cell)
                original_size=(H, W),
                object_id=-1,  # Not specific to one object (this is a find query for all)
                frame_index=0,
            ),
        )

        # Create SAM3 Datapoint
        datapoint = Datapoint(
            find_queries=[find_query],  # Can have multiple queries per image
            images=[sam3_image],         # Currently single-image
        )

        return datapoint


def collate_fn(batch: List[Datapoint]) -> Dict[str, Any]:
    """
    Collate function to batch multiple Datapoints.

    For now, returns a simple dict. SAM3's training infrastructure
    expects BatchedDatapoint, which we'll integrate later.

    Args:
        batch: List of Datapoint objects

    Returns:
        Dictionary with batched data
    """
    return {
        'datapoints': batch,
        'batch_size': len(batch),
    }


if __name__ == "__main__":
    # Test the dataset
    config = CompiledCellDatasetConfig(
        data_dir="/data1/cellsam/compiled",
        split="train",
        text_prompt="wholecell",
    )

    dataset = CompiledCellDataset(config)
    print(f"\nDataset has {len(dataset)} samples")

    # Load first sample
    print("\nLoading sample 0...")
    datapoint = dataset[0]

    print(f"✓ Datapoint loaded")
    print(f"  Find queries: {len(datapoint.find_queries)}")
    print(f"  Images: {len(datapoint.images)}")
    print(f"  Image shape: {datapoint.images[0].data.shape}")
    print(f"  Number of objects: {len(datapoint.images[0].objects)}")

    if len(datapoint.images[0].objects) > 0:
        obj = datapoint.images[0].objects[0]
        print(f"  First object:")
        print(f"    - BBox: {obj.bbox}")
        print(f"    - Mask shape: {obj.segment.shape}")
        print(f"    - Object ID: {obj.object_id}")

    print("\n✓ Dataset test complete!")
