"""Loader: Lambda-era flat memory-mapped `.npy` files.

LEGACY. No config selects it for training any more (all set use_v3 or use_zarr), but the
offline evaluator and the E3.x post-hoc arms still read flat val splits through it.

It no longer owns the augmentation — that moved to data/augment.py, where both other loaders
can import it without depending on a storage format they do not use.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from scipy import ndimage

from cellsam3.training.data.augment import CellAugmentation, SimpleAugmentation

from sam3.train.data.sam3_image_dataset import (
    Datapoint,
    FindQueryLoaded,
    Image,
    Object,
    InferenceMetadata,
)


class CellSAM3FlatDataset:
    """
    Dataset for loading compiled cell segmentation data in SAM3 format.

    Loads from memory-mapped .npy files:
    - Images: (N, 3, H, W) uint8 or float32
    - Masks: (N, H, W) int32/int64 (instance segmentation)
    - Labels: (N,) str (dataset source names)
    - Label Types (optional): (N,) str (per-sample text prompts)

    Returns SAM3 Datapoint objects for training.
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        text_prompt: str = "wholecell",
        max_objects_per_image: int = 256,
        min_mask_area: int = 100,
        image_size: Tuple[int, int] = (1024, 1024),
        apply_augmentation: bool = False,
        augmentation_type: str = "simple",
        data_prefix: Optional[str] = None,
        use_label_types: bool = False,
        norm_mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        norm_std: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    ):
        """
        Initialize CellSAM3 dataset.

        Args:
            data_dir: Path to compiled data directory
            split: Dataset split ("train", "val", or "test")
            text_prompt: Text prompt for queries (fallback if use_label_types=False)
            max_objects_per_image: Maximum objects per image
            min_mask_area: Minimum mask area in pixels
            image_size: Target image size (height, width)
            apply_augmentation: Whether to apply augmentation
            augmentation_type: "simple" (rotations/flips) or "advanced" (full pipeline)
            data_prefix: Prefix for data files (e.g., "combined" -> combined_train_images.npy)
            use_label_types: If True, load per-sample text prompts from label_types.npy
            norm_mean: Normalization mean (SAM3 expects 0.5)
            norm_std: Normalization std (SAM3 expects 0.5)
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.text_prompt = text_prompt
        self.max_objects_per_image = max_objects_per_image
        self.min_mask_area = min_mask_area
        self.image_size = tuple(image_size)

        # Initialize augmentation
        self.augmentation = None
        if apply_augmentation:
            if augmentation_type == "advanced":
                self.augmentation = CellAugmentation()
                print("✓ Using advanced augmentation (geometric + per-channel intensity)")
            else:
                self.augmentation = SimpleAugmentation()
                print("✓ Using simple augmentation (rotations + flips)")

        # Construct file paths
        file_prefix = data_prefix if data_prefix else text_prompt
        prefix = f"{file_prefix}_{split}"
        self.images_path = self.data_dir / f"{prefix}_images.npy"
        self.masks_path = self.data_dir / f"{prefix}_masks.npy"
        self.labels_path = self.data_dir / f"{prefix}_dataset_labels.npy"
        self.label_types_path = self.data_dir / f"{prefix}_label_types.npy"

        # Verify required files exist
        for path in [self.images_path, self.masks_path, self.labels_path]:
            if not path.exists():
                raise FileNotFoundError(f"Required file not found: {path}")

        # Load with memory mapping
        print(f"Loading {split} dataset with memory mapping...")
        self.images = np.load(self.images_path, mmap_mode='r')
        self.masks = np.load(self.masks_path, mmap_mode='r')
        self.labels = np.load(self.labels_path, mmap_mode='r')

        # Load label_types if requested
        self.label_types = None
        if use_label_types:
            if not self.label_types_path.exists():
                raise FileNotFoundError(
                    f"label_types file not found: {self.label_types_path}\n"
                    f"Set use_label_types=False to use fixed text_prompt instead"
                )
            self.label_types = np.load(self.label_types_path, mmap_mode='r')
            print(f"✓ Using per-sample text prompts from label_types")
            unique_types = np.unique(self.label_types)
            print(f"  Label types: {list(unique_types)}")

        # Verify shapes
        assert self.images.shape[0] == self.masks.shape[0] == self.labels.shape[0]
        if self.label_types is not None:
            assert self.images.shape[0] == self.label_types.shape[0]

        # Check if resizing needed
        self.source_size = self.images.shape[2:]  # (H, W)
        self.needs_resize = self.source_size != self.image_size
        if self.needs_resize:
            print(f"⚠ Will resize images from {self.source_size} to {self.image_size}")

        self.num_samples = self.images.shape[0]
        print(f"✓ Loaded {self.num_samples} samples from {split} split")
        print(f"  Images: {self.images.shape}, dtype: {self.images.dtype}")
        print(f"  Masks: {self.masks.shape}, dtype: {self.masks.dtype}")

        # Normalization for SAM3
        self.norm_mean = torch.tensor(norm_mean, dtype=torch.float32).view(3, 1, 1)
        self.norm_std = torch.tensor(norm_std, dtype=torch.float32).view(3, 1, 1)
        print(f"✓ Normalizing images: mean={norm_mean}, std={norm_std}")
        print(f"  Input range [0,1] -> Output range [-1.0,1.0]")

    def __len__(self) -> int:
        return self.num_samples

    def extract_bboxes_and_masks(
        self,
        instance_mask: np.ndarray
    ) -> List[Tuple[np.ndarray, np.ndarray, int]]:
        """
        Extract bounding boxes and individual masks from instance segmentation.

        Uses connected component analysis to handle disconnected regions.

        Args:
            instance_mask: (H, W) where 0=background, 1,2,3...=object IDs

        Returns:
            List of (bbox, binary_mask, object_id) tuples
        """
        objects = []
        unique_ids = np.unique(instance_mask)
        object_ids = [oid for oid in unique_ids if oid > 0]

        for obj_id in object_ids:
            binary_mask = (instance_mask == obj_id)

            if binary_mask.sum() < self.min_mask_area:
                continue

            # Find connected components
            labeled, num_features = ndimage.label(binary_mask)
            if num_features == 0:
                continue

            # Keep largest component
            component_sizes = [(labeled == i).sum() for i in range(1, num_features + 1)]
            largest_idx = np.argmax(component_sizes) + 1
            if component_sizes[largest_idx - 1] < self.min_mask_area:
                continue

            binary_mask = (labeled == largest_idx)

            # Extract bounding box
            rows, cols = np.where(binary_mask)
            if len(rows) == 0:
                continue

            x1, y1 = cols.min(), rows.min()
            x2, y2 = cols.max(), rows.max()

            # Normalize to [0, 1]
            H, W = binary_mask.shape
            bbox = np.array([x1/W, y1/H, x2/W, y2/H], dtype=np.float32)

            objects.append((bbox, binary_mask, int(obj_id)))

            if len(objects) >= self.max_objects_per_image:
                break

        return objects

    def __getitem__(self, idx: int) -> Datapoint:
        """Load a sample and convert to SAM3 Datapoint format."""

        # Load data
        image_np = np.array(self.images[idx])  # (C, H, W)
        mask_np = np.array(self.masks[idx])    # (H, W)

        # Convert to float32 [0, 1]
        if image_np.dtype == np.uint8:
            if image_np.max() > 1:
                image_np = image_np.astype(np.float32) / 255.0
            else:
                image_np = image_np.astype(np.float32)
        elif image_np.dtype != np.float32:
            image_np = image_np.astype(np.float32)

        # Get text prompt
        if self.label_types is not None:
            text_prompt = str(self.label_types[idx])
        else:
            text_prompt = self.text_prompt

        # Resize if needed
        if self.needs_resize:
            image_hwc = np.transpose(image_np, (1, 2, 0))
            image_hwc = cv2.resize(image_hwc, self.image_size[::-1], interpolation=cv2.INTER_LINEAR)
            image_np = np.transpose(image_hwc, (2, 0, 1))
            mask_np = cv2.resize(mask_np, self.image_size[::-1], interpolation=cv2.INTER_NEAREST)

        # Apply augmentation (expects HWC format)
        if self.augmentation is not None:
            image_hwc = np.transpose(image_np, (1, 2, 0))
            image_hwc, mask_np = self.augmentation(image_hwc, mask_np)
            image_np = np.transpose(image_hwc, (2, 0, 1))

        # Convert to tensor and normalize
        image_tensor = torch.from_numpy(image_np)
        image_tensor = (image_tensor - self.norm_mean) / self.norm_std

        # Extract objects
        objects_data = self.extract_bboxes_and_masks(mask_np)

        # Create SAM3 Object instances
        sam3_objects = []
        for list_idx, (bbox, binary_mask, orig_obj_id) in enumerate(objects_data):
            sam3_obj = Object(
                bbox=torch.from_numpy(bbox),
                area=float(binary_mask.sum()),
                segment=torch.from_numpy(binary_mask),
                object_id=list_idx,
                frame_index=0,
                is_crowd=False,
            )
            sam3_objects.append(sam3_obj)

        # Create SAM3 Image
        H, W = image_tensor.shape[1:]
        sam3_image = Image(
            data=image_tensor,
            objects=sam3_objects,
            size=(H, W),
        )

        # Create FindQuery
        object_ids_in_image = list(range(len(sam3_objects)))
        find_query = FindQueryLoaded(
            query_text=text_prompt,
            image_id=0,
            object_ids_output=object_ids_in_image,
            is_exhaustive=True,
            inference_metadata=InferenceMetadata(
                coco_image_id=idx,
                original_image_id=idx,
                original_category_id=1,
                original_size=(H, W),
                object_id=-1,
                frame_index=0,
            ),
        )

        # Create Datapoint
        return Datapoint(
            find_queries=[find_query],
            images=[sam3_image],
        )

    def get_loader(self, epoch: Optional[int] = None):
        """For SAM3 TorchDataset compatibility."""
        return self


def collate_fn(batch: List[Datapoint]) -> Dict[str, Any]:
    """Simple collate function for batching Datapoints."""
    return {
        'datapoints': batch,
        'batch_size': len(batch),
    }


# =============================================================================
# Test
# =============================================================================

if __name__ == "__main__":
    print("Testing CellSAM3FlatDataset...")

    # Test augmentation classes
    print("\n--- Testing Augmentation ---")
    image = np.random.rand(1024, 1024, 3).astype(np.float32)
    mask = np.zeros((1024, 1024), dtype=np.int32)
    mask[100:200, 100:200] = 1
    mask[300:400, 300:400] = 2

    simple_aug = SimpleAugmentation()
    img_aug, mask_aug = simple_aug(image, mask)
    print(f"✓ SimpleAugmentation: {img_aug.shape}, {mask_aug.shape}")

    cell_aug = CellAugmentation()
    img_aug, mask_aug = cell_aug(image, mask)
    print(f"✓ CellAugmentation: {img_aug.shape}, {mask_aug.shape}")
    print(f"  Unique mask values: {np.unique(mask_aug)}")

    print("\n✓ All tests passed!")
