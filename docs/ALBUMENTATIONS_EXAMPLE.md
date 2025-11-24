# Albumentations for Cell Segmentation with SAM3

## Full Support for Image + Mask + BBox Augmentation

Albumentations can transform **all three simultaneously**:
- Images (pixel data)
- Instance segmentation masks
- Bounding boxes (in various formats)
- Keypoints (bonus: if you need point prompts)

## Example: Cell Dataset with Heavy Augmentation

```python
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from sam3.train.data.sam3_image_dataset import (
    Datapoint, FindQueryLoaded, Image, Object, InferenceMetadata
)


class CellDatasetWithAugmentation(Dataset):
    def __init__(
        self,
        data_dir='/data1/cellsam/compiled',
        split='train',
        dataset_type='wholecell',
        augment=True
    ):
        # Load memory-mapped data
        self.images = np.load(
            f'{data_dir}/{dataset_type}_{split}_images.npy',
            mmap_mode='r'
        )
        self.masks = np.load(
            f'{data_dir}/{dataset_type}_{split}_masks.npy',
            mmap_mode='r'
        )

        self.augment = augment

        if augment:
            # Heavy augmentation pipeline
            self.transform = A.Compose(
                [
                    # Geometric transforms
                    A.RandomRotate90(p=0.5),
                    A.Flip(p=0.5),
                    A.ShiftScaleRotate(
                        shift_limit=0.1,
                        scale_limit=0.2,
                        rotate_limit=45,
                        border_mode=0,  # cv2.BORDER_CONSTANT
                        p=0.7
                    ),

                    # Elastic deformation (good for cells)
                    A.ElasticTransform(
                        alpha=120,
                        sigma=6,
                        alpha_affine=3.6,
                        border_mode=0,
                        p=0.3
                    ),

                    # Optical distortion
                    A.OpticalDistortion(
                        distort_limit=0.2,
                        shift_limit=0.2,
                        border_mode=0,
                        p=0.3
                    ),

                    # Noise and blur
                    A.OneOf([
                        A.GaussNoise(var_limit=(10.0, 50.0)),
                        A.GaussianBlur(blur_limit=(3, 7)),
                        A.MotionBlur(blur_limit=7),
                        A.MedianBlur(blur_limit=7),
                    ], p=0.4),

                    # Brightness/contrast (important for microscopy)
                    A.RandomBrightnessContrast(
                        brightness_limit=0.3,
                        contrast_limit=0.3,
                        p=0.6
                    ),

                    # Gamma correction (simulate different exposures)
                    A.RandomGamma(gamma_limit=(70, 130), p=0.4),

                    # CLAHE (good for low-contrast cells)
                    A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.3),
                ],
                # IMPORTANT: Specify what to transform together
                bbox_params=A.BboxParams(
                    format='pascal_voc',  # [x_min, y_min, x_max, y_max]
                    label_fields=['class_labels'],  # Track which bbox belongs to which class
                    min_visibility=0.3,  # Drop boxes with <30% visible after crop/transform
                ),
                additional_targets={
                    'mask': 'mask'  # Instance segmentation mask
                }
            )
        else:
            # Validation: no augmentation
            self.transform = None

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Load data (memory-mapped, so no RAM usage until accessed)
        image = self.images[idx].copy()  # (3, 1024, 1024) float32
        mask = self.masks[idx].copy()    # (1024, 1024) int64

        # Extract all cell instances
        instance_ids = np.unique(mask)[1:]  # Skip background (0)

        if len(instance_ids) == 0:
            # No cells in this image, skip
            # (In practice, you'd handle this better)
            raise ValueError(f"No cells in image {idx}")

        # Extract bboxes and labels BEFORE augmentation
        bboxes = []
        class_labels = []

        for inst_id in instance_ids:
            inst_mask = (mask == inst_id)

            # Determine class based on channel signal
            channel_1_signal = (image[1] * inst_mask).sum()  # Nuclear
            channel_2_signal = (image[2] * inst_mask).sum()  # Wholecell

            if channel_1_signal > channel_2_signal:
                class_label = 0  # nucleus
            else:
                class_label = 1  # wholecell

            # Extract bbox in pascal_voc format [x_min, y_min, x_max, y_max]
            coords = np.argwhere(inst_mask)
            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0)

            bboxes.append([x_min, y_min, x_max, y_max])
            class_labels.append(class_label)

        # Apply augmentation
        if self.augment and self.transform:
            # Albumentations expects (H, W, C) for images
            image_hwc = np.transpose(image, (1, 2, 0))  # (1024, 1024, 3)

            transformed = self.transform(
                image=image_hwc,
                mask=mask,
                bboxes=bboxes,
                class_labels=class_labels
            )

            image_hwc = transformed['image']
            mask = transformed['mask']
            bboxes = transformed['bboxes']  # Updated after augmentation!
            class_labels = transformed['class_labels']  # Matched to surviving bboxes

            # Back to (C, H, W)
            image = np.transpose(image_hwc, (2, 0, 1))

        # Now build SAM3 Datapoint from augmented data
        find_queries = []
        objects = []

        # Rebuild instance IDs after augmentation
        # (Some instances might have been cropped out)
        new_instance_ids = np.unique(mask)[1:]

        # Match remaining bboxes to remaining instances
        for bbox, class_label in zip(bboxes, class_labels):
            x_min, y_min, x_max, y_max = bbox

            # Find which instance this bbox corresponds to
            # (Sample the mask at bbox center)
            center_y = int((y_min + y_max) / 2)
            center_x = int((x_min + x_max) / 2)
            inst_id = mask[center_y, center_x]

            if inst_id == 0:
                # Bbox center is background, skip
                continue

            # Get the instance mask
            inst_mask = (mask == inst_id)

            # Text prompt based on class
            text = "nucleus" if class_label == 0 else "wholecell"

            # Create FindQueryLoaded
            query = FindQueryLoaded(
                query_text=text,
                image_id=idx,
                object_ids_output=[int(inst_id)],
                is_exhaustive=True,
                input_bbox=None,  # Could provide bbox as prompt
                inference_metadata=InferenceMetadata(
                    coco_image_id=idx,
                    original_image_id=idx,
                    original_category_id=class_label + 1,
                    original_size=(1024, 1024),
                    object_id=int(inst_id),
                    frame_index=0,
                    is_conditioning_only=False
                )
            )
            find_queries.append(query)

            # Create Object
            obj = Object(
                bbox=torch.tensor(bbox, dtype=torch.float32),  # [x_min, y_min, x_max, y_max]
                area=float(inst_mask.sum()),
                segment=torch.from_numpy(inst_mask.astype(np.uint8)),
                object_id=int(inst_id),
                is_crowd=False,
                frame_index=0
            )
            objects.append(obj)

        # Create Datapoint
        datapoint = Datapoint(
            find_queries=find_queries,
            images=[Image(
                data=torch.from_numpy(image.astype(np.float32)),
                objects=objects,
                size=(1024, 1024)
            )],
            raw_images=None
        )

        return datapoint
```

## Bbox Format Options in Albumentations

```python
A.BboxParams(
    format='pascal_voc',    # [x_min, y_min, x_max, y_max] - SAM3 uses this initially
    # OR
    format='coco',          # [x_min, y_min, width, height]
    # OR
    format='yolo',          # [x_center, y_center, width, height] normalized
    # OR
    format='albumentations' # [x_min, y_min, x_max, y_max] normalized
)
```

## Key Parameters

### `min_visibility`
```python
bbox_params=A.BboxParams(
    format='pascal_voc',
    min_visibility=0.3  # Drop boxes with <30% visible after transform
)

# Example: If a crop cuts off 80% of a cell, that bbox is removed
# Remaining bboxes and class_labels are automatically filtered
```

### `label_fields`
```python
bbox_params=A.BboxParams(
    format='pascal_voc',
    label_fields=['class_labels', 'instance_ids']  # Track multiple labels per bbox
)

# You can track multiple pieces of info:
transformed = transform(
    image=image,
    bboxes=bboxes,
    class_labels=[0, 1, 0, 1],      # nucleus/wholecell
    instance_ids=[1, 2, 3, 4]        # Original instance IDs
)

# After transform, both lists are filtered to match surviving bboxes
```

## Example: Before and After Augmentation

```python
# Before augmentation
bboxes = [
    [10, 20, 50, 60],    # Cell 1
    [100, 100, 150, 200], # Cell 2
    [500, 500, 600, 700], # Cell 3
]
class_labels = [0, 1, 0]  # nucleus, wholecell, nucleus

# Apply random crop that cuts off Cell 3
transformed = transform(
    image=image,
    mask=mask,
    bboxes=bboxes,
    class_labels=class_labels
)

# After augmentation (Cell 3 cropped out, others transformed)
transformed['bboxes'] = [
    [15, 25, 55, 65],    # Cell 1 (shifted by crop)
    [95, 95, 145, 195],  # Cell 2 (shifted by crop)
]
transformed['class_labels'] = [0, 1]  # Cell 3's label automatically removed!
```

## Additional Features

### Keypoints (for Point Prompts)
```python
transform = A.Compose(
    [...],
    keypoint_params=A.KeypointParams(
        format='xy',
        remove_invisible=True
    )
)

# Use for point prompts (centroids, clicks, etc.)
centroids = [[x1, y1], [x2, y2], ...]
transformed = transform(
    image=image,
    keypoints=centroids,
    keypoint_labels=[0, 1, 0, ...]  # Track which cell each point belongs to
)
```

## Recommended Augmentation for Cell Segmentation

```python
# Training augmentation
train_transform = A.Compose([
    # Essential for cells
    A.RandomRotate90(p=0.5),
    A.Flip(p=0.5),

    # Geometric (cells can appear at different scales/positions)
    A.ShiftScaleRotate(
        shift_limit=0.1,
        scale_limit=0.2,
        rotate_limit=45,
        p=0.7
    ),

    # Elastic (cells deform)
    A.ElasticTransform(alpha=120, sigma=6, p=0.3),

    # Photometric (microscopy variations)
    A.RandomBrightnessContrast(
        brightness_limit=0.3,
        contrast_limit=0.3,
        p=0.6
    ),
    A.RandomGamma(gamma_limit=(70, 130), p=0.4),

    # Noise (imaging noise)
    A.OneOf([
        A.GaussNoise(var_limit=(10, 50)),
        A.GaussianBlur(blur_limit=(3, 7)),
    ], p=0.3),

], bbox_params=A.BboxParams(
    format='pascal_voc',
    label_fields=['class_labels'],
    min_visibility=0.3
))

# Validation: no augmentation (or minimal)
val_transform = None  # or just Normalize/ToTensor
```

## Integration with SAM3's Transforms

You can combine albumentations with SAM3's transforms:

```python
class CellDataset(Dataset):
    def __init__(self, augment=True, sam3_transforms=None):
        # Heavy augmentation with albumentations
        self.albumentations_transform = ... if augment else None

        # SAM3's transforms (ToTensor, Normalize, etc.)
        self.sam3_transforms = sam3_transforms

    def __getitem__(self, idx):
        # 1. Load data
        image, mask = ...

        # 2. Apply albumentations (image + mask + bbox together)
        if self.albumentations_transform:
            transformed = self.albumentations_transform(
                image=image, mask=mask, bboxes=bboxes, class_labels=labels
            )
            image, mask, bboxes = transformed['image'], transformed['mask'], transformed['bboxes']

        # 3. Build Datapoint
        datapoint = Datapoint(...)

        # 4. Apply SAM3 transforms (if needed)
        if self.sam3_transforms:
            for transform in self.sam3_transforms:
                datapoint = transform(datapoint, epoch=0)

        return datapoint
```

## Summary

✅ **Albumentations handles bboxes automatically**
✅ **Keeps image + mask + bbox synchronized**
✅ **Filters out invalid bboxes** (min_visibility)
✅ **Supports multiple labels per bbox** (label_fields)
✅ **Works with SAM3's Datapoint format**
✅ **Much easier than manual bbox transformation**

**Recommendation**: Use albumentations for heavy augmentation, extract bboxes from masks AFTER augmentation, then build SAM3 Datapoint.
