"""
Advanced data augmentation for cell segmentation using Albumentations.

Adapted from CellSAM2 for use with CellSAM3/SAM3.
"""

import albumentations as A
import numpy as np
import cv2


class CellAugmentation:
    """
    Augmentation pipeline for cell segmentation.

    Includes geometric and intensity transformations that preserve instance masks.
    """

    def __init__(
        self,
        image_size=1024,
        scale_limit=0.2,
        shift_limit=0.1,
        rotate_limit=180,
        elastic_alpha=50,
        elastic_sigma=5,
        brightness_limit=0.2,
        contrast_limit=0.2,
        blur_limit=3,
        noise_var=0.01,
        p=0.8,  # Probability of applying augmentation
    ):
        """
        Initialize augmentation pipeline.

        Args:
            image_size: Target image size (will crop/pad to this)
            scale_limit: Max scale change (0.2 = ±20%)
            shift_limit: Max translation (0.1 = ±10%)
            rotate_limit: Max rotation in degrees (180 = full rotation)
            elastic_alpha: Elastic deformation strength
            elastic_sigma: Elastic deformation smoothness
            brightness_limit: Max brightness change
            contrast_limit: Max contrast change
            blur_limit: Max blur kernel size
            noise_var: Gaussian noise variance
            p: Probability of applying each augmentation
        """
        self.image_size = image_size

        # Geometric transformations (applied to both image and mask)
        self.geometric_transform = A.Compose([
            # Random scaling and rotation
            A.ShiftScaleRotate(
                shift_limit=shift_limit,
                scale_limit=scale_limit,
                rotate_limit=rotate_limit,
                border_mode=cv2.BORDER_REFLECT_101,
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,  # Preserve instance IDs
                p=p,
            ),

            # Random 90-degree rotations
            A.RandomRotate90(p=0.5),

            # Random flips
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),

            # Elastic deformation (simulates tissue deformation)
            A.ElasticTransform(
                alpha=elastic_alpha,
                sigma=elastic_sigma,
                p=0.3,
            ),

            # Grid distortion (simulates optical distortions)
            A.GridDistortion(
                num_steps=5,
                distort_limit=0.2,
                border_mode=cv2.BORDER_REFLECT_101,
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,
                p=0.2,
            ),
        ])

        # Intensity transformations (applied only to image, not mask)
        # Note: These transforms apply the same random parameters to all channels
        # but do NOT mix channel information (no cross-channel statistics computed)
        self.intensity_transform = A.Compose([
            # Brightness and contrast (same adjustment applied to each channel)
            A.RandomBrightnessContrast(
                brightness_limit=brightness_limit,
                contrast_limit=contrast_limit,
                p=0.5,
            ),

            # Gamma correction (same gamma applied to each channel)
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),

            # Gaussian blur (same kernel applied to each channel)
            A.GaussianBlur(blur_limit=(3, blur_limit), p=0.2),

            # Gaussian noise (per_channel=True samples independent noise per channel)
            A.GaussNoise(var_limit=(0.0, noise_var), per_channel=True, p=0.2),
        ])

        # Final resize/crop to ensure consistent size
        self.resize_transform = A.Compose([
            # Pad if needed
            A.PadIfNeeded(
                min_height=image_size,
                min_width=image_size,
                border_mode=cv2.BORDER_REFLECT_101,
            ),

            # Random crop to target size
            A.RandomCrop(height=image_size, width=image_size),
        ])

    def __call__(self, image, mask):
        """
        Apply augmentation to image and mask.

        Args:
            image: (H, W, C) uint8 or float32
            mask: (H, W) int32/int64 instance segmentation

        Returns:
            image_aug: Augmented image (H, W, C) same dtype as input
            mask_aug: Augmented mask (H, W) - instance IDs preserved
        """
        # Convert image to uint8 if needed
        original_dtype = image.dtype
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        # Ensure mask is int32 for albumentations
        mask = mask.astype(np.int32)

        # Apply geometric transformations
        transformed = self.geometric_transform(image=image, mask=mask)
        image_geo = transformed['image']
        mask_geo = transformed['mask']

        # Apply intensity transformations (image only)
        # Note: These apply same params to all channels but don't mix channel info
        image_intensity = self.intensity_transform(image=image_geo)['image']

        # Resize/crop
        final = self.resize_transform(image=image_intensity, mask=mask_geo)
        image_final = final['image']
        mask_final = final['mask']

        # Convert back to original dtype if needed
        if original_dtype == np.float32:
            image_final = image_final.astype(np.float32) / 255.0

        return image_final, mask_final


class SimpleAugmentation:
    """
    Simple augmentation with just rotations and flips.

    Faster than full augmentation, good for quick training.
    """

    def __call__(self, image, mask):
        """
        Apply simple augmentation to image and mask.

        Args:
            image: (H, W, C) uint8 or float32
            mask: (H, W) int32/int64 instance segmentation

        Returns:
            image_aug: Augmented image (H, W, C)
            mask_aug: Augmented mask (H, W)
        """
        # Random rotation (0, 90, 180, or 270 degrees)
        num_rotations = np.random.randint(0, 4)
        if num_rotations > 0:
            image = np.rot90(image, k=num_rotations, axes=(0, 1))
            mask = np.rot90(mask, k=num_rotations, axes=(0, 1))

        # Random horizontal flip
        if np.random.rand() > 0.5:
            image = np.fliplr(image)
            mask = np.fliplr(mask)

        # Random vertical flip
        if np.random.rand() > 0.5:
            image = np.flipud(image)
            mask = np.flipud(mask)

        # Ensure arrays are contiguous in memory
        image = np.ascontiguousarray(image)
        mask = np.ascontiguousarray(mask)

        return image, mask


if __name__ == "__main__":
    # Test augmentation
    print("Testing CellAugmentation...")

    # Create dummy data
    image = np.random.rand(1024, 1024, 3).astype(np.float32)
    mask = np.zeros((1024, 1024), dtype=np.int32)
    mask[100:200, 100:200] = 1
    mask[300:400, 300:400] = 2

    # Test full augmentation
    aug = CellAugmentation(image_size=1024)
    image_aug, mask_aug = aug(image, mask)

    print(f"✓ Image shape: {image_aug.shape}, dtype: {image_aug.dtype}")
    print(f"✓ Mask shape: {mask_aug.shape}, dtype: {mask_aug.dtype}")
    print(f"✓ Mask unique values: {np.unique(mask_aug)}")

    # Test simple augmentation
    simple_aug = SimpleAugmentation()
    image_aug2, mask_aug2 = simple_aug(image, mask)

    print(f"✓ Simple aug image shape: {image_aug2.shape}")
    print(f"✓ Simple aug mask shape: {mask_aug2.shape}")

    print("\n✓ Augmentation test complete!")
