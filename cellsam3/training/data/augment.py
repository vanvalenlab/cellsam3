"""Augmentation for CellSAM3 — geometric + photometric, instance-mask safe.

THIS IS WHY dataset_flat_npy.py WAS NOT DELETABLE.
Until 2026-07-12 these two classes lived inside `dataset_flat_npy.py`, a module named after
a storage format nobody uses any more. Both other loaders imported them from there, so the
"legacy" .npy loader was load-bearing for the live training path and nobody could tell.
Augmentation is not a property of how bytes are stored. It lives here.

BORDER_CONSTANT, not BORDER_REFLECT: reflecting a rotated instance mask mirrors instance IDs
into the corners and invents cells that are not there (fixed 2026-07-12).
"""

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage


class SimpleAugmentation:
    """
    Simple augmentation with just rotations and flips.

    Fast and safe - good for validation or quick experiments.
    """

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply simple augmentation to image and mask.

        Args:
            image: (H, W, C) float32
            mask: (H, W) int32 instance segmentation

        Returns:
            Augmented image and mask (same shapes)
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

        # Ensure arrays are contiguous
        return np.ascontiguousarray(image), np.ascontiguousarray(mask)


class CellAugmentation:
    """
    Advanced augmentation for cell segmentation.

    Geometric transforms applied to all channels + mask together.
    Intensity transforms applied per-channel to channels 1 & 2 only (skip channel 0).
    """

    def __init__(
        self,
        scale_limit: float = 0.2,
        shift_limit: float = 0.1,
        rotate_limit: int = 180,
        brightness_limit: float = 0.2,
        contrast_limit: float = 0.2,
        gamma_limit: Tuple[int, int] = (80, 120),
        blur_limit: int = 5,
        noise_var: float = 0.01,
        p_geometric: float = 0.8,
        p_intensity: float = 0.5,
    ):
        """
        Initialize augmentation pipeline.

        Args:
            scale_limit: Max scale change (0.2 = ±20%)
            shift_limit: Max translation (0.1 = ±10%)
            rotate_limit: Max rotation in degrees
            brightness_limit: Max brightness change
            contrast_limit: Max contrast change
            gamma_limit: Gamma range (80-120 = 0.8-1.2)
            blur_limit: Max blur kernel size (odd number)
            noise_var: Gaussian noise variance
            p_geometric: Probability of geometric transforms
            p_intensity: Probability of each intensity transform
        """
        self.scale_limit = scale_limit
        self.shift_limit = shift_limit
        self.rotate_limit = rotate_limit
        self.brightness_limit = brightness_limit
        self.contrast_limit = contrast_limit
        self.gamma_limit = gamma_limit
        self.blur_limit = blur_limit
        self.noise_var = noise_var
        self.p_geometric = p_geometric
        self.p_intensity = p_intensity

    def _apply_geometric(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply geometric transforms to image and mask together."""

        # Random 90-degree rotation
        if np.random.rand() < 0.5:
            k = np.random.randint(1, 4)
            image = np.rot90(image, k=k, axes=(0, 1))
            mask = np.rot90(mask, k=k, axes=(0, 1))

        # Random flips
        if np.random.rand() < 0.5:
            image = np.fliplr(image)
            mask = np.fliplr(mask)

        if np.random.rand() < 0.5:
            image = np.flipud(image)
            mask = np.flipud(mask)

        # Affine transform (shift, scale, rotate)
        if np.random.rand() < self.p_geometric:
            h, w = image.shape[:2]

            # Random parameters
            scale = 1.0 + np.random.uniform(-self.scale_limit, self.scale_limit)
            angle = np.random.uniform(-self.rotate_limit, self.rotate_limit)
            shift_x = np.random.uniform(-self.shift_limit, self.shift_limit) * w
            shift_y = np.random.uniform(-self.shift_limit, self.shift_limit) * h

            # Build transformation matrix
            center = (w / 2, h / 2)
            M = cv2.getRotationMatrix2D(center, angle, scale)
            M[0, 2] += shift_x
            M[1, 2] += shift_y

            # Border handling: BOTH must be BORDER_CONSTANT=0. Rotating by a non-90
            # angle leaves empty corner wedges (up to ~17% of the frame at 45 deg).
            # BORDER_REFLECT_101 -- what this used to do -- fills them by mirroring the
            # interior back in. On the IMAGE that is harmless and conventional. On an
            # INSTANCE-LABEL map it is not: the mirrored pixels carry the SAME instance
            # ids, so one cell ends up labelling two disjoint blobs far apart. Nothing
            # downstream repairs it -- extract_objects_meta explicitly "keeps the WHOLE
            # mask per id (no connected-component split)", so find_objects returns a bbox
            # spanning both blobs and the GPU one-hot (instance_map == pixel_id) puts both
            # in the target. The model was being trained to regress one box around a cell
            # AND its mirror image (measured: up to 111x the cell's own area) and to
            # segment both as one instance. Measured on real v4 data with an otherwise
            # identical control: objects with disconnected components went 1.8% (constant)
            # -> 14.9% (reflect), affecting ~73% of training images.
            #
            # The image must be BORDER_CONSTANT too, not just the mask: reflecting only
            # the image would paint convincing cell-like content into a region the mask
            # leaves unlabelled, and the model would be penalised as a false positive for
            # correctly segmenting it. Black wedges, no labels, consistent between the two.
            image = cv2.warpAffine(
                image, M, (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

            # Apply to mask (nearest neighbor to preserve instance IDs)
            mask = cv2.warpAffine(
                mask, M, (w, h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

        return image, mask

    def _apply_intensity_per_channel(self, channel: np.ndarray) -> np.ndarray:
        """Apply intensity transforms to a single channel."""

        # Random brightness
        if np.random.rand() < self.p_intensity:
            delta = np.random.uniform(-self.brightness_limit, self.brightness_limit)
            channel = channel + delta

        # Random contrast
        if np.random.rand() < self.p_intensity:
            factor = 1.0 + np.random.uniform(-self.contrast_limit, self.contrast_limit)
            mean = channel.mean()
            channel = (channel - mean) * factor + mean

        # Random gamma
        if np.random.rand() < self.p_intensity:
            gamma = np.random.uniform(self.gamma_limit[0], self.gamma_limit[1]) / 100.0
            # Gamma correction: clip to [0,1] first, apply gamma, then allow full range
            channel = np.clip(channel, 0, 1)
            channel = np.power(channel, gamma)

        # Random Gaussian blur
        if np.random.rand() < self.p_intensity * 0.5:  # Lower probability for blur
            ksize = np.random.choice([3, 5, min(7, self.blur_limit)])
            channel = cv2.GaussianBlur(channel, (ksize, ksize), 0)

        # Random Gaussian noise
        if np.random.rand() < self.p_intensity * 0.5:  # Lower probability for noise
            noise = np.random.normal(0, np.sqrt(self.noise_var), channel.shape)
            channel = channel + noise

        return channel

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply augmentation to image and mask.

        Args:
            image: (H, W, C) float32 in [0, 1]
            mask: (H, W) int32 instance segmentation

        Returns:
            Augmented image and mask (same shapes as input)
        """
        # Ensure correct dtypes
        image = image.astype(np.float32)
        mask = mask.astype(np.int32)

        # 1. Geometric transforms (all channels + mask)
        image, mask = self._apply_geometric(image, mask)

        # 2. Per-channel intensity transforms (channels 1 & 2 only, skip 0)
        # Channel 0 is typically empty in our microscopy data
        for c in [1, 2]:
            if c < image.shape[2]:
                image[:, :, c] = self._apply_intensity_per_channel(image[:, :, c])

        # Clip to valid range
        image = np.clip(image, 0, 1)

        # Ensure contiguous
        return np.ascontiguousarray(image), np.ascontiguousarray(mask)


# =============================================================================
# Dataset Class
# =============================================================================

