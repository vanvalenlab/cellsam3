"""
Tiled predictor for large image inference.

Runs CellSAM3 inference on large images using tiling and stitching.
"""

import logging
import numpy as np
from typing import List, Optional, Tuple, Union, Callable, TYPE_CHECKING

# Lazy import torch - only needed at runtime for actual inference
if TYPE_CHECKING:
    import torch

try:
    from tqdm import tqdm
except ImportError:
    # Fallback if tqdm not available
    def tqdm(iterable, **kwargs):
        return iterable

from .tile_generator import TileGenerator, TileInfo
from .stitcher import MaskStitcher, TileResult, stitch_tile_masks

logger = logging.getLogger(__name__)


class TiledPredictor:
    """
    Run CellSAM3 inference on large images using tiling.

    Args:
        predict_fn: Function that takes (image_batch, text_prompt) and returns
            List of (masks, scores) tuples. Image batch is (B, C, H, W) tensor.
        tile_size: Size of each tile. Default 1008 for SAM3.
        overlap: Overlap between adjacent tiles. Default 200.
        batch_size: Number of tiles to process at once.
        device: Device for inference.
        score_threshold: Minimum score to keep a prediction.
        iou_threshold: IoU threshold for stitching overlap matching.

    Example:
        >>> # Define prediction function wrapping your model
        >>> def predict_fn(images, prompt):
        ...     with torch.no_grad():
        ...         outputs = model(images, text_prompt=prompt)
        ...     return [(masks_i, scores_i) for masks_i, scores_i in zip(outputs.masks, outputs.scores)]
        >>>
        >>> predictor = TiledPredictor(predict_fn, tile_size=1008, overlap=200)
        >>> result = predictor.predict(large_image, text_prompt="wholecell")
        >>> labeled_mask = result  # (H, W) with unique cell IDs
    """

    def __init__(
        self,
        predict_fn: Callable,
        tile_size: int = 1008,
        overlap: int = 200,
        batch_size: int = 4,
        device: str = "cuda",
        score_threshold: float = 0.5,
        iou_threshold: float = 0.5,
    ):
        self.predict_fn = predict_fn
        self.tile_generator = TileGenerator(tile_size, overlap)
        self.batch_size = batch_size
        self.device = device
        self.score_threshold = score_threshold
        self.iou_threshold = iou_threshold

    def predict(
        self,
        image: np.ndarray,
        text_prompt: str = "wholecell",
        return_tiles: bool = False,
        show_progress: bool = True,
    ) -> Union[np.ndarray, Tuple[np.ndarray, List[TileResult]]]:
        """
        Run inference on a large image.

        Args:
            image: Input image as (H, W, C) or (C, H, W) numpy array.
                   Values should be in [0, 1] range.
            text_prompt: Text prompt for segmentation (e.g., "wholecell", "nuclei")
            return_tiles: If True, also return per-tile results
            show_progress: If True, show progress bar

        Returns:
            labeled_mask: (H, W) instance segmentation
            tile_results: Optional list of per-tile results (if return_tiles=True)
        """
        # Normalize image format to (H, W, C)
        if image.ndim == 3 and image.shape[0] in (1, 2, 3, 4):
            # Assume (C, H, W) format
            image = np.transpose(image, (1, 2, 0))

        image_height, image_width = image.shape[:2]
        logger.info(f"Processing image of size {image_width}x{image_height}")

        # Generate tiles
        tiles = self.tile_generator.get_tiles(image_height, image_width)
        n_rows, n_cols = self.tile_generator.get_tile_grid_size(image_height, image_width)
        logger.info(f"Generated {len(tiles)} tiles ({n_rows} rows x {n_cols} cols)")

        # Process tiles in batches
        tile_results = []
        tile_iterator = range(0, len(tiles), self.batch_size)
        if show_progress:
            tile_iterator = tqdm(tile_iterator, desc="Processing tiles", total=len(tiles) // self.batch_size + 1)

        for batch_start in tile_iterator:
            batch_tiles = tiles[batch_start:batch_start + self.batch_size]
            batch_results = self._process_batch(image, batch_tiles, text_prompt)
            tile_results.extend(batch_results)

        # Stitch results
        logger.info("Stitching tile results...")
        labeled_mask = stitch_tile_masks(
            tile_results,
            (image_height, image_width),
            self.tile_generator,
            iou_threshold=self.iou_threshold,
        )

        if return_tiles:
            return labeled_mask, tile_results
        return labeled_mask

    def _process_batch(
        self,
        image: np.ndarray,
        tiles: List[TileInfo],
        text_prompt: str,
    ) -> List[TileResult]:
        """Process a batch of tiles."""
        # Extract tile images
        tile_images = []
        for tile in tiles:
            tile_img = image[tile.slice]

            # Pad if tile is smaller than expected (edge tiles)
            if tile_img.shape[0] < self.tile_generator.tile_size or \
               tile_img.shape[1] < self.tile_generator.tile_size:
                padded = np.zeros(
                    (self.tile_generator.tile_size, self.tile_generator.tile_size, tile_img.shape[2]),
                    dtype=tile_img.dtype
                )
                padded[:tile_img.shape[0], :tile_img.shape[1]] = tile_img
                tile_img = padded

            tile_images.append(tile_img)

        # Convert to tensor batch (B, C, H, W)
        batch = np.stack(tile_images, axis=0)
        if batch.ndim == 4 and batch.shape[-1] in (1, 2, 3, 4):
            batch = np.transpose(batch, (0, 3, 1, 2))

        import torch
        batch_tensor = torch.from_numpy(batch).float().to(self.device)

        # Run prediction
        predictions = self.predict_fn(batch_tensor, text_prompt)

        # Convert to TileResults
        results = []
        import torch
        for tile, (masks, scores) in zip(tiles, predictions):
            # Filter by score
            if isinstance(scores, torch.Tensor):
                scores = scores.cpu().numpy()
            if isinstance(masks, torch.Tensor):
                masks = masks.cpu().numpy()

            valid_idx = scores >= self.score_threshold
            masks = [masks[i] for i in range(len(masks)) if valid_idx[i]]
            scores = scores[valid_idx]

            # Crop masks to actual tile size (remove padding)
            cropped_masks = []
            for mask in masks:
                cropped = mask[:tile.height, :tile.width]
                if cropped.sum() > 0:  # Skip empty masks
                    cropped_masks.append(cropped)

            results.append(TileResult(
                tile_info=tile,
                masks=cropped_masks,
                scores=scores[:len(cropped_masks)] if len(cropped_masks) < len(scores) else scores,
            ))

        return results


def create_sam3_predict_fn(
    model,
    device: str = "cuda",
    mask_threshold: float = 0.5,
):
    """
    Create a prediction function for SAM3 model.

    Args:
        model: SAM3 model instance
        device: Device for inference
        mask_threshold: Threshold for binarizing mask logits

    Returns:
        Prediction function compatible with TiledPredictor
    """
    import torch
    model.eval()
    model.to(device)

    def predict_fn(images: "torch.Tensor", text_prompt: str):
        """
        Run SAM3 inference on a batch of images.

        Args:
            images: (B, C, H, W) tensor in [0, 1] range
            text_prompt: Text prompt for segmentation

        Returns:
            List of (masks, scores) tuples for each image
        """
        with torch.no_grad():
            # TODO: Adapt to actual SAM3 API
            # This is a placeholder - adjust based on your model's interface
            outputs = model(images, text_prompt=text_prompt)

            results = []
            for i in range(len(images)):
                # Extract masks and scores for this image
                mask_logits = outputs['pred_masks'][i]  # (N, H, W)
                class_logits = outputs['pred_logits'][i]  # (N, num_classes)

                # Get scores via sigmoid
                scores = class_logits.sigmoid().max(dim=-1)[0]

                # Binarize masks
                masks = (mask_logits.sigmoid() > mask_threshold).cpu().numpy()
                scores = scores.cpu().numpy()

                results.append((masks, scores))

        return results

    return predict_fn
