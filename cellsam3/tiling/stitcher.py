"""
Mask stitcher for tiled inference.

Stitches per-tile predictions into a coherent full-image segmentation
by matching overlapping masks in adjacent tiles using IoU.
"""

import logging
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

from .tile_generator import TileInfo, TileGenerator, OverlapRegion

logger = logging.getLogger(__name__)


@dataclass
class TileResult:
    """Prediction results for a single tile."""

    tile_info: TileInfo
    masks: List[np.ndarray]  # Binary masks in tile-local coordinates
    scores: np.ndarray       # Confidence scores per mask

    @property
    def num_masks(self) -> int:
        return len(self.masks)


class UnionFind:
    """
    Union-Find (Disjoint Set) data structure for label merging.

    Used to efficiently track which labels across different tiles
    should be merged into the same instance.
    """

    def __init__(self):
        self.parent = {}
        self.rank = {}

    def find(self, x: Tuple[int, int]) -> Tuple[int, int]:
        """
        Find the root of the set containing x.

        Args:
            x: (tile_idx, local_label) tuple

        Returns:
            Root of the set
        """
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0
            return x

        # Path compression
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: Tuple[int, int], y: Tuple[int, int]):
        """
        Merge the sets containing x and y.

        Args:
            x: (tile_idx, local_label) tuple
            y: (tile_idx, local_label) tuple
        """
        root_x = self.find(x)
        root_y = self.find(y)

        if root_x == root_y:
            return

        # Union by rank
        if self.rank[root_x] < self.rank[root_y]:
            self.parent[root_x] = root_y
        elif self.rank[root_x] > self.rank[root_y]:
            self.parent[root_y] = root_x
        else:
            self.parent[root_y] = root_x
            self.rank[root_x] += 1

    def get_components(self) -> Dict[Tuple[int, int], List[Tuple[int, int]]]:
        """
        Get all connected components.

        Returns:
            Dictionary mapping root -> list of all members
        """
        components = {}
        for x in self.parent:
            root = self.find(x)
            if root not in components:
                components[root] = []
            components[root].append(x)
        return components


class MaskStitcher:
    """
    Stitch tile predictions using IoU matching in overlap regions.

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

    Args:
        iou_threshold: Minimum IoU for matching masks in overlap regions
        score_threshold: Minimum score to include a mask

    Example:
        >>> stitcher = MaskStitcher(iou_threshold=0.5)
        >>> final_mask = stitcher.stitch(tile_results, image_shape, overlaps)
    """

    def __init__(
        self,
        iou_threshold: float = 0.5,
        score_threshold: float = 0.0,
    ):
        self.iou_threshold = iou_threshold
        self.score_threshold = score_threshold

    def stitch(
        self,
        tile_results: List[TileResult],
        image_shape: Tuple[int, int],
        overlaps: List[OverlapRegion],
    ) -> np.ndarray:
        """
        Stitch tile predictions into full labeled mask.

        Args:
            tile_results: List of TileResult for each tile
            image_shape: (height, width) of full image
            overlaps: Overlap regions from TileGenerator

        Returns:
            (H, W) labeled array where each cell has unique ID
        """
        if not tile_results:
            return np.zeros(image_shape, dtype=np.int32)

        # Step 1: Create local labeled masks for each tile
        tile_labeled = {}
        for result in tile_results:
            tile_idx = result.tile_info.tile_idx
            labeled = self._create_labeled_mask(result)
            tile_labeled[tile_idx] = labeled

        # Step 2: Find matching labels in overlaps
        uf = UnionFind()

        # Initialize all labels in Union-Find
        for result in tile_results:
            tile_idx = result.tile_info.tile_idx
            for label in range(1, result.num_masks + 1):
                uf.find((tile_idx, label))

        # Match labels in overlap regions
        for overlap in overlaps:
            tile_a_idx = overlap.tile_a_idx
            tile_b_idx = overlap.tile_b_idx

            if tile_a_idx not in tile_labeled or tile_b_idx not in tile_labeled:
                continue

            labeled_a = tile_labeled[tile_a_idx]
            labeled_b = tile_labeled[tile_b_idx]

            # Extract overlap regions
            region_a = labeled_a[overlap.a_slice]
            region_b = labeled_b[overlap.b_slice]

            # Find matching labels
            matches = self._match_overlap_labels(region_a, region_b)

            # Add to Union-Find
            for label_a, label_b in matches:
                uf.union((tile_a_idx, label_a), (tile_b_idx, label_b))

        # Step 3: Build global label mapping
        components = uf.get_components()
        global_label_map = {}
        next_global_label = 1

        for root, members in components.items():
            for member in members:
                global_label_map[member] = next_global_label
            next_global_label += 1

        # Step 4: Assemble final mask with blending
        final_mask = np.zeros(image_shape, dtype=np.int32)

        for result in tile_results:
            tile_idx = result.tile_info.tile_idx
            tile_info = result.tile_info
            labeled = tile_labeled[tile_idx]

            # Get owned region for this tile
            owned = self._get_owned_region(tile_info, overlaps)
            ox1, oy1, ox2, oy2 = owned

            # Local coordinates in tile
            local_x1 = ox1 - tile_info.x1
            local_y1 = oy1 - tile_info.y1
            local_x2 = ox2 - tile_info.x1
            local_y2 = oy2 - tile_info.y1

            # Extract owned portion
            owned_labeled = labeled[local_y1:local_y2, local_x1:local_x2]

            # Remap to global labels
            remapped = np.zeros_like(owned_labeled)
            for local_label in np.unique(owned_labeled):
                if local_label == 0:
                    continue
                key = (tile_idx, local_label)
                if key in global_label_map:
                    global_label = global_label_map[key]
                    remapped[owned_labeled == local_label] = global_label

            # Place in final mask
            final_mask[oy1:oy2, ox1:ox2] = remapped

        logger.info(f"Stitched {len(tile_results)} tiles into {next_global_label - 1} instances")
        return final_mask

    def _create_labeled_mask(self, result: TileResult) -> np.ndarray:
        """Create labeled mask from list of binary masks."""
        if not result.masks:
            h = result.tile_info.height
            w = result.tile_info.width
            return np.zeros((h, w), dtype=np.int32)

        # Filter by score
        valid_indices = []
        for i, score in enumerate(result.scores):
            if score >= self.score_threshold:
                valid_indices.append(i)

        if not valid_indices:
            h = result.tile_info.height
            w = result.tile_info.width
            return np.zeros((h, w), dtype=np.int32)

        # Get shape from first mask
        h, w = result.masks[0].shape
        labeled = np.zeros((h, w), dtype=np.int32)

        # Higher score masks painted last (take precedence)
        sorted_indices = sorted(valid_indices, key=lambda i: result.scores[i])

        label = 1
        for idx in sorted_indices:
            mask = result.masks[idx]
            labeled[mask > 0] = label
            label += 1

        return labeled

    def _match_overlap_labels(
        self,
        region_a: np.ndarray,
        region_b: np.ndarray,
    ) -> List[Tuple[int, int]]:
        """
        Find matching labels in two overlap regions using confusion matrix IoU.

        Args:
            region_a: Labeled mask from tile A's overlap region
            region_b: Labeled mask from tile B's overlap region

        Returns:
            List of (label_a, label_b) pairs that should be merged
        """
        from sklearn.metrics import confusion_matrix

        # Get unique labels (excluding background)
        labels_a = np.unique(region_a)
        labels_a = labels_a[labels_a > 0]
        labels_b = np.unique(region_b)
        labels_b = labels_b[labels_b > 0]

        if len(labels_a) == 0 or len(labels_b) == 0:
            return []

        # All labels we need
        all_labels = np.union1d(labels_a, labels_b)
        all_labels = np.concatenate([[0], all_labels[all_labels > 0]])

        # Compute confusion matrix (intersection counts)
        conf_mat = confusion_matrix(
            region_a.ravel(),
            region_b.ravel(),
            labels=all_labels,
        ).astype(np.float32)

        # Skip background row/col (index 0)
        conf_mat = conf_mat[1:, 1:]

        if conf_mat.size == 0:
            return []

        # Map back to original labels
        label_list_a = all_labels[1:][np.isin(all_labels[1:], labels_a)]
        label_list_b = all_labels[1:][np.isin(all_labels[1:], labels_b)]

        # Get indices for labels_a and labels_b in conf_mat
        idx_a = np.where(np.isin(all_labels[1:], labels_a))[0]
        idx_b = np.where(np.isin(all_labels[1:], labels_b))[0]

        # Extract relevant submatrix
        sub_conf = conf_mat[np.ix_(idx_a, idx_b)]

        # Compute areas
        area_a = sub_conf.sum(axis=1, keepdims=True)  # Row sums
        area_b = sub_conf.sum(axis=0, keepdims=True)  # Col sums

        # Compute union
        union = area_a + area_b - sub_conf

        # Compute IoU
        with np.errstate(divide='ignore', invalid='ignore'):
            iou = np.where(union > 0, sub_conf / union, 0)

        # Find matches above threshold
        matches = []
        matched_a = set()
        matched_b = set()

        # Greedy matching by IoU
        while True:
            # Find highest unmatched IoU
            best_iou = self.iou_threshold
            best_i, best_j = -1, -1

            for i in range(len(idx_a)):
                if i in matched_a:
                    continue
                for j in range(len(idx_b)):
                    if j in matched_b:
                        continue
                    if iou[i, j] > best_iou:
                        best_iou = iou[i, j]
                        best_i, best_j = i, j

            if best_i < 0:
                break

            # Record match
            label_a = label_list_a[best_i]
            label_b = label_list_b[best_j]
            matches.append((int(label_a), int(label_b)))
            matched_a.add(best_i)
            matched_b.add(best_j)

        return matches

    def _get_owned_region(
        self,
        tile: TileInfo,
        overlaps: List[OverlapRegion],
    ) -> Tuple[int, int, int, int]:
        """Get the region that a tile owns after blending."""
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


def stitch_tile_masks(
    tile_results: List[TileResult],
    image_shape: Tuple[int, int],
    tile_generator: TileGenerator,
    iou_threshold: float = 0.5,
) -> np.ndarray:
    """
    Convenience function to stitch tile predictions.

    Args:
        tile_results: List of TileResult for each tile
        image_shape: (height, width) of full image
        tile_generator: TileGenerator used to create tiles
        iou_threshold: Minimum IoU for matching masks

    Returns:
        (H, W) labeled array
    """
    tiles = [r.tile_info for r in tile_results]
    n_rows, n_cols = tile_generator.get_tile_grid_size(*image_shape)
    overlaps = tile_generator.get_overlap_regions(tiles, n_rows, n_cols)

    stitcher = MaskStitcher(iou_threshold=iou_threshold)
    return stitcher.stitch(tile_results, image_shape, overlaps)
