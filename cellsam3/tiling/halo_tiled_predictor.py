"""
Halo-based tiled predictor for large image inference.

An alternative to the overlap + IoU-stitching approach in `tiled_predictor.py` /
`stitcher.py`. Instead of fusing cells that are split across tile boundaries,
this scheme guarantees every cell is detected by exactly one tile and never
needs merging.

Geometry
--------
Each tile has two nested rectangles, both in global image coordinates:

    read region  = what we feed the model (core + halo on all sides)
    core region  = the disjoint area this tile "owns"

The cores tile the image on a strict `core_size` stride, so they *partition*
the image exactly (the union covers every pixel; no two cores overlap). The
read region is the core grown by `halo` pixels per side, clamped to the image
and padded up to the model's fixed input size.

Ownership rule
--------------
A detected mask is kept by a tile iff its centroid falls inside that tile's
core (half-open intervals `[x1, x2)`, `[y1, y2)`). Because cores partition the
image, every centroid lands in exactly one core => every cell is claimed once.
No IoU matching, no Union-Find.

Correctness conditions
-----------------------
- Deduplication (no double counting) holds for ANY halo size -- it follows
  purely from the cores partitioning the plane.
- Completeness (an owned cell is fully segmented, not clipped at the read
  boundary) requires:  halo >= max distance from a cell centroid to its
  farthest edge (i.e. the maximum cell radius), plus any extra context the
  model wants near edges. Size the halo off the LARGEST expected cell.

  read_size (model input) = core_size + 2 * halo
  =>  core_size = model_input - 2 * halo
"""

import logging
from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np
from scipy import ndimage

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

logger = logging.getLogger(__name__)


def interior_centroid(mask: np.ndarray) -> Tuple[float, float]:
    """
    Return an (x, y) point guaranteed to lie *inside* the mask.

    Uses the Euclidean distance transform and picks the pixel farthest from the
    boundary (the "most interior" point). Unlike the pixel mean, this is always
    inside the mask even for non-convex shapes (C / U / ring), so it assigns a
    stable, unambiguous owner to every cell.

    Args:
        mask: 2D boolean array (a single instance). Must be non-empty.

    Returns:
        (x, y) in the mask's local pixel coordinates.
    """
    # EDT over the tight bounding box keeps this cheap for small cells.
    ys, xs = np.nonzero(mask)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    sub = mask[y0:y1, x0:x1]

    dist = ndimage.distance_transform_edt(sub)
    ly, lx = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return float(x0 + lx), float(y0 + ly)


@dataclass
class HaloTile:
    """A tile with a disjoint `core` (owned) region and a larger `read` region."""

    idx: int
    row: int
    col: int

    # Core: the disjoint partition cell this tile owns (global, half-open).
    core_x1: int
    core_y1: int
    core_x2: int
    core_y2: int

    # Read: core grown by halo, clamped to image bounds (global).
    read_x1: int
    read_y1: int
    read_x2: int
    read_y2: int

    @property
    def read_slice(self) -> Tuple[slice, slice]:
        """(row_slice, col_slice) to extract the read region from the image."""
        return (slice(self.read_y1, self.read_y2), slice(self.read_x1, self.read_x2))

    @property
    def read_width(self) -> int:
        return self.read_x2 - self.read_x1

    @property
    def read_height(self) -> int:
        return self.read_y2 - self.read_y1

    def owns_centroid(self, gx: float, gy: float) -> bool:
        """True if global centroid (gx, gy) lies in this tile's core (half-open)."""
        return (self.core_x1 <= gx < self.core_x2) and (self.core_y1 <= gy < self.core_y2)


class HaloTileGenerator:
    """
    Generate halo tiles whose cores partition the image.

    Args:
        model_input: Size of the (square) window fed to the model. Read regions
            are padded up to this. Default 1008 for SAM3.
        halo: Border (pixels) added around each core on every side. Must satisfy
            2 * halo < model_input. Size it >= the maximum expected cell radius.
    """

    def __init__(self, model_input: int = 1008, halo: int = 128):
        if 2 * halo >= model_input:
            raise ValueError(
                f"2*halo ({2 * halo}) must be < model_input ({model_input})"
            )
        self.model_input = model_input
        self.halo = halo
        self.core_size = model_input - 2 * halo

    def get_tiles(self, image_height: int, image_width: int) -> List[HaloTile]:
        tiles: List[HaloTile] = []
        idx = 0
        # Core starts on a strict core_size grid; last core clamps to the edge.
        y_starts = list(range(0, image_height, self.core_size))
        x_starts = list(range(0, image_width, self.core_size))

        for row, cy1 in enumerate(y_starts):
            cy2 = min(cy1 + self.core_size, image_height)
            for col, cx1 in enumerate(x_starts):
                cx2 = min(cx1 + self.core_size, image_width)

                rx1 = max(0, cx1 - self.halo)
                ry1 = max(0, cy1 - self.halo)
                rx2 = min(image_width, cx2 + self.halo)
                ry2 = min(image_height, cy2 + self.halo)

                tiles.append(HaloTile(
                    idx=idx, row=row, col=col,
                    core_x1=cx1, core_y1=cy1, core_x2=cx2, core_y2=cy2,
                    read_x1=rx1, read_y1=ry1, read_x2=rx2, read_y2=ry2,
                ))
                idx += 1
        return tiles


class HaloTiledPredictor:
    """
    Run inference on large images using halo tiling + centroid ownership.

    Args:
        predict_fn: Callable (batch_tensor[B,C,H,W], text_prompt) -> list of
            (masks, scores) per image. `masks` is (N, h, w) binary (or logits >
            0); `scores` is (N,). Same contract as `create_sam3_predict_fn` in
            tiled_predictor.py, so existing adapters drop in unchanged.
        model_input: Square model input size (read window). Default 1008.
        halo: Halo border per side. Size >= max cell radius. Default 128.
        batch_size: Tiles per forward pass.
        device: Torch device.
        score_threshold: Drop predictions below this score.
        discard_border_touching: If True (default), drop any detection whose
            mask touches a read-window edge that is NOT the image edge. Such a
            detection is clipped, so the cell is fully contained -- and owned --
            by a neighbouring tile. Together with centroid-in-core this makes
            ownership unique for halo >= max cell radius.
    """

    def __init__(
        self,
        predict_fn: Callable,
        model_input: int = 1008,
        halo: int = 128,
        batch_size: int = 4,
        device: str = "cuda",
        score_threshold: float = 0.5,
        discard_border_touching: bool = True,
        nms_iou: float = 1.01,
    ):
        self.predict_fn = predict_fn
        self.tile_generator = HaloTileGenerator(model_input, halo)
        self.model_input = model_input
        self.batch_size = batch_size
        self.device = device
        self.score_threshold = score_threshold
        self.discard_border_touching = discard_border_touching
        # WITHIN-TILE duplicate suppression. Centroid ownership dedups ACROSS tiles -- it says
        # nothing about two queries firing on the SAME cell inside one tile, and until 2026-07-28
        # nothing in this class did. The single-tile path (`segment`) has always run
        # `_assemble(masks, scores, nms_iou)`; `segment_large` never passed an nms_iou at all, so
        # the tiled path ran with NO mask NMS.
        #
        # That is why the mSA operating-point sweep measured `nms_iou` as inert: on `tuning` most
        # frames exceed 1008px and go through THIS path, where the knob was not connected. It was
        # a disconnected knob, not a useless one.
        #
        # Default 1.01 = OFF, preserving the historical behaviour of every number recorded before
        # this parameter existed. Callers opt in.
        self.nms_iou = float(nms_iou)

    def predict(
        self,
        image: np.ndarray,
        text_prompt: str = "wholecell",
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Args:
            image: (H, W, C) or (C, H, W), values in [0, 1].
            text_prompt: Segmentation prompt.

        Returns:
            (H, W) int32 instance label map (0 = background, 1.. = cell IDs).
        """
        if image.ndim == 3 and image.shape[0] in (1, 2, 3, 4):
            image = np.transpose(image, (1, 2, 0))  # -> (H, W, C)

        H, W = image.shape[:2]
        tiles = self.tile_generator.get_tiles(H, W)
        logger.info(f"Image {W}x{H}: {len(tiles)} halo tiles "
                    f"(core={self.tile_generator.core_size}, halo={self.tile_generator.halo})")

        label_map = np.zeros((H, W), dtype=np.int32)
        next_label = 1

        it = range(0, len(tiles), self.batch_size)
        if show_progress:
            it = tqdm(it, desc="Halo tiles", total=(len(tiles) + self.batch_size - 1) // self.batch_size)

        for start in it:
            batch_tiles = tiles[start:start + self.batch_size]
            per_tile = self._run_batch(image, batch_tiles, text_prompt)
            for tile, (masks, scores) in zip(batch_tiles, per_tile):
                next_label = self._claim_and_paint(tile, masks, scores, label_map, next_label, H, W)

        logger.info(f"Assigned {next_label - 1} cells")
        return label_map

    def _run_batch(self, image, tiles: List[HaloTile], text_prompt):
        import torch

        # Extract read regions, pad up to model_input (bottom/right).
        windows = []
        for t in tiles:
            win = image[t.read_slice]
            if win.shape[0] < self.model_input or win.shape[1] < self.model_input:
                padded = np.zeros((self.model_input, self.model_input, win.shape[2]), dtype=win.dtype)
                padded[:win.shape[0], :win.shape[1]] = win
                win = padded
            windows.append(win)

        batch = np.stack(windows, axis=0)            # (B, H, W, C)
        batch = np.transpose(batch, (0, 3, 1, 2))    # (B, C, H, W)
        batch_tensor = torch.from_numpy(batch).float().to(self.device)

        preds = self.predict_fn(batch_tensor, text_prompt)

        out = []
        for (masks, scores) in preds:
            if isinstance(masks, torch.Tensor):
                masks = masks.cpu().numpy()
            if isinstance(scores, torch.Tensor):
                scores = scores.cpu().numpy()
            out.append((masks, scores))
        return out

    def _touches_inner_border(self, m: np.ndarray, tile: HaloTile, H: int, W: int) -> bool:
        """True if the mask touches a read edge that is not the image edge."""
        if tile.read_y1 > 0 and m[0, :].any():
            return True
        if tile.read_y2 < H and m[-1, :].any():
            return True
        if tile.read_x1 > 0 and m[:, 0].any():
            return True
        if tile.read_x2 < W and m[:, -1].any():
            return True
        return False

    def _nms_keep(self, masks, scores):
        """Indices surviving greedy mask-IoU NMS within ONE tile, highest score first.

        Mirrors `cellsam3.model._mask_nms` so the tiled and single-tile paths suppress
        duplicates by the same rule. `nms_iou >= 1.0` disables it and returns every index in
        the original order -- the pre-2026-07-28 behaviour.

        SPARSE, AND BOX-PREFILTERED, BECAUSE THE DENSE VERSION IS UNUSABLE HERE. The obvious
        implementation ANDs two full boolean rasters per pair. On a dense tile that is ~500
        detections => ~125k pairs, each touching a 1008^2 array; measured, it did ONE frame in
        26 minutes while sparse frames finished 13. Cells occupy a few hundred pixels of a
        million, so:
          * compare SORTED FLAT INDICES (np.intersect1d), cost O(area) not O(H*W);
          * skip any pair whose bounding boxes miss, which is almost all of them.
        Identical output to the dense form -- only the cost differs.
        """
        n = len(masks)
        if n == 0:
            return []
        if self.nms_iou >= 1.0 or scores is None:
            return list(range(n))

        idx, box, area = [], [], []
        for m in masks:
            m = np.asarray(m)
            if m.dtype != bool:
                m = m > 0
            ys, xs = np.nonzero(m)
            if ys.size == 0:
                idx.append(np.empty(0, np.int64))
                box.append((0, 0, -1, -1))
                area.append(0.0)
                continue
            idx.append(np.flatnonzero(m.ravel()))
            box.append((ys.min(), xs.min(), ys.max(), xs.max()))
            area.append(float(ys.size))

        order = list(np.argsort(-np.asarray(scores, dtype=np.float64)))
        keep = []
        while order:
            i = order.pop(0)
            keep.append(i)
            if not order:
                break
            y0, x0, y1, x1 = box[i]
            survivors = []
            for j in order:
                if area[i] == 0 or area[j] == 0:
                    survivors.append(j)
                    continue
                a0, b0, a1, b1 = box[j]
                if a1 < y0 or a0 > y1 or b1 < x0 or b0 > x1:
                    survivors.append(j)                    # boxes miss -> IoU is 0
                    continue
                inter = float(np.intersect1d(idx[i], idx[j], assume_unique=True).size)
                union = area[i] + area[j] - inter
                if union <= 0 or inter / union < self.nms_iou:
                    survivors.append(j)
            order = survivors
        return keep

    def _claim_and_paint(self, tile: HaloTile, masks, scores, label_map, next_label, H, W):
        """Keep masks whose centroid is in `tile`'s core; paint into label_map."""
        if masks is None or len(masks) == 0:
            return next_label

        keep_idx = self._nms_keep(masks, scores)

        for i in keep_idx:
            if scores is not None and scores[i] < self.score_threshold:
                continue

            # Mask is in read-window-local coords; crop off the padding.
            m = masks[i][:tile.read_height, :tile.read_width].astype(bool)
            if not m.any():
                continue

            # Clipped detection -> a neighbour fully contains and owns this cell.
            if self.discard_border_touching and self._touches_inner_border(m, tile, H, W):
                continue

            # Interior point (guaranteed inside the mask) -> global coords.
            lx, ly = interior_centroid(m)
            gx = tile.read_x1 + lx
            gy = tile.read_y1 + ly

            if not tile.owns_centroid(gx, gy):
                continue  # a neighbouring tile's core owns this cell

            # Paint at global coordinates. Only write into background to avoid
            # clobbering an already-claimed neighbour (cells rarely overlap).
            ys, xs = np.nonzero(m)
            gys = ys + tile.read_y1
            gxs = xs + tile.read_x1
            free = label_map[gys, gxs] == 0
            label_map[gys[free], gxs[free]] = next_label
            next_label += 1

        return next_label
