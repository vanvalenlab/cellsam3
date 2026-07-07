"""
CellSAM3 v3 Dataset: scale-invariant, count-aware on-the-fly cropping loader.

This is the training loader for the ``compiled_v3_scaleinv`` format (see
``V3_BUILD_PLAN.md``). Unlike the ``.npy`` (``dataset.py``) and zarr
(``dataset_zarr.py``) loaders -- which read images already squashed to a fixed
1008x1008 canvas at a compile-time scale -- v3 stores samples at **native
resolution** (per-sample ``.npz``) and pushes *all* scale, cropping, and
cap-enforcement into the loader:

    compiled_v3_scaleinv/
        <split>/<idx:06d>.npz    img (uint8 3,H,W), mask (uint16 H,W),
                                 centroids (float32 N,2 == (y, x))
        manifest_<split>.csv     idx, dataset, label_type, cell_count, thick,
                                 native_h, native_w

Per training sample the loader does a **count-aware random-resized-crop**:
draw a zoom from the scale-invariance range (clamped per-sample by a
thickness floor ``z_min = 8 / thick`` so elongated cells keep >= ~8 px of
process width on zoom-out), take a crop, count the cells whose centroid falls
in the window in O(N) via the stored centroids, and if the count exceeds the
model's **256-cell cap** shrink the window (zoom in) and retry. The crop is
resized to 1008 (bilinear image / nearest mask), **every cell intersecting the
window is kept** (border-truncated cells included -- no partial dropping, so
visible cell pixels never become background), and ids are relabelled contiguous.
The cap is therefore enforced on the true object count (cells intersecting the
window), not on centroid-in-window count.

Validation is **deterministic**: a centered zoom=1 crop (native scale, padded
if the frame is smaller than 1008), with a deterministic centered zoom-in only
if the centered window itself exceeds the cap.

The output is a SAM3 ``Datapoint`` **identical** to ``CellSAM3ZarrDataset``
(``segment_format="instance_map"``): the object back-end
(``extract_objects_meta`` -> per-object pixel ids + the whole instance map ->
GPU one-hot) and the collate/decode path (``collate_fn_api_onehot`` /
``decode_rle_targets``) are reused unchanged, so the loss path needs no edits.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import cv2
import torch

# Reuse augmentation + the whole object/collate/decode back-end.
from dataset import SimpleAugmentation, CellAugmentation  # noqa: F401
from dataset_zarr import (  # noqa: F401
    extract_objects_meta,
    zarr_worker_init,
    collate_fn_api_onehot,
    collate_fn_api_rle,
    decode_rle_targets,
)

# SAM3 datapoint scaffolding (same types the zarr loader packs into).
from sam3.train.data.sam3_image_dataset import (
    Datapoint,
    FindQueryLoaded,
    Image,
    Object,
    InferenceMetadata,
)


# =============================================================================
# Crop geometry (pure functions, shared by train + val so val is reproducible)
# =============================================================================

# Scale-normalize-then-jitter (V4_LOADER_CHANGES.md). Per-sample zoom =
# scale48 * LogUniform(GLOBAL_Z_MIN, GLOBAL_Z_MAX), where scale48 = 48/diam
# (precomputed in the manifest) normalizes cells to a 48px target diameter.
# GLOBAL_Z_MIN/MAX are the JITTER multipliers around that baseline, NOT absolute
# zoom bounds: 0.5-2.0 keeps apparent diameter in ~[24, 96]px (>= SAM patch floor).
GLOBAL_Z_MIN = 0.5           # jitter low  -> ~24px apparent diameter
GLOBAL_Z_MAX = 2.0           # jitter high -> ~96px apparent diameter
THICK_FLOOR_PX = 8.0         # keep >= this many px of process width on zoom-out
MIN_CROP_SIDE = 64           # never crop below this many native px
MAX_CROP_RETRIES = 16        # cap-enforcement shrink iterations
MAX_EMPTY_RETRIES = 8        # resamples to avoid an all-background (empty) crop


def count_in_window(cy: np.ndarray, cx: np.ndarray,
                    y0: float, x0: float, side: float) -> int:
    """Number of centroids whose (y, x) falls in [y0, y0+side) x [x0, x0+side).

    O(N) over the stored centroids. No longer used for cap enforcement (we keep
    ALL cells that intersect the window, not just centroid-in ones), but retained
    as a cheap density probe / for tests.
    """
    return int(np.count_nonzero(
        (cy >= y0) & (cy < y0 + side) & (cx >= x0) & (cx < x0 + side)
    ))


def count_ids_in_window(mask: np.ndarray, y0: int, x0: int, side: int,
                        H: int, W: int) -> int:
    """Number of DISTINCT cell ids that have >=1 pixel in the window.

    This is the true post-crop object count (we keep every cell intersecting the
    window, including border-truncated ones), so the 256 cap is enforced on this
    rather than on centroid-in-window count. Windows may extend past the frame
    (padding) -- only the in-frame overlap can contain ids. O(window px) via a
    bincount; a few candidate windows are tested per sample.
    """
    iy0, ix0 = max(0, y0), max(0, x0)
    iy1, ix1 = min(H, y0 + side), min(W, x0 + side)
    if iy1 <= iy0 or ix1 <= ix0:
        return 0
    sub = mask[iy0:iy1, ix0:ix1]
    mx = int(sub.max())
    if mx == 0:
        return 0
    return int(np.count_nonzero(np.bincount(sub.reshape(-1), minlength=mx + 1)[1:]))


def survivors_in_window(mask: np.ndarray, y0: int, x0: int, side: int,
                        H: int, W: int, scale: float, min_area: int) -> int:
    """Number of cells that survive as OBJECTS: in-window and final area >= min_area.

    A cell's final (post-resize) area is ``in_window_px * scale**2`` where
    ``scale = out_size / side``. This matches ``min_mask_area`` applied by
    ``extract_objects_meta`` on the resized mask, so it counts exactly the cells
    that will become training objects -- unlike :func:`count_ids_in_window`, which
    counts every intersecting cell (a heavily zoomed-out cell may intersect yet
    fall below ``min_area`` and be dropped).
    """
    iy0, ix0 = max(0, y0), max(0, x0)
    iy1, ix1 = min(H, y0 + side), min(W, x0 + side)
    if iy1 <= iy0 or ix1 <= ix0:
        return 0
    sub = mask[iy0:iy1, ix0:ix1]
    mx = int(sub.max())
    if mx == 0:
        return 0
    thr_px = max(1, int(np.ceil(min_area / (scale * scale))))  # native px -> final >= min_area
    counts = np.bincount(sub.reshape(-1), minlength=mx + 1)
    counts[0] = 0
    return int(np.count_nonzero(counts >= thr_px))


def _has_object(mask: np.ndarray, min_area: int) -> bool:
    """True if the mask has at least one cell with >= ``min_area`` pixels."""
    if mask.size == 0:
        return False
    mx = int(mask.max())
    if mx == 0:
        return False
    counts = np.bincount(mask.reshape(-1), minlength=mx + 1)
    counts[0] = 0
    return bool((counts >= min_area).any())


def _place_and_cap(mask: np.ndarray, cy: np.ndarray, cx: np.ndarray,
                   H: int, W: int, z0: float, rng: np.random.Generator,
                   out_size: int, cap: int, anchor: Optional[int] = None,
                   ) -> Tuple[int, int, int, int]:
    """Place a window at zoom ``z0`` and zoom in until <= cap cells intersect it.

    Returns ``(side, y0, x0, n)`` where ``n`` is the true object count (cells
    intersecting the window). If ``anchor`` is given, the window is centered on
    that cell (guarantees the cell stays in-window through the cap shrink);
    otherwise the location is random. Terminates because the count is
    non-increasing as the window shrinks.
    """
    z = z0
    for _ in range(MAX_CROP_RETRIES):
        side = int(max(MIN_CROP_SIDE, round(out_size / z)))
        if anchor is None:
            y0 = int(rng.integers(0, H - side + 1)) if side <= H else -((side - H) // 2)
            x0 = int(rng.integers(0, W - side + 1)) if side <= W else -((side - W) // 2)
        else:
            y0 = int(round(cy[anchor] - side / 2))
            x0 = int(round(cx[anchor] - side / 2))
        n = count_ids_in_window(mask, y0, x0, side, H, W)
        if n <= cap:
            return side, y0, x0, n
        z *= 1.4  # zoom in and retry

    # Cap still not met: shrink centered on a cell until it is.
    N = len(cy)
    if N == 0:
        side = min(out_size, H, W)
        return side, (H - side) // 2, (W - side) // 2, 0
    a = anchor if anchor is not None else int(rng.integers(0, N))
    side = int(max(MIN_CROP_SIDE, round(out_size / z)))
    for _ in range(MAX_CROP_RETRIES):
        y0 = int(round(cy[a] - side / 2))
        x0 = int(round(cx[a] - side / 2))
        n = count_ids_in_window(mask, y0, x0, side, H, W)
        if n <= cap or side <= MIN_CROP_SIDE:
            return side, y0, x0, n
        side = max(MIN_CROP_SIDE, int(side * 0.8))
    y0, x0 = int(round(cy[a] - side / 2)), int(round(cx[a] - side / 2))
    return side, y0, x0, count_ids_in_window(mask, y0, x0, side, H, W)


def choose_train_crop(mask: np.ndarray, cy: np.ndarray, cx: np.ndarray,
                      H: int, W: int, thick: float, scale48: float,
                      rng: np.random.Generator,
                      out_size: int = 1008, cap: int = 256,
                      z_min: float = GLOBAL_Z_MIN, z_max: float = GLOBAL_Z_MAX,
                      min_cells: int = 1, min_area: int = 100,
                      ) -> Tuple[int, int, int]:
    """Pick a count-aware random-resized-crop: returns (crop_side, y0, x0).

    Scale-normalize-then-jitter (V4_LOADER_CHANGES.md): the baseline zoom is
    ``scale48`` (= 48/diam, normalizing cells to a 48px target diameter),
    multiplied by a log-uniform jitter in ``[z_min, z_max]`` (0.5-2.0). The
    zoom-OUT is clamped to ``>= 8/thick`` so thin/elongated cells keep >= 8px of
    process width. Every cell intersecting the window is kept (border-truncated
    included), and if that true count exceeds ``cap`` the window zooms in until
    it fits.

    **Empty-crop guard:** a crop can hold zero *objects* two ways -- a zoomed-in
    window landing on background (no cell intersects), or a zoomed-out window
    shrinking its cells below ``min_area``. Both are counted by
    :func:`survivors_in_window` (in-window AND final area >= min_area). We
    resample the (zoom, location) up to ``MAX_EMPTY_RETRIES`` times, return the
    first crop with ``>= min_cells`` survivors, and keep the best seen. If none
    reaches ``min_cells`` but the frame has cells, a final crop is anchored on a
    random cell and zoomed in until that cell clears ``min_area`` -- so a train
    crop is **never all-background whenever the frame contains any cell**.
    (Genuinely sparse frames may still yield fewer than ``min_cells``: best-effort.)
    """
    zoom_floor = THICK_FLOOR_PX / max(float(thick), 1e-3)   # min zoom (thin-cell guard)
    base = float(scale48)                                   # 48px-diameter baseline
    lo_zoom = max(base * z_min, zoom_floor)                 # most zoomed-out this sample

    best: Optional[Tuple[int, int, int, int]] = None  # (n_survivors, side, y0, x0)
    for _ in range(MAX_EMPTY_RETRIES):
        jitter = float(np.exp(rng.uniform(np.log(z_min), np.log(z_max))))
        z = max(base * jitter, zoom_floor)
        side, y0, x0, _ = _place_and_cap(mask, cy, cx, H, W, z, rng, out_size, cap)
        n = survivors_in_window(mask, y0, x0, side, H, W, out_size / side, min_area)
        if best is None or n > best[0]:
            best = (n, side, y0, x0)
        if n >= min_cells:
            return side, y0, x0

    # Best-effort exhausted. If still short but the frame has cells, anchor on a
    # random cell and zoom in until it survives min_area (guaranteed non-empty:
    # at MIN_CROP_SIDE the upscale is ~15x so any cell clears min_area).
    if best[0] < min_cells and len(cy) > 0:
        a = int(rng.integers(0, len(cy)))
        side = int(max(MIN_CROP_SIDE, round(out_size / max(1.0, lo_zoom))))
        for _ in range(MAX_CROP_RETRIES):
            y0 = int(round(cy[a] - side / 2))
            x0 = int(round(cx[a] - side / 2))
            if count_ids_in_window(mask, y0, x0, side, H, W) <= cap:
                n = survivors_in_window(mask, y0, x0, side, H, W, out_size / side, min_area)
                if n >= 1:
                    return side, y0, x0
            if side <= MIN_CROP_SIDE:
                break
            side = max(MIN_CROP_SIDE, int(side * 0.8))
    return best[1], best[2], best[3]


def choose_val_crop(mask: np.ndarray, H: int, W: int,
                    scale48: float, thick: float,
                    out_size: int = 1008, cap: int = 256,
                    ) -> Tuple[int, int, int]:
    """Deterministic scale-normalized centered crop at ``zoom = scale48`` (no jitter).

    Matches training's 48px-diameter baseline so train/val see cells at the same
    apparent size (V4_LOADER_CHANGES.md). Zoom-out is clamped to ``>= 8/thick``.
    If more than ``cap`` cells intersect the centered window, shrink it centered
    (deterministic) so validation respects the model's query cap.
    """
    zoom = max(float(scale48), THICK_FLOOR_PX / max(float(thick), 1e-3))
    side = int(max(MIN_CROP_SIDE, round(out_size / zoom)))
    for _ in range(MAX_CROP_RETRIES):
        y0 = (H - side) // 2
        x0 = (W - side) // 2
        if count_ids_in_window(mask, y0, x0, side, H, W) <= cap or side <= MIN_CROP_SIDE:
            return side, y0, x0
        side = max(MIN_CROP_SIDE, int(side * 0.85))
    return side, (H - side) // 2, (W - side) // 2


def apply_crop(img_hwc: np.ndarray, mask: np.ndarray,
               side: int, y0: int, x0: int, out_size: int = 1008,
               ) -> Tuple[np.ndarray, np.ndarray]:
    """Crop (with zero-padding for out-of-frame windows), resize, and relabel.

    **Keeps every cell with >=1 pixel in the window**, including border-truncated
    ones -- a clipped cell's visible pixels stay labelled so they never become
    background (false negatives). No centroid/partial filtering. Surviving ids are
    relabelled contiguous ``1..K``; the 256 cap is enforced upstream on the true
    object count (:func:`count_ids_in_window`), so ``K <= cap``.

    Args:
        img_hwc: (H, W, 3) uint8 native image.
        mask:    (H, W) int instance mask, ids contiguous ``1..N``.
        side:    crop side in native px (may exceed the frame -> padded).
        y0, x0:  top-left of the window in native px (may be negative -> padded).
        out_size: resize target (square).

    Returns:
        (img_out (out, out, 3) uint8, mask_out (out, out) uint16).
    """
    H, W = mask.shape
    # Zero canvas at crop resolution; blit the in-frame overlap into it (handles
    # negative offsets and side > frame in one shot).
    img_c = np.zeros((side, side, img_hwc.shape[2]), dtype=img_hwc.dtype)
    mask_c = np.zeros((side, side), dtype=mask.dtype)
    iy0, ix0 = max(0, y0), max(0, x0)
    iy1, ix1 = min(H, y0 + side), min(W, x0 + side)
    if iy1 > iy0 and ix1 > ix0:
        dy, dx = iy0 - y0, ix0 - x0
        img_c[dy:dy + (iy1 - iy0), dx:dx + (ix1 - ix0)] = img_hwc[iy0:iy1, ix0:ix1]
        mask_c[dy:dy + (iy1 - iy0), dx:dx + (ix1 - ix0)] = mask[iy0:iy1, ix0:ix1]

    # Resize to model input (linear image, nearest mask to preserve ids).
    if side != out_size:
        img_c = cv2.resize(img_c, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
        mask_c = cv2.resize(mask_c, (out_size, out_size), interpolation=cv2.INTER_NEAREST)

    # Relabel every id present in the resized window contiguous 1..K (present ids
    # only -> guarantees contiguity even if a cell vanishes under nearest-resize).
    mx = int(mask_c.max())
    uniq = np.unique(mask_c)
    uniq = uniq[uniq > 0]
    remap = np.zeros(mx + 1, dtype=mask.dtype)
    remap[uniq] = np.arange(1, len(uniq) + 1, dtype=mask.dtype)
    return img_c, remap[mask_c]


# =============================================================================
# Dataset
# =============================================================================

class CellSAM3V3Dataset(torch.utils.data.Dataset):
    """Scale-invariant, count-aware crop dataset for ``compiled_v3_scaleinv``.

    Drop-in for ``CellSAM3ZarrDataset`` at the ``Datapoint`` level: emits the
    ``instance_map`` object representation and is consumed by
    ``collate_fn_api_onehot`` + ``decode_rle_targets`` unchanged.

    Args:
        data_dir: ``compiled_v3_scaleinv`` root (holds ``manifest_<split>.csv``
            and ``<split>/``).
        split: "train" | "val" | "test".
        text_prompt: fallback query text when ``use_label_types=False``.
        use_label_types: use the manifest ``label_type`` ("wholecell"/"nuclear")
            as the query text.
        max_objects_per_image / min_mask_area: object filters (post-crop).
        image_size: model input (square); source is native, always resized here.
        apply_augmentation / augmentation_type: geometric+photometric aug (train).
        cap: per-crop cell cap (256; the model has 384 query slots).
        z_min / z_max: scale-invariance zoom range (train).
        min_cells: empty-crop guard (train) -- resample the crop until it holds
            at least this many cells; a train crop is never all-background when
            the frame contains any cell. Best-effort for genuinely sparse frames.
        nuclear_dropout_p: prob. of zeroing the auxiliary nuclear channel for
            **wholecell** samples only (never for nuclear tasks / the primary
            channel). 0 disables.
        nuclear_channel: channel index of the nuclear signal (default 1; layout
            is [reserved, nuclear, wholecell]).
        seed: base RNG seed (mixed with idx + epoch for per-sample determinism).
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        text_prompt: str = "wholecell",
        use_label_types: bool = False,
        max_objects_per_image: int = 256,
        min_mask_area: int = 100,
        image_size: Tuple[int, int] = (1008, 1008),
        apply_augmentation: bool = False,
        augmentation_type: str = "advanced",
        cap: int = 256,
        z_min: float = GLOBAL_Z_MIN,
        z_max: float = GLOBAL_Z_MAX,
        target_diam: float = 48.0,
        min_cells: int = 1,
        nuclear_dropout_p: float = 0.0,
        nuclear_channel: int = 1,
        norm_mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        norm_std: Tuple[float, float, float] = (0.5, 0.5, 0.5),
        seed: int = 0,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.text_prompt = text_prompt
        self.use_label_types = use_label_types
        self.max_objects_per_image = max_objects_per_image
        self.min_mask_area = min_mask_area
        if tuple(image_size)[0] != tuple(image_size)[1]:
            raise ValueError(f"v3 loader expects a square image_size, got {image_size}")
        self.out_size = int(image_size[0])
        self.is_train = split == "train"
        self.cap = cap
        self.z_min = z_min
        self.z_max = z_max
        # scale48 (manifest) = 48/diam; multiply by target_diam/48 to retarget the
        # normalized apparent diameter (e.g. 80px zooms in 1.67x vs the 48px default).
        self.scale_mult = float(target_diam) / 48.0
        self.min_cells = min_cells
        self.nuclear_dropout_p = nuclear_dropout_p
        self.nuclear_channel = nuclear_channel
        self.seed = seed
        self.epoch = 0

        self.split_dir = self.data_dir / split
        manifest = self.data_dir / f"manifest_{split}.csv"
        if not manifest.exists():
            raise FileNotFoundError(f"v3 manifest not found: {manifest}")
        self._read_manifest(manifest)

        # Augmentation (train only). Applied post-crop at out_size.
        self.augmentation = None
        if apply_augmentation:
            self.augmentation = (
                # scale_limit=0 AND shift_limit=0: the count-aware resized-crop in
                # choose_train_crop is the single source of both random zoom and
                # translation (V4_LOADER_CHANGES.md §2). Rotation/flips and the
                # per-channel photometric stack stay on.
                CellAugmentation(scale_limit=0.0, shift_limit=0.0) if augmentation_type == "advanced"
                else SimpleAugmentation()
            )

        self.norm_mean = torch.tensor(norm_mean, dtype=torch.float32).view(3, 1, 1)
        self.norm_std = torch.tensor(norm_std, dtype=torch.float32).view(3, 1, 1)

    # -- manifest --------------------------------------------------------------

    def _read_manifest(self, path: Path) -> None:
        """Load manifest columns as arrays (idx, dataset, label_type, thick)."""
        rows = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
        rows = np.atleast_1d(rows)
        self.sample_idx = rows["idx"].astype(np.int64)
        self.dataset_labels = rows["dataset"].astype(str)
        self.label_types = rows["label_type"].astype(str)
        self.cell_counts = rows["cell_count"].astype(np.int64)
        self.thick = rows["thick"].astype(np.float32)
        self.diam = rows["diam"].astype(np.float32)          # cell equiv-diameter (px)
        self.scale48 = rows["scale48"].astype(np.float32)    # 48/diam: 48px-target baseline zoom
        self.num_samples = len(self.sample_idx)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_samples

    def _rng(self, idx: int, salt: int = 0) -> np.random.Generator:
        """Per-(sample, epoch, salt) RNG so a worker restart is reproducible.

        ``salt`` yields independent streams for augmentations that must not share
        draws -- e.g. the crop (salt 0) and the nuclear-channel dropout (salt 1);
        reusing one seed would tie the dropout to the crop's zoom draw.
        """
        base = (self.seed * 1_000_003 + int(self.sample_idx[idx])) * 1_000_003 + self.epoch
        return np.random.default_rng(base * 1_000_003 + salt)

    # -- crop pipeline (returns out_size image + relabelled mask) --------------

    def _load_npz(self, idx: int):
        d = np.load(self.split_dir / f"{int(self.sample_idx[idx]):06d}.npz")
        img = d["img"]                       # (3, H, W) uint8
        mask = d["mask"].astype(np.int32)    # (H, W)
        cen = np.asarray(d["centroids"], dtype=np.float32)  # (N, 2) == (y, x)
        cy = cen[:, 0] if len(cen) else np.zeros(0, np.float32)
        cx = cen[:, 1] if len(cen) else np.zeros(0, np.float32)
        return img, mask, cy, cx

    def _cropped_sample(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Deterministic (val) or random (train) crop -> (img HWC uint8, mask int32).

        This is the single source of truth for what pixels the model sees at a
        given idx, so the val metric/visualization views can reproduce it exactly.
        """
        img, mask, cy, cx = self._load_npz(idx)
        img_hwc = np.ascontiguousarray(np.transpose(img, (1, 2, 0)))  # (H, W, 3)
        H, W = mask.shape

        base_scale = float(self.scale48[idx]) * self.scale_mult   # retarget to target_diam
        if self.is_train:
            side, y0, x0 = choose_train_crop(
                mask, cy, cx, H, W, float(self.thick[idx]), base_scale,
                self._rng(idx), out_size=self.out_size, cap=self.cap,
                z_min=self.z_min, z_max=self.z_max, min_cells=self.min_cells,
                min_area=self.min_mask_area,
            )
        else:
            side, y0, x0 = choose_val_crop(
                mask, H, W, base_scale, float(self.thick[idx]),
                out_size=self.out_size, cap=self.cap,
            )

        img_out, mask_out = apply_crop(
            img_hwc, mask, side, y0, x0, out_size=self.out_size
        )
        return img_out, mask_out.astype(np.int32)

    def val_mask(self, idx: int) -> np.ndarray:
        """Post-crop uint16 instance mask (out, out) -- for val metrics."""
        _, mask_out = self._cropped_sample(idx)
        return mask_out.astype(np.uint16)

    def val_image(self, idx: int) -> np.ndarray:
        """Post-crop float32 image (3, out, out) in [0, 1] -- for visualization."""
        img_out, _ = self._cropped_sample(idx)
        return np.transpose(img_out.astype(np.float32) / 255.0, (2, 0, 1))

    # -- dataset protocol ------------------------------------------------------

    def __getitem__(self, idx: int) -> Datapoint:
        img_hwc_u8, mask_np = self._cropped_sample(idx)
        label_type = self.label_types[idx]

        image_np = img_hwc_u8.astype(np.float32) / 255.0  # (H, W, 3) [0, 1]

        # Augment (geometric + photometric) on HWC + mask. Geometric transforms
        # (shift/scale/rotate) can push a lone cell out of frame on sparse
        # samples -- if augmentation would empty an otherwise non-empty crop,
        # keep the un-augmented crop so the model is never fed all-background.
        if self.augmentation is not None:
            aug_img, aug_mask = self.augmentation(image_np, mask_np)
            aug_mask = aug_mask.astype(np.int32)
            if _has_object(aug_mask, self.min_mask_area) or not _has_object(
                mask_np.astype(np.int32), self.min_mask_area
            ):
                image_np, mask_np = aug_img, aug_mask
            else:
                mask_np = mask_np.astype(np.int32)

        # Asymmetric nuclear-channel dropout: only for wholecell tasks, only the
        # auxiliary nuclear channel -- never the channel the label depends on.
        if (self.augmentation is not None and self.nuclear_dropout_p > 0.0
                and label_type == "wholecell"):
            if self._rng(idx, salt=1).random() < self.nuclear_dropout_p:
                image_np = image_np.copy()
                image_np[..., self.nuclear_channel] = 0.0

        # To CHW tensor + SAM3 normalization ([0,1] -> [-1,1] at 0.5/0.5).
        image_chw = np.ascontiguousarray(np.transpose(image_np, (2, 0, 1)))
        image_tensor = torch.from_numpy(image_chw)
        image_tensor = (image_tensor - self.norm_mean) / self.norm_std

        text_prompt = label_type if self.use_label_types else self.text_prompt

        # Object back-end: instance_map representation (GPU one-hot downstream).
        sam3_objects: List[Object] = []
        for list_idx, (bbox, area, pixel_id) in enumerate(
            extract_objects_meta(mask_np, self.min_mask_area, self.max_objects_per_image)
        ):
            obj = Object(
                bbox=torch.from_numpy(bbox),
                area=area,
                segment=None,  # rebuilt on GPU from the instance map + pixel id
                object_id=list_idx,
                frame_index=0,
                is_crowd=False,
            )
            obj._pixel_id = int(pixel_id)
            sam3_objects.append(obj)

        Himg, Wimg = image_tensor.shape[1:]
        sam3_image = Image(data=image_tensor, objects=sam3_objects, size=(Himg, Wimg))
        # Whole instance map for the GPU one-hot (read by collate_fn_api_onehot).
        sam3_image._instance_map = torch.from_numpy(np.ascontiguousarray(mask_np))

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
                original_size=(Himg, Wimg),
                object_id=-1,
                frame_index=0,
            ),
        )
        return Datapoint(find_queries=[find_query], images=[sam3_image])

    def get_loader(self, epoch: Optional[int] = None):
        if epoch is not None:
            self.set_epoch(epoch)
        return self


# =============================================================================
# Val metric/visualization views (reproduce the deterministic val crop)
# =============================================================================

class V3ValMaskView:
    """``len()`` + integer-indexable view yielding the post-crop val masks.

    Slots into ``trainer.raw_val_masks``: metrics are computed against exactly
    the (deterministically) cropped GT the model was scored on.
    """

    def __init__(self, dataset: CellSAM3V3Dataset):
        self._ds = dataset

    def __len__(self) -> int:
        return len(self._ds)

    def __getitem__(self, idx: int) -> np.ndarray:
        return self._ds.val_mask(idx)


class V3ValImageView:
    """``len()`` + integer-indexable view yielding post-crop val images (viz)."""

    def __init__(self, dataset: CellSAM3V3Dataset):
        self._ds = dataset

    def __len__(self) -> int:
        return len(self._ds)

    def __getitem__(self, idx: int) -> np.ndarray:
        return self._ds.val_image(idx)


# =============================================================================
# Smoke test
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Smoke test CellSAM3V3Dataset")
    parser.add_argument(
        "--data-dir",
        default="/resnick/scratch/vanvalen/data/cellsam/compiled_v3_scaleinv",
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--aug", action="store_true")
    args = parser.parse_args()

    ds = CellSAM3V3Dataset(
        data_dir=args.data_dir,
        split=args.split,
        use_label_types=True,
        apply_augmentation=args.aug,
        nuclear_dropout_p=0.4 if args.aug else 0.0,
    )
    print(f"v3 dataset: {len(ds)} samples | split={args.split} | out={ds.out_size}")

    over = 0
    for i in range(min(args.n, len(ds))):
        dp = ds[i]
        img = dp.images[0]
        n_obj = len(img.objects)
        over += int(n_obj > ds.cap)
        assert img.data.shape[1:] == (ds.out_size, ds.out_size)
        assert img._instance_map.shape == (ds.out_size, ds.out_size)
        print(f"  [{i}] {ds.dataset_labels[i]:24s} manifest_count={ds.cell_counts[i]:5d} "
              f"-> kept={n_obj:4d}  img{tuple(img.data.shape)} "
              f"range[{img.data.min():.2f},{img.data.max():.2f}] q={dp.find_queries[0].query_text!r}")

    print(f"\n{over} samples exceeded cap={ds.cap} (must be 0). Smoke test passed.")
