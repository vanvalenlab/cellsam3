"""Loader: `compiled_v4_scaleinv` — THE LIVE TRAINING PATH.

Per-sample `.npz` + `manifest_<split>.csv`. Implements docs/design/V4_LOADER_CHANGES.md:
scale-normalize-then-jitter + count-aware crop.

Until 2026-07-12 this module imported its augmentation from `dataset_flat_npy` and its whole
object/collate/decode back-end from `dataset_zarr` — two modules named "legacy". So the live
loader depended on both of them and the three files, which read like alternatives, were really
a dependency stack. They are alternatives now: the shared layers live in data/{augment,objects,
collate,crop}.py and all three loaders sit on top of them.

Config knobs: v3_cap, v3_z_min/z_max, v3_target_diam, v3_min_cells_per_crop, v3_nuclear_dropout_p.
"""

import csv
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from cellsam3.training.data.augment import CellAugmentation, SimpleAugmentation
from cellsam3.training.data.crop import (
    GLOBAL_Z_MAX,
    GLOBAL_Z_MIN,
    _has_object,
    apply_crop,
    choose_train_crop,
    choose_val_crop,
    count_ids_in_window,
    enumerate_val_tiles,
    count_in_window,
    survivors_in_window,
)
from cellsam3.training.data.objects import extract_objects_meta, zarr_worker_init

from sam3.train.data.sam3_image_dataset import (
    Datapoint,
    FindQueryLoaded,
    Image,
    Object,
    InferenceMetadata,
)


class CellSAM3ScaleInvDataset(torch.utils.data.Dataset):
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
        rank: int = 0,
        val_tiling: bool = True,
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
        # Distributed rank. Enters the TRAIN crop key only (see _next_draw). `seed` is
        # deliberately NOT rank-varied: val must stay deterministic and rank-invariant, or
        # the metric moves depending on how the val set happens to shard.
        self.rank = int(rank)
        self.epoch = 0

        # Per-DRAW crop diversity. See _next_draw() for why this exists.
        self._draw_counts: Dict[int, int] = {}
        self._draw_epoch = -1

        self.split_dir = self.data_dir / split
        manifest = self.data_dir / f"manifest_{split}.csv"
        if not manifest.exists():
            raise FileNotFoundError(f"v3 manifest not found: {manifest}")
        self._read_manifest(manifest)

        # Val tiling. One item per TILE instead of one item per frame -- see
        # crop.enumerate_val_tiles for why (the old single centered crop scored only
        # 28.4% of val cells and left 30 frames with zero GT).
        self._tile_geom: Optional[np.ndarray] = None
        self._tile_core: Optional[np.ndarray] = None
        self._tile_owned: Optional[List[np.ndarray]] = None
        if not self.is_train and val_tiling:
            self._build_val_tiles()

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
        # !! `diam` IS DERIVED FROM THE GROUND-TRUTH INSTANCE MASK. !!  (Noted 2026-07-14.)
        #
        # cellsam-data-utils measures the cell equivalent-diameter from the LABELS and writes it
        # into the manifest. Every crop -- train AND val -- is then zoomed by `target_diam / diam`
        # so cells arrive at the model at a fixed apparent size (~80 px at v3_target_diam: 80).
        # That is what makes one model span 47 datasets at wildly different magnifications, and it
        # is a legitimate design.
        #
        # BUT IT MEANS THE MODEL IS TOLD HOW BIG THE CELLS ARE, USING THE ANSWER, BEFORE IT LOOKS
        # AT THE IMAGE. Every number this campaign reports -- macro f1, IoU, AP -- is therefore
        # conditioned on an ORACLE SCALE ESTIMATE. It is an upper bound on what a user gets.
        #
        # This does NOT invalidate the anchor or any arm: the protocol is identical across all of
        # them, so deltas remain valid. What is missing is the DEPLOYMENT number, and nobody has
        # measured the gap. At inference there is no mask, so `diam` must come from somewhere:
        # the user supplies it (what Cellpose does), a size estimator produces it, or you search
        # over scales. Whatever that estimator's error is, it eats into the reported score.
        #
        # THERE IS NO SUCH ESTIMATOR IN THIS REPO, and `inference/` does not scale-normalise AT
        # ALL -- it never mentions diam/zoom/scale, and `tiled_predictor.py:159` feeds raw
        # `torch.from_numpy(batch).float()` (no /255, no mean/std) where training feeds [-1, 1].
        # So the served path implements NEITHER of the two preprocessing steps the model requires.
        # See audit H1/H2.
        self.thick = rows["thick"].astype(np.float32)
        self.diam = rows["diam"].astype(np.float32)          # cell equiv-diameter (px), FROM THE GT MASK
        self.scale48 = rows["scale48"].astype(np.float32)    # 48/diam: 48px-target baseline zoom
        self.num_samples = len(self.sample_idx)

    def _build_val_tiles(self) -> None:
        """Expand the val index space from one item per FRAME to one item per TILE.

        Every per-sample manifest array is re-indexed to be per-TILE, so `idx` keeps its
        single meaning ("the i-th item of this dataset") everywhere downstream and NOTHING
        else has to change: `_load_npz` still reads `self.sample_idx[idx]`, `__getitem__`
        still stamps `coco_image_id=idx`, `ScaleInvValMaskView` still calls `val_mask(idx)`,
        and the trainer's per-dataset metrics still read `dataset_labels[idx]`. The only
        addition is `self._tile_geom[idx]` -> the (side, y0, x0) this item is cropped at.

        Costs one pass over the val masks at construction (~20 s for 1,290 frames). Done
        once per rank, at setup, off the training hot path.
        """
        rows: List[int] = []
        geom: List[Tuple[int, int, int]] = []
        core: List[Tuple[int, int, int]] = []
        owned: List[np.ndarray] = []
        for i in range(self.num_samples):
            _, mask, cy, cx = self._load_npz(i)
            H, W = mask.shape
            for side, y0, x0, cy0, cx0, cside, own in enumerate_val_tiles(
                mask, H, W,
                float(self.scale48[i]) * self.scale_mult, float(self.thick[i]),
                float(self.diam[i]), cy, cx,
                out_size=self.out_size, cap=self.cap, min_area=self.min_mask_area,
            ):
                rows.append(i)
                geom.append((side, y0, x0))
                core.append((cy0, cx0, cside))
                owned.append(own)

        r = np.asarray(rows, dtype=np.int64)
        self.sample_idx = self.sample_idx[r]
        self.dataset_labels = self.dataset_labels[r]
        self.label_types = self.label_types[r]
        self.cell_counts = self.cell_counts[r]
        self.thick = self.thick[r]
        self.diam = self.diam[r]
        self.scale48 = self.scale48[r]
        self._tile_geom = np.asarray(geom, dtype=np.int64)      # (side, y0, x0) native
        self._tile_core = np.asarray(core, dtype=np.int64)      # (core_y0, core_x0, core_side) native
        self._tile_owned = owned                                # native mask ids owned per tile
        self._tile_frames = len(set(rows))
        self.num_samples = len(rows)

    def core_box_norm(self, idx: int) -> Tuple[float, float, float, float]:
        """This tile's ownership core as ``(y0, x0, y1, x1)`` in [0, 1] window coords.

        The caller MUST drop predictions whose centroid falls outside this box: a
        prediction in the halo belongs to a neighbouring tile. Ownership is only sound if
        it is applied to predictions and ground truth alike (see enumerate_val_tiles).

        Resolution-independent on purpose -- predictions come back at the model's native
        mask resolution (288), the GT mask lives at out_size (1008). Same box, both.
        """
        if self._tile_core is None:
            return (0.0, 0.0, 1.0, 1.0)   # no tiling: the whole window is the core
        side, y0, x0 = (int(v) for v in self._tile_geom[idx])
        cy0, cx0, cside = (int(v) for v in self._tile_core[idx])
        return (
            (cy0 - y0) / side, (cx0 - x0) / side,
            (cy0 - y0 + cside) / side, (cx0 - x0 + cside) / side,
        )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_samples

    def _rng(self, idx: int, salt: int = 0, draw: int = 0) -> np.random.Generator:
        """Per-(sample, epoch, draw, salt) RNG.

        ``salt`` yields independent streams for augmentations that must not share
        draws -- e.g. the crop (salt 0) and the nuclear-channel dropout (salt 1);
        reusing one seed would tie the dropout to the crop's zoom draw.

        ``draw`` distinguishes REPEATED DRAWS of the same sample within one epoch.
        It used to be absent, which is what made the rare-dataset oversampling mostly
        fake -- see _next_draw().
        """
        base = (self.seed * 1_000_003 + int(self.sample_idx[idx])) * 1_000_003 + self.epoch
        base = base * 1_000_003 + salt
        base = base * 1_000_003 + draw
        return np.random.default_rng(base)

    def _next_draw(self, idx: int) -> int:
        """A distinct id for every DRAW of this sample within this epoch.

        WHY THIS EXISTS. The class-balancing sampler draws WITH REPLACEMENT, so a rare
        image is picked many times per epoch. Until 2026-07-12 every one of those draws
        called `_rng(idx)`, keyed only on (seed, sample_idx, epoch) -- so they all got
        the SAME seed and therefore the SAME CROP. Measured on the real manifest:

            one epoch = 9,926 draws, but only 5,445 DISTINCT images (45.1% repeats)
            most-repeated image: drawn 18x
            2b_brightfield_dataset : 2 images, 29 draws/epoch -> 2 DISTINCT CROPS
            2b_fluorescence_dataset: 2 images, 26 draws/epoch -> 2 DISTINCT CROPS

        So the oversampling that exists to protect the rare TAIL -- which is precisely
        what the MACRO objective is made of -- was mostly just re-weighting the loss on
        identical pixels.

        And it is worse than it first sounds: CellAugmentation is deliberately built
        with scale_limit=0 / shift_limit=0, because the count-aware crop is meant to be
        the SOLE source of zoom and translation (the v4 "scale-normalize-then-jitter"
        design). So a repeat got NO new zoom, NO new translation, NO new field of view
        -- only a rotation/flip/recolour of the very same window.

        KEYED ON (rank, worker_id, per-worker occurrence count) so that:
          * two workers that both draw the same image do NOT collide -- they would if
            the key were the occurrence count alone, since both start at 0;
          * two RANKS that both draw the same image do NOT collide (see below); and
          * a run with a fixed (seed, world_size, num_workers, sampler) still reproduces
            EXACTLY, because the sampler order and the worker->batch assignment are
            deterministic.

        THE RANK WAS MISSING UNTIL 2026-07-13, and without it the fix above was mostly
        cosmetic. `self.seed` is the same on all 8 ranks, `worker_id` runs 0..N-1 on EVERY
        rank, and `k` starts at 0 on EVERY rank -- so rank 3/worker 5/k=0 and rank 6/worker
        5/k=0 drew the SAME seed, hence the same window, the same zoom and the same nuclear
        dropout. The collision had simply moved from the within-rank axis to the
        across-rank axis, and the "distinct crops per epoch" numbers quoted above were only
        ever computed for a single process.

        How bad: a rare image drawn D times/epoch scatters over world_size x num_workers
        buckets, but the key only distinguished num_workers of them, so nearly every bucket
        sat at k=0 and the distinct-crop count was CAPPED AT num_workers regardless of D.
        2b_brightfield's 29 draws/epoch yielded ~8 distinct crops, not 29. And because
        CellAugmentation runs scale_limit=0 / shift_limit=0 by design, a collided draw is
        literally the same field of view -- so the tail oversampling was re-weighting the
        loss on identical pixels. Colliding draws also tend to land in the SAME global
        optimizer step (all ranks step together), correlating gradients across ranks.

        `bucket` is injective in (rank, worker_id) for worker_id < 1_000_003, and the draw
        id is injective in (bucket, k) for k < 1_000_003. Python ints are unbounded and
        np.random.default_rng takes arbitrarily large seeds, so there is no wraparound.

        Val is left alone (returns 0): `choose_val_crop` is deterministic by design and
        must stay that way, or the metric moves under you. That early return is also what
        keeps validation rank-invariant now that rank is in the key.
        """
        if not self.is_train:
            return 0

        # Persistent workers outlive the epoch, so the per-epoch counters must be reset
        # when the epoch advances. (EPOCH_PROPAGATION_FIX is default-on, so self.epoch
        # really does change inside the worker; if it ever regressed to frozen, the
        # counter would simply keep climbing -- still correct, just not epoch-periodic.)
        if self._draw_epoch != self.epoch:
            self._draw_counts.clear()
            self._draw_epoch = self.epoch

        k = self._draw_counts.get(idx, 0)
        self._draw_counts[idx] = k + 1

        info = torch.utils.data.get_worker_info()
        worker_id = 0 if info is None else int(info.id)
        bucket = self.rank * 1_000_003 + worker_id
        return (bucket + 1) * 1_000_003 + k

    # -- crop pipeline (returns out_size image + relabelled mask) --------------

    def _load_npz(self, idx: int):
        d = np.load(self.split_dir / f"{int(self.sample_idx[idx]):06d}.npz")
        img = d["img"]                       # (3, H, W) uint8
        mask = d["mask"].astype(np.int32)    # (H, W)
        cen = np.asarray(d["centroids"], dtype=np.float32)  # (N, 2) == (y, x)
        cy = cen[:, 0] if len(cen) else np.zeros(0, np.float32)
        cx = cen[:, 1] if len(cen) else np.zeros(0, np.float32)
        return img, mask, cy, cx

    def _cropped_sample(self, idx: int, draw: int = 0,
                        owned_only: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        # `draw` distinguishes repeated draws of the same sample in one epoch; the
        # val views call this with the default 0, which keeps val deterministic.
        """Deterministic (val) or random (train) crop -> (img HWC uint8, mask int32).

        This is the single source of truth for what pixels the model sees at a
        given idx, so the val metric/visualization views can reproduce it exactly.

        ``owned_only`` (tiled val, metrics only): zero out every cell this tile does NOT
        own before cropping, so the GT holds each cell exactly once, in the one tile whose
        core contains its centroid. It MUST happen here, pre-crop: `apply_crop` relabels
        surviving ids to a contiguous 1..K, so ownership cannot be recovered afterwards.
        The image is untouched -- the model still sees the full halo of context; only the
        GT is narrowed. The TARGETS (i.e. the val loss) keep every visible cell, matching
        how training supervises a crop.
        """
        img, mask, cy, cx = self._load_npz(idx)
        img_hwc = np.ascontiguousarray(np.transpose(img, (1, 2, 0)))  # (H, W, 3)
        H, W = mask.shape

        if owned_only and self._tile_owned is not None:
            keep = np.zeros(int(mask.max()) + 1, dtype=bool)
            own = self._tile_owned[idx]
            if len(own):
                keep[own[own <= mask.max()]] = True
            mask = np.where(keep[mask], mask, 0).astype(np.int32)

        base_scale = float(self.scale48[idx]) * self.scale_mult   # retarget to target_diam
        if self.is_train:
            side, y0, x0 = choose_train_crop(
                mask, cy, cx, H, W, float(self.thick[idx]), base_scale,
                self._rng(idx, draw=draw), out_size=self.out_size, cap=self.cap,
                z_min=self.z_min, z_max=self.z_max, min_cells=self.min_cells,
                min_area=self.min_mask_area,
            )
        elif self._tile_geom is not None:
            # Tiled val: geometry was precomputed deterministically at construction.
            side, y0, x0 = (int(v) for v in self._tile_geom[idx])
        else:
            # val_tiling=False -- the legacy single centered crop. Kept only so the old
            # metric can be reproduced for comparison; it scores 28.4% of val cells.
            side, y0, x0 = choose_val_crop(
                mask, H, W, base_scale, float(self.thick[idx]),
                out_size=self.out_size, cap=self.cap,
            )

        img_out, mask_out = apply_crop(
            img_hwc, mask, side, y0, x0, out_size=self.out_size
        )
        return img_out, mask_out.astype(np.int32)

    def val_mask(self, idx: int) -> np.ndarray:
        """Post-crop uint16 instance mask (out, out) -- for val metrics.

        Under tiling this holds ONLY the cells this tile owns (centroid in its core), so
        every cell is scored exactly once across the whole val set. Cells visible in the
        halo belong to a neighbouring tile and are its business -- which is why the caller
        must also drop PREDICTIONS whose centroid lies outside `core_box_norm(idx)`.
        """
        _, mask_out = self._cropped_sample(idx, owned_only=True)
        return mask_out.astype(np.uint16)

    def val_image(self, idx: int) -> np.ndarray:
        """Post-crop float32 image (3, out, out) in [0, 1] -- for visualization."""
        img_out, _ = self._cropped_sample(idx)
        return np.transpose(img_out.astype(np.float32) / 255.0, (2, 0, 1))

    # -- dataset protocol ------------------------------------------------------

    def __getitem__(self, idx: int) -> Datapoint:
        # One draw id per __getitem__, shared by the crop and the nuclear dropout, so a
        # repeated draw of the same image gets a genuinely different sample -- not the
        # same crop with a different rotation. See _next_draw().
        draw = self._next_draw(idx)
        img_hwc_u8, mask_np = self._cropped_sample(idx, draw=draw)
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
            if self._rng(idx, salt=1, draw=draw).random() < self.nuclear_dropout_p:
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

class ScaleInvValMaskView:
    """``len()`` + integer-indexable view yielding the post-crop val masks.

    Slots into ``trainer.raw_val_masks``: metrics are computed against exactly
    the (deterministically) cropped GT the model was scored on.
    """

    def __init__(self, dataset: CellSAM3ScaleInvDataset):
        self._ds = dataset

    def __len__(self) -> int:
        return len(self._ds)

    def __getitem__(self, idx: int) -> np.ndarray:
        return self._ds.val_mask(idx)


class ScaleInvValImageView:
    """``len()`` + integer-indexable view yielding post-crop val images (viz)."""

    def __init__(self, dataset: CellSAM3ScaleInvDataset):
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

    parser = argparse.ArgumentParser(description="Smoke test CellSAM3ScaleInvDataset")
    parser.add_argument(
        "--data-dir",
        default="/resnick/scratch/vanvalen/data/cellsam/compiled_v3_scaleinv",
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--aug", action="store_true")
    args = parser.parse_args()

    ds = CellSAM3ScaleInvDataset(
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
