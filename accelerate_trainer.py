"""
CellSAM3 Accelerate Trainer

A clean, standalone trainer using HuggingFace Accelerate for distributed training.
Combines the simplicity of simple_trainer.py with stability fixes from cellsam3_trainer.py.

Key features:
- HuggingFace Accelerate for DDP, AMP, and gradient accumulation
- Decoder coordinate cache clearing for multi-GPU compatibility
- Prediction sanitization to prevent NaN cascades
- Gradient health monitoring
- Supports both simple YAML configs and Hydra configs
"""

import os
import sys
import yaml
import math
import random
import logging
import contextlib
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed, gather_object
import numpy as np
import cv2
from omegaconf import OmegaConf, DictConfig
from hydra.utils import instantiate
from tqdm import tqdm

# SAM3 imports
from sam3.model_builder import build_sam3_image_model
from sam3.train.data.collator import collate_fn_api
from sam3.train.loss.loss_fns import CORE_LOSS_KEY
from sam3.model.utils.misc import copy_data_to_device

# Local imports
from dataset import CellSAM3Dataset
from dataset_zarr import (
    CellSAM3ZarrDataset,
    collate_fn_api_rle,
    collate_fn_api_onehot,
    decode_rle_targets,
    zarr_worker_init,
)
from dataset_v3 import (
    CellSAM3V3Dataset,
    V3ValMaskView,
    V3ValImageView,
)
from metrics import CellMetrics

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# v2 helpers: layer-wise ViT LR decay, per-dataset weighted sampling.
# Pure-logic functions kept module-level so they're unit-testable without a GPU.
# ============================================================================
import re as _re


def _vit_layer_id(name: str, num_blocks: int) -> int:
    """Map a ViT-trunk param name to a layer id in [0, num_blocks+1].

    0 = patch/pos/cls embeddings (deepest decay), i+1 = transformer block i,
    num_blocks+1 = post-trunk (norm/etc., gets the base lr). Standard BEiT/timm
    layer-wise-decay assignment.
    """
    if ('patch_embed' in name or 'pos_embed' in name or 'cls_token' in name
            or 'pos_enc' in name or 'pe_layer' in name):
        return 0
    m = _re.search(r'\.blocks\.(\d+)\.', name)
    if m is not None:
        return int(m.group(1)) + 1
    return num_blocks + 1


def _build_vit_param_groups(named_params, base_lr, layer_decay):
    """Build optimizer param group(s) for the ViT trunk.

    layer_decay >= 1.0 (or no blocks found) -> a single group at base_lr.
    Otherwise -> one group per layer id with lr = base_lr * layer_decay^(L-id),
    where L = num_layers-1, so the post-trunk layer gets base_lr and the
    embeddings get base_lr * layer_decay^L (smallest).
    """
    if not named_params:
        return []
    block_ids = [
        int(m.group(1))
        for n, _ in named_params
        for m in [_re.search(r'\.blocks\.(\d+)\.', n)] if m
    ]
    num_blocks = (max(block_ids) + 1) if block_ids else 0

    if layer_decay is None or layer_decay >= 1.0 or num_blocks == 0:
        return [{'params': [p for _, p in named_params], 'lr': base_lr, 'name': 'vit_trunk'}]

    num_layers = num_blocks + 1  # layer ids span 0 .. num_blocks+1
    buckets = {}
    for name, p in named_params:
        lid = _vit_layer_id(name, num_blocks)
        buckets.setdefault(lid, []).append(p)

    groups = []
    for lid in sorted(buckets):
        scale = layer_decay ** (num_layers - lid)
        groups.append({
            'params': buckets[lid],
            'lr': base_lr * scale,
            'name': f'vit_trunk.L{lid}',
        })
    return groups


def _inverse_sqrt_lr_lambda(warmup_steps, timescale, cooldown_steps, total_steps):
    """SAM3 InverseSquareRootParamScheduler as a LambdaLR multiplier factory.

    warmup (linear 0->1) -> 1/sqrt((step+timescale-warmup)/timescale) decay ->
    linear cooldown (->0) over the final cooldown_steps. The returned multiplier
    scales each param group's own base lr.
    """
    warmup_steps = max(1, int(warmup_steps))
    timescale = int(timescale) or warmup_steps
    cooldown_steps = int(cooldown_steps)
    shift = timescale - warmup_steps

    def lr_lambda(current_step):
        m = 1.0
        if current_step > warmup_steps:
            m = m / math.sqrt((current_step + shift) / float(timescale))
        if warmup_steps > 0:
            m = m * min(1.0, current_step / float(warmup_steps))
        if cooldown_steps > 0:
            m = m * min(1.0, (total_steps - current_step) / float(cooldown_steps))
        return max(0.0, m)

    return lr_lambda


def compute_dataset_sample_weights(
    dataset_labels,
    scheme="sqrt_tempered",
    temperature=0.5,
    basis="cell_count",
    cell_counts=None,
):
    """Per-sample sampling weights to rebalance datasets, + an audit summary.

    target per-dataset sampling fraction q_d ∝ (natural_frac_d) ** temperature;
    natural_frac_d is the dataset's share of total cells (basis="cell_count") or
    of images (basis="image_count"). Per-image weight = q_d / n_images_d (uniform
    within a dataset). temperature 1 -> natural, 0 -> equal across datasets,
    0.5 -> sqrt-tempered. Returns (weights float64[N], summary dict).
    """
    labels = np.asarray([str(x) for x in dataset_labels])
    n = len(labels)
    uniq, inv = np.unique(labels, return_inverse=True)

    n_images = np.array([(labels == d).sum() for d in uniq], dtype=np.float64)
    if basis == "cell_count":
        if cell_counts is None:
            raise ValueError("dataset_weighting_basis='cell_count' requires cell_counts")
        cc = np.asarray(cell_counts, dtype=np.float64)
        mass = np.array([cc[labels == d].sum() for d in uniq], dtype=np.float64)
    elif basis == "image_count":
        mass = n_images.copy()
    else:
        raise ValueError(f"unknown basis: {basis}")

    natural_frac = mass / mass.sum()
    q = natural_frac ** float(temperature)
    q = q / q.sum()                         # target per-dataset sampling fraction
    per_image_w = q / n_images              # uniform within dataset
    weights = per_image_w[inv]
    weights = weights / weights.sum() * n   # mean weight ~1 (cosmetic)

    order = np.argsort(-natural_frac)
    summary = {
        "num_datasets": int(len(uniq)),
        "temperature": float(temperature),
        "basis": basis,
        "per_dataset": [
            {
                "dataset": str(uniq[i]),
                "natural_frac": float(natural_frac[i]),
                "target_frac": float(q[i]),
                "n_images": int(n_images[i]),
            }
            for i in order
        ],
    }
    return weights.astype(np.float64), summary


class EpochSeededWeightedSampler(torch.utils.data.WeightedRandomSampler):
    """WeightedRandomSampler whose RNG reseeds per epoch via set_epoch().

    Mirrors how DistributedSampler.set_epoch is called in the train loop, so
    each epoch draws a fresh weighted ordering. Accelerate shards the resulting
    index stream across ranks the same way it shards the default RandomSampler.
    """

    def __init__(self, weights, num_samples, base_seed=0, replacement=True):
        super().__init__(weights, num_samples, replacement=replacement)
        self.base_seed = int(base_seed)
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.base_seed + self.epoch)
        rand = torch.multinomial(
            self.weights, self.num_samples, self.replacement, generator=g
        )
        return iter(rand.tolist())


@dataclass
class TrainingConfig:
    """Training configuration for Accelerate-based trainer.

    Supports loading from:
    - Simple YAML files (from_yaml)
    - Hydra DictConfig objects (from_hydra)
    """
    # Data paths
    data_dir: str = "/data1/cellsam/compiled_v6"
    experiment_dir: str = "./experiments/accelerate_v1"
    checkpoint_dir: Optional[str] = None  # Override checkpoint location (default: experiment_dir/checkpoints)
    bpe_path: str = "./sam3/assets/bpe_simple_vocab_16e6.txt.gz"

    # Dataset settings
    data_prefix: str = "combined"
    use_label_types: bool = True
    text_prompt: str = "wholecell"
    max_objects_per_image: int = 256
    min_mask_area: int = 100
    image_size: Tuple[int, int] = (1008, 1008)
    train_augmentation: bool = True
    augmentation_type: str = "simple"

    # Zarr dataloader (compact RLE pipeline; see docs/OBJECT_MATERIALIZATION_PLAN.md)
    use_zarr: bool = False                  # Use CellSAM3ZarrDataset + RLE collate instead of .npy CellSAM3Dataset
    zarr_data_dir: Optional[str] = None     # Zarr group dir (default: data_dir); keep data_dir on the .npy dir so val metrics still load
    zarr_prefix: str = "combined"           # Zarr group filename prefix -> {prefix}_{split}.zarr
    segment_format: str = "instance_map"    # "instance_map" (GPU one-hot, fastest), "rle" (CPU decode), or "dense" (legacy) — only used when use_zarr
    zarr_prefetch_factor: int = 4           # Per-worker prefetch depth for zarr loaders

    # v3 scale-invariant, count-aware crop dataloader (see V3_BUILD_PLAN.md).
    # Native-resolution per-sample npz + on-the-fly crop/resize/cap in the loader.
    # Always uses the instance_map -> GPU one-hot object path (reuses the zarr
    # collate/decode). Mutually exclusive with use_zarr; takes precedence.
    use_v3: bool = False                    # Use CellSAM3V3Dataset instead of zarr/.npy
    v3_data_dir: Optional[str] = None       # compiled_v3_scaleinv root (default: data_dir)
    v3_cap: int = 256                       # per-crop cell cap (model has 384 query slots; 256 safe)
    v3_z_min: float = 0.25                  # most zoomed-out (biggest crop); per-sample clamp = max(z_min, 8/thick)
    v3_z_max: float = 4.0                   # most zoomed-in from augmentation
    v3_target_diam: float = 48.0            # scale-normalization target cell diameter (px); scales the scale48 baseline (48->target)
    v3_min_cells_per_crop: int = 1          # empty-crop guard: resample a train crop until it holds >= this many cells
    v3_nuclear_dropout_p: float = 0.0       # asymmetric nuclear-channel dropout, wholecell samples only
    v3_nuclear_channel: int = 1             # nuclear channel index (layout: [reserved, nuclear, wholecell])

    # Training hyperparameters
    num_epochs: int = 5
    batch_size: int = 2
    gradient_accumulation_steps: int = 1
    num_workers: int = 4

    # Learning rates (per parameter group)
    lr_transformer: float = 2.0e-5
    lr_sam3_neck: float = 2.0e-5  # Separate LR for SAM3 neck
    lr_vision_backbone: float = 2.0e-5
    lr_language_backbone: float = 1.0e-6
    weight_decay: float = 0.1
    max_grad_norm: float = 0.01

    # Learning rate scheduler
    use_scheduler: bool = False  # Enable LR scheduler
    scheduler_type: str = "cosine_with_warmup"  # "cosine", "cosine_with_warmup", "linear", "step_decay"
    warmup_steps: int = 500  # Linear warmup steps (only for cosine_with_warmup and step_decay)
    min_lr_ratio: float = 0.01  # Minimum LR as ratio of initial (e.g., 0.01 = 1%)
    # Step decay scheduler settings
    step_milestones: list = None  # Epochs at which to decay LR, e.g., [32, 48]
    step_gammas: list = None  # Multiply LR by this at each milestone, e.g., [0.5, 0.1]
    # Inverse-sqrt scheduler settings (scheduler_type="inverse_sqrt"), SAM3-style:
    # warmup (linear 0->base) -> 1/sqrt((step+timescale-warmup)/timescale) decay
    # -> linear cooldown (base->0) over the final cooldown_steps. timescale==warmup
    # puts the peak at the end of warmup. Same multiplier applied to all param
    # groups (each decays from its own base lr).
    scheduler_timescale: int = 0       # 0 -> defaults to warmup_steps at setup
    scheduler_cooldown_steps: int = 0  # 0 -> no cooldown

    # Layer-wise LR decay on the ViT trunk (SAM3 lrd_vision_backbone). 1.0 = off.
    # Block i (of N) gets lr_vision_backbone * layer_decay_vision^(N - i); the
    # patch/pos embeddings get the smallest, the final norm the largest (==base).
    layer_decay_vision: float = 1.0

    # Per-dataset sampling reweighting (WeightedRandomSampler). Off by default.
    # target per-dataset sampling fraction q_d ∝ (natural_frac_d)^temperature,
    # natural_frac by basis ("cell_count" -> share of total cells; "image_count"
    # -> share of images). temperature=1 -> natural (uniform), 0 -> fully
    # equalized across datasets, 0.5 -> sqrt-tempered. Per-image weight is
    # uniform within a dataset (q_d / n_images_d).
    use_dataset_weighting: bool = False
    dataset_weighting_scheme: str = "sqrt_tempered"  # documentation label
    dataset_weighting_temperature: float = 0.5
    dataset_weighting_basis: str = "cell_count"      # "cell_count" | "image_count"

    # Mixed precision (handled by Accelerate)
    mixed_precision: str = "bf16"  # "no", "fp16", "bf16"

    # Model freezing settings (granular control over vision backbone components)
    # NOTE: freeze_vision_backbone now only freezes the ViT trunk, not the necks
    freeze_vision_backbone: bool = True   # Freeze ViT trunk (default: frozen)
    freeze_sam3_neck: bool = False        # Freeze SAM3 neck for segmentation (default: trainable)
    freeze_sam2_neck: bool = True         # Freeze SAM2 neck for tracking (default: frozen)
    freeze_position_encoding: bool = True # Freeze positional encodings (default: frozen)
    num_queries: int = 200  # Number of object queries in transformer decoder

    # Stability settings
    skip_prediction_sanitization: bool = False
    use_clamped_loss: bool = True  # Use custom loss with logit clamping (recommended)
    logit_clamp_value: float = 10.0  # Clamp logits to ±this value

    # Mask loss point sampling (PointRend-style). None -> dense mask loss
    # (predictions upsampled to the full target resolution, focal+dice over every
    # pixel). Set to e.g. 12544 (=112^2) to instead compute the mask loss on
    # sampled points -> far less GPU compute/memory (no full-res prediction
    # upsampling). NOTE: GT masks are still densified once for sampling, so this
    # does not reduce the trainer-side one-hot cost, only the loss itself.
    mask_num_sample_points: Optional[int] = None
    mask_oversample_ratio: float = 3.0
    mask_importance_sample_ratio: float = 0.75

    # SAM 3.1 perf knobs
    compile_model: bool = False  # Pass compile=True to build_sam3_image_model (torch.compile vision backbone + segmentation head)

    # Validation metrics settings
    compute_val_metrics: bool = True  # Compute instance segmentation metrics during validation
    metrics_score_threshold: float = 0.5  # Score threshold for predictions
    metrics_downsample_size: int = 288  # Use SAM3's native 288x288 output resolution
    max_val_samples_for_metrics: Optional[int] = None  # Limit samples for faster metrics (None = all)

    # Logging
    log_freq: int = 10
    val_freq: int = 1
    save_freq: int = 1
    save_steps_freq: Optional[int] = None  # Save mid-epoch checkpoint every N optimizer steps (None = disabled)

    # Wandb (optional)
    wandb_project: str = "cellsam3"
    wandb_name: str = "accelerate_v1"
    wandb_tags: List[str] = field(default_factory=lambda: ["accelerate"])
    use_wandb: bool = True

    # Visualization logging
    log_visualizations: bool = True  # Log prediction visualizations to wandb
    vis_num_samples: int = 4  # Number of samples to visualize per validation (legacy mode)
    vis_score_threshold: float = 0.5  # Score threshold for visualization
    # If True, log ONE example per source dataset (guaranteed full coverage,
    # gathered across ranks) instead of the first vis_num_samples of rank-0's
    # shard. Captioned with the dataset name.
    vis_all_datasets: bool = False
    vis_resolution: int = 384  # downsampled HxW for per-dataset viz payloads

    # Seed
    seed: int = 123

    # Debug / smoke: stop after this many optimizer steps (None = full training)
    max_train_steps: Optional[int] = None

    @classmethod
    def from_yaml(cls, path: str) -> "TrainingConfig":
        """Load config from simple YAML file."""
        with open(path, 'r') as f:
            cfg_dict = yaml.safe_load(f)

        # Handle image_size as list -> tuple
        if 'image_size' in cfg_dict and isinstance(cfg_dict['image_size'], list):
            cfg_dict['image_size'] = tuple(cfg_dict['image_size'])

        return cls(**cfg_dict)

    @classmethod
    def from_hydra(cls, cfg: DictConfig) -> "TrainingConfig":
        """Convert Hydra config to TrainingConfig.

        Maps the complex Hydra config structure to our simplified dataclass.
        """
        return cls(
            # Paths
            data_dir=cfg.paths.data_dir,
            experiment_dir=cfg.paths.experiment_log_dir,
            bpe_path=cfg.paths.bpe_path,

            # Dataset
            data_prefix=cfg.cellsam_config.data_prefix,
            use_label_types=cfg.cellsam_config.use_label_types,
            text_prompt=cfg.cellsam_config.text_prompt,
            max_objects_per_image=cfg.cellsam_config.max_objects_per_image,
            min_mask_area=cfg.cellsam_config.min_mask_area,
            image_size=tuple(cfg.cellsam_config.image_size),
            train_augmentation=cfg.cellsam_config.train_augmentation,
            augmentation_type=cfg.cellsam_config.get('train_augmentation_type', 'simple'),

            # Training
            num_epochs=cfg.trainer.max_epochs,
            batch_size=cfg.scratch.train_batch_size,
            gradient_accumulation_steps=cfg.scratch.gradient_accumulation_steps,
            num_workers=cfg.scratch.num_train_workers,

            # Learning rates
            lr_transformer=cfg.scratch.lr_transformer,
            lr_vision_backbone=cfg.scratch.lr_vision_backbone,
            lr_language_backbone=cfg.scratch.lr_language_backbone,
            weight_decay=cfg.scratch.wd,
            max_grad_norm=cfg.trainer.optim.gradient_clip.max_norm,

            # Mixed precision
            mixed_precision="bf16" if cfg.trainer.optim.amp.enabled else "no",

            # Model
            freeze_vision_backbone=cfg.trainer.get('freeze_vision_backbone', False),

            # Stability
            skip_prediction_sanitization=cfg.trainer.get('skip_prediction_sanitization', False),

            # Logging
            log_freq=cfg.trainer.logging.log_freq,
            wandb_project=cfg.trainer.logging.wandb_writer.project,
            wandb_name=cfg.trainer.logging.wandb_writer.name,
            wandb_tags=list(cfg.trainer.logging.wandb_writer.tags),

            # Seed
            seed=cfg.trainer.seed_value,
        )


class _ZarrArrayView:
    """Adapt a zarr array to the raw .npy val-array access the trainer expects.

    The trainer indexes the raw val masks/images by sample index and calls
    ``len()`` on them. A zarr v3 ``Array`` supports integer indexing but **not**
    ``len()`` (only ``.shape``), so this thin view provides ``__len__`` via
    ``shape[0]`` and returns a materialized numpy array per index.

    With ``to_float=True`` it also converts uint8 ``[0,255]`` -> float32
    ``[0,1]`` so zarr images match the legacy float ``[0,1]`` visualization
    semantics. Masks (instance labels) are returned as-is.
    """

    def __init__(self, arr, to_float: bool = False):
        self._arr = arr
        self._to_float = to_float

    def __len__(self):
        return int(self._arr.shape[0])

    def __getitem__(self, idx):
        x = np.asarray(self._arr[idx])
        if self._to_float:
            if x.dtype == np.uint8:
                x = x.astype(np.float32) / 255.0
            elif x.dtype != np.float32:
                x = x.astype(np.float32)
                if x.max() > 1.0:
                    x = x / 255.0
        return x


class AccelerateTrainer:
    """
    SAM3 trainer using HuggingFace Accelerate for distributed training.

    Preserves all stability fixes from CellSAM3Trainer:
    - Prediction sanitization (clamp degenerate boxes, replace NaN/Inf)
    - Gradient health monitoring
    - Decoder coordinate cache clearing for multi-GPU
    - NaN cascade detection
    """

    # Stability constants (from CellSAM3Trainer)
    MIN_BOX_DIM = 0.01  # Minimum box dimension (normalized)
    GRAD_NORM_EXPLOSION_THRESHOLD = 100.0
    GRAD_EXPLOSION_WINDOW = 5
    MAX_CONSECUTIVE_SKIPS = 10

    def __init__(self, config: TrainingConfig, loss_config: Optional[DictConfig] = None):
        """
        Initialize AccelerateTrainer.

        Args:
            config: TrainingConfig instance
            loss_config: Optional Hydra config for loss function. If None,
                        loads from default config file.
        """
        self.config = config
        self.loss_config = loss_config

        # Initialize Accelerator
        # Note: Don't use log_with here - we'll handle Wandb separately for more control
        # Note: We set mixed_precision="no" because Accelerate's fp32 conversion wrapper
        # doesn't handle SAM3's custom SAM3Output class. We handle AMP manually instead.
        #
        # We set static_graph=True because:
        # 1. SAM3 has conditional branches and frozen parameters
        # 2. The loss is computed outside the model's forward pass
        # static_graph automatically detects unused parameters, so we don't need find_unused_parameters
        ddp_kwargs = DistributedDataParallelKwargs(static_graph=True)
        self.accelerator = Accelerator(
            mixed_precision="no",  # Handle AMP manually for SAM3 compatibility
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            kwargs_handlers=[ddp_kwargs],
        )

        # Store desired mixed precision for manual AMP handling
        self.amp_enabled = config.mixed_precision != "no"
        self.amp_dtype = torch.bfloat16 if config.mixed_precision == "bf16" else torch.float16

        # Set seed for reproducibility
        set_seed(config.seed)

        # Stability tracking
        self._grad_norm_history = []  # Short window for explosion detection
        self._epoch_grad_norms = []   # Full epoch for distribution stats
        self._sanitization_count = 0
        self.consecutive_skips = 0

        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_metric = float('inf')
        self.resume_batch_idx = None  # For mid-epoch resumption

        # Will be initialized in setup()
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.loss_fn = None
        self.train_loader = None
        self.val_loader = None
        self.use_wandb = False

        if config.skip_prediction_sanitization:
            logger.warning("Prediction sanitization DISABLED - relying on gradient clipping for stability")

    def setup(self):
        """Initialize all training components."""
        self._setup_model()
        self._force_norm_layers_fp32()  # Force fp32 for LayerNorm/BatchNorm in mixed precision
        self._configure_freezing()  # Granular control over which components are frozen
        self._setup_loss()
        self._setup_optimizer()
        self._setup_data()
        self._prepare_for_accelerate()  # BEFORE scheduler - so we use sharded loader length
        self._setup_scheduler()  # AFTER prepare - uses correct len(train_loader) per GPU
        self._clear_decoder_cache()  # CRITICAL: After prepare(), before training
        self._setup_logging()

        if self.accelerator.is_main_process:
            logger.info(f"Training config: {self.config}")
            logger.info(f"Number of processes: {self.accelerator.num_processes}")
            logger.info(f"Mixed precision: {self.config.mixed_precision} (manual AMP)")
            logger.info(f"Gradient accumulation steps: {self.config.gradient_accumulation_steps}")

    def _setup_model(self):
        """Build SAM3 model.

        Builds model with default 200 queries, then expands to config.num_queries
        if needed. This allows SAM3 to be installed directly from GitHub without
        modification.
        """
        if self.accelerator.is_main_process:
            logger.info("Building SAM3 model...")

        # Build with default 200 queries (SAM3's default)
        self.model = build_sam3_image_model(
            bpe_path=self.config.bpe_path,
            device="cpu",  # Start on CPU, Accelerate will move to correct device
            eval_mode=False,
            load_from_HF=True,
            enable_segmentation=True,
            compile=self.config.compile_model,
        )

        # Expand query embeddings if needed (e.g., 200 -> 384)
        if self.config.num_queries != 200:
            self._expand_query_embeddings(self.config.num_queries)

        if self.accelerator.is_main_process:
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            logger.info(f"Model built: {total_params/1e6:.1f}M total params, "
                       f"{trainable_params/1e6:.1f}M trainable")

    def _expand_query_embeddings(self, num_queries: int):
        """Expand query embeddings from default 200 to num_queries.

        SAM3's transformer decoder has learnable query embeddings (nn.Embedding)
        that determine how many objects can be detected. This method expands
        them to support more objects per image.

        The expansion strategy:
        1. Keep original 200 embeddings as-is
        2. For new embeddings (200 to num_queries), randomly sample from originals
        3. Add small noise to break symmetry

        Args:
            num_queries: Target number of queries (must be >= 200)
        """
        if num_queries <= 200:
            return

        decoder = self.model.transformer.decoder

        # Expand query_embed (main object queries)
        old_embed = decoder.query_embed.weight.data.clone()
        d_model = old_embed.shape[1]

        decoder.query_embed = nn.Embedding(num_queries, d_model)
        decoder.query_embed.weight.data[:200] = old_embed
        # Sample from existing embeddings for new queries
        sample_indices = torch.randint(0, 200, (num_queries - 200,))
        decoder.query_embed.weight.data[200:] = old_embed[sample_indices]
        # Add small noise for diversity
        decoder.query_embed.weight.data[200:] += torch.randn_like(
            decoder.query_embed.weight.data[200:]
        ) * 0.01

        # Expand reference_points (initial box positions)
        old_ref = decoder.reference_points.weight.data.clone()

        decoder.reference_points = nn.Embedding(num_queries, 4)
        decoder.reference_points.weight.data[:200] = old_ref
        decoder.reference_points.weight.data[200:] = old_ref[sample_indices]
        decoder.reference_points.weight.data[200:] += torch.randn_like(
            decoder.reference_points.weight.data[200:]
        ) * 0.01

        # Update decoder's num_queries attribute
        decoder.num_queries = num_queries

        if self.accelerator.is_main_process:
            logger.info(f"Expanded query embeddings: 200 -> {num_queries}")

    def _force_norm_layers_fp32(self):
        """Force LayerNorm and BatchNorm layers to run in fp32 for numerical stability.

        When using bf16 mixed precision, normalization layers can accumulate
        rounding errors that lead to NaN/Inf. This wraps norm layers to ensure
        they compute in fp32 even within autocast contexts.
        """
        if not self.amp_enabled:
            return  # No mixed precision, no need to force fp32

        norm_count = 0

        def make_fp32_forward(original_forward, module_name):
            """Create a wrapper that forces fp32 computation."""
            def fp32_forward(x, *args, **kwargs):
                # Disable autocast for this layer
                with torch.amp.autocast(device_type='cuda', enabled=False):
                    # Cast input to fp32, run norm, cast back
                    return original_forward(x.float(), *args, **kwargs).to(x.dtype)
            return fp32_forward

        for name, module in self.model.named_modules():
            if isinstance(module, (torch.nn.LayerNorm, torch.nn.BatchNorm1d,
                                   torch.nn.BatchNorm2d, torch.nn.BatchNorm3d,
                                   torch.nn.GroupNorm)):
                # Store original forward and replace with fp32 version
                original_forward = module.forward
                module.forward = make_fp32_forward(original_forward, name)
                norm_count += 1

        if self.accelerator.is_main_process:
            logger.info(f"Wrapped {norm_count} normalization layers to use fp32 computation")

    def _configure_freezing(self):
        """Configure which model components are frozen/trainable.

        Provides granular control over vision backbone components:
        - ViT trunk (freeze_vision_backbone)
        - SAM3 neck for segmentation (freeze_sam3_neck)
        - SAM2 neck for tracking (freeze_sam2_neck)
        - Position encoding (freeze_position_encoding)

        Must be called BEFORE optimizer creation so frozen params
        aren't included in param groups.
        """
        # Navigate to vision backbone
        vision_backbone = None
        if hasattr(self.model, 'backbone') and hasattr(self.model.backbone, 'vision_backbone'):
            vision_backbone = self.model.backbone.vision_backbone

        if vision_backbone is None:
            if self.accelerator.is_main_process:
                logger.warning("Could not find vision backbone - skipping freeze configuration")
            return

        frozen_components = []

        # ViT trunk
        if self.config.freeze_vision_backbone:
            if hasattr(vision_backbone, 'trunk'):
                for param in vision_backbone.trunk.parameters():
                    param.requires_grad = False
                frozen_components.append('ViT trunk')
            else:
                if self.accelerator.is_main_process:
                    logger.warning("Could not find vision_backbone.trunk to freeze")

        # SAM3 neck (instance segmentation)
        if self.config.freeze_sam3_neck:
            if hasattr(vision_backbone, 'convs'):
                for param in vision_backbone.convs.parameters():
                    param.requires_grad = False
                frozen_components.append('SAM3 neck')
            else:
                if self.accelerator.is_main_process:
                    logger.warning("Could not find vision_backbone.convs to freeze")

        # SAM2 neck (tracking) - optional, may not exist
        if self.config.freeze_sam2_neck:
            if hasattr(vision_backbone, 'sam2_convs') and vision_backbone.sam2_convs is not None:
                for param in vision_backbone.sam2_convs.parameters():
                    param.requires_grad = False
                frozen_components.append('SAM2 neck')

        # Position encoding
        if self.config.freeze_position_encoding:
            if hasattr(vision_backbone, 'position_encoding'):
                for param in vision_backbone.position_encoding.parameters():
                    param.requires_grad = False
                frozen_components.append('Position encoding')
            else:
                if self.accelerator.is_main_process:
                    logger.warning("Could not find vision_backbone.position_encoding to freeze")

        if self.accelerator.is_main_process:
            if frozen_components:
                logger.info(f"Frozen components: {', '.join(frozen_components)}")
            else:
                logger.info("No components frozen - all parameters trainable")

        # Log detailed parameter status
        self._log_trainable_parameters()

    def _log_trainable_parameters(self):
        """Log which components are trainable and their parameter counts."""
        if not self.accelerator.is_main_process:
            return

        components = {
            'ViT trunk': 'backbone.vision_backbone.trunk',
            'SAM3 neck': 'backbone.vision_backbone.convs',
            'SAM2 neck': 'backbone.vision_backbone.sam2_convs',
            'Position encoding': 'backbone.vision_backbone.position_encoding',
            'Transformer encoder': 'transformer.encoder',
            'Transformer decoder': 'transformer.decoder',
            'Segmentation head': 'segmentation_head',
            'Language backbone': 'backbone.language_backbone',
        }

        logger.info("Parameter status by component:")
        total_trainable = 0
        total_frozen = 0

        for component_name, path_prefix in components.items():
            trainable_params = 0
            frozen_params = 0

            for name, param in self.model.named_parameters():
                if path_prefix in name:
                    if param.requires_grad:
                        trainable_params += param.numel()
                    else:
                        frozen_params += param.numel()

            total = trainable_params + frozen_params
            if total > 0:
                status = "TRAINABLE" if trainable_params > 0 else "FROZEN"
                logger.info(f"  {component_name}: {status} ({trainable_params/1e6:.1f}M trainable, {frozen_params/1e6:.1f}M frozen)")

            total_trainable += trainable_params
            total_frozen += frozen_params

        logger.info(f"Total: {total_trainable/1e6:.1f}M trainable, {total_frozen/1e6:.1f}M frozen")

    def _setup_loss(self):
        """Setup SAM3 loss function.

        If use_clamped_loss is True, uses custom loss functions that clamp
        logits to ±logit_clamp_value to prevent NaN in bf16 training.
        """
        if self.accelerator.is_main_process:
            logger.info("Setting up loss function...")

        if self.loss_config is not None:
            # Use provided loss config
            self.loss_fn = instantiate(self.loss_config, _convert_="all")
        else:
            # Choose config based on clamped loss setting
            if self.config.use_clamped_loss:
                config_path = Path(__file__).parent / "configs" / "loss_clamped.yaml"
                if self.accelerator.is_main_process:
                    logger.info(f"Using CLAMPED loss functions (±{self.config.logit_clamp_value})")
            else:
                config_path = Path(__file__).parent / "configs" / "cellsam3_combined_v2.yaml"
                if self.accelerator.is_main_process:
                    logger.info("Using standard loss functions (no clamping)")

            with open(config_path, 'r') as f:
                cfg_dict = yaml.safe_load(f)
            cfg = OmegaConf.create(cfg_dict)
            self.loss_fn = instantiate(cfg.cellsam_config.loss, _convert_="all")

        # Optionally switch the mask loss to point sampling (overrides whatever
        # the loss YAML set). Applied post-instantiation so the YAML stays generic.
        self._apply_mask_point_sampling()

        # Move loss to device will happen in prepare()
        if self.accelerator.is_main_process:
            logger.info("Loss function ready")

    def _apply_mask_point_sampling(self):
        """Enable PointRend-style mask point sampling if configured.

        Sets ``num_sample_points`` / sampling ratios on every SAM3 ``Masks`` loss
        reachable from the loss wrapper. No-op when ``mask_num_sample_points`` is
        None (dense mask loss).
        """
        n = self.config.mask_num_sample_points
        if n is None:
            return
        from sam3.train.loss.loss_fns import Masks as _Sam3Masks

        def _iter_loss_fns(loss_fn):
            for attr in ("loss_fns_find", "loss_fns", "loss_fns_track"):
                for fn in getattr(loss_fn, attr, None) or []:
                    yield fn

        count = 0
        for fn in _iter_loss_fns(self.loss_fn):
            if isinstance(fn, _Sam3Masks):
                fn.num_sample_points = n
                fn.oversample_ratio = self.config.mask_oversample_ratio
                fn.importance_sample_ratio = self.config.mask_importance_sample_ratio
                count += 1
        if self.accelerator.is_main_process:
            if count:
                logger.info(
                    f"Mask loss point sampling ON: num_sample_points={n}, "
                    f"oversample={self.config.mask_oversample_ratio}, "
                    f"importance={self.config.mask_importance_sample_ratio} "
                    f"({count} mask loss(es))"
                )
            else:
                logger.warning(
                    "mask_num_sample_points set but no Masks loss found to apply it to."
                )

    def _setup_optimizer(self):
        """Setup optimizer with per-parameter learning rates.

        Parameter groups:
        - SAM3 neck (convs): lr_sam3_neck - for instance segmentation fine-tuning
        - ViT trunk: lr_vision_backbone - usually frozen, but configurable
        - Language backbone: lr_language_backbone
        - Other (transformer, decoder, etc.): lr_transformer
        """
        if self.accelerator.is_main_process:
            logger.info("Setting up optimizer...")

        # Group parameters by component (more granular than before)
        sam3_neck_params = []
        vit_trunk_named = []          # keep names for optional layer-wise LR decay
        language_backbone_params = []
        other_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue

            # SAM3 neck (convs) - separate group for fine-tuning
            if 'backbone.vision_backbone.convs' in name:
                sam3_neck_params.append(param)
            # ViT trunk (usually frozen, but may be unfrozen)
            elif 'backbone.vision_backbone.trunk' in name:
                vit_trunk_named.append((name, param))
            # Position encoding and other vision backbone parts go with ViT
            elif 'backbone.vision_backbone' in name:
                vit_trunk_named.append((name, param))
            # Language backbone
            elif 'backbone.language_backbone' in name:
                language_backbone_params.append(param)
            # Everything else (transformer, decoder, segmentation head)
            else:
                other_params.append(param)

        # Build param groups - only include non-empty groups
        param_groups = []
        if other_params:
            param_groups.append({'params': other_params, 'lr': self.config.lr_transformer, 'name': 'transformer'})
        if sam3_neck_params:
            param_groups.append({'params': sam3_neck_params, 'lr': self.config.lr_sam3_neck, 'name': 'sam3_neck'})

        # ViT trunk: single group, or per-layer groups with layer-wise LR decay.
        vit_groups = _build_vit_param_groups(
            vit_trunk_named,
            base_lr=self.config.lr_vision_backbone,
            layer_decay=self.config.layer_decay_vision,
        )
        param_groups.extend(vit_groups)

        if language_backbone_params:
            param_groups.append({'params': language_backbone_params, 'lr': self.config.lr_language_backbone, 'name': 'language'})

        self.optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=self.config.weight_decay,
        )

        if self.accelerator.is_main_process:
            logger.info(f"Optimizer groups: transformer={len(other_params)}, "
                       f"sam3_neck={len(sam3_neck_params)}, "
                       f"vit_trunk={sum(len(g['params']) for g in vit_groups)} "
                       f"in {len(vit_groups)} group(s) "
                       f"(layer_decay={self.config.layer_decay_vision}), "
                       f"language={len(language_backbone_params)}")
            if len(vit_groups) > 1:
                lrs = [round(g['lr'], 8) for g in vit_groups]
                logger.info(f"ViT layer-wise LRs (first/last group): {lrs[0]} .. {lrs[-1]}")
            elif self.config.layer_decay_vision < 1.0 and vit_trunk_named:
                # Asked for layer decay but got a single group -> block names did
                # not match the regex. Fail loud rather than silently train flat.
                logger.warning(
                    "layer_decay_vision=%s requested but ViT split into 1 group "
                    "(no '.blocks.N.' names matched) — LAYER DECAY DID NOT ENGAGE. "
                    "Check ViT param naming before the real run.",
                    self.config.layer_decay_vision,
                )

    def _setup_scheduler(self):
        """Setup learning rate scheduler.

        IMPORTANT: Must be called AFTER _prepare_for_accelerate() so that
        len(self.train_loader) returns the correct per-GPU sharded length,
        not the full dataset length.

        Supports:
        - cosine: Cosine annealing to min_lr_ratio * initial_lr
        - cosine_with_warmup: Linear warmup then cosine decay
        - linear: Linear decay to min_lr_ratio * initial_lr
        - step_decay: DETR-style step decay with optional warmup
        """
        if not self.config.use_scheduler:
            if self.accelerator.is_main_process:
                logger.info("Learning rate scheduler disabled")
            return

        # Calculate total training steps
        # NOTE: len(self.train_loader) returns per-GPU batch count after accelerator.prepare()
        batches_per_epoch = len(self.train_loader)
        steps_per_epoch = batches_per_epoch // self.config.gradient_accumulation_steps
        total_steps = steps_per_epoch * self.config.num_epochs

        if self.accelerator.is_main_process:
            logger.info(f"Scheduler setup: batches/epoch/GPU={batches_per_epoch}, "
                       f"optimizer_steps/epoch={steps_per_epoch}, total_steps={total_steps}")
            logger.info(f"Setting up {self.config.scheduler_type} scheduler "
                       f"(warmup={self.config.warmup_steps}, min_lr_ratio={self.config.min_lr_ratio})")

        if self.config.scheduler_type == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=total_steps,
                eta_min=self.config.lr_transformer * self.config.min_lr_ratio,
            )
        elif self.config.scheduler_type == "cosine_with_warmup":
            # Use LambdaLR for custom warmup + cosine schedule
            warmup_steps = self.config.warmup_steps
            min_lr_ratio = self.config.min_lr_ratio

            def lr_lambda(current_step):
                if current_step < warmup_steps:
                    # Linear warmup
                    return float(current_step) / float(max(1, warmup_steps))
                else:
                    # Cosine decay
                    progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                    return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

            self.scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer,
                lr_lambda=lr_lambda,
            )
        elif self.config.scheduler_type == "linear":
            self.scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=self.config.min_lr_ratio,
                total_iters=total_steps,
            )
        elif self.config.scheduler_type == "step_decay":
            # Step decay with optional warmup
            # Milestones are in epochs, we convert to steps
            warmup_steps = self.config.warmup_steps
            milestones = self.config.step_milestones or [32, 48]
            gammas = self.config.step_gammas or [0.5, 0.1]

            # Convert epoch milestones to step milestones
            step_milestones = [m * steps_per_epoch for m in milestones]

            if self.accelerator.is_main_process:
                logger.info(f"Step decay: milestones (epochs)={milestones}, gammas={gammas}")
                logger.info(f"Step decay: milestones (steps)={step_milestones}")

            # Build cumulative gamma for each milestone
            cumulative_gammas = []
            cum = 1.0
            for g in gammas:
                cum *= g
                cumulative_gammas.append(cum)

            def lr_lambda(current_step):
                # Warmup phase
                if current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))

                # Find which milestone we're past
                multiplier = 1.0
                for i, milestone in enumerate(step_milestones):
                    if current_step >= milestone:
                        multiplier = cumulative_gammas[i]

                return multiplier

            self.scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer,
                lr_lambda=lr_lambda,
            )
        elif self.config.scheduler_type == "inverse_sqrt":
            # SAM3 InverseSquareRootParamScheduler, expressed as a multiplier:
            #   warmup (linear) -> 1/sqrt decay -> linear cooldown to 0.
            # Returned value multiplies each param group's own base lr (so the
            # layer-decayed ViT groups decay proportionally).
            warmup_steps = max(1, self.config.warmup_steps)
            timescale = self.config.scheduler_timescale or warmup_steps
            cooldown_steps = self.config.scheduler_cooldown_steps

            if self.accelerator.is_main_process:
                logger.info(
                    f"Inverse-sqrt: warmup={warmup_steps}, timescale={timescale}, "
                    f"cooldown={cooldown_steps}, total_steps={total_steps}"
                )

            self.scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer,
                lr_lambda=_inverse_sqrt_lr_lambda(
                    warmup_steps, timescale, cooldown_steps, total_steps
                ),
            )
        else:
            raise ValueError(f"Unknown scheduler type: {self.config.scheduler_type}")

        if self.accelerator.is_main_process:
            logger.info(f"Scheduler initialized: {self.config.scheduler_type}")

    def _setup_data(self):
        """Setup data loaders."""
        if self.accelerator.is_main_process:
            logger.info("Setting up data loaders...")

        # Extra DataLoader kwargs (worker init / persistence) — zarr/v3-only.
        loader_extra = {}

        if self.config.use_v3:
            # v3 scale-invariant loader: native npz + on-the-fly count-aware crop.
            # Emits the instance_map object representation, so it reuses the zarr
            # GPU one-hot collate (collate_fn_api_onehot) + decode path unchanged.
            v3_dir = self.config.v3_data_dir or self.config.data_dir
            if self.accelerator.is_main_process:
                logger.info(
                    f"Using v3 scale-invariant dataloader (dir={v3_dir}, "
                    f"count-aware crop, cap={self.config.v3_cap}, "
                    f"zoom=[{self.config.v3_z_min},{self.config.v3_z_max}])"
                )

            train_dataset = CellSAM3V3Dataset(
                data_dir=v3_dir,
                split="train",
                text_prompt=self.config.text_prompt,
                use_label_types=self.config.use_label_types,
                max_objects_per_image=self.config.max_objects_per_image,
                min_mask_area=self.config.min_mask_area,
                image_size=self.config.image_size,
                apply_augmentation=self.config.train_augmentation,
                augmentation_type=self.config.augmentation_type,
                cap=self.config.v3_cap,
                z_min=self.config.v3_z_min,
                z_max=self.config.v3_z_max,
                target_diam=self.config.v3_target_diam,
                min_cells=self.config.v3_min_cells_per_crop,
                nuclear_dropout_p=self.config.v3_nuclear_dropout_p,
                nuclear_channel=self.config.v3_nuclear_channel,
                seed=self.config.seed,
            )
            val_dataset = CellSAM3V3Dataset(
                data_dir=v3_dir,
                split="val",
                text_prompt=self.config.text_prompt,
                use_label_types=self.config.use_label_types,
                max_objects_per_image=self.config.max_objects_per_image,
                min_mask_area=self.config.min_mask_area,
                image_size=self.config.image_size,
                apply_augmentation=False,
                cap=self.config.v3_cap,
                target_diam=self.config.v3_target_diam,
                seed=self.config.seed,
            )

            # v3 always ships the instance map -> GPU one-hot.
            def collate_fn(batch):
                return collate_fn_api_onehot(batch, dict_key="all", repeats=1)

            loader_extra["worker_init_fn"] = zarr_worker_init
            if self.config.num_workers > 0:
                loader_extra["persistent_workers"] = True
                loader_extra["prefetch_factor"] = self.config.zarr_prefetch_factor
        elif self.config.use_zarr:
            # Compact zarr pipeline: zarr dataset + (optionally) RLE-compact collate
            # whose dense masks are decoded trainer-side past the IPC boundary.
            zarr_dir = self.config.zarr_data_dir or self.config.data_dir
            if self.accelerator.is_main_process:
                logger.info(
                    f"Using zarr dataloader (dir={zarr_dir}, "
                    f"segment_format={self.config.segment_format!r})"
                )

            train_dataset = CellSAM3ZarrDataset(
                data_dir=zarr_dir,
                split="train",
                prefix=self.config.zarr_prefix,
                text_prompt=self.config.text_prompt,
                use_label_types=self.config.use_label_types,
                max_objects_per_image=self.config.max_objects_per_image,
                min_mask_area=self.config.min_mask_area,
                image_size=self.config.image_size,
                apply_augmentation=self.config.train_augmentation,
                augmentation_type=self.config.augmentation_type,
                segment_format=self.config.segment_format,
            )
            val_dataset = CellSAM3ZarrDataset(
                data_dir=zarr_dir,
                split="val",
                prefix=self.config.zarr_prefix,
                text_prompt=self.config.text_prompt,
                use_label_types=self.config.use_label_types,
                max_objects_per_image=self.config.max_objects_per_image,
                min_mask_area=self.config.min_mask_area,
                image_size=self.config.image_size,
                apply_augmentation=False,
                segment_format=self.config.segment_format,
            )

            if self.config.segment_format == "instance_map":
                def collate_fn(batch):
                    return collate_fn_api_onehot(batch, dict_key="all", repeats=1)
            elif self.config.segment_format == "rle":
                def collate_fn(batch):
                    return collate_fn_api_rle(batch, dict_key="all", repeats=1)
            else:
                def collate_fn(batch):
                    return collate_fn_api(
                        batch, dict_key="all", with_seg_masks=True, repeats=1
                    )

            loader_extra["worker_init_fn"] = zarr_worker_init
            if self.config.num_workers > 0:
                loader_extra["persistent_workers"] = True
                loader_extra["prefetch_factor"] = self.config.zarr_prefetch_factor
        else:
            # Legacy .npy pipeline (dense masks materialized in workers).
            train_dataset = CellSAM3Dataset(
                data_dir=self.config.data_dir,
                split="train",
                text_prompt=self.config.text_prompt,
                data_prefix=self.config.data_prefix,
                use_label_types=self.config.use_label_types,
                max_objects_per_image=self.config.max_objects_per_image,
                min_mask_area=self.config.min_mask_area,
                image_size=self.config.image_size,
                apply_augmentation=self.config.train_augmentation,
                augmentation_type=self.config.augmentation_type,
            )
            val_dataset = CellSAM3Dataset(
                data_dir=self.config.data_dir,
                split="val",
                text_prompt=self.config.text_prompt,
                data_prefix=self.config.data_prefix,
                use_label_types=self.config.use_label_types,
                max_objects_per_image=self.config.max_objects_per_image,
                min_mask_area=self.config.min_mask_area,
                image_size=self.config.image_size,
                apply_augmentation=False,
            )

            # Collate function - reuse SAM3's collator (dense masks).
            def collate_fn(batch):
                return collate_fn_api(
                    batch,
                    dict_key="all",
                    with_seg_masks=True,
                    repeats=1,
                )

        # Optional per-dataset weighted sampling (rebalance dataset mix).
        # Accelerate shards the sampler's index stream across ranks just as it
        # does the default RandomSampler (shuffle=True).
        self.train_sampler = None
        if self.config.use_dataset_weighting:
            if self.config.use_v3:
                # Per-sample dataset + cell_count come straight from the manifest.
                dataset_labels = np.asarray(train_dataset.dataset_labels)
                cell_counts = np.asarray(train_dataset.cell_counts)
            elif self.config.use_zarr:
                import zarr
                zpath = Path(zarr_dir) / f"{self.config.zarr_prefix}_train.zarr"
                g = zarr.open_group(str(zpath), mode="r")
                dataset_labels = np.asarray(g["dataset_labels"][:])
                cell_counts = (
                    np.asarray(g["cell_counts"][:])
                    if "cell_counts" in g.array_keys() else None
                )
            else:
                raise NotImplementedError(
                    "use_dataset_weighting is implemented for the zarr and v3 "
                    "dataloaders only."
                )
            assert len(dataset_labels) == len(train_dataset), (
                f"dataset_labels ({len(dataset_labels)}) != train_dataset "
                f"({len(train_dataset)}) — sampler weights would misalign"
            )
            weights, summary = compute_dataset_sample_weights(
                dataset_labels,
                scheme=self.config.dataset_weighting_scheme,
                temperature=self.config.dataset_weighting_temperature,
                basis=self.config.dataset_weighting_basis,
                cell_counts=cell_counts,
            )
            self.train_sampler = EpochSeededWeightedSampler(
                torch.as_tensor(weights, dtype=torch.double),
                num_samples=len(train_dataset),
                base_seed=self.config.seed,
                replacement=True,
            )
            if self.accelerator.is_main_process:
                logger.info(
                    f"Dataset weighting ON ({summary['basis']}, "
                    f"scheme={self.config.dataset_weighting_scheme}, "
                    f"T={summary['temperature']}, {summary['num_datasets']} datasets). "
                    f"natural->target sampling fraction (top 6):"
                )
                for row in summary["per_dataset"][:6]:
                    logger.info(
                        f"  {row['dataset']:28s} {row['natural_frac']*100:5.1f}% "
                        f"-> {row['target_frac']*100:5.1f}%  (n_img={row['n_images']})"
                    )

        # Note: Accelerate handles distributed sampler sharding automatically
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            sampler=self.train_sampler,
            shuffle=(self.train_sampler is None),
            num_workers=self.config.num_workers,
            pin_memory=True,
            drop_last=True,
            collate_fn=collate_fn,
            **loader_extra,
        )

        self.val_loader = DataLoader(
            val_dataset,
            batch_size=1,  # Validation with batch size 1
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=True,
            drop_last=False,
            collate_fn=collate_fn,
            **loader_extra,
        )

        # Load raw validation masks (metrics) and images (visualization).
        # Both are indexed by the dataset sample index (== the zarr/.npy row),
        # need only len() + integer indexing, and are read in the main training
        # loop (not in DataLoader workers), so a zarr array handle works directly.
        self.raw_val_masks = None
        self.raw_val_images = None
        # Per-sample source dataset name (for per-dataset metrics); None -> all
        # samples fall into a single "all" bucket (aggregate only).
        self.raw_val_dataset_labels = None

        if self.config.use_v3:
            # v3 val is a deterministic center-crop, so the metric/visualization
            # GT must be the POST-CROP view (not the native frame). These views
            # reproduce the exact crop the model was scored on, indexed by the
            # same sample order the val loader emits.
            if self.config.compute_val_metrics:
                self.raw_val_masks = V3ValMaskView(val_dataset)
                self.raw_val_dataset_labels = np.asarray(val_dataset.dataset_labels)
                if self.accelerator.is_main_process:
                    logger.info(
                        f"Loaded raw val masks (v3 post-crop view) for metrics: "
                        f"{len(self.raw_val_masks)} samples"
                    )
            if self.config.log_visualizations:
                self.raw_val_images = V3ValImageView(val_dataset)
                if self.accelerator.is_main_process:
                    logger.info(
                        f"Loaded raw val images (v3 post-crop view) for visualization: "
                        f"{len(self.raw_val_images)} samples"
                    )
        elif self.config.use_zarr:
            # Pull the raw (un-augmented, source-res) val arrays from the val zarr
            # group -- same group/order the val dataset reads, so sample_idx aligns.
            import zarr
            zarr_dir = self.config.zarr_data_dir or self.config.data_dir
            val_zarr = Path(zarr_dir) / f"{self.config.zarr_prefix}_val.zarr"
            val_group = None
            if (self.config.compute_val_metrics or self.config.log_visualizations):
                if val_zarr.exists():
                    val_group = zarr.open_group(str(val_zarr), mode="r")
                else:
                    if self.accelerator.is_main_process:
                        logger.warning(
                            f"Val zarr not found at {val_zarr}; metrics/visualization disabled"
                        )
                    self.config.compute_val_metrics = False
                    self.config.log_visualizations = False

            if self.config.compute_val_metrics and val_group is not None:
                # zarr (N, H, W) uint16 instance masks; view adds len() support.
                self.raw_val_masks = _ZarrArrayView(val_group["masks"])
                if "dataset_labels" in val_group:
                    self.raw_val_dataset_labels = _ZarrArrayView(val_group["dataset_labels"])
                if self.accelerator.is_main_process:
                    logger.info(
                        f"Loaded raw val masks (zarr) for metrics: {val_group['masks'].shape}"
                        + ("" if self.raw_val_dataset_labels is not None
                           else " (no dataset_labels -> aggregate metrics only)")
                    )

            if self.config.log_visualizations and val_group is not None:
                # uint8 [0,255] -> float [0,1] on access (legacy .npy semantics).
                self.raw_val_images = _ZarrArrayView(val_group["images"], to_float=True)
                if self.accelerator.is_main_process:
                    logger.info(
                        f"Loaded raw val images (zarr) for visualization: {val_group['images'].shape}"
                    )
        else:
            # Legacy .npy pipeline (memory-mapped).
            if self.config.compute_val_metrics:
                masks_path = Path(self.config.data_dir) / f"{self.config.data_prefix}_val_masks.npy"
                if masks_path.exists():
                    self.raw_val_masks = np.load(masks_path, mmap_mode='r')
                    labels_path = Path(self.config.data_dir) / f"{self.config.data_prefix}_val_dataset_labels.npy"
                    if labels_path.exists():
                        self.raw_val_dataset_labels = np.load(labels_path, allow_pickle=True)
                    if self.accelerator.is_main_process:
                        logger.info(
                            f"Loaded raw val masks for metrics: {self.raw_val_masks.shape}"
                            + ("" if self.raw_val_dataset_labels is not None
                               else " (no dataset_labels -> aggregate metrics only)")
                        )
                else:
                    if self.accelerator.is_main_process:
                        logger.warning(f"Raw val masks not found at {masks_path}, metrics disabled")
                    self.config.compute_val_metrics = False

            if self.config.log_visualizations:
                images_path = Path(self.config.data_dir) / f"{self.config.data_prefix}_val_images.npy"
                if images_path.exists():
                    self.raw_val_images = np.load(images_path, mmap_mode='r')
                    if self.accelerator.is_main_process:
                        logger.info(f"Loaded raw val images for visualization: {self.raw_val_images.shape}")
                else:
                    if self.accelerator.is_main_process:
                        logger.warning(f"Raw val images not found at {images_path}, visualization disabled")
                    self.config.log_visualizations = False

        if self.accelerator.is_main_process:
            logger.info(f"Training samples: {len(train_dataset)}")
            logger.info(f"Validation samples: {len(val_dataset)}")
            logger.info(f"Steps per epoch: {len(self.train_loader)}")

    def _prepare_for_accelerate(self):
        """Wrap components with Accelerate.

        This replaces manual DDP wrapping and handles:
        - Device placement
        - DDP wrapping
        - Distributed samplers
        - Mixed precision setup
        """
        if self.accelerator.is_main_process:
            logger.info("Preparing model and data with Accelerate...")

        # Prepare model, optimizer, and dataloaders
        self.model, self.optimizer, self.train_loader, self.val_loader = \
            self.accelerator.prepare(
                self.model, self.optimizer, self.train_loader, self.val_loader
            )

        # Move loss function to device
        self.loss_fn = self.loss_fn.to(self.accelerator.device)

    def _clear_decoder_cache(self):
        """Clear decoder coordinate cache for multi-GPU compatibility.

        CRITICAL: Must be called AFTER accelerator.prepare() but BEFORE training.

        SAM3's TransformerDecoder caches coordinate tensors on the first forward pass.
        In multi-GPU training, this cache is created on cuda:0 during model loading,
        which causes device mismatch errors when other GPUs try to use it.

        By clearing the cache after Accelerate distributes the model, each GPU
        will rebuild the cache on its own device during the first forward pass.
        """
        if self.accelerator.is_main_process:
            logger.info("Clearing decoder coordinate cache for multi-GPU compatibility...")

        # Unwrap model to access internals
        model = self.accelerator.unwrap_model(self.model)

        # Navigate to decoder - SAM3's structure is: Sam3Image -> transformer -> decoder
        decoder = None
        if hasattr(model, 'transformer') and hasattr(model.transformer, 'decoder'):
            decoder = model.transformer.decoder
        elif hasattr(model, 'decoder'):
            decoder = model.decoder

        if decoder is not None:
            # Clear the compilable cache (main cache causing device mismatch)
            if hasattr(decoder, 'compilable_cord_cache') and decoder.compilable_cord_cache is not None:
                if self.accelerator.is_main_process:
                    logger.info("Clearing decoder.compilable_cord_cache")
                decoder.compilable_cord_cache = None

            # Reset stored size so cache is rebuilt on next forward
            if hasattr(decoder, 'compilable_stored_size'):
                decoder.compilable_stored_size = None

            # Clear the dict-based cache
            if hasattr(decoder, 'coord_cache') and decoder.coord_cache:
                if self.accelerator.is_main_process:
                    logger.info(f"Clearing decoder.coord_cache ({len(decoder.coord_cache)} entries)")
                decoder.coord_cache = {}
        else:
            if self.accelerator.is_main_process:
                logger.warning("Could not find decoder to clear coord cache")

    def _setup_logging(self):
        """Setup experiment directory and Wandb logging."""
        # Setup checkpoint path for all processes (needed for load_checkpoint)
        if self.config.checkpoint_dir:
            self.checkpoint_path = Path(self.config.checkpoint_dir)
        else:
            self.checkpoint_path = Path(self.config.experiment_dir) / "checkpoints"

        if self.accelerator.is_main_process:
            exp_dir = Path(self.config.experiment_dir)
            exp_dir.mkdir(parents=True, exist_ok=True)
            (exp_dir / "logs").mkdir(exist_ok=True)
            self.checkpoint_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Checkpoints will be saved to: {self.checkpoint_path}")

            # Setup Wandb
            if self.config.use_wandb:
                try:
                    import wandb
                    wandb.init(
                        project=self.config.wandb_project,
                        name=self.config.wandb_name,
                        config={
                            'learning_rate': self.config.lr_transformer,
                            'vision_lr': self.config.lr_vision_backbone,
                            'batch_size': self.config.batch_size,
                            'epochs': self.config.num_epochs,
                            'gradient_clip': self.config.max_grad_norm,
                            'mixed_precision': self.config.mixed_precision,
                            'gradient_accumulation': self.config.gradient_accumulation_steps,
                            'freeze_vision_backbone': self.config.freeze_vision_backbone,
                        },
                        tags=self.config.wandb_tags,
                    )
                    self.use_wandb = True
                    logger.info("Wandb initialized")
                except Exception as e:
                    logger.warning(f"Wandb init failed: {e}")
                    self.use_wandb = False

    def _sanitize_predictions(self, find_stages) -> Tuple[Any, bool]:
        """Sanitize model predictions to prevent NaN/Inf in loss computation.

        Defensively clamps box dimensions and replaces NaN/Inf values
        to prevent the Hungarian matcher from crashing.

        Args:
            find_stages: SAM3Output (list of stage output dicts)

        Returns:
            Tuple of (sanitized_stages, had_issues)
        """
        if self.config.skip_prediction_sanitization:
            return find_stages, False

        had_issues = False
        n_nan_fixed = 0
        n_inf_fixed = 0
        n_degenerate_fixed = 0

        for stage_out in find_stages:
            # Check pred_boxes (cxcywh normalized format)
            if 'pred_boxes' in stage_out:
                boxes = stage_out['pred_boxes']
                needs_modification = False

                # Check for NaN
                nan_mask = torch.isnan(boxes)
                if nan_mask.any():
                    n_nan_fixed += nan_mask.sum().item()
                    had_issues = True
                    needs_modification = True

                # Check for Inf
                inf_mask = torch.isinf(boxes)
                if inf_mask.any():
                    n_inf_fixed += inf_mask.sum().item()
                    had_issues = True
                    needs_modification = True

                # Check for degenerate boxes (width/height too small)
                if boxes.shape[-1] == 4:
                    w = boxes[..., 2]
                    h = boxes[..., 3]
                    degenerate_mask = (w < self.MIN_BOX_DIM) | (h < self.MIN_BOX_DIM)
                    if degenerate_mask.any():
                        n_degenerate_fixed += degenerate_mask.sum().item()
                        had_issues = True
                        needs_modification = True

                if needs_modification:
                    boxes = boxes.clone()

                    # Replace NaN with center
                    if nan_mask.any():
                        boxes = torch.where(nan_mask,
                            torch.tensor(0.5, device=boxes.device, dtype=boxes.dtype), boxes)

                    # Replace Inf with center
                    if inf_mask.any():
                        boxes = torch.where(inf_mask,
                            torch.tensor(0.5, device=boxes.device, dtype=boxes.dtype), boxes)

                    # Clamp to valid range
                    boxes = boxes.clamp(0.0, 1.0)

                    # Clamp width/height to minimum
                    if boxes.shape[-1] == 4:
                        cx_cy = boxes[..., :2]
                        w_clamped = boxes[..., 2:3].clamp(min=self.MIN_BOX_DIM)
                        h_clamped = boxes[..., 3:4].clamp(min=self.MIN_BOX_DIM)
                        boxes = torch.cat([cx_cy, w_clamped, h_clamped], dim=-1)

                    stage_out['pred_boxes'] = boxes

            # Check pred_logits
            if 'pred_logits' in stage_out:
                logits = stage_out['pred_logits']
                if torch.isnan(logits).any() or torch.isinf(logits).any():
                    had_issues = True
                    stage_out['pred_logits'] = logits.clone().clamp(-30, 30)

            # Check pred_masks
            if 'pred_masks' in stage_out:
                masks = stage_out['pred_masks']
                if torch.isnan(masks).any() or torch.isinf(masks).any():
                    had_issues = True
                    masks = masks.clone()
                    masks = torch.where(torch.isnan(masks) | torch.isinf(masks),
                                       torch.zeros_like(masks), masks)
                    stage_out['pred_masks'] = masks

        if had_issues:
            self._sanitization_count += 1
            if self._sanitization_count <= 10 or self._sanitization_count % 100 == 0:
                logger.warning(
                    f"[_sanitize_predictions] Fixed: NaN={n_nan_fixed}, "
                    f"Inf={n_inf_fixed}, degenerate={n_degenerate_fixed} "
                    f"(total: {self._sanitization_count})"
                )

        return find_stages, had_issues


    def _detect_nan_source(self, outputs, prefix=""):
        """Detect which specific tensor contains NaN values.

        Recursively checks all tensors in the outputs and logs which ones have NaN.
        Returns True if any NaN was found.
        """
        import torch
        found_nan = False

        if hasattr(outputs, '__iter__') and not isinstance(outputs, (str, torch.Tensor)):
            # It's a list or iterable
            if hasattr(outputs, 'items'):
                # Dict-like
                for key, value in outputs.items():
                    if self._detect_nan_source(value, f"{prefix}.{key}" if prefix else key):
                        found_nan = True
            else:
                # List-like
                try:
                    for i, item in enumerate(outputs):
                        if self._detect_nan_source(item, f"{prefix}[{i}]"):
                            found_nan = True
                except TypeError:
                    pass  # Not iterable after all
        elif isinstance(outputs, torch.Tensor):
            nan_count = torch.isnan(outputs).sum().item()
            inf_count = torch.isinf(outputs).sum().item()
            if nan_count > 0 or inf_count > 0:
                found_nan = True
                try:
                    valid_vals = outputs[~torch.isnan(outputs) & ~torch.isinf(outputs)]
                    min_val = valid_vals.min().item() if len(valid_vals) > 0 else 'all_invalid'
                    max_val = valid_vals.max().item() if len(valid_vals) > 0 else 'all_invalid'
                except:
                    min_val = max_val = 'error'
                logger.error(
                    f"[NaN DETECTED] {prefix}: shape={list(outputs.shape)}, "
                    f"dtype={outputs.dtype}, NaN={nan_count}, Inf={inf_count}, "
                    f"min={min_val}, max={max_val}"
                )
        elif hasattr(outputs, '__dict__'):
            # Object with attributes - check common SAM3 output fields
            for attr_name in ['pred_logits', 'pred_boxes', 'pred_masks', 'pred_ious']:
                try:
                    if hasattr(outputs, attr_name):
                        attr_val = getattr(outputs, attr_name)
                        if isinstance(attr_val, torch.Tensor):
                            if self._detect_nan_source(attr_val, f"{prefix}.{attr_name}" if prefix else attr_name):
                                found_nan = True
                except Exception as e:
                    pass

        return found_nan


    def _check_gradient_health(self) -> Tuple[float, bool]:
        """Check gradient norms and detect potential explosion.

        Returns:
            Tuple of (grad_norm, is_exploding)
        """
        model = self.accelerator.unwrap_model(self.model)

        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2).item()
                total_norm += param_norm ** 2
        total_norm = total_norm ** 0.5

        # Track history
        self._grad_norm_history.append(total_norm)
        if len(self._grad_norm_history) > self.GRAD_EXPLOSION_WINDOW:
            self._grad_norm_history.pop(0)

        # Track full epoch for distribution stats
        self._epoch_grad_norms.append(total_norm)

        # Check for explosion
        is_exploding = False
        if total_norm > self.GRAD_NORM_EXPLOSION_THRESHOLD:
            is_exploding = True
            logger.warning(f"High gradient norm: {total_norm:.2f}")

        # Check for rapid increase
        if len(self._grad_norm_history) >= 3:
            recent = self._grad_norm_history[-3:]
            if all(recent[i] < recent[i+1] for i in range(len(recent)-1)):
                if recent[-1] > 2 * recent[0]:
                    logger.warning(f"Gradient norm increasing rapidly: "
                                 f"{recent[0]:.2f} -> {recent[-1]:.2f}")

        return total_norm, is_exploding

    def _log_gradient_distribution(self) -> Dict[str, float]:
        """Compute and log gradient norm distribution stats for the epoch.

        Returns dict with stats for inclusion in epoch summary.
        """
        import numpy as np

        if not self._epoch_grad_norms:
            return {}

        norms = np.array(self._epoch_grad_norms)
        stats = {
            'grad_norm/mean': float(np.mean(norms)),
            'grad_norm/std': float(np.std(norms)),
            'grad_norm/min': float(np.min(norms)),
            'grad_norm/max': float(np.max(norms)),
            'grad_norm/p50': float(np.percentile(norms, 50)),
            'grad_norm/p90': float(np.percentile(norms, 90)),
            'grad_norm/p99': float(np.percentile(norms, 99)),
        }

        # Log to wandb if available
        if self.use_wandb and self.accelerator.is_main_process:
            import wandb
            # Log summary stats
            wandb.log({f'epoch/{k}': v for k, v in stats.items()}, step=self.global_step)
            # Log histogram
            wandb.log({'epoch/grad_norm_histogram': wandb.Histogram(norms)}, step=self.global_step)

        # Log to console
        if self.accelerator.is_main_process:
            logger.info(
                f"Gradient norms - mean: {stats['grad_norm/mean']:.4f}, "
                f"p50: {stats['grad_norm/p50']:.4f}, p90: {stats['grad_norm/p90']:.4f}, "
                f"p99: {stats['grad_norm/p99']:.4f}, max: {stats['grad_norm/max']:.4f}"
            )

        # Reset for next epoch
        self._epoch_grad_norms = []

        return stats

    def train_epoch(self) -> Dict[str, float]:
        """Run one training epoch."""
        self.model.train()

        # Set sampler epoch for deterministic shuffling (critical for reproducibility)
        # This ensures the same sample order when resuming from a checkpoint
        if hasattr(self.train_loader, 'sampler') and hasattr(self.train_loader.sampler, 'set_epoch'):
            self.train_loader.sampler.set_epoch(self.epoch)
        # Our weighted sampler may be wrapped by Accelerate (so train_loader.sampler
        # above may not reach it) — reseed the original directly as well.
        if getattr(self, 'train_sampler', None) is not None:
            self.train_sampler.set_epoch(self.epoch)
        # v3 dataset mixes the epoch into its per-sample RNG, so each epoch draws
        # fresh crops/zooms/augmentations. Accelerate wraps the dataset, so reach
        # the underlying one.
        base_ds = getattr(self.train_loader, 'dataset', None)
        if base_ds is not None and hasattr(base_ds, 'set_epoch'):
            base_ds.set_epoch(self.epoch)

        total_loss = 0.0
        num_batches = 0

        # Steady-state step-timing (skips warmup) for epoch ETA.
        import time as _time
        _timing_warmup = 5
        _timing_start = None
        _timing_steps = 0
        _steps_per_epoch = len(self.train_loader)

        # Determine starting batch for mid-epoch resumption
        start_batch_idx = getattr(self, 'resume_batch_idx', None) or 0
        if start_batch_idx > 0 and self.accelerator.is_main_process:
            logger.info(f"Resuming epoch {self.epoch} from batch {start_batch_idx}")

        pbar = tqdm(
            enumerate(self.train_loader),
            total=len(self.train_loader),
            desc=f"Epoch {self.epoch}",
            disable=not self.accelerator.is_main_process,
        )

        for batch_idx, batch in pbar:
            # Skip batches before resume point (for mid-epoch resumption)
            if batch_idx < start_batch_idx:
                continue
            # Extract BatchedDatapoint from collate_fn_api output
            if isinstance(batch, dict):
                batch = batch["all"]

            # Move batch to device (SAM3's BatchedDatapoint is a custom object)
            batch = copy_data_to_device(batch, self.accelerator.device, non_blocking=True)

            # accelerator.accumulate() handles:
            # - model.no_sync() for intermediate steps
            # - loss / accumulation_steps division
            # - gradient sync on final step
            with self.accelerator.accumulate(self.model):
                # Forward pass with manual AMP (Accelerate's wrapper doesn't handle SAM3Output)
                with torch.amp.autocast(device_type='cuda', dtype=self.amp_dtype, enabled=self.amp_enabled):
                    outputs = self.model(batch)

                # Detect NaN source before sanitization
                if self._detect_nan_source(outputs, "model_output"):
                    logger.error(f"[NaN DETECTED] Found NaN in model output at step {self.global_step}, batch_idx {batch_idx}")

                # Sanitize predictions
                outputs, had_issues = self._sanitize_predictions(outputs)

                # Get targets using model's back_convert method
                unwrapped_model = self.accelerator.unwrap_model(self.model)
                find_targets = [unwrapped_model.back_convert(t) for t in batch.find_targets]

                # Decode any RLE-compact mask targets to dense here, past the
                # DataLoader IPC boundary (no-op for the legacy dense collate).
                decode_rle_targets(
                    find_targets, batch.img_batch.shape[-2:], device=self.accelerator.device
                )

                # Compute loss
                losses = self.loss_fn(outputs, find_targets)
                loss = losses[CORE_LOSS_KEY]

                # Check for NaN/Inf loss
                if not math.isfinite(loss.item()):
                    self.consecutive_skips += 1
                    if self.consecutive_skips >= self.MAX_CONSECUTIVE_SKIPS:
                        raise RuntimeError(
                            f"NaN cascade: {self.consecutive_skips} consecutive "
                            f"batches failed. Model weights likely corrupted."
                        )
                    logger.warning(f"Loss is {loss.item()}, skipping batch "
                                 f"({self.consecutive_skips}/{self.MAX_CONSECUTIVE_SKIPS})")
                    continue

                self.consecutive_skips = 0

                # Backward pass (replaces scaler.scale(loss).backward())
                self.accelerator.backward(loss)

                # Gradient operations on sync step
                if self.accelerator.sync_gradients:
                    # Check gradient health BEFORE clipping (to see actual gradient magnitude)
                    grad_norm, is_exploding = self._check_gradient_health()

                    # Gradient clipping
                    self.accelerator.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm
                    )

                    self.global_step += 1

                # Optimizer step
                self.optimizer.step()
                self.optimizer.zero_grad()

                # Scheduler step - ONLY on actual optimizer updates (sync steps)
                # Must be after optimizer.step() and outside accumulation for correct behavior
                if self.accelerator.sync_gradients and self.scheduler is not None:
                    self.scheduler.step()

                # Mid-epoch checkpoint saving (for long epochs)
                if (self.accelerator.sync_gradients and
                    self.config.save_steps_freq is not None and
                    self.global_step > 0 and
                    self.global_step % self.config.save_steps_freq == 0):
                    # Save checkpoint with current batch position
                    mid_epoch_metrics = {'loss': loss.item()}
                    self.save_checkpoint(mid_epoch_metrics, batch_idx=batch_idx)

            total_loss += loss.item()
            num_batches += 1

            # Steady-state step timing + epoch ETA (main process; skip warmup).
            if self.accelerator.is_main_process:
                if num_batches == _timing_warmup:
                    _timing_start = _time.perf_counter()
                    _timing_steps = 0
                elif _timing_start is not None:
                    _timing_steps += 1
                    if num_batches % self.config.log_freq == 0:
                        s_per_step = (_time.perf_counter() - _timing_start) / max(_timing_steps, 1)
                        logger.info(
                            f"[timing] {s_per_step:.2f} s/step steady | "
                            f"epoch ETA {s_per_step * _steps_per_epoch / 60:.1f} min "
                            f"over {_steps_per_epoch} steps "
                            f"(eff. batch {self.config.batch_size * self.accelerator.num_processes * self.config.gradient_accumulation_steps})"
                        )

            # Debug/smoke: stop early after a fixed number of optimizer steps.
            if (self.config.max_train_steps is not None and
                    self.global_step >= self.config.max_train_steps):
                if self.accelerator.is_main_process:
                    logger.info(
                        f"Reached max_train_steps={self.config.max_train_steps}; "
                        f"ending epoch {self.epoch} early."
                    )
                break

            # Logging
            if self.accelerator.is_main_process and batch_idx % self.config.log_freq == 0:
                avg_loss = total_loss / num_batches
                pbar.set_postfix({'loss': f'{avg_loss:.4f}', 'step': self.global_step})

                if self.use_wandb:
                    import wandb
                    # Log training progress
                    log_dict = {
                        'train/loss': loss.item(),  # Current batch loss
                        'train/loss_avg': avg_loss,  # Running average
                        'train/step': self.global_step,
                        'train/epoch': self.epoch,
                        'train/batch': batch_idx,
                        'train/grad_norm': grad_norm if 'grad_norm' in dir() else 0,
                    }
                    # Log learning rates for each parameter group
                    for i, pg in enumerate(self.optimizer.param_groups):
                        group_name = pg.get('name', f'group_{i}')
                        log_dict[f'lr/{group_name}'] = pg['lr']
                    # Add individual loss components under Step_Losses/
                    # (filter out auxiliary losses with _aux suffix)
                    for key, value in losses.items():
                        if key != CORE_LOSS_KEY and hasattr(value, 'item') and '_aux' not in key:
                            log_dict[f'Step_Losses/{key}'] = value.item()
                    wandb.log(log_dict, step=self.global_step)

        avg_loss = total_loss / max(num_batches, 1)

        # Clear resume position after epoch completes (prevents double-skipping)
        self.resume_batch_idx = None

        # Log gradient norm distribution at end of epoch
        grad_stats = self._log_gradient_distribution()

        result = {'loss': avg_loss}
        result.update(grad_stats)
        return result

    def _get_sample_index(self, batch, batch_idx: int) -> int:
        """Get the original sample index from batch metadata for GT mask lookup."""
        if hasattr(batch, 'find_metadatas') and len(batch.find_metadatas) > batch_idx:
            metadata = batch.find_metadatas[batch_idx]
            if hasattr(metadata, 'coco_image_id'):
                idx = metadata.coco_image_id
                if torch.is_tensor(idx):
                    idx = idx.item() if idx.numel() == 1 else idx[0].item()
                return int(idx)
        return -1

    def _val_dataset_label(self, sample_idx: int) -> str:
        """Source dataset name for a val sample (for per-dataset metrics).

        Falls back to "all" when no per-sample dataset labels are available, so
        everything lands in a single bucket and the aggregate is unchanged.
        """
        labels = self.raw_val_dataset_labels
        if labels is None or not (0 <= sample_idx < len(labels)):
            return "all"
        try:
            return str(np.asarray(labels[sample_idx]).item())
        except Exception:
            return str(labels[sample_idx])

    def _extract_predictions(
        self,
        outputs,
        batch_idx: int,
        upsample: bool = False,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Extract prediction masks, boxes, and scores from SAM3 output.

        Args:
            outputs: SAM3 model output
            batch_idx: Index within batch
            upsample: If True, upsample to image_size; if False, keep native 288x288

        Returns:
            pred_masks: [num_queries, H, W] tensor or None
            pred_boxes: [num_queries, 4] tensor in [x1, y1, x2, y2] normalized format or None
            pred_scores: [num_queries] tensor or None
        """
        pred_masks = None
        pred_boxes = None
        pred_scores = None

        # SAM3 output is nested: outputs.output[batch][stage] -> dict
        if hasattr(outputs, 'output') and outputs.output:
            if len(outputs.output) > batch_idx:
                batch_output = outputs.output[batch_idx]
                if isinstance(batch_output, list) and len(batch_output) > 0:
                    stage_output = batch_output[0]

                    if isinstance(stage_output, dict):
                        if 'pred_masks' in stage_output:
                            pred_masks = stage_output['pred_masks']  # [1, num_queries, H, W]
                            if pred_masks.dim() == 4 and pred_masks.shape[0] == 1:
                                pred_masks = pred_masks.squeeze(0)  # [num_queries, H, W]

                            # Only upsample if requested (for visualization, not metrics)
                            if upsample and pred_masks.shape[-1] != self.config.image_size[-1]:
                                pred_masks = torch.nn.functional.interpolate(
                                    pred_masks.unsqueeze(0).float(),
                                    size=self.config.image_size,
                                    mode='bilinear',
                                    align_corners=False,
                                ).squeeze(0)

                        if 'pred_boxes' in stage_output:
                            boxes = stage_output['pred_boxes']  # [1, num_queries, 4] already in xyxy format
                            if boxes.dim() == 3 and boxes.shape[0] == 1:
                                boxes = boxes.squeeze(0)  # [num_queries, 4]
                            # Model boxes are already in xyxy format
                            pred_boxes = boxes

                        if 'pred_logits' in stage_output:
                            logits = stage_output['pred_logits']  # [1, num_queries, 1]
                            if logits.dim() == 3:
                                logits = logits.squeeze(0)  # [num_queries, 1]
                            pred_scores = logits.sigmoid().squeeze(-1)  # [num_queries]

        # Default scores if we have masks but no scores
        if pred_masks is not None and pred_scores is None:
            pred_scores = torch.ones(len(pred_masks), device=pred_masks.device)

        return pred_masks, pred_boxes, pred_scores

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation with loss and optional instance segmentation metrics."""
        self.model.eval()

        total_loss = 0.0
        num_batches = 0
        val_images = []  # Collect visualization images (legacy first-N mode)
        vis_by_dataset = {}  # label -> compact payload (vis_all_datasets mode)

        # Per-dataset metrics: one CellMetrics accumulator per source dataset,
        # created on demand. The aggregate is the merge of all of them.
        metrics_enabled = self.config.compute_val_metrics and self.raw_val_masks is not None
        metrics_by_dataset: Dict[str, CellMetrics] = {}

        def _get_metrics(label: str) -> CellMetrics:
            m = metrics_by_dataset.get(label)
            if m is None:
                m = CellMetrics(
                    score_threshold=self.config.metrics_score_threshold,
                    downsample_size=self.config.metrics_downsample_size,
                )
                metrics_by_dataset[label] = m
            return m

        # Limit samples for faster metrics if configured
        max_samples = self.config.max_val_samples_for_metrics
        samples_processed = 0

        pbar = tqdm(
            self.val_loader,
            desc="Validation",
            disable=not self.accelerator.is_main_process,
        )

        for batch_idx, batch in enumerate(pbar):
            if isinstance(batch, dict):
                batch = batch["all"]

            # Move batch to device
            batch = copy_data_to_device(batch, self.accelerator.device, non_blocking=True)

            # Forward pass with manual AMP
            # Note: We need training mode for loss computation (to get indices from matcher)
            # but we disable gradients. Temporarily switch to train mode.
            self.model.train()
            with torch.amp.autocast(device_type='cuda', dtype=self.amp_dtype, enabled=self.amp_enabled):
                outputs = self.model(batch)
            self.model.eval()

            # Sanitize predictions
            outputs, _ = self._sanitize_predictions(outputs)

            # Get targets
            unwrapped_model = self.accelerator.unwrap_model(self.model)
            find_targets = [unwrapped_model.back_convert(t) for t in batch.find_targets]

            # Decode any RLE-compact mask targets to dense (no-op for dense collate).
            decode_rle_targets(
                find_targets, batch.img_batch.shape[-2:], device=self.accelerator.device
            )

            # Compute loss
            losses = self.loss_fn(outputs, find_targets)
            loss = losses[CORE_LOSS_KEY]

            if math.isfinite(loss.item()):
                total_loss += loss.item()
                num_batches += 1

            # Compute instance segmentation metrics if enabled
            if metrics_enabled:
                should_compute = max_samples is None or samples_processed < max_samples

                if should_compute:
                    # Extract predictions (use native 288x288 resolution, no upsampling)
                    pred_masks, pred_boxes, pred_scores = self._extract_predictions(outputs, 0, upsample=False)

                    # Get GT from raw masks using sample index
                    sample_idx = self._get_sample_index(batch, 0)
                    if 0 <= sample_idx < len(self.raw_val_masks):
                        gt_mask = np.array(self.raw_val_masks[sample_idx])
                    else:
                        gt_mask = None

                    # Convert predictions to format expected by CellMetrics
                    if pred_masks is not None and pred_scores is not None:
                        # Filter by score threshold and convert to numpy
                        score_threshold = self.config.metrics_score_threshold
                        pred_scores_np = pred_scores.float().cpu().numpy()
                        valid_mask = pred_scores_np >= score_threshold

                        # Convert masks to list of binary numpy arrays
                        pred_masks_np = pred_masks.sigmoid().float().cpu().numpy()  # [N, H, W]
                        pred_masks_list = [
                            (pred_masks_np[i] > 0.5).astype(np.float32)
                            for i in range(len(pred_masks_np)) if valid_mask[i]
                        ]
                        pred_scores_filtered = pred_scores_np[valid_mask]

                        # Get boxes for valid predictions
                        if pred_boxes is not None:
                            pred_boxes_np = pred_boxes.float().cpu().numpy()
                            pred_boxes_filtered = pred_boxes_np[valid_mask]
                        else:
                            pred_boxes_filtered = np.array([]).reshape(0, 4)
                    else:
                        pred_masks_list = []
                        pred_boxes_filtered = np.array([]).reshape(0, 4)
                        pred_scores_filtered = np.array([])

                    # Convert GT instance mask to list of binary masks
                    if gt_mask is not None:
                        gt_masks_list = self._instance_mask_to_binary_list(gt_mask)
                    else:
                        gt_masks_list = []

                    # Update the accumulator for this sample's source dataset
                    # (aggregate is recovered by merging all of them later).
                    label = self._val_dataset_label(sample_idx)
                    _get_metrics(label).update(
                        pred_masks=pred_masks_list,
                        pred_boxes=pred_boxes_filtered,
                        pred_scores=pred_scores_filtered,
                        gt_masks=gt_masks_list,
                    )
                    samples_processed += 1

                    # Collect visualization images. Two modes:
                    #  - vis_all_datasets: ONE per source dataset, collected on
                    #    EVERY rank (gathered later) -> guaranteed full coverage.
                    #  - legacy: first vis_num_samples on the main process only.
                    # NOTE: the all-datasets path gates on CONFIG only (identical
                    # on every rank) so all ranks collect + join the later gather.
                    # use_wandb is main-process-only, so gating collectives on it
                    # would desync the ranks (NCCL timeout -> SIGABRT).
                    _have_raw = self.raw_val_images is not None and gt_mask is not None
                    if self.config.log_visualizations and self.config.vis_all_datasets and _have_raw:
                        _collect = label not in vis_by_dataset  # first per dataset, this rank
                    elif (self.use_wandb and self.config.log_visualizations and _have_raw and
                          self.accelerator.is_main_process and
                          len(val_images) < self.config.vis_num_samples):
                        _collect = True                          # legacy, main only
                    else:
                        _collect = False

                    if _collect:
                        try:
                            image_np = self._get_image_from_batch(batch, 0)
                            pred_instance_mask = self._create_pred_instance_mask(
                                pred_masks, pred_scores,
                                self.config.vis_score_threshold,
                                image_np.shape[:2]
                            )
                            gt_instance_mask = gt_mask
                            if gt_instance_mask.shape != image_np.shape[:2]:
                                gt_instance_mask = cv2.resize(
                                    gt_instance_mask.astype(np.float32),
                                    (image_np.shape[1], image_np.shape[0]),
                                    interpolation=cv2.INTER_NEAREST
                                ).astype(np.int32)

                            if self.config.vis_all_datasets:
                                # Store a compact, picklable payload (downsampled +
                                # id-remapped) so it can be gathered across ranks.
                                R = self.config.vis_resolution
                                img_s = cv2.resize(image_np, (R, R), interpolation=cv2.INTER_AREA)
                                img_s = (np.clip(img_s * 255, 0, 255).astype(np.uint8)
                                         if img_s.dtype != np.uint8 and img_s.max() <= 1.0
                                         else img_s.astype(np.uint8))
                                gt_s = cv2.resize(gt_instance_mask.astype(np.int32), (R, R),
                                                  interpolation=cv2.INTER_NEAREST).astype(np.int32)
                                pr_s = cv2.resize(pred_instance_mask.astype(np.int32), (R, R),
                                                  interpolation=cv2.INTER_NEAREST).astype(np.int32)
                                gt_w, gt_labels = self._remap_mask_for_wandb(gt_s, "cell_")
                                pr_w, pr_labels = self._remap_mask_for_wandb(pr_s, "pred_")
                                vis_by_dataset[label] = dict(
                                    image=img_s,
                                    gt=gt_w.astype(np.uint8), gt_labels=gt_labels,
                                    pred=pr_w.astype(np.uint8), pred_labels=pr_labels,
                                    n_gt=len(gt_masks_list), n_pred=len(pred_masks_list),
                                    sample_idx=int(sample_idx),
                                )
                            else:
                                import wandb
                                gt_w, gt_labels = self._remap_mask_for_wandb(gt_instance_mask, "cell_")
                                pred_w, pred_labels = self._remap_mask_for_wandb(pred_instance_mask, "pred_")
                                val_images.append(wandb.Image(
                                    image_np,
                                    masks={
                                        "ground_truth": {"mask_data": gt_w, "class_labels": gt_labels},
                                        "predictions": {"mask_data": pred_w, "class_labels": pred_labels},
                                    },
                                    caption=f"Sample {sample_idx} | GT: {len(gt_masks_list)} | Pred: {len(pred_masks_list)}"
                                ))
                        except Exception as e:
                            logger.warning(f"Failed to create visualization for sample {sample_idx}: {e}")

            # When metrics are capped, stop the val loop too (don't forward the
            # whole val set just to average loss over samples we won't score).
            if max_samples is not None and samples_processed >= max_samples:
                break

        # Sync loss across processes
        avg_loss = total_loss / max(num_batches, 1)
        loss_tensor = torch.tensor([avg_loss], device=self.accelerator.device)
        loss_tensor = self.accelerator.gather(loss_tensor).mean()
        avg_loss = loss_tensor.item()

        results = {'val_loss': avg_loss}

        # Gather and compute metrics on main process (aggregate + per-dataset)
        if metrics_enabled:
            self.accelerator.wait_for_everyone()

            # Gather each process's {dataset_label: state} mapping.
            local_states = {lbl: m.get_state() for lbl, m in metrics_by_dataset.items()}
            gathered = gather_object([local_states])

            if self.accelerator.is_main_process:
                from collections import defaultdict

                # Collect every process's state for each dataset label.
                per_label_states = defaultdict(list)
                for proc_states in gathered:
                    for lbl, st in proc_states.items():
                        per_label_states[lbl].append(st)

                st = self.config.metrics_score_threshold
                ds = self.config.metrics_downsample_size

                # Aggregate = merge across all datasets and processes (unchanged
                # numbers vs. the old single-accumulator path).
                all_states = [s for sts in per_label_states.values() for s in sts]
                agg = CellMetrics.merge_states(all_states, score_threshold=st, downsample_size=ds)
                agg_metrics = agg.compute()
                for k, v in agg_metrics.items():
                    if k != 'num_samples':
                        results[f'Metrics/{k}'] = v

                # Per-dataset metrics under Metrics/by_dataset/<label>/..., and
                # accumulate a macro average (mean over datasets, equal weight
                # each -- unlike the sample-weighted aggregate above).
                per_dataset_summary = {}
                macro_sums = defaultdict(float)
                for lbl in sorted(per_label_states):
                    dm = CellMetrics.merge_states(
                        per_label_states[lbl], score_threshold=st, downsample_size=ds
                    ).compute()
                    per_dataset_summary[lbl] = (
                        dm.get('mask/f1@0.5', 0.0),
                        dm.get('mask/mean_matched_iou', 0.0),
                        int(dm.get('num_samples', 0)),
                    )
                    for k, v in dm.items():
                        if k != 'num_samples':
                            results[f'Metrics/by_dataset/{lbl}/{k}'] = v
                            macro_sums[k] += v

                # Macro average over datasets under Metrics/macro/...
                n_datasets = len(per_label_states)
                if n_datasets > 0:
                    for k, total in macro_sums.items():
                        results[f'Metrics/macro/{k}'] = total / n_datasets

                # Log summary: aggregate (micro), macro, then per-dataset.
                logger.info(
                    f"Validation metrics: "
                    f"micro mask F1={agg_metrics.get('mask/f1@0.5', 0):.3f} "
                    f"IoU={agg_metrics.get('mask/mean_matched_iou', 0):.3f} "
                    f"N={int(agg_metrics.get('num_samples', 0))} | "
                    f"macro mask F1={results.get('Metrics/macro/mask/f1@0.5', 0):.3f} "
                    f"IoU={results.get('Metrics/macro/mask/mean_matched_iou', 0):.3f} "
                    f"over {n_datasets} datasets"
                )
                for lbl in sorted(per_dataset_summary):
                    f1, iou, n = per_dataset_summary[lbl]
                    logger.info(f"  [{lbl}] mask F1={f1:.3f} IoU={iou:.3f} N={n}")

        # Log visualization images to wandb.
        if self.config.log_visualizations and self.config.vis_all_datasets:
            # One-per-dataset mode: gather each rank's payloads, dedupe to one per
            # dataset (union across shards -> full coverage), build + log on main.
            # The gather is a COLLECTIVE -> must run on ALL ranks (gate on config,
            # not use_wandb which is main-only); only the wandb.log is main-gated.
            self.accelerator.wait_for_everyone()
            gathered_vis = gather_object([vis_by_dataset])
            if self.accelerator.is_main_process and self.use_wandb:
                import wandb
                merged = {}
                for proc in gathered_vis:
                    for lbl, p in proc.items():
                        merged.setdefault(lbl, p)  # first rank that has it wins
                imgs = []
                for lbl in sorted(merged):
                    p = merged[lbl]
                    imgs.append(wandb.Image(
                        p['image'],
                        masks={
                            "ground_truth": {"mask_data": p['gt'], "class_labels": p['gt_labels']},
                            "predictions": {"mask_data": p['pred'], "class_labels": p['pred_labels']},
                        },
                        caption=f"{lbl} | GT:{p['n_gt']} Pred:{p['n_pred']} (idx {p['sample_idx']})",
                    ))
                if imgs:
                    wandb.log({'val/predictions': imgs}, step=self.global_step)
                    logger.info(
                        f"Logged {len(imgs)} per-dataset visualization images to wandb "
                        f"({len(merged)} datasets covered)"
                    )
        elif self.use_wandb and self.accelerator.is_main_process and val_images:
            import wandb
            wandb.log({
                'val/predictions': val_images,
            }, step=self.global_step)
            logger.info(f"Logged {len(val_images)} visualization images to wandb")

        return results

    def _instance_mask_to_binary_list(self, instance_mask: np.ndarray) -> List[np.ndarray]:
        """Convert instance segmentation mask to list of binary masks.

        Args:
            instance_mask: (H, W) array where 0=background, 1,2,3...=instance IDs

        Returns:
            List of (H, W) binary masks, one per instance
        """
        instance_ids = np.unique(instance_mask)
        instance_ids = instance_ids[instance_ids > 0]  # Remove background

        binary_masks = []
        for inst_id in instance_ids:
            binary_mask = (instance_mask == inst_id).astype(np.float32)
            binary_masks.append(binary_mask)

        return binary_masks

    def _get_image_from_batch(self, batch, idx: int = 0) -> np.ndarray:
        """Extract and denormalize image from batch for visualization.

        Args:
            batch: BatchedDatapoint from collate_fn_api
            idx: Batch index to extract

        Returns:
            Image as (H, W, 3) uint8 array in [0, 255] range
        """
        # Navigate to the image data in the batch structure
        # batch.find_targets[idx] contains the target, but we need image from find_metadatas
        # The image is in the original datapoint structure
        try:
            # Try to access through the batch's underlying structure
            if hasattr(batch, 'images') and len(batch.images) > idx:
                image_tensor = batch.images[idx].data  # (3, H, W)
            else:
                # Fallback: try to get from the validation dataset using sample index
                sample_idx = self._get_sample_index(batch, idx)
                if 0 <= sample_idx < len(self.raw_val_images):
                    # Load from memory-mapped array
                    image = np.array(self.raw_val_images[sample_idx])  # (3, H, W) float32 [0,1]
                    # Convert to (H, W, 3) uint8
                    image = (image.transpose(1, 2, 0) * 255).astype(np.uint8)
                    return image
                else:
                    logger.warning(f"Could not find image for sample {sample_idx}")
                    return np.zeros((288, 288, 3), dtype=np.uint8)

            # Denormalize from [-1, 1] to [0, 1]
            # Convert to float32 first (bf16 doesn't convert to numpy directly)
            image = image_tensor.float().cpu().numpy()  # (3, H, W)
            if image.min() < 0:
                image = (image + 1.0) / 2.0
            image = np.clip(image, 0, 1)

            # Convert to (H, W, 3) uint8
            image = (image.transpose(1, 2, 0) * 255).astype(np.uint8)
            return image

        except Exception as e:
            logger.warning(f"Failed to extract image from batch: {e}")
            return np.zeros((288, 288, 3), dtype=np.uint8)

    def _create_pred_instance_mask(
        self,
        pred_masks: Optional[torch.Tensor],
        pred_scores: Optional[torch.Tensor],
        score_threshold: float,
        target_size: Tuple[int, int]
    ) -> np.ndarray:
        """Combine predicted masks into single instance segmentation mask.

        Args:
            pred_masks: (num_queries, H, W) predicted masks (sigmoid applied)
            pred_scores: (num_queries,) prediction scores
            score_threshold: Minimum score to include
            target_size: (H, W) output size

        Returns:
            Instance mask as (H, W) int32 array (0=bg, 1,2,3...=instances)
        """
        h, w = target_size
        instance_mask = np.zeros((h, w), dtype=np.int32)

        if pred_masks is None or pred_scores is None:
            return instance_mask

        # Convert to numpy (cast to float32: numpy has no bf16, and predictions
        # are bf16 under autocast).
        if isinstance(pred_masks, torch.Tensor):
            pred_masks = pred_masks.float().cpu().numpy()
        if isinstance(pred_scores, torch.Tensor):
            pred_scores = pred_scores.float().cpu().numpy()

        # Filter by score threshold
        valid_idx = pred_scores >= score_threshold
        if not valid_idx.any():
            return instance_mask

        valid_masks = pred_masks[valid_idx]
        valid_scores = pred_scores[valid_idx]

        # Sort by score (lower scores painted first, higher scores on top)
        order = np.argsort(valid_scores)

        instance_id = 1
        for idx in order:
            mask = valid_masks[idx]

            # Resize if needed
            if mask.shape != (h, w):
                mask = cv2.resize(
                    mask.astype(np.float32),
                    (w, h),
                    interpolation=cv2.INTER_LINEAR
                )

            # Threshold to binary
            binary_mask = mask > 0.5

            # Paint instance
            instance_mask[binary_mask] = instance_id
            instance_id += 1

        return instance_mask

    @staticmethod
    def _remap_mask_for_wandb(mask: np.ndarray, prefix: str):
        """Remap an instance mask for a wandb overlay.

        wandb mask overlays require ``mask_data`` ids in [0, 255], but cell images
        routinely have hundreds of instances. Cycle ids into 1..255 (0 stays
        background) so the overlay renders -- adjacent cells stay distinct; only
        instances exactly 255 apart can share a color. Returns (uint8 mask,
        class_labels for the ids actually present).
        """
        m = np.asarray(mask)
        out = np.zeros(m.shape, dtype=np.uint8)
        pos = m > 0
        out[pos] = ((m[pos].astype(np.int64) - 1) % 255 + 1).astype(np.uint8)
        class_labels = {int(v): f"{prefix}{int(v)}" for v in np.unique(out) if v != 0}
        return out, class_labels

    def save_checkpoint(self, metrics: Dict[str, float], batch_idx: Optional[int] = None):
        """Save model checkpoint with complete training state for exact resumption.

        Args:
            metrics: Dictionary of metrics to save
            batch_idx: Current batch index within epoch (for mid-epoch checkpoints).
                      If None, indicates end-of-epoch checkpoint.
        """
        self.accelerator.wait_for_everyone()

        if not self.accelerator.is_main_process:
            return

        checkpoint_dir = self.checkpoint_path

        # Get unwrapped model state
        unwrapped_model = self.accelerator.unwrap_model(self.model)

        # Capture RNG states for exact reproducibility
        rng_state = {
            'torch': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'numpy': np.random.get_state(),
            'python': random.getstate(),
        }

        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': unwrapped_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'metrics': metrics,
            'config': vars(self.config) if hasattr(self.config, '__dict__') else str(self.config),
            # New fields for exact resumption
            'best_metric': self.best_metric,
            'rng_state': rng_state,
            'batch_idx': batch_idx,  # None for end-of-epoch, int for mid-epoch
            'sampler_epoch': self.epoch,  # For deterministic shuffling
        }

        # Save latest
        torch.save(checkpoint, checkpoint_dir / "latest.pt")

        # Save epoch checkpoint (only for end-of-epoch saves)
        if batch_idx is None:
            torch.save(checkpoint, checkpoint_dir / f"epoch_{self.epoch}.pt")
        else:
            # Mid-epoch checkpoint with step info
            torch.save(checkpoint, checkpoint_dir / f"step_{self.global_step}.pt")
            logger.info(f"Mid-epoch checkpoint saved at step {self.global_step}, batch {batch_idx}")

        # Save best if improved
        val_loss = metrics.get('val_loss', float('inf'))
        if val_loss < self.best_metric:
            self.best_metric = val_loss
            torch.save(checkpoint, checkpoint_dir / "best.pt")
            logger.info(f"New best model saved (val_loss: {val_loss:.4f})")

    def load_checkpoint(self, checkpoint_path: str):
        """Load checkpoint with complete training state for exact resumption.

        Restores model, optimizer, scheduler, RNG states, and resume position.
        """
        if self.accelerator.is_main_process:
            logger.info(f"Loading checkpoint from {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.accelerator.device)

        # Load model state
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        unwrapped_model.load_state_dict(checkpoint['model_state_dict'])

        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # Load scheduler state if available
        # NOTE: We check if scheduler state is corrupted (from old buggy code that stepped 16x too fast)
        # If so, we reset the scheduler and advance to the correct position
        if self.scheduler:
            target_step = checkpoint['global_step']

            # Calculate expected total steps for sanity check
            batches_per_epoch = len(self.train_loader)
            steps_per_epoch = batches_per_epoch // self.config.gradient_accumulation_steps
            expected_total_steps = steps_per_epoch * self.config.num_epochs

            if checkpoint.get('scheduler_state_dict'):
                saved_last_epoch = checkpoint['scheduler_state_dict'].get('last_epoch', 0)

                # Check if scheduler state is corrupted (step count > 2x expected total)
                if saved_last_epoch > expected_total_steps * 2:
                    if self.accelerator.is_main_process:
                        logger.warning(f"Scheduler state corrupted (last_epoch={saved_last_epoch} > 2*total_steps={expected_total_steps*2})")
                        logger.warning(f"Resetting scheduler and advancing to step {target_step}")
                    # Don't load corrupted state - advance fresh scheduler to correct position
                    for _ in range(target_step):
                        self.scheduler.step()
                    if self.accelerator.is_main_process:
                        current_lrs = [pg['lr'] for pg in self.optimizer.param_groups]
                        logger.info(f"Scheduler reset to step {target_step}, current LRs: {current_lrs}")
                else:
                    # State looks valid, load it
                    self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                    if self.accelerator.is_main_process:
                        logger.info(f"Loaded scheduler state (last_epoch: {self.scheduler.last_epoch})")
            else:
                # No scheduler state - manually advance to correct position
                if self.accelerator.is_main_process:
                    logger.warning(f"No scheduler_state_dict in checkpoint, advancing to step {target_step}")
                for _ in range(target_step):
                    self.scheduler.step()
                if self.accelerator.is_main_process:
                    current_lrs = [pg['lr'] for pg in self.optimizer.param_groups]
                    logger.info(f"Scheduler advanced to step {target_step}, current LRs: {current_lrs}")

        # Restore training state
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']

        # Restore best_metric (prefer explicit field, fallback to metrics dict)
        if 'best_metric' in checkpoint:
            self.best_metric = checkpoint['best_metric']
        else:
            self.best_metric = checkpoint.get('metrics', {}).get('val_loss', float('inf'))

        # Restore RNG states for exact reproducibility
        if 'rng_state' in checkpoint:
            rng_state = checkpoint['rng_state']

            if rng_state.get('torch') is not None:
                torch.set_rng_state(rng_state['torch'])

            if rng_state.get('torch_cuda') is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng_state['torch_cuda'])

            if rng_state.get('numpy') is not None:
                np.random.set_state(rng_state['numpy'])

            if rng_state.get('python') is not None:
                random.setstate(rng_state['python'])

            if self.accelerator.is_main_process:
                logger.info("Restored RNG states from checkpoint")
        else:
            if self.accelerator.is_main_process:
                logger.warning("No RNG state in checkpoint - augmentation may differ on resume")

        # Store batch_idx for mid-epoch resumption (None = start of next epoch)
        self.resume_batch_idx = checkpoint.get('batch_idx', None)

        if self.accelerator.is_main_process:
            if self.resume_batch_idx is not None:
                logger.info(f"Resumed from epoch {self.epoch}, step {self.global_step}, batch {self.resume_batch_idx}")
            else:
                # End-of-epoch checkpoint: advance to next epoch
                self.epoch += 1
                logger.info(f"Resumed from end of epoch {checkpoint['epoch']}, will start epoch {self.epoch}")

    def load_pretrained_weights(self, checkpoint_path: str):
        """Load model weights only from a checkpoint (not optimizer/scheduler/epoch).

        This is useful for fine-tuning from a pre-trained model while starting
        fresh optimizer state and training from epoch 0.
        """
        if self.accelerator.is_main_process:
            print(f"=" * 60, flush=True)
            print(f"Loading pretrained weights from: {checkpoint_path}", flush=True)
            print(f"=" * 60, flush=True)

        # Wait for all processes
        self.accelerator.wait_for_everyone()

        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.accelerator.device)

            # Load model state only
            unwrapped_model = self.accelerator.unwrap_model(self.model)
            unwrapped_model.load_state_dict(checkpoint['model_state_dict'])

            if self.accelerator.is_main_process:
                source_epoch = checkpoint.get('epoch', 'unknown')
                source_loss = checkpoint.get('best_val_loss', checkpoint.get('loss', 'unknown'))
                print(f"✓ Loaded model weights successfully!", flush=True)
                print(f"  Source checkpoint epoch: {source_epoch}", flush=True)
                print(f"  Source checkpoint loss: {source_loss}", flush=True)
                print(f"  Starting fresh training from epoch 0 with new optimizer/scheduler", flush=True)
                print(f"=" * 60, flush=True)
        except Exception as e:
            print(f"ERROR loading pretrained weights: {e}", flush=True)
            raise

        # Sync all processes after loading
        self.accelerator.wait_for_everyone()

    def load_model_and_optimizer(self, checkpoint_path: str):
        """Load model weights AND optimizer state from a checkpoint, but start fresh epoch/scheduler.

        This is useful for continuing training with the optimizer's momentum/Adam state preserved,
        but without restoring the epoch counter or learning rate schedule. Ideal for:
        - Branching from a checkpoint to try a different LR schedule
        - Continuing training with a modified config
        """
        if self.accelerator.is_main_process:
            print(f"=" * 60, flush=True)
            print(f"Loading model + optimizer from: {checkpoint_path}", flush=True)
            print(f"=" * 60, flush=True)

        # Wait for all processes
        self.accelerator.wait_for_everyone()

        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.accelerator.device)

            # Load model state
            unwrapped_model = self.accelerator.unwrap_model(self.model)
            unwrapped_model.load_state_dict(checkpoint['model_state_dict'])

            # Load optimizer state
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            if self.accelerator.is_main_process:
                source_epoch = checkpoint.get('epoch', 'unknown')
                source_loss = checkpoint.get('best_val_loss', checkpoint.get('loss', 'unknown'))
                print(f"✓ Loaded model weights successfully!", flush=True)
                print(f"✓ Loaded optimizer state (Adam momentum preserved)!", flush=True)
                print(f"  Source checkpoint epoch: {source_epoch}", flush=True)
                print(f"  Source checkpoint loss: {source_loss}", flush=True)
                print(f"  Starting training from epoch 0 with FRESH scheduler", flush=True)
                print(f"=" * 60, flush=True)
        except Exception as e:
            print(f"ERROR loading model+optimizer: {e}", flush=True)
            raise

        # Sync all processes after loading
        self.accelerator.wait_for_everyone()

    def train(self):
        """Main training loop."""
        if self.accelerator.is_main_process:
            logger.info(f"Starting training for {self.config.num_epochs} epochs")
            # Log resume position if applicable
            if hasattr(self, 'resume_batch_idx') and self.resume_batch_idx is not None:
                logger.info(f"Resuming from epoch {self.epoch}, batch {self.resume_batch_idx}")
            elif self.epoch > 0:
                logger.info(f"Resuming from epoch {self.epoch}")

        for epoch in range(self.epoch, self.config.num_epochs):
            self.epoch = epoch

            # Train
            train_metrics = self.train_epoch()

            if self.accelerator.is_main_process:
                logger.info(f"Epoch {epoch} train metrics: {train_metrics}")

            # Validate
            if (epoch + 1) % self.config.val_freq == 0:
                val_metrics = self.validate()
                train_metrics.update(val_metrics)

                if self.accelerator.is_main_process:
                    logger.info(f"Epoch {epoch} val metrics: {val_metrics}")

                    if self.use_wandb:
                        import wandb
                        log_dict = {
                            'val/loss': val_metrics['val_loss'],
                            'epoch': epoch,
                        }
                        # Add all segmentation metrics (they have Metrics/ prefix)
                        for k, v in val_metrics.items():
                            if k.startswith('Metrics/'):
                                log_dict[k] = v
                        wandb.log(log_dict, step=self.global_step)

            # Save checkpoint
            if (epoch + 1) % self.config.save_freq == 0:
                self.save_checkpoint(train_metrics)

            # Sync
            self.accelerator.wait_for_everyone()

            # Debug/smoke: stop after the step budget (a validation pass for this
            # partial epoch has already run above).
            if (self.config.max_train_steps is not None and
                    self.global_step >= self.config.max_train_steps):
                if self.accelerator.is_main_process:
                    logger.info(
                        f"Stopping training: reached max_train_steps="
                        f"{self.config.max_train_steps} (global_step={self.global_step})."
                    )
                break

        if self.accelerator.is_main_process:
            logger.info("Training complete!")
            if self.use_wandb:
                import wandb
                wandb.finish()


def main():
    """Main entry point for standalone usage."""
    import argparse

    parser = argparse.ArgumentParser(description="CellSAM3 training with Accelerate")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume (loads model, optimizer, scheduler state)")
    parser.add_argument("--pretrained-weights", type=str, default=None, help="Path to checkpoint to load model weights only (fresh optimizer/scheduler)")
    parser.add_argument("--resume-optimizer", type=str, default=None, help="Path to checkpoint to load model+optimizer (fresh scheduler, epoch=0)")
    args = parser.parse_args()

    # Load config
    config = TrainingConfig.from_yaml(args.config)

    # Create trainer
    trainer = AccelerateTrainer(config)
    trainer.setup()

    # Load weights: resume (full state), resume-optimizer (model+optimizer), or pretrained (weights only)
    if args.resume:
        trainer.load_checkpoint(args.resume)
    elif args.resume_optimizer:
        trainer.load_model_and_optimizer(args.resume_optimizer)
    elif args.pretrained_weights:
        trainer.load_pretrained_weights(args.pretrained_weights)

    # Train
    trainer.train()


if __name__ == "__main__":
    main()
