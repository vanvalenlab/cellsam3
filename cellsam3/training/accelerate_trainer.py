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
import shutil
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
from cellsam3.training.data import CellSAM3FlatDataset
from cellsam3.training.data import (
    CellSAM3ZarrDataset,
    collate_fn_api_rle,
    collate_fn_api_onehot,
    decode_rle_targets,
    zarr_worker_init,
)
from cellsam3.training.data import (
    CellSAM3ScaleInvDataset,
    ScaleInvValMaskView,
    ScaleInvValImageView,
)
from cellsam3.training.metrics import CellMetrics, downsample_labels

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


# SAM3 exempts pos_embed from layer-wise LR decay (upstream
# odinw_text_only_train.yaml:393-395: overrides pattern '*pos_embed*' value 1.0).
# Our BEiT/timm layer-decay port dropped that override; see _build_vit_param_groups.
_POS_EMBED_NO_LAYER_DECAY = True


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


def _is_no_decay(name, param, embed_names=()):
    """True for parameters that must NOT be weight-decayed.

    Decaying these is the classic silent-damage bug (fixed 2026-07-13). AdamW's decoupled
    decay shrinks EVERY parameter it is handed, every step, toward zero:

      * 1-D params -- all LayerNorm/GroupNorm gains and every bias. A norm's gain is a
        SCALE, not a weight; pulling it toward 0 pulls the layer's output toward 0. This
        also fights `_force_norm_layers_fp32()` head-on, which keeps those gains in fp32
        precisely because they are numerically delicate.
      * Embedding tables and positional/query embeddings -- these are LOOKUPS, not linear
        maps. Only the rows touched by a batch get gradient, but decay hits every row every
        step, so rare tokens/queries are dragged to zero purely by not being used. The SAM3
        query embeddings and the CLIP text embedding table were both being decayed at 0.1.

    Standard ViT/DETR practice is to decay only >=2-D weight matrices and convolution kernels.

    !! WE KNOWINGLY DIVERGE FROM SAM3 HERE, AND WE STOP AT THIS LINE. !! (Audit C4, 2026-07-13.)

    "(and SAM3's own recipe)" used to appear in the sentence above. IT IS FALSE. Meta's config
    (`odinw_text_only_train.yaml`) exempts ONLY biases and LayerNorm:

        weight_decay:
          - scheduler: {value: ${scratch.wd}}                  # everything
          - scheduler: {value: 0.0}                            # except...
            param_names: ['*bias*']
            module_cls_names: ['torch.nn.LayerNorm']

    SAM3 DECAYS its embedding tables and positional embeddings. We do not. That is a deliberate
    deviation -- the reasoning above (decay drags un-sampled rows of a lookup table toward zero)
    is sound, and it is the standard recipe everywhere else -- but it IS a deviation, and it is
    the ONLY one we take on weight decay.

    So: the language backbone's positional-embedding table is a 2-D bare Parameter that this
    carve-out does not catch, and the audit filed that as an incompleteness. WE ARE NOT "FIXING"
    IT. Doing so would deviate FURTHER from the recipe Meta validated on this exact architecture,
    to chase a general convention. That is precisely the reasoning that got `pos_embed` wrong for
    the whole campaign (we re-implemented layer decay from the general ViT recipe and dropped
    SAM3's explicit exemption). One knowing deviation, documented. Not two.

    NOTE the token list is deliberately PRECISE. A blanket 'embed' substring would also
    catch `patch_embed.proj.weight` -- which is a convolution kernel and SHOULD be decayed.
    Real embedding TABLES (nn.Embedding, e.g. the CLIP text table) are found by module type
    in _setup_optimizer and passed in via `embed_names`, not guessed from the name.
    """
    if param.ndim <= 1:
        return True
    if name in embed_names:
        return True
    lname = name.lower()
    return any(tok in lname for tok in (
        'pos_embed', 'position_embed',   # additive positional tables
        'query_embed', 'level_embed',    # DETR/SAM3 query + level embeddings
        'cls_token',
        'rel_pos',                       # relative position tables
        'logit_scale',
    ))


def _split_wd(named_params, lr, group_name, weight_decay, embed_names=()):
    """Split (name, param) pairs into a decayed and a non-decayed optimizer group."""
    decay = [p for n, p in named_params if not _is_no_decay(n, p, embed_names)]
    no_decay = [p for n, p in named_params if _is_no_decay(n, p, embed_names)]
    groups = []
    if decay:
        groups.append({'params': decay, 'lr': lr,
                       'weight_decay': weight_decay, 'name': group_name})
    if no_decay:
        groups.append({'params': no_decay, 'lr': lr,
                       'weight_decay': 0.0, 'name': f'{group_name}.no_decay'})
    return groups


def _build_vit_param_groups(named_params, base_lr, layer_decay, weight_decay=0.0,
                            embed_names=()):
    """Build optimizer param group(s) for the ViT trunk.

    layer_decay >= 1.0 (or no blocks found) -> a single group at base_lr.
    Otherwise -> one group per layer id with lr = base_lr * layer_decay^(L-id),
    where L = num_layers-1, so the post-trunk layer gets base_lr and the
    embeddings get base_lr * layer_decay^L (smallest).

    EXCEPT `pos_embed`, which is EXEMPT from layer decay and gets the full base_lr.
    That is SAM3's own rule, not ours -- upstream's layer_decay_param_modifier carries
    an explicit `overrides: [{pattern: '*pos_embed*', value: 1.0}]`
    (sam3/train/configs/odinw13/odinw_text_only_train.yaml:393-395). Our clean-room
    BEiT/timm re-implementation dropped it, so from the port until 2026-07-13 `pos_embed`
    landed in layer 0 -- the DEEPEST decay -- and trained at

        2.5e-5 * 0.9**33 = 7.7e-7    i.e. 32.4x slower than SAM3 intends.

    That is the wrong parameter to freeze: SAM3's `pos_embed` is pretrained at 336^2
    (vitdet.py:869-873) and TILED up to our 1008^2 grid (`tile_abs_pos=True`), over a cell
    -image scale distribution nothing about the pretrain saw. It needs to move. Our
    weight-decay carve-out (which upstream does NOT have) also exempts it from decay, so
    between the two it was very nearly frozen.

    Every group is further split into decayed / non-decayed halves (see _is_no_decay).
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
        return _split_wd(named_params, base_lr, 'vit_trunk', weight_decay, embed_names)

    num_layers = num_blocks + 1  # layer ids span 0 .. num_blocks+1
    buckets = {}
    pos_embed_params = []
    for name, p in named_params:
        # SAM3's explicit layer-decay override: pos_embed is exempt (scale 1.0). See docstring.
        if _POS_EMBED_NO_LAYER_DECAY and 'pos_embed' in name:
            pos_embed_params.append((name, p))
            continue
        lid = _vit_layer_id(name, num_blocks)
        buckets.setdefault(lid, []).append((name, p))

    groups = []
    for lid in sorted(buckets):
        scale = layer_decay ** (num_layers - lid)
        groups.extend(_split_wd(
            buckets[lid], base_lr * scale, f'vit_trunk.L{lid}', weight_decay, embed_names
        ))
    if pos_embed_params:
        groups.extend(_split_wd(
            pos_embed_params, base_lr, 'vit_trunk.pos_embed', weight_decay, embed_names
        ))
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
    use_zarr: bool = False                  # Use CellSAM3ZarrDataset + RLE collate instead of .npy CellSAM3FlatDataset
    zarr_data_dir: Optional[str] = None     # Zarr group dir (default: data_dir); keep data_dir on the .npy dir so val metrics still load
    zarr_prefix: str = "combined"           # Zarr group filename prefix -> {prefix}_{split}.zarr
    segment_format: str = "instance_map"    # "instance_map" (GPU one-hot, fastest), "rle" (CPU decode), or "dense" (legacy) — only used when use_zarr
    zarr_prefetch_factor: int = 4           # Per-worker prefetch depth for zarr loaders

    # v3 scale-invariant, count-aware crop dataloader (see V3_BUILD_PLAN.md).
    # Native-resolution per-sample npz + on-the-fly crop/resize/cap in the loader.
    # Always uses the instance_map -> GPU one-hot object path (reuses the zarr
    # collate/decode). Mutually exclusive with use_zarr; takes precedence.
    use_v3: bool = False                    # Use CellSAM3ScaleInvDataset instead of zarr/.npy
    v3_data_dir: Optional[str] = None       # compiled_v3_scaleinv root (default: data_dir)
    v3_cap: int = 256                       # per-crop cell cap (model has 384 query slots; 256 safe)
    v3_z_min: float = 0.25                  # most zoomed-out (biggest crop); per-sample clamp = max(z_min, 8/thick)
    v3_z_max: float = 4.0                   # most zoomed-in from augmentation
    v3_target_diam: float = 48.0            # scale-normalization target cell diameter (px); scales the scale48 baseline (48->target)
    v3_min_cells_per_crop: int = 1          # empty-crop guard: resample a train crop until it holds >= this many cells
    # Val tiling. True = score EVERY tile of each val frame (deterministic non-overlapping
    # grid, empty tiles dropped). False = the legacy single centered crop, which evaluated
    # only 28.4% of val cells and left 30/1290 frames with ZERO GT. Keep True; the flag
    # exists only to reproduce the old (biased) metric for comparison.
    v3_val_tiling: bool = True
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
    # 0.1 IS SAM3'S OWN VALUE -- do not "tune" it without reading this.
    #
    # Every SAM3 training config Meta ships sets `gradient_clip.max_norm: 0.1`
    # (train/configs/{eval_base,odinw13/odinw_text_only_train,roboflow_v100/...}.yaml),
    # applied exactly as here: a global L2 clip over model.parameters(), paired with plain
    # AdamW at the default eps=1e-8. Our port matches it.
    #
    # It clips on 100% of steps and always will: SAM3's loss sums focal + dice(x10) +
    # L1(x5) + GIoU(x2) over the final decoder layer AND every aux layer, so real gradient
    # norms run ~300-450 (measured over the 100-epoch anchor 64978290: p50 311-431, min
    # 129.55, max 30,622). Against a 0.1 threshold that is a ~3,000-4,000x rescale, every
    # step. THIS IS THE DESIGN, not a defect -- it makes the update magnitude independent of
    # the loss's raw scale, which is the normalized-gradient recipe the DETR family uses.
    #
    # And it does NOT shrink the step: AdamW is scale-invariant, since a constant factor c
    # cancels between m and sqrt(v). The one thing it does not cancel is eps --
    # lr * m/(sqrt(v) + eps/c) -- so the clip's real effect is an effective eps of
    # eps*||g||/max_norm ~ 4e-5. That inflated eps is present in SAM3's own runs too; it is
    # part of the recipe Meta validated on this architecture.
    #
    # Was 0.01 until 2026-07-13 -- matching NEITHER SAM3 nor any config in this repo, so any
    # config omitting the key silently got a 10x more aggressive, never-validated clip.
    max_grad_norm: float = 0.1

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
    # Default True (2026-07-13): _sanitize_predictions is net-harmful. It has never caught a
    # NaN/Inf (0 of 6,051 logged firings) and its MIN_BOX_DIM clamp zeroes the w/h gradient of
    # every small box, on every step. See _sanitize_predictions for the full write-up.
    skip_prediction_sanitization: bool = True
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
    metrics_score_threshold: float = 0.5  # Operating point for precision/recall/f1
    # Low tail fed to CellMetrics so COCO AP can trace the PR curve. Detections between
    # this and metrics_score_threshold affect AP only -- precision/recall/f1 still cut
    # at metrics_score_threshold, inside CellMetrics. Raising this truncates the PR
    # curve and biases AP upward; 0.05 is the COCO convention.
    metrics_ap_score_threshold: float = 0.05

    # Walk the whole model output every micro-batch counting NaN/Inf. Each tensor costs
    # TWO blocking device syncs and the tree includes the raw 1008^2 input batch, so this
    # is ~100+ stalls per micro-batch. Redundant in the happy path (a NaN reaches the loss
    # or the gradients, both of which we already check with a single sync). Turn it on only
    # when you are actually hunting a NaN's origin.
    debug_nan_detection: bool = False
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
            skip_prediction_sanitization=cfg.trainer.get('skip_prediction_sanitization', True),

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
    # Calibrated against the REAL gradient-norm distribution, 2026-07-13. It was 100.0 --
    # BELOW THE FLOOR: the smallest norm in the entire 100-epoch anchor (64978290) was
    # 129.55, so "High gradient norm" fired on essentially every optimizer step (15,200
    # warnings in one run), burying any real signal in noise. Real norms: p50 ~310-430,
    # max 30,622. 5,000 flags the genuine tail without flagging normal training.
    # (See TrainingConfig.max_grad_norm: norms in the hundreds are expected here.)
    GRAD_NORM_EXPLOSION_THRESHOLD = 5000.0
    GRAD_EXPLOSION_WINDOW = 5
    MAX_CONSECUTIVE_SKIPS = 10

    # THE metric best.pt is selected on -- the campaign objective, the single number every
    # technique arm is judged by. Higher is better.
    #
    # It used to select on `val_loss`. That is not the objective, it is a proxy for it, and
    # the two are free to disagree: E3.1/E3.2/E3.3/E3.4 all load best.pt, so a best.pt chosen
    # by loss hands every post-hoc arm a checkpoint that is not the best model by the measure
    # they report. On the E0.1 anchor the two happened to agree at epoch 99 -- by luck.
    SELECTION_METRIC = 'Metrics/macro/mask/f1@0.5'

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
        # ===================================================================================
        # static_graph=True IS INCOMPATIBLE WITH GRADIENT ACCUMULATION. IT SILENTLY DISABLED
        # DDP's GRADIENT ALL-REDUCE FOR THE ENTIRE LIFE OF THIS REPO. (Found 2026-07-13.)
        # ===================================================================================
        # The old code set static_graph=True, with `gradient_accumulation_steps: 2` in every
        # config. Those two cannot coexist:
        #
        #   * gradient accumulation works by SKIPPING the all-reduce on intermediate
        #     micro-batches -- Accelerate does this with DDP's no_sync(), which DISARMS the
        #     reducer (it skips prepare_for_backward()).
        #   * static_graph installs its autograd hooks UNCONDITIONALLY, because it is replaying
        #     a graph it recorded on the first iteration.
        #
        # A hook then fires while the reducer is not armed. In a minimal 2-rank repro PyTorch
        # hard-asserts on exactly this (`expect_autograd_hooks_ INTERNAL ASSERT FAILED`,
        # reducer.cpp:1660). Under Accelerate it fails SILENTLY instead: the reducer simply
        # never runs, and gradients are NEVER averaged across ranks.
        #
        # Measured on the real 8-GPU run before the fix:
        #   - all 5 parameter classes probed (norm / MXFP8 linear / bias / decoder / language)
        #     FAILED an explicit all_reduce delta test -- i.e. none of them had been reduced;
        #   - the 8 ranks' WEIGHTS diverged from the first optimizer step that applied a
        #     non-zero LR.
        # So the 8 GPUs were training 8 DIFFERENT models, each on its own shard at an effective
        # batch of 64 (32x2), and only rank 0's was ever checkpointed. Everything looked healthy
        # -- no crash, no hang, a normal-looking loss curve (rank 0's).
        #
        # The repro matrix (2 ranks, CPU/gloo, plain PyTorch):
        #   static_graph=True,  accum=2  -> CRASH (the assert above)
        #   static_graph=True,  accum=1  -> reduced correctly
        #   static_graph=False, accum=2  -> reduced correctly   <-- what we now do
        #   static_graph=False, accum=1  -> reduced correctly
        #
        # Was static_graph load-bearing? Its stated reasons do not survive contact:
        #   - "frozen parameters": DDP ignores requires_grad=False params entirely. Never an issue.
        #   - activation checkpointing (the usual REAL reason to need static_graph): SAM3 uses
        #     NON-reentrant checkpointing (`use_reentrant=False`, act_ckpt_utils.py:50 and
        #     vitdet.py:983), which is fine with DDP without static_graph.
        #   - "conditional branches": REAL -- SAM3 leaves 11 trainable tensors (1.97M params)
        #     ungradiented, and with find_unused_parameters=False DDP raises "Expected to have
        #     finished reduction in the prior iteration" (verified, job 65016823).
        #     BUT find_unused_parameters=True does NOT fix it either (verified, job 65017233):
        #     DDP derives "unused" by walking back from the MODEL'S OUTPUTS, and this trainer
        #     computes the loss OUTSIDE the forward and ignores some of those outputs -- so DDP
        #     expects gradients the loss never produces, and the reducer never finishes.
        #     The fix is to FREEZE those dead heads (DEAD_PARAM_PATTERNS / _freeze_dead_parameters).
        #     Frozen params are invisible to DDP, so we need NEITHER static_graph NOR the
        #     find_unused_parameters traversal: correct, and with no overhead.
        #
        # Note the asymmetry that decided this: find_unused_parameters is LOUD when it is wrong.
        # static_graph was SILENT -- and cost 8x the compute for the life of the repo.
        #
        # DO NOT re-enable static_graph while gradient_accumulation_steps > 1. The failure is
        # silent, and it invalidates the entire run.
        ddp_kwargs = DistributedDataParallelKwargs(static_graph=False, find_unused_parameters=False)
        self.accelerator = Accelerator(
            mixed_precision="no",  # Handle AMP manually for SAM3 compatibility
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            kwargs_handlers=[ddp_kwargs],
        )

        # Store desired mixed precision for manual AMP handling
        self.amp_enabled = config.mixed_precision != "no"
        self.amp_dtype = torch.bfloat16 if config.mixed_precision == "bf16" else torch.float16

        # Seed. `device_specific=True` is LOAD-BEARING, not a nicety: it adds
        # AcceleratorState().process_index to the seed so each rank gets its own.
        #
        # Without it (the state until 2026-07-12), all 8 ranks seeded random/numpy/torch
        # IDENTICALLY. The train DataLoader is built with no `generator=`, so torch draws
        # its `_base_seed` from the GLOBAL torch RNG -- identical on every rank. Each
        # worker then seeds numpy from f(_base_seed, worker_id), so rank 0's worker 3 and
        # rank 7's worker 3 got the SAME numpy stream. And data/augment.py:CellAugmentation
        # draws from the global numpy RNG (np.random.rand/randint/uniform), so it read that
        # shared stream.
        #
        # Net effect, measured: every rank drew bit-identical rotation angles, flips,
        # brightness, contrast, gamma, blur and noise. The global batch of 8 x 32 = 256
        # images carried only 32 DISTINCT augmentation parameter tuples, each applied to 8
        # different images -- augmentation perfectly correlated with position-in-batch
        # across the node. ~8x less augmentation entropy than the design assumes. Invisible
        # on 1 GPU; no error; the loss curve looks fine.
        #
        # TWO THINGS THAT MAKE THIS SAFE (checked, not assumed):
        #  1. The weighted sampler is NOT affected. EpochSeededWeightedSampler.__iter__
        #     builds its OWN torch.Generator seeded with (base_seed + epoch), independent of
        #     the global RNG -- so every rank still generates a bit-identical index stream
        #     and Accelerate's BatchSamplerShard still shards it DISJOINTLY. Rank-specific
        #     seeding here would otherwise have made the ranks draw different sample lists
        #     and silently overlap/miss data.
        #  2. _expand_query_embeddings() DOES use the global RNG (torch.randint /
        #     randn_like), so each rank would now expand differently -- but it runs at
        #     :608, BEFORE accelerator.prepare() at :1440, and DDP broadcasts rank-0's
        #     parameters at construction. All ranks resync to rank 0's embeddings.
        #
        # The Accelerator is constructed above, so AcceleratorState() is available here.
        set_seed(config.seed, device_specific=True)

        # Stability tracking
        self._grad_norm_history = []  # Short window for explosion detection
        self._epoch_grad_norms = []   # Full epoch for distribution stats
        self._sanitization_count = 0
        self.consecutive_skips = 0

        # Training state
        self.epoch = 0
        self.global_step = 0
        # best.pt tracks THE CAMPAIGN OBJECTIVE -- the macro F1 every arm is judged on --
        # not val_loss. Higher is better, so the sentinel is -inf, not +inf. See
        # SELECTION_METRIC and save_checkpoint().
        self.best_metric = float('-inf')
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

        self._freeze_dead_parameters()

        # Log detailed parameter status
        self._log_trainable_parameters()

    # Heads SAM3 builds that OUR task never uses. They end every backward with `p.grad is None`
    # -- measured on 8 ranks (job 65017233): exactly these 11 tensors, 1.97M params.
    #
    #   * `segmentation_head.semantic_seg_head` -- dead by construction:
    #     `configs/loss_clamped.yaml` sets `loss_fn_semantic_seg: null`.
    #   * the unused pixel-decoder / FPN level and CLIP's text_projection -- outputs the loss
    #     never reads (this trainer computes the loss OUTSIDE the model's forward).
    #
    # THESE MUST BE FROZEN, NOT MERELY TOLERATED, and that is a load-bearing claim:
    # DDP decides "unused" by walking back from the MODEL'S OUTPUTS. These params ARE reachable
    # from the outputs, so DDP expects gradients for them -- and the loss never produces any. The
    # reducer then never finishes, and `find_unused_parameters=True` does NOT fix it (verified:
    # job 65017233 still raised "Expected to have finished reduction in the prior iteration").
    #
    # THAT is what `static_graph=True` was really papering over -- it learns the used-set from the
    # first BACKWARD rather than from the output graph, so it tolerated this. And in exchange it
    # silently disabled gradient all-reduce for the entire life of the repo (see __init__).
    #
    # Freezing them makes DDP ignore them outright, which lets us run
    # `static_graph=False, find_unused_parameters=False`: correct AND with no traversal overhead.
    # It also stops AdamW's decoupled weight decay from shrinking them toward zero every step for
    # no reason -- which it has been doing all along, to parameters that never learn anything.
    DEAD_PARAM_PATTERNS = (
        "backbone.vision_backbone.convs.3.",
        "backbone.language_backbone.encoder.text_projection",
        "segmentation_head.pixel_decoder.conv_layers.2.",
        "segmentation_head.pixel_decoder.norms.2.",
        "segmentation_head.semantic_seg_head.",
    )

    def _freeze_dead_parameters(self):
        """Freeze the heads that never receive a gradient. See DEAD_PARAM_PATTERNS."""
        frozen, by_pattern = [], {p: 0 for p in self.DEAD_PARAM_PATTERNS}
        for name, param in self.model.named_parameters():
            for pat in self.DEAD_PARAM_PATTERNS:
                if name.startswith(pat) or name == pat:
                    by_pattern[pat] += 1
                    if param.requires_grad:
                        param.requires_grad = False
                        frozen.append(name)
                    break

        # Same guard philosophy as mxfp8's stays_bf16: a pattern that matches NOTHING means SAM3
        # renamed something under us, and we would silently be back to a never-finishing reducer.
        # Fail loudly at setup rather than hang or mis-train.
        missing = [p for p, n in by_pattern.items() if n == 0]
        if missing:
            raise RuntimeError(
                f"[dead-params] these patterns matched NO parameter: {missing}. SAM3's module "
                "names have drifted. Re-derive the unused set (run with DDP_DIAG=1, which lists "
                "every trainable param whose .grad is None after a backward) before training -- "
                "otherwise DDP's reducer will wait forever for gradients that never arrive."
            )

        if frozen and self.accelerator.is_main_process:
            n = sum(p.numel() for name, p in self.model.named_parameters() if name in set(frozen))
            logger.info(
                f"[dead-params] froze {len(frozen)} tensors ({n/1e6:.2f}M params) that receive no "
                f"gradient (semantic-seg head, unused FPN/pixel-decoder level, CLIP text_projection). "
                f"This is what lets DDP run without find_unused_parameters."
            )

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
            if not self.config.use_clamped_loss:
                # There is no unclamped loss YAML. This branch used to point at
                # configs/cellsam3_combined_v2.yaml, which has not existed since the v2
                # cleanup, so `use_clamped_loss: false` died on a bare FileNotFoundError.
                # It is not a supported mode either way: SAM3's presence_logit_dec overflows
                # sigmoid_focal_loss in bf16 around epoch 8-9 and corrupts the language
                # embedding table. Say so instead of failing obscurely.
                raise ValueError(
                    "use_clamped_loss: false is not supported — there is no unclamped loss "
                    "config, and bf16 training NaNs without the clamp (SAM3's presence_logit_dec "
                    "overflows sigmoid_focal_loss ~epoch 8-9). Keep use_clamped_loss: true and "
                    "tune logit_clamp_value, or pass an explicit loss config via --hydra-config."
                )

            config_path = Path(__file__).parent / "configs" / "loss_clamped.yaml"
            if self.accelerator.is_main_process:
                logger.info(f"Using CLAMPED loss functions (±{self.config.logit_clamp_value})")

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
                sam3_neck_params.append((name, param))
            # ViT trunk (usually frozen, but may be unfrozen)
            elif 'backbone.vision_backbone.trunk' in name:
                vit_trunk_named.append((name, param))
            # Position encoding and other vision backbone parts go with ViT
            elif 'backbone.vision_backbone' in name:
                vit_trunk_named.append((name, param))
            # Language backbone
            elif 'backbone.language_backbone' in name:
                language_backbone_params.append((name, param))
            # Everything else (transformer, decoder, segmentation head)
            else:
                other_params.append((name, param))

        # Build param groups - only include non-empty groups.
        #
        # Every group is split decayed / non-decayed. AdamW used to be handed a single
        # global `weight_decay=0.1` with NO carve-out, so it decayed every norm gain, every
        # bias, the SAM3 query embeddings and the CLIP text embedding table -- see
        # _is_no_decay for why each of those is actively harmful. Each group now carries its
        # OWN weight_decay, and the AdamW default below is 0.0 so nothing can be decayed by
        # accident again.
        wd = self.config.weight_decay

        # Real embedding TABLES, found by module type rather than guessed from the name --
        # this is what catches the CLIP text embedding table. A lookup table only receives
        # gradient on the rows a batch touches, but weight decay hits EVERY row EVERY step,
        # so decaying it drags rare tokens to zero purely for being rare.
        embed_names = {
            f"{mn}.{pn}" if mn else pn
            for mn, m in self.model.named_modules()
            if isinstance(m, torch.nn.Embedding)
            for pn, _ in m.named_parameters(recurse=False)
        }

        param_groups = []
        param_groups.extend(_split_wd(other_params, self.config.lr_transformer, 'transformer', wd, embed_names))
        param_groups.extend(_split_wd(sam3_neck_params, self.config.lr_sam3_neck, 'sam3_neck', wd, embed_names))

        # ViT trunk: single group, or per-layer groups with layer-wise LR decay.
        vit_groups = _build_vit_param_groups(
            vit_trunk_named,
            base_lr=self.config.lr_vision_backbone,
            layer_decay=self.config.layer_decay_vision,
            weight_decay=wd,
            embed_names=embed_names,
        )
        param_groups.extend(vit_groups)
        param_groups.extend(_split_wd(language_backbone_params, self.config.lr_language_backbone, 'language', wd, embed_names))

        self.optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=0.0,   # per-group only; see the comment above
        )
        n_dec = sum(p.numel() for g in param_groups if g['weight_decay'] > 0 for p in g['params'])
        n_no = sum(p.numel() for g in param_groups if g['weight_decay'] == 0 for p in g['params'])

        if self.accelerator.is_main_process:
            logger.info(
                f"Weight decay {wd}: applied to {n_dec/1e6:.1f}M params, "
                f"EXCLUDED from {n_no/1e6:.1f}M (norm gains, biases, embeddings) "
                f"across {len(param_groups)} groups"
            )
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

            train_dataset = CellSAM3ScaleInvDataset(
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
                # The crop RNG key must include the rank, or every rank's worker w draws the
                # SAME window/zoom for the same image on its k-th draw -- capping distinct
                # crops per image at num_workers and faking the rare-tail oversampling.
                # See CellSAM3ScaleInvDataset._next_draw.
                rank=self.accelerator.process_index,
            )
            val_dataset = CellSAM3ScaleInvDataset(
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
                # NO rank here, deliberately. Val must be deterministic and rank-invariant,
                # or the metric shifts with how the val set happens to shard. (_next_draw
                # early-returns 0 for val anyway, so this is belt-and-braces.)
                #
                # One item per TILE, not per frame: the old single centered crop scored
                # 28.4% of val cells and left 30/1290 frames with zero GT. Expands the val
                # set 1,290 -> 7,440 items at 100% cell coverage.
                val_tiling=self.config.v3_val_tiling,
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
            train_dataset = CellSAM3FlatDataset(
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
            val_dataset = CellSAM3FlatDataset(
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

        # Capture the per-device val batch size BEFORE accelerator.prepare() replaces this
        # DataLoader with a DataLoaderShard, whose `.batch_size` is None (it carries a
        # batch_sampler instead). validate()'s even_batches pad-drop needs the true value to
        # compute each rank's real share; reading it back off the PREPARED loader silently
        # yields None, which disarmed that fix -- twice.
        self._val_batch_size = 1

        # Load raw validation masks (metrics) and images (visualization).
        # Both are indexed by the dataset sample index (== the zarr/.npy row),
        # need only len() + integer indexing, and are read in the main training
        # loop (not in DataLoader workers), so a zarr array handle works directly.
        self.raw_val_masks = None
        self.raw_val_images = None
        # Per-sample source dataset name (for per-dataset metrics); None -> all
        # samples fall into a single "all" bucket (aggregate only).
        self.raw_val_dataset_labels = None
        # Tiled val only: idx -> the tile's ownership core, normalized to [0,1] window
        # coords. None => no tiling, the whole window is scored.
        self._val_core_box = None

        if self.config.use_v3:
            # v3 val is a deterministic center-crop, so the metric/visualization
            # GT must be the POST-CROP view (not the native frame). These views
            # reproduce the exact crop the model was scored on, indexed by the
            # same sample order the val loader emits.
            if self.config.compute_val_metrics:
                self.raw_val_masks = ScaleInvValMaskView(val_dataset)
                self.raw_val_dataset_labels = np.asarray(val_dataset.dataset_labels)
                # Halo-tile ownership: a tile is scored ONLY on the cells whose centroid
                # lies in its core. val_mask() already narrows the GT to those; predictions
                # must be narrowed the same way or a cell visible in two tiles' halos gets
                # counted as a false positive in the tile that does not own it.
                self._val_core_box = val_dataset.core_box_norm
                if self.accelerator.is_main_process:
                    logger.info(
                        f"Loaded raw val masks (v3 post-crop view) for metrics: "
                        f"{len(self.raw_val_masks)} samples"
                    )
            if self.config.log_visualizations:
                self.raw_val_images = ScaleInvValImageView(val_dataset)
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
                    # RAISE. Do not swallow.  (Changed 2026-07-13.)
                    #
                    # This used to log a WARNING and set use_wandb=False, so a 100-epoch, 8-hour,
                    # 8-GPU run would train all the way to completion with ZERO telemetry -- no
                    # loss curve, no metrics, no record. Not destructive, but it turns a
                    # successful run into one you cannot defend, and you find out at the end.
                    #
                    # A run this expensive should refuse to start rather than run blind. If you
                    # genuinely want no telemetry, say so: `use_wandb: false` (or WANDB_MODE=
                    # disabled, which the smoke launcher sets).
                    raise RuntimeError(
                        f"wandb.init() failed: {type(e).__name__}: {e}\n"
                        "Refusing to start: this run would train to completion with no telemetry "
                        "at all. Fix WANDB_API_KEY / the network, or set `use_wandb: false` in the "
                        "config if you really mean to run blind."
                    ) from e

    def _sanitize_predictions(self, find_stages) -> Tuple[Any, bool]:
        """DISABLED BY DEFAULT (skip_prediction_sanitization=True). Net-harmful — do not re-enable
        without reading this.

        It was written to keep NaN/Inf out of the loss and "prevent the Hungarian matcher from
        crashing". It does neither, and it damages the box head:

        1. It has NEVER caught a NaN or an Inf. Across all 6,051 firings logged in this repo's
           run history: NaN=0, Inf=0, degenerate=382,403. The only thing it has ever done is
           clamp boxes.
        2. The MIN_BOX_DIM=0.01 clamp fires if ANY of the B*Q (32*384 = 12,288) boxes is
           degenerate -- i.e. every step (logs show ~63 boxes/step, from step 0). torch.clamp has
           ZERO gradient outside its range, so every query predicting a box under 1% of the image
           (~10px at 1008^2) gets no L1 gradient on w/h. That is the small-cell regime this model
           is being fine-tuned for. Same failure that was already removed for pred_masks
           (see loss.py, the point-sampled/dense mask-loss notes).
        3. It writes back `pred_boxes` only. SAM3 keeps boxes in TWO independent tensors
           (sam3_image.py: outputs_coord -> "pred_boxes", box_cxcywh_to_xyxy(...) ->
           "pred_boxes_xyxy") and its Boxes.get_loss reads BOTH: loss_bbox from `pred_boxes`,
           loss_giou from `pred_boxes_xyxy`. So on every step this fired, the two box losses were
           supervising different tensors.
        4. It cannot protect the matcher. `_compute_matching` runs INSIDE the model forward
           (sam3_image.py:495), so out["indices"] is already computed from raw tensors before the
           trainer ever sees them. It also skips aux_outputs entirely, which carry full loss
           weight across 5 decoder layers.

        Real NaN protection lives elsewhere and is untouched: the +/-10 logit clamp in the loss
        (use_clamped_loss -> configs/loss_clamped.yaml), and the non-finite-gradient optimizer-step
        skip in train_epoch.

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

        # TELL THE SHARD, NOT JUST THE SAMPLER.  (Fixed 2026-07-13.)
        #
        # Accelerate's DataLoaderShard.__iter__ does `self.set_epoch(self.iteration)`
        # (data_loader.py:581) with `self.iteration` initialised to 0 (:566) and incremented once
        # per iteration (:609). So it OVERWRITES whatever epoch we set on the sampler underneath it.
        #
        # On a fresh run that is invisible: iteration and epoch both count 0,1,2... and agree.
        # On a --resume at epoch 30, the shard is BRAND NEW, so iteration == 0, and the weighted
        # sampler is told epoch=0 -- it replays epoch 0's exact index stream. This cluster is
        # preemptible and a 24-hour job WILL be requeued, so this is a scheduled event, not a
        # hypothetical.
        #
        # DataLoaderShard.set_epoch(e) sets `self.iteration = e` AND propagates down to the sampler
        # and the dataset (:621-624), so calling it here makes __iter__'s later
        # `set_epoch(self.iteration)` a no-op re-set of the same value. Fix it at the shard; the
        # direct calls below stay as belt-and-braces for the un-prepared (single-process) path.
        if hasattr(self.train_loader, 'set_epoch'):
            self.train_loader.set_epoch(self.epoch)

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

                # NaN-source diagnostic — OFF by default (changed 2026-07-12).
                #
                # This walked the ENTIRE output tree on EVERY micro-batch, doing
                # `torch.isnan(t).sum().item()` AND `torch.isinf(t).sum().item()` on every
                # tensor it reached. Each `.item()` is a BLOCKING device sync. And the tree
                # is not small: SAM3Output carries encoder_hidden_states, the whole
                # backbone_fpn, the vision position encodings, text features, pred_masks
                # [B,384,H,W], 5 aux_outputs dicts -- and `img_batch_all_stages`, i.e. the
                # RAW 32x3x1008x1008 INPUT BATCH. So it re-read on the order of a gigabyte
                # and stalled the CPU ~100+ times per micro-batch (x4 per optimizer step),
                # every step of every run.
                #
                # It is also redundant: a NaN anywhere in the graph shows up in the loss
                # (`loss_is_finite`, below) or in the gradients (checked on the sync step).
                # Both of those are single syncs we already pay for.
                #
                # Keep it for debugging, pay for it only when asked: `debug_nan_detection`.
                if self.config.debug_nan_detection:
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

                loss_is_finite = math.isfinite(loss.item())

                # ---------------------------------------------------------------------
                # NEVER SKIP THE BACKWARD.  (Changed 2026-07-12.)
                #
                # This used to `continue` here on a non-finite loss. That decision is
                # RANK-LOCAL: SAM3's loss all_reduces only `num_boxes`, never the loss
                # value (sam3_loss.py:75), so each rank computes its loss on its own
                # micro-batch and a NaN on one rank is INVISIBLE to the other seven.
                #
                # Skipping the backward means skipping DDP's gradient all-reduce -- and
                # that is a COLLECTIVE. The seven healthy ranks enter it and block,
                # waiting for a peer that has already jumped to the next batch. Result:
                # eight idle GPUs until the NCCL watchdog reaps the job. No traceback,
                # no crash -- just a run that silently stops making progress, in the
                # middle of the epoch 8-9 window where the presence NaN lives.
                # (On a NON-sync micro-batch it does not hang, which is arguably worse:
                # that rank accumulates k-1 micro-batches while the others accumulate k,
                # and the next all-reduce quietly averages mismatched gradients.)
                #
                # THE FIX: always run backward, so the collective ALWAYS completes on
                # every rank. Non-finite gradients are then caught on the sync step
                # below -- and that check is collective-safe BY CONSTRUCTION, because
                # DDP has already all-reduced the gradients by the time backward()
                # returns, so every rank holds IDENTICAL gradients and therefore cannot
                # disagree about whether to take the step. No extra all_reduce needed.
                # ---------------------------------------------------------------------
                self.accelerator.backward(loss)

                skip_optimizer_step = False

                # Gradient operations on sync step
                if self.accelerator.sync_gradients:
                    # Post-all-reduce, so `grad_norm` is bit-identical across ranks.
                    # It is non-finite iff some gradient is -- which also catches the
                    # case where the loss was finite but the backward produced NaN.
                    # `is_exploding` is ADVISORY ONLY -- it logs, it does not gate the step.
                    # Deliberate: the only condition that may skip an optimizer step is a
                    # NON-FINITE gradient (below), because that decision has to be identical
                    # on every rank. A large-but-finite norm is normal here (see
                    # TrainingConfig.max_grad_norm) and the 0.1 clip already bounds it.
                    grad_norm, _is_exploding_advisory = self._check_gradient_health()

                    if not math.isfinite(grad_norm):
                        self.consecutive_skips += 1
                        if self.consecutive_skips >= self.MAX_CONSECUTIVE_SKIPS:
                            raise RuntimeError(
                                f"NaN cascade: {self.consecutive_skips} consecutive "
                                f"optimizer steps had non-finite gradients. Model weights "
                                f"likely corrupted."
                            )
                        logger.warning(
                            f"Non-finite gradient (norm={grad_norm}) at step "
                            f"{self.global_step} — DISCARDING this optimizer step "
                            f"({self.consecutive_skips}/{self.MAX_CONSECUTIVE_SKIPS}). "
                            f"Every rank takes this branch (gradients are all-reduced), "
                            f"so there is no DDP desync. To find WHERE the NaN is born, "
                            f"re-run with `debug_nan_detection: true` in the config."
                        )
                        # Drop the poisoned gradients; do NOT clip them (clipping by a
                        # NaN norm would just rescale NaN into every parameter).
                        skip_optimizer_step = True
                    else:
                        self.consecutive_skips = 0
                        # Gradient clipping
                        self.accelerator.clip_grad_norm_(
                            self.model.parameters(),
                            self.config.max_grad_norm
                        )

                    self.global_step += 1

                # Optimizer step. AcceleratedOptimizer.step()/zero_grad() are no-ops off
                # the sync step, so calling zero_grad() unconditionally is safe -- and on
                # a discarded sync step it is exactly what clears the poisoned gradients.
                if not skip_optimizer_step:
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

            # Only finite losses feed the running average. Previously the `continue` on a
            # non-finite loss skipped these two lines as a side effect; now that we always
            # fall through (so the DDP collective completes), guard them explicitly --
            # otherwise a single NaN would poison the reported epoch loss forever.
            if loss_is_finite:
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
                # max(...,1): `num_batches` only increments on a FINITE loss, and this branch is
                # always taken at batch 0 (0 % log_freq == 0). So a single non-finite FIRST
                # micro-batch used to raise ZeroDivisionError -- on rank 0 ONLY, because this is
                # main-process-guarded. Rank 0 died; ranks 1-7 blocked in the next collective; the
                # node hung. The identical expression 25 lines below was already guarded this way;
                # the in-loop copy was missed.
                avg_loss = total_loss / max(num_batches, 1)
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

    @staticmethod
    def _compute_matching_for_eval(unwrapped_model, outputs, batch) -> None:
        """Populate `out["indices"]` on an eval-mode forward.

        SAM3 computes the Hungarian matching inside forward(), but gates it on
        `self.training or num_interactive_steps_val > 0` (sam3_image.py:494) -- while its
        loss unconditionally reads `out["indices"]` (sam3_loss.py:104). That single gate is
        the whole reason validate() used to run the model in train mode, with dropout and
        stochastic depth switched on for every reported number.

        This makes the same call forward() makes, on the same raw target, for every stage
        dict in the output. Already-matched dicts are left alone, so this stays correct if
        `num_interactive_steps_val` is ever set nonzero.
        """
        stages = getattr(outputs, "output", None)
        if not stages:
            return
        targets = None
        for stage_outs in stages:
            for out in stage_outs:
                if not isinstance(out, dict) or "indices" in out:
                    continue
                if targets is None:
                    # back_convert on the RAW batch target -- exactly what the model does at
                    # sam3_image.py:495 (the RLE decode the loss needs happens on a separate
                    # copy, downstream; the matcher never saw a decoded target in train mode
                    # either).
                    targets = unwrapped_model.back_convert(batch.find_targets[0])
                unwrapped_model._compute_matching(out, targets)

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

        # Sample cap: the config number is a GLOBAL budget, so divide it across the ranks.
        #
        # It used to be applied PER RANK against a per-rank counter, while `val_loader` is
        # sharded by accelerator.prepare(). So `max_val_samples_for_metrics: 64` scored
        # 64 x 8 = 512 samples, not 64 -- 8x what was asked. (On the anchor's 256 it happens
        # to be INERT rather than inflating: each rank's shard is only ~162 batches, so the
        # cap never binds and the full val set is scored anyway. A knob that quietly does
        # nothing, while the config advertises a fast capped val.)
        _cfg_max = self.config.max_val_samples_for_metrics
        max_samples = (
            None if _cfg_max is None
            else max(1, math.ceil(_cfg_max / self.accelerator.num_processes))
        )
        samples_processed = 0

        # `even_batches=True` (Accelerate's default) pads the SHORT ranks so every rank runs
        # the same number of batches. With 1,290 val samples over 8 ranks that is 1,296 slots
        # -- so six samples are scored TWICE, double-counted in both the val loss and the
        # metrics, and `num_samples` is over-reported.
        #
        # !! The replay lands on a DIFFERENT RANK than the original. !!
        # Verified against the real BatchSamplerShard: idx 0 appears once on rank 0 (its
        # legitimate round-robin slot) and once on rank 2 (as padding); idx 1 on ranks 1 and
        # 3; and so on. So a per-rank "have I already seen this index" check does NOT work --
        # each rank sees each duplicate exactly once. (I shipped exactly that check first; it
        # was a silent no-op.)
        #
        # What IS true: the pad is always appended to the END of a short rank's stream. So a
        # rank can drop it by knowing its own TRUE share -- no collective, no cross-rank state:
        #     real_len(r) = total_batches // R  +  (1 if r < total_batches % R else 0)
        # Verified to keep exactly one slot per sample at N = 7, 100, 1290, 1291, 1296.
        # !! THE PAD MUST STILL BE COMPUTED, ONLY NOT COUNTED. !!
        # The obvious fix -- `continue` past the pad -- DEADLOCKS. SAM3's loss all_reduces
        # `num_boxes` (sam3_loss.py:75), so the loss is a COLLECTIVE. The pad is the tail of
        # a SHORT rank's stream, and even_batches means every rank runs the same number of
        # iterations; skipping the loss call on the short rank while the other seven execute
        # it leaves those seven blocked in an all_reduce that never completes -- an 8-GPU hang
        # at the end of every validation. So we run the forward and the loss on the pad exactly
        # like every other rank, and simply leave it out of the accumulators (loss, metrics,
        # sample count). That is what de-duplication has to mean here.
        #
        # `self._val_batch_size` is captured pre-prepare(): the PREPARED loader's `.batch_size`
        # is None, which is what silently disarmed this drop the last two times it was "fixed".
        _R = self.accelerator.num_processes
        _rank = self.accelerator.process_index
        _bs = getattr(self, "_val_batch_size", None) or getattr(self.val_loader, "batch_size", None)
        try:
            _total_batches = math.ceil(len(self.val_loader.dataset) / _bs)
        except (TypeError, AttributeError, ZeroDivisionError):
            _total_batches = None
        _real_len = (
            None if _total_batches is None or _R <= 1
            else _total_batches // _R + (1 if _rank < _total_batches % _R else 0)
        )
        if _real_len is None and _R > 1 and self.accelerator.is_main_process:
            logger.warning(
                "Could not resolve the val batch size; the even_batches pad-drop is INERT and "
                "a few samples will be double-counted in the val metrics."
            )

        pbar = tqdm(
            self.val_loader,
            desc="Validation",
            disable=not self.accelerator.is_main_process,
        )

        for batch_idx, batch in enumerate(pbar):
            if isinstance(batch, dict):
                batch = batch["all"]

            # The even_batches pad: a replay of a sample another rank scores legitimately.
            # It is still forwarded and still fed to the loss (the loss is a collective --
            # see the note by `_real_len`), but it is counted NOWHERE.
            is_pad = _real_len is not None and batch_idx >= _real_len

            # Move batch to device
            batch = copy_data_to_device(batch, self.accelerator.device, non_blocking=True)

            unwrapped_model = self.accelerator.unwrap_model(self.model)

            # Forward pass with manual AMP, in EVAL MODE.  (Changed 2026-07-13.)
            #
            # This used to flip the WHOLE model to .train() for the forward. The stated reason
            # -- "we need training mode to get indices from the matcher" -- is real but far
            # narrower than the fix applied: SAM3 runs the Hungarian matching INSIDE forward()
            # and only when `self.training` (sam3_image.py:494), and the loss then reads
            # out["indices"]. `indices` was the ONLY thing train mode was ever needed for.
            #
            # The cost of getting it that way was that every val forward also ran with SAM3's
            # dropout (p=0.1), stochastic depth (drop_path=0.1) and the decoder's DAC path
            # ACTIVE -- so EVERY validation number this repo has ever reported, the anchor's
            # 0.7808 included, came from a STOCHASTIC forward of a model that will be deployed
            # deterministically. It measured a model nobody will ever run.
            #
            # So: forward in eval (dropout/drop_path/DAC off, deterministic), then compute the
            # matching ourselves with the model's own `_compute_matching` -- the identical call
            # forward() makes in train mode, on the identical raw target. Safe because
            # `num_interactive_steps_val == 0` (SAM3's default; never overridden here), so an
            # eval forward is a single non-interactive stage -- no prompt sampling, no GT leak.
            with torch.amp.autocast(device_type='cuda', dtype=self.amp_dtype, enabled=self.amp_enabled):
                outputs = self.model(batch)

            # Matching BEFORE _sanitize_predictions, mirroring train mode exactly (there the
            # matcher runs inside forward(), on the unsanitized boxes).
            self._compute_matching_for_eval(unwrapped_model, outputs, batch)

            # Sanitize predictions
            outputs, _ = self._sanitize_predictions(outputs)

            # Get targets
            find_targets = [unwrapped_model.back_convert(t) for t in batch.find_targets]

            # Decode any RLE-compact mask targets to dense (no-op for dense collate).
            decode_rle_targets(
                find_targets, batch.img_batch.shape[-2:], device=self.accelerator.device
            )

            # Compute loss.  NOTE: an eval-mode forward does not populate `aux_outputs`
            # (SAM3 gates those on self.training too), so val_loss is now the loss of the
            # FINAL decoder layer only, where it used to sum the final layer plus every
            # auxiliary one. It is therefore several times SMALLER than every val_loss in
            # this repo's history, and not comparable to them. This is telemetry only --
            # model selection now runs on the macro F1 (see save_checkpoint).
            losses = self.loss_fn(outputs, find_targets)
            loss = losses[CORE_LOSS_KEY]

            if math.isfinite(loss.item()) and not is_pad:
                total_loss += loss.item()
                num_batches += 1

            # Compute instance segmentation metrics if enabled
            if metrics_enabled and not is_pad:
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
                        # Filter at the AP TAIL threshold, not the operating point.
                        # COCO AP integrates a PR curve, so it needs the low-score
                        # detections too; cutting at 0.5 here truncates the curve and
                        # AP silently collapses toward precision. CellMetrics re-applies
                        # metrics_score_threshold internally for precision/recall/f1, so
                        # the operating point -- and those numbers -- are unchanged.
                        # SCORE-FILTER, BINARIZE AND DECIDE OWNERSHIP ON THE GPU; copy only the
                        # SURVIVORS to host (2026-07-13). This path -- not the metric maths --
                        # was what made validation slow. It used to sigmoid + copy ALL 384
                        # query masks to host (127 MB/sample) and then call np.nonzero() on
                        # each one just to get a centroid: 264 ms + 279 ms per sample, ~13 min
                        # of every validation. Only a handful of the 384 queries ever survive,
                        # so copying all of them first and filtering second was backwards.
                        #
                        # float64 for the centroid is LOAD-BEARING, not caution. The numerator
                        # is a sum of pixel indices up to 287 * 82,944 ~ 23.8M, which OVERFLOWS
                        # float32's exact-integer range (2^24 = 16.7M) and would round. In
                        # float64 a sum of integers is exact regardless of summation order, so
                        # this reproduces numpy's `ys.mean()` BIT-FOR-BIT -- which is what keeps
                        # seed 312 comparable to seeds 123/231, which ran the old code.
                        score_threshold = self.config.metrics_ap_score_threshold
                        scores_t = pred_scores.float()
                        keep_t = scores_t >= score_threshold

                        binz_t = pred_masks.sigmoid() > 0.5          # [N, H, W] bool, on device
                        area_t = binz_t.sum(dim=(1, 2))              # exact integer counts
                        keep_t &= area_t > 0                         # an empty mask owns nothing
                                                                     # (this is also what stops
                                                                     # empty masks counting as
                                                                     # false positives, ~0.6%)

                        # HALO-TILE OWNERSHIP. Each val tile is scored only on the cells whose
                        # centroid lies in its core; `val_mask()` has already narrowed the GT
                        # that way. Predictions MUST be narrowed identically -- a cell sitting
                        # in this tile's halo is owned and scored by its NEIGHBOUR, so counting
                        # our (correct!) prediction of it here would make it a false positive in
                        # one tile and a true positive in the other. Ownership is only sound if
                        # it is applied to predictions and ground truth alike.
                        if self._val_core_box is not None:
                            cy0, cx0, cy1, cx1 = self._val_core_box(sample_idx)
                            mh, mw = binz_t.shape[-2:]
                            dev = binz_t.device
                            iy = torch.arange(mh, device=dev, dtype=torch.float64)
                            ix = torch.arange(mw, device=dev, dtype=torch.float64)
                            cnt = area_t.to(torch.float64).clamp(min=1.0)
                            # centroids for ALL masks in two reductions -- no Python loop.
                            # Same value AND same order of operations as `ys.mean() / mh`:
                            # mean first, then normalize.
                            cy_t = (binz_t.sum(2).to(torch.float64) * iy).sum(1) / cnt / mh
                            cx_t = (binz_t.sum(1).to(torch.float64) * ix).sum(1) / cnt / mw
                            keep_t &= (cy_t >= cy0) & (cy_t < cy1) & (cx_t >= cx0) & (cx_t < cx1)

                        # ONE host copy, of the survivors only.
                        sel = keep_t.nonzero(as_tuple=True)[0]       # ascending -> order preserved
                        pred_masks_list = list(binz_t[sel].to(torch.float32).cpu().numpy())
                        pred_scores_filtered = scores_t[sel].cpu().numpy()

                        if pred_boxes is not None:
                            pred_boxes_filtered = pred_boxes.float()[sel].cpu().numpy()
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
        """Convert instance mask -> list of binary masks, applying the SAME min_mask_area
        filter the training targets apply.

        The area filter is not cosmetic. `data/objects.py:extract_objects_meta` drops every
        instance with `area < min_mask_area` (100 px) when it builds the TARGETS -- so the
        model is never once taught to emit those objects. This function used to build the
        metric GT with a bare `np.unique()` and NO area filter, which meant the metric
        scored the model against objects it was structurally forbidden from learning.

        Measured on the real val crops: of 84,852 GT instances scored, **1,064 (1.25%)**
        were under 100 px, spread over 557 / 1,290 samples. Every one was an unreachable
        false negative -- a hard floor on recall/F1/AP that no amount of training could
        remove, and one that biased per-dataset comparisons toward datasets with big cells.

        Targets and metric GT now come from the same rule. Fixed 2026-07-13.

        DOWNSAMPLES THE LABEL MAP ONCE, up front, instead of emitting one dense 1008^2 mask
        per cell for CellMetrics to downsample one at a time (2026-07-13). The old shape
        built ~106 MB of >99%-zero arrays per tile and recomputed the identical
        nearest-neighbour resampling once per cell (26x over on a 26-cell tile).
        Nearest-neighbour picks a source pixel by INDEX, not by content, so
        `downsample(labels == c) == (downsample(labels) == c)` -- exactly. Pure speedup;
        moves no number. The area filter still runs on the FULL-resolution mask, so
        `min_mask_area` keeps meaning precisely what it meant.

        Args:
            instance_mask: (H, W) array where 0=background, 1,2,3...=instance IDs

        Returns:
            List of binary masks at metrics_downsample_size, one per instance that clears
            min_mask_area
        """
        min_area = int(self.config.min_mask_area)

        # Area filter FIRST, at full resolution -- this is where min_mask_area is defined.
        instance_ids, counts = np.unique(instance_mask, return_counts=True)
        keep = instance_ids > 0
        if min_area > 0:
            keep &= counts >= min_area
        instance_ids = instance_ids[keep]

        # Then resample the label map once, and split at the metric's resolution.
        ds = downsample_labels(instance_mask, int(self.config.metrics_downsample_size))

        return [(ds == inst_id).astype(np.float32) for inst_id in instance_ids]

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

    def save_checkpoint(
        self,
        metrics: Dict[str, float],
        batch_idx: Optional[int] = None,
        archive: bool = True,
    ):
        """Save model checkpoint with complete training state for exact resumption.

        Args:
            metrics: Dictionary of metrics to save
            batch_idx: Current batch index within epoch (for mid-epoch checkpoints).
                      If None, indicates end-of-epoch checkpoint.
            archive: Keep the standalone `epoch_N.pt` / `step_N.pt` archive. When False the
                     bytes are still written and still reachable through `latest.pt` (and
                     `best.pt`, if this was an improvement), but no permanent per-epoch copy
                     is retained. That is what lets EVERY validation epoch be a candidate for
                     best.pt without multiplying the ~10 GB archives on disk.
        """
        self.accelerator.wait_for_everyone()

        # RANK 0 SAVES, BUT EVERY RANK LEAVES THIS FUNCTION TOGETHER.  (Changed 2026-07-13.)
        #
        # This used to `return` early on non-main ranks, with no try/except around torch.save and
        # no exit barrier. So if rank 0 raised -- and on a 60 GB-capped home, an over-quota
        # torch.save of a ~10 GB checkpoint is not hypothetical -- it unwound out of train() while
        # ranks 1-7 sat blocked in the next collective. Result: an 8-GPU HANG until the NCCL
        # watchdog or the wall clock killed it, losing the node AND the run, instead of failing
        # fast with the actual error.
        #
        # Now: rank 0's failure is caught, every rank reaches the exit barrier, the failure is
        # broadcast, and all 8 raise together.
        save_error = None
        if self.accelerator.is_main_process:
            try:
                self._write_checkpoint(metrics, batch_idx, archive)
            except Exception as e:                    # noqa: BLE001 -- deliberately broad
                save_error = e
                logger.error(f"CHECKPOINT SAVE FAILED on rank 0: {type(e).__name__}: {e}")

        self.accelerator.wait_for_everyone()          # exit barrier: nobody is left behind

        failed = save_error is not None
        if self.accelerator.num_processes > 1:
            flag = torch.tensor([0 if failed else 1], device=self.accelerator.device)
            torch.distributed.broadcast(flag, src=0)  # rank 0's verdict, for everyone
            failed = flag.item() == 0
        if failed:
            raise RuntimeError(
                "Checkpoint save failed on rank 0 (see the error above). Failing all ranks "
                "deliberately: the alternative is 7 ranks hanging in the next collective."
            ) from save_error

    def _write_checkpoint(self, metrics, batch_idx, archive):
        """The actual save. MAIN PROCESS ONLY -- called from save_checkpoint()."""
        checkpoint_dir = self.checkpoint_path

        # Get unwrapped model state
        unwrapped_model = self.accelerator.unwrap_model(self.model)

        # DECIDE `best` BEFORE SERIALIZING.  (Changed 2026-07-13.)
        #
        # The old order updated self.best_metric AFTER building the dict, so every checkpoint
        # on disk stored the PREVIOUS best -- and --resume then restored that stale value,
        # letting an already-beaten score win again. Decide first, write the decided value.
        #
        # Mid-epoch checkpoints (batch_idx is not None) carry no val metrics and are never
        # best.pt candidates.
        selection_score = metrics.get(self.SELECTION_METRIC)
        is_best = (
            batch_idx is None
            and selection_score is not None
            and math.isfinite(selection_score)
            and selection_score > self.best_metric
        )
        if is_best:
            self.best_metric = selection_score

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
            # WHICH metric best_metric holds. Without this, a checkpoint written by the old
            # val_loss-selecting trainer (best_metric ~ 248.4) would be restored on resume and
            # compared against an F1 in [0, 1] -- nothing would ever beat it and best.pt would
            # never update again. load_checkpoint() refuses a mismatched name.
            'best_metric_name': self.SELECTION_METRIC,
            'rng_state': rng_state,
            'batch_idx': batch_idx,  # None for end-of-epoch, int for mid-epoch
            'sampler_epoch': self.epoch,  # For deterministic shuffling
        }

        # Serialize ONCE, then hardlink the aliases.  (Changed 2026-07-12.)
        #
        # This used to call torch.save() up to THREE times per save event -- latest.pt,
        # epoch_N.pt and best.pt -- each a full re-serialization of the SAME dict (861M
        # params + two AdamW moments). Measured on a real run: 3 x 10.08 GB = ~30 GB
        # written per save, for three byte-identical files.
        #
        # A hardlink costs one inode and zero bytes. They are write-once files, so sharing
        # an inode is safe -- and if epoch_N.pt is later deleted, the link keeps the data
        # alive for latest.pt / best.pt.
        primary = (checkpoint_dir / f"epoch_{self.epoch}.pt" if batch_idx is None
                   else checkpoint_dir / f"step_{self.global_step}.pt")

        # ATOMIC: write to a temp name, then rename into place.  (Changed 2026-07-13.)
        #
        # `torch.save(checkpoint, primary)` wrote STRAIGHT to the final path. A preemption or an
        # over-quota failure part-way through left a TRUNCATED ~10 GB `epoch_N.pt` sitting at the
        # real filename -- a file that looks like a checkpoint and fails to load. On a 60 GB-capped
        # home that is a realistic Tuesday, not a thought experiment.
        #
        # os.replace() is atomic within a filesystem: the final name either points at the OLD bytes
        # or the COMPLETE new ones, never at a half-written file.
        tmp = primary.with_suffix(".pt.tmp")
        try:
            torch.save(checkpoint, tmp)
            os.replace(tmp, primary)
        finally:
            if tmp.exists():
                tmp.unlink()          # a failed save leaves no corpse pretending to be a checkpoint

        if batch_idx is not None:
            logger.info(f"Mid-epoch checkpoint saved at step {self.global_step}, batch {batch_idx}")

        def _alias(dst: Path) -> None:
            """Point `dst` at the bytes we just wrote. Hardlink; copy across devices.

            NEVER unlink `dst` before the replacement exists. The old code did
                dst.unlink(); os.link(primary, dst)
            with a `shutil.copyfile` fallback -- so on the copy path the previous best.pt was
            ALREADY DELETED when the copy began, and a copy that then failed (quota!) destroyed
            the last good checkpoint with nothing to fall back to. Build the new link under a temp
            name and os.replace() it over the old one: atomic, and the old file survives until the
            new one is complete.
            """
            dst_tmp = dst.with_suffix(".pt.tmp")
            try:
                if dst_tmp.exists():
                    dst_tmp.unlink()
                try:
                    os.link(primary, dst_tmp)
                except OSError:
                    shutil.copyfile(primary, dst_tmp)  # different filesystem, or links unsupported
                os.replace(dst_tmp, dst)               # atomic swap; old dst survives until now
            finally:
                if dst_tmp.exists():
                    dst_tmp.unlink()

        _alias(checkpoint_dir / "latest.pt")

        if is_best:
            _alias(checkpoint_dir / "best.pt")
            logger.info(
                f"New best model saved (epoch {self.epoch}, "
                f"{self.SELECTION_METRIC}: {selection_score:.4f})"
            )

        # A validation-only save: the bytes live on through latest.pt / best.pt (hardlinks
        # to this same inode), so dropping the archive link frees the name, not the data.
        # Without this, making every val epoch a best.pt candidate would leave a ~10 GB
        # epoch_N.pt for every validation instead of every save_freq.
        if not archive and batch_idx is None:
            try:
                primary.unlink()
            except OSError as e:
                logger.warning(f"Could not remove the non-archived checkpoint {primary}: {e}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load checkpoint with complete training state for exact resumption.

        Restores model, optimizer, scheduler, RNG states, and resume position.
        """
        if self.accelerator.is_main_process:
            logger.info(f"Loading checkpoint from {checkpoint_path}")

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.accelerator.device,
            # torch>=2.6 defaults weights_only=True, which REFUSES to unpickle the numpy
            # RNG state we save ('rng_state'->'numpy' = np.random.get_state(), a tuple
            # holding a numpy array). Without this, torch.load raises
            #   WeightsUnpickler error: Unsupported global:
            #   GLOBAL numpy.core.multiarray._reconstruct ...
            # and --resume dies before it reads a single tensor. That is why no run has
            # ever logged "Resumed from": resume was not merely buggy, it was IMPOSSIBLE.
            # Safe here: these are OUR checkpoints, written by OUR training run, on OUR
            # filesystem. Every eval script in the repo already loads them this way.
            weights_only=False,
        )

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

        # Restore best_metric -- but ONLY if it was recorded under the metric we now select on.
        #
        # best.pt used to be chosen by val_loss (lower-is-better, order ~100s); it is now chosen
        # by the macro F1 (higher-is-better, in [0, 1]). Restoring a legacy best_metric of e.g.
        # 248.4 into an F1 comparison would mean no epoch could ever beat it, and best.pt would
        # silently never update again for the rest of the run. A checkpoint that does not name
        # its metric, or names a different one, gets the -inf sentinel: the first validation
        # after the resume re-establishes the best.
        saved_name = checkpoint.get('best_metric_name')
        if saved_name == self.SELECTION_METRIC and 'best_metric' in checkpoint:
            self.best_metric = checkpoint['best_metric']
        else:
            self.best_metric = float('-inf')
            if self.accelerator.is_main_process and 'best_metric' in checkpoint:
                logger.warning(
                    f"Checkpoint's best_metric was recorded under {saved_name!r}, but selection "
                    f"now runs on {self.SELECTION_METRIC!r}. Discarding it; the first validation "
                    f"after this resume re-establishes best.pt."
                )

        # RNG on resume: RE-SEED PER RANK. Do NOT restore the checkpoint's rng_state.
        #
        # WHY THE OLD CODE WAS A SILENT DISASTER (fixed 2026-07-13):
        # `save_checkpoint` early-returns on every non-main rank, so the `rng_state` in the
        # file is RANK 0's torch/numpy/python state -- there is no such thing as "the" RNG
        # state of an 8-rank run. The old restore block then applied that single state on
        # EVERY rank, with no rank guard (only the log line was guarded). Result: after any
        # --resume, all 8 ranks carried rank 0's global RNG.
        #
        # That is fatal here, because the global RNG is exactly what decorrelates the ranks:
        #   * data/augment.py draws from the GLOBAL np.random (22 call sites);
        #   * the train DataLoader is built with no `generator=`, so torch derives each
        #     worker's `_base_seed` from the GLOBAL torch RNG, and the workers seed their
        #     numpy from f(_base_seed, worker_id);
        #   * `set_seed(config.seed, device_specific=True)` at setup is the ONE thing that
        #     makes those global streams differ per rank (it adds process_index to the seed).
        # So restoring rank 0's state onto all 8 ranks wiped that out and gave every rank
        # IDENTICAL flips/rotations/photometrics -- reinstating, on every resume, the ~8x
        # augmentation-entropy collapse that was fixed on 2026-07-12. Nothing crashed, nothing
        # warned, and the loss curve looked FINE (less diverse augmentation is easier to fit).
        #
        # THE FIX: re-seed deterministically from the epoch we are resuming at, with
        # device_specific=True so the per-rank offset is reapplied. We give up bit-exact
        # continuation of the original augmentation stream -- which buys nothing, it is just
        # noise -- and keep the two properties that actually matter:
        #   * ranks stay decorrelated (the whole point);
        #   * the run is still reproducible: (seed, epoch) -> the same streams every time.
        # `rng_state` is still WRITTEN to checkpoints (harmless, and old checkpoints stay
        # loadable); it is simply no longer restored. Deliberately ignored, not forgotten.
        _resume_seed = int(self.config.seed) + int(checkpoint['epoch']) + 1
        set_seed(_resume_seed, device_specific=True)
        if self.accelerator.is_main_process:
            logger.info(
                f"RNG re-seeded per-rank for resume: base={_resume_seed} "
                f"(seed={self.config.seed} + epoch={checkpoint['epoch']} + 1), device_specific=True. "
                f"Checkpoint 'rng_state' is intentionally NOT restored -- it holds rank 0's state "
                f"only, and applying it to all ranks would collapse per-rank augmentation entropy."
            )

        # Store batch_idx for mid-epoch resumption (None = start of next epoch)
        self.resume_batch_idx = checkpoint.get('batch_idx', None)

        # ---------------------------------------------------------------------
        # `self.epoch += 1` MUST run on EVERY rank. It used to sit inside the
        # `is_main_process` guard below, alongside the logging.
        #
        # load_checkpoint() is called on every rank (scripts/train.py:148, no guard),
        # so rank 0 would resume at epoch N+1 while ranks 1-7 resumed at epoch N.
        # train() then iterates `for epoch in range(self.epoch, num_epochs)` and fires
        # validation on `(epoch + 1) % val_freq == 0` -- so the ranks end up DISAGREEING
        # ABOUT WHICH EPOCHS ARE VALIDATION EPOCHS. validate() has no rank guard and
        # calls accelerator.gather() -- a COLLECTIVE. Seven ranks enter it; rank 0 skips
        # straight into the next epoch's backward(). Mismatched collectives => NCCL hang.
        #
        # With the anchor's val_freq=10 / save_freq=25 this diverges on loop iteration 0
        # when resuming from epoch_49.pt, and by iteration 4 from epoch_24/74. And it is
        # not probabilistic: `save_steps_freq` is unset everywhere, so every checkpoint is
        # end-of-epoch, so `resume_batch_idx` is always None, so this branch is ALWAYS taken.
        #
        # Rule of thumb this violated: `is_main_process` may wrap I/O (logging, saving)
        # but NEVER state. The moment it wraps state, the ranks diverge.
        # ---------------------------------------------------------------------
        if self.resume_batch_idx is None:
            # End-of-epoch checkpoint: the saved epoch is COMPLETE, so start the next one.
            self.epoch += 1

        if self.accelerator.is_main_process:
            if self.resume_batch_idx is not None:
                logger.info(f"Resumed from epoch {self.epoch}, step {self.global_step}, batch {self.resume_batch_idx}")
            else:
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
            checkpoint = torch.load(
            checkpoint_path,
            map_location=self.accelerator.device,
            # torch>=2.6 defaults weights_only=True, which REFUSES to unpickle the numpy
            # RNG state we save ('rng_state'->'numpy' = np.random.get_state(), a tuple
            # holding a numpy array). Without this, torch.load raises
            #   WeightsUnpickler error: Unsupported global:
            #   GLOBAL numpy.core.multiarray._reconstruct ...
            # and --resume dies before it reads a single tensor. That is why no run has
            # ever logged "Resumed from": resume was not merely buggy, it was IMPOSSIBLE.
            # Safe here: these are OUR checkpoints, written by OUR training run, on OUR
            # filesystem. Every eval script in the repo already loads them this way.
            weights_only=False,
        )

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
            checkpoint = torch.load(
            checkpoint_path,
            map_location=self.accelerator.device,
            # torch>=2.6 defaults weights_only=True, which REFUSES to unpickle the numpy
            # RNG state we save ('rng_state'->'numpy' = np.random.get_state(), a tuple
            # holding a numpy array). Without this, torch.load raises
            #   WeightsUnpickler error: Unsupported global:
            #   GLOBAL numpy.core.multiarray._reconstruct ...
            # and --resume dies before it reads a single tensor. That is why no run has
            # ever logged "Resumed from": resume was not merely buggy, it was IMPOSSIBLE.
            # Safe here: these are OUR checkpoints, written by OUR training run, on OUR
            # filesystem. Every eval script in the repo already loads them this way.
            weights_only=False,
        )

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
            did_validate = (epoch + 1) % self.config.val_freq == 0
            if did_validate:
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

            # Save checkpoint.  EVERY VALIDATION IS A best.pt CANDIDATE.  (Changed 2026-07-13.)
            #
            # This used to save only on `save_freq`, which meant best.pt was only ever even
            # CONSIDERED where save_freq and val_freq coincide -- for the anchor's
            # save_freq=25 / val_freq=10 / 100 epochs, that is epochs 49 and 99: two of the ten
            # validations. The other eight computed a full 11k-tile metric and threw the
            # selection away. Worse, a job dying before epoch 49 left NO best.pt at all, and
            # E3.1/E3.2/E3.3/E3.4 all load it.
            #
            # Now: validation epochs save too, but `archive=False` drops their per-epoch copy
            # afterwards -- best.pt/latest.pt hold the bytes. So the archive cadence on disk is
            # still exactly save_freq, while selection sees every validation.
            is_archive_epoch = (epoch + 1) % self.config.save_freq == 0
            if is_archive_epoch or did_validate:
                self.save_checkpoint(train_metrics, archive=is_archive_epoch)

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


if __name__ == "__main__":
    # This module is a LIBRARY. It is deliberately not runnable.
    #
    # It used to carry a main() and this guard, so it looked like an entry point -- and it is
    # the first thing a newcomer tries. Running it goes straight to a Triton/ptxas crash on
    # B300, because it skips every step scripts/train.py exists to guarantee:
    #
    #   1. b300_patch.configure_triton_ptxas()  BEFORE torch is imported
    #   2. a distributed process group           (SAM3's losses all_reduce even on 1 GPU)
    #   3. fa3_patch.apply()                     BEFORE this module imports build_sam3_image_model
    #   4. b300_patch.apply()                    before the model is built
    #   5. the E0.8 perf bundle, and the arm's patches in their canonical order
    #
    # Fail with the answer instead of a stack trace 300 lines deep in Triton.
    raise SystemExit(
        "accelerate_trainer.py is a library, not an entry point — running it directly skips "
        "the B300 ptxas fix, the distributed init, and every runtime patch, and it will crash.\n\n"
        "Use the launcher:\n"
        "    accelerate launch --num_processes=8 -m cellsam3.training.train \\\n"
        "        --config cellsam3/training/configs/cellsam3_v4_baseline_short.yaml --patches mxfp8\n\n"
        "See docs/training.md."
    )
