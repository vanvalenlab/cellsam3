"""
CellSAM3 Trainer - extends SAM3's Trainer to add Wandb support and fix validation.
"""

import os
import time
from collections import OrderedDict

import torch.distributed as dist
from sam3.train.trainer import Trainer, unwrap_ddp_if_wrapped
from sam3.train.utils.train_utils import (
    get_machine_local_and_dist_rank,
    AverageMeter,
    MemMeter,
    ProgressMeter,
    Phase,
)
from wandb_logger import ExtendedLogger


class GradientAccumulationDataLoader:
    """
    Wrapper that groups batches from a dataloader into lists for gradient accumulation.

    SAM3's trainer expects batches to be pre-grouped when gradient_accumulation_steps > 1.
    This wrapper yields lists of `accumulation_steps` batches at a time.

    By default, partial batches at the end of an epoch are dropped to avoid issues
    with SAM3's assertion that expects exactly accumulation_steps batches.
    Set drop_last=False to include partial batches (our _run_step handles this).
    """

    def __init__(self, dataloader, accumulation_steps, drop_last=False):
        self.dataloader = dataloader
        self.accumulation_steps = accumulation_steps
        self.drop_last = drop_last

    def __iter__(self):
        batch_group = []
        for batch in self.dataloader:
            batch_group.append(batch)
            if len(batch_group) == self.accumulation_steps:
                yield batch_group
                batch_group = []
        # Yield any remaining batches (partial group at end of epoch)
        # Our _run_step override handles partial batches correctly
        if batch_group and not self.drop_last:
            yield batch_group

    def __len__(self):
        # Number of grouped batches (optimizer steps per epoch)
        base_len = len(self.dataloader)
        if self.drop_last:
            return base_len // self.accumulation_steps
        return (base_len + self.accumulation_steps - 1) // self.accumulation_steps

    def set_epoch(self, epoch):
        """Pass through set_epoch for DistributedSampler."""
        if hasattr(self.dataloader, 'set_epoch'):
            self.dataloader.set_epoch(epoch)
        elif hasattr(self.dataloader, 'sampler') and hasattr(self.dataloader.sampler, 'set_epoch'):
            self.dataloader.sampler.set_epoch(epoch)


class CellSAM3Trainer(Trainer):
    """
    Extended SAM3 Trainer with Wandb logging support and validation fix.

    Overrides:
    1. Logger initialization to use ExtendedLogger (TensorBoard + Wandb)
    2. _step to manually compute matching indices during validation
    3. val_epoch to explicitly log metrics to Wandb
    4. _setup_torch_dist_and_backend to skip if already initialized
    5. Defensive fixes to prevent NaN cascades from degenerate predictions
    """

    # Minimum box dimension (normalized) to prevent degenerate boxes
    # 0.01 = 1% of image width/height, prevents GIoU numerical issues
    MIN_BOX_DIM = 0.01
    # Gradient norm threshold for explosion warning
    GRAD_NORM_EXPLOSION_THRESHOLD = 100.0
    # Track gradient explosion for early warning
    GRAD_EXPLOSION_WINDOW = 5  # Check last N steps
    # Check weights for NaN every N steps
    WEIGHT_CHECK_FREQUENCY = 100

    def __init__(self, freeze_vision_backbone: bool = False, skip_prediction_sanitization: bool = False, **kwargs):
        """
        Initialize CellSAM3Trainer.

        Args:
            freeze_vision_backbone: If True, freeze vision backbone parameters
                to prevent gradient computation. Saves memory and preserves
                pretrained features for tracking.
            skip_prediction_sanitization: If True, skip the prediction sanitization
                step that clamps degenerate boxes. Use with aggressive gradient
                clipping as the primary defense against instability.
            **kwargs: Arguments passed to parent Trainer class.
        """
        self.freeze_vision_backbone = freeze_vision_backbone
        self.skip_prediction_sanitization = skip_prediction_sanitization
        # Track gradient norms for explosion detection
        self._grad_norm_history = []
        # Count of prediction sanitizations (for logging)
        self._sanitization_count = 0
        if skip_prediction_sanitization:
            print("WARNING: Prediction sanitization DISABLED - relying on gradient clipping for stability")
        super().__init__(**kwargs)

    def _sanitize_predictions(self, find_stages):
        """
        Sanitize model predictions to prevent NaN/Inf in loss computation.

        This defensively clamps box dimensions and replaces NaN/Inf values
        to prevent the Hungarian matcher from crashing. The root cause is
        model predictions becoming degenerate during training, not bad data.

        Args:
            find_stages: SAM3Output (list of stage output dicts)

        Returns:
            Tuple of (sanitized_stages, had_issues) where had_issues indicates
            if any sanitization was needed.
        """
        import logging
        import torch

        had_issues = False
        n_nan_fixed = 0
        n_inf_fixed = 0
        n_degenerate_fixed = 0

        for stage_out in find_stages:
            # SAM3 stores predictions in 'pred_boxes' key (cxcywh normalized format)
            if 'pred_boxes' in stage_out:
                boxes = stage_out['pred_boxes']
                needs_modification = False

                # Check for NaN
                nan_mask = torch.isnan(boxes)
                if nan_mask.any():
                    n_nan = nan_mask.sum().item()
                    n_nan_fixed += n_nan
                    had_issues = True
                    needs_modification = True

                # Check for Inf
                inf_mask = torch.isinf(boxes)
                if inf_mask.any():
                    n_inf = inf_mask.sum().item()
                    n_inf_fixed += n_inf
                    had_issues = True
                    needs_modification = True

                # Clamp width and height (last two dims) to minimum value
                # Boxes are in cxcywh format: [cx, cy, w, h]
                if boxes.shape[-1] == 4:
                    # Check for degenerate boxes before clamping
                    w = boxes[..., 2]
                    h = boxes[..., 3]
                    degenerate_mask = (w < self.MIN_BOX_DIM) | (h < self.MIN_BOX_DIM)
                    if degenerate_mask.any():
                        n_degenerate = degenerate_mask.sum().item()
                        n_degenerate_fixed += n_degenerate
                        had_issues = True
                        needs_modification = True

                # Only clone and modify if needed (preserves autograd graph when no issues)
                if needs_modification:
                    # Clone to avoid in-place modification breaking autograd
                    boxes = boxes.clone()

                    # Replace NaN with center of image (0.5)
                    if nan_mask.any():
                        boxes = torch.where(nan_mask, torch.tensor(0.5, device=boxes.device, dtype=boxes.dtype), boxes)

                    # Replace Inf with clamped values
                    if inf_mask.any():
                        boxes = torch.where(inf_mask, torch.tensor(0.5, device=boxes.device, dtype=boxes.dtype), boxes)

                    # Clamp box coordinates to valid range [0, 1]
                    boxes = boxes.clamp(0.0, 1.0)

                    # Clamp width and height to minimum (using concat to avoid in-place)
                    if boxes.shape[-1] == 4:
                        cx_cy = boxes[..., :2]
                        w_clamped = boxes[..., 2:3].clamp(min=self.MIN_BOX_DIM)
                        h_clamped = boxes[..., 3:4].clamp(min=self.MIN_BOX_DIM)
                        boxes = torch.cat([cx_cy, w_clamped, h_clamped], dim=-1)

                    stage_out['pred_boxes'] = boxes

            # Also check logits for NaN/Inf
            if 'pred_logits' in stage_out:
                logits = stage_out['pred_logits']
                if torch.isnan(logits).any() or torch.isinf(logits).any():
                    had_issues = True
                    # Clone and clamp logits to reasonable range to prevent softmax overflow
                    stage_out['pred_logits'] = logits.clone().clamp(-100, 100)

            # Check pred_masks for NaN/Inf (used in dice/mask loss)
            if 'pred_masks' in stage_out:
                masks = stage_out['pred_masks']
                if torch.isnan(masks).any() or torch.isinf(masks).any():
                    had_issues = True
                    logging.warning("[_sanitize_predictions] NaN/Inf detected in pred_masks!")
                    # Replace NaN/Inf with zeros (neutral for sigmoid)
                    masks = masks.clone()
                    masks = torch.where(torch.isnan(masks) | torch.isinf(masks),
                                       torch.zeros_like(masks), masks)
                    stage_out['pred_masks'] = masks

        if had_issues:
            self._sanitization_count += 1
            if self._sanitization_count <= 10 or self._sanitization_count % 100 == 0:
                logging.warning(
                    f"[_sanitize_predictions] Fixed predictions: "
                    f"NaN={n_nan_fixed}, Inf={n_inf_fixed}, degenerate={n_degenerate_fixed} "
                    f"(total sanitizations: {self._sanitization_count})"
                )

        return find_stages, had_issues

    def _check_gradient_health(self):
        """
        Check gradient norms and detect potential explosion.

        Returns:
            Tuple of (grad_norm, is_exploding) where is_exploding indicates
            if gradients are trending toward explosion.
        """
        import torch
        import logging

        # Compute total gradient norm
        total_norm = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2).item()
                total_norm += param_norm ** 2
        total_norm = total_norm ** 0.5

        # Track history
        self._grad_norm_history.append(total_norm)
        if len(self._grad_norm_history) > self.GRAD_EXPLOSION_WINDOW:
            self._grad_norm_history.pop(0)

        # Check for explosion
        is_exploding = False
        if total_norm > self.GRAD_NORM_EXPLOSION_THRESHOLD:
            is_exploding = True
            logging.warning(
                f"[_check_gradient_health] High gradient norm: {total_norm:.2f} "
                f"(threshold: {self.GRAD_NORM_EXPLOSION_THRESHOLD})"
            )

        # Check for rapid increase (potential cascade starting)
        if len(self._grad_norm_history) >= 3:
            recent = self._grad_norm_history[-3:]
            if all(recent[i] < recent[i+1] for i in range(len(recent)-1)):
                # Monotonically increasing
                if recent[-1] > 2 * recent[0]:
                    logging.warning(
                        f"[_check_gradient_health] Gradient norm increasing rapidly: "
                        f"{recent[0]:.2f} -> {recent[-1]:.2f}"
                    )

        return total_norm, is_exploding

    def _setup_torch_dist_and_backend(self, cuda_conf, distributed_conf) -> None:
        """
        Override to skip process group initialization if already done.

        This allows run_training.py to initialize the process group before
        Hydra instantiates the TorchDataset objects (which need DistributedSampler).
        """
        import torch

        # Set CUDA settings
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic = cuda_conf.cudnn_deterministic
            torch.backends.cudnn.benchmark = cuda_conf.cudnn_benchmark
            torch.backends.cuda.matmul.allow_tf32 = (
                cuda_conf.matmul_allow_tf32
                if cuda_conf.matmul_allow_tf32 is not None
                else cuda_conf.allow_tf32
            )
            torch.backends.cudnn.allow_tf32 = (
                cuda_conf.cudnn_allow_tf32
                if cuda_conf.cudnn_allow_tf32 is not None
                else cuda_conf.allow_tf32
            )

        # Skip process group initialization if already done
        if dist.is_initialized():
            self.rank = dist.get_rank()
            print(f"Process group already initialized. Rank: {self.rank}")
        else:
            # Fall back to parent behavior
            from sam3.train.utils.train_utils import setup_distributed_backend
            self.rank = setup_distributed_backend(
                distributed_conf.backend, distributed_conf.timeout_mins
            )

    def _maybe_instantiate(self, obj):
        """Instantiate if it's a config dict, otherwise return as-is.

        Handles two cases:
        1. Config dict: instantiate it
        2. TorchDataset with uninstantiated nested configs: fix dataset, collate_fn, AND sampler

        CRITICAL: When _recursive_: false is used, TorchDataset.__init__ creates a
        DistributedSampler with the config dict instead of the actual dataset.
        This causes len(sampler) to return the number of config keys (e.g., 11)
        instead of the actual dataset size. We must recreate the sampler after
        instantiating the real dataset.
        """
        import logging
        from hydra.utils import instantiate
        from omegaconf import DictConfig, OmegaConf
        from sam3.train.data.torch_dataset import TorchDataset
        from torch.utils.data import DistributedSampler

        if obj is None:
            return None

        # Case 1: Already instantiated TorchDataset but with dict nested configs
        # This happens when _recursive_: false prevents nested config instantiation
        if isinstance(obj, TorchDataset):
            # Fix uninstantiated dataset
            dataset_was_dict = isinstance(obj.dataset, (dict, DictConfig))
            if dataset_was_dict:
                logging.info(f"[_maybe_instantiate] TorchDataset has dict dataset, instantiating...")
                obj.dataset = instantiate(obj.dataset, _convert_="all")
                logging.info(f"[_maybe_instantiate] Nested dataset instantiated: {type(obj.dataset)}")
                logging.info(f"[_maybe_instantiate] Dataset length: {len(obj.dataset)}")

            # Fix uninstantiated collate_fn
            if isinstance(obj.collate_fn, (dict, DictConfig)):
                logging.info(f"[_maybe_instantiate] TorchDataset has dict collate_fn, instantiating...")
                obj.collate_fn = instantiate(obj.collate_fn, _convert_="all")
                logging.info(f"[_maybe_instantiate] collate_fn instantiated: {type(obj.collate_fn)}")

            # CRITICAL: Recreate DistributedSampler with the actual dataset
            # The sampler was created with the dict, so it has the wrong length
            if dataset_was_dict and obj.sampler is not None:
                old_sampler_len = len(obj.sampler)
                logging.info(f"[_maybe_instantiate] Recreating DistributedSampler (old length: {old_sampler_len})")
                obj.sampler = DistributedSampler(obj.dataset, shuffle=obj.shuffle)
                new_sampler_len = len(obj.sampler)
                logging.info(f"[_maybe_instantiate] New sampler length: {new_sampler_len}")

            return obj

        # Case 2: Config dict - instantiate it
        if isinstance(obj, (dict, DictConfig)):
            return instantiate(obj, _convert_="all")

        return obj

    def _setup_components(self):
        """Override to use ExtendedLogger instead of Logger"""
        import logging
        import torch
        import torch.nn as nn
        from hydra.utils import instantiate
        from sam3.train.utils.train_utils import Phase
        from sam3.train.utils.train_utils import collect_dict_keys
        from sam3.train.trainer import print_model_summary
        from omegaconf import DictConfig

        # Skip dict_keys collection - we use a simple single-dataset setup
        # The parent class validation can be handled elsewhere if needed

        logging.info("Setting up components: Model, loss, optim, meters etc.")
        self.epoch = 0
        self.steps = {Phase.TRAIN: 0, Phase.VAL: 0}

        # Track global cumulative training steps for Wandb (never resets)
        self.global_train_step = 0

        # Use ExtendedLogger instead of Logger
        self.logger = ExtendedLogger(self.logging_conf)

        # Handle model - may be already instantiated by Hydra or a config dict
        self.model = self._maybe_instantiate(self.model_conf)

        # Freeze vision backbone if configured
        if getattr(self, 'freeze_vision_backbone', False):
            self._freeze_vision_backbone()

        print_model_summary(self.model)

        self.loss = None
        if self.loss_conf:
            loss_result = self._maybe_instantiate(self.loss_conf)
            if isinstance(loss_result, dict):
                self.loss = nn.ModuleDict(loss_result)
            else:
                # Already a ModuleDict or similar
                self.loss = loss_result

        self.meters = {}
        self.best_meter_values = {}
        if self.meters_conf:
            self.meters = self._maybe_instantiate(self.meters_conf)

        self.scaler = torch.amp.GradScaler(
            self.device,
            enabled=self.optim_conf.amp.enabled if self.optim_conf else False,
        )

        self.gradient_clipper = (
            self._maybe_instantiate(self.optim_conf.gradient_clip) if self.optim_conf else None
        )
        self.gradient_logger = (
            self._maybe_instantiate(self.optim_conf.gradient_logger) if self.optim_conf else None
        )

        logging.info("Finished setting up components: Model, loss, optim, meters etc.")

    def _move_to_device(self):
        """
        Override to clear decoder's coord cache after moving model to device.

        SAM3's decoder has a coordinate cache that gets initialized with device="cuda"
        (defaulting to cuda:0). In multi-GPU DDP training, this causes device mismatch
        errors because the cache tensors stay on cuda:0 while the model replica on cuda:1
        expects tensors on cuda:1.

        This fix clears the cache after the model is moved to the correct device,
        forcing it to be re-initialized with the correct device during the first forward pass.
        """
        import logging

        # Call parent to move model to device
        super()._move_to_device()

        # Clear decoder coord caches so they get re-initialized on correct device
        model = unwrap_ddp_if_wrapped(self.model)

        # Navigate to the decoder - SAM3's model structure is:
        # Sam3Image -> transformer -> decoder (TransformerDecoder)
        # The decoder is at model.transformer.decoder, NOT model.decoder
        decoder = None

        # Try the correct path first: model.transformer.decoder
        if hasattr(model, 'transformer') and hasattr(model.transformer, 'decoder'):
            decoder = model.transformer.decoder
        # Fallback: direct decoder attribute (different model structures)
        elif hasattr(model, 'decoder'):
            decoder = model.decoder
        # Fallback: check for module wrapper (DDP)
        elif hasattr(model, 'module'):
            if hasattr(model.module, 'transformer') and hasattr(model.module.transformer, 'decoder'):
                decoder = model.module.transformer.decoder
            elif hasattr(model.module, 'decoder'):
                decoder = model.module.decoder

        if decoder is not None:
            # Clear the compilable cache (used for torch.compile)
            # This is the main cache that causes device mismatch issues
            if hasattr(decoder, 'compilable_cord_cache') and decoder.compilable_cord_cache is not None:
                logging.info(f"[_move_to_device] Clearing decoder.compilable_cord_cache for multi-GPU compatibility")
                decoder.compilable_cord_cache = None

            # Also reset the stored size so cache is rebuilt on next forward
            if hasattr(decoder, 'compilable_stored_size'):
                decoder.compilable_stored_size = None

            # Clear the dict-based cache
            if hasattr(decoder, 'coord_cache') and decoder.coord_cache:
                logging.info(f"[_move_to_device] Clearing decoder.coord_cache ({len(decoder.coord_cache)} entries)")
                decoder.coord_cache = {}
        else:
            logging.warning("[_move_to_device] Could not find decoder to clear coord cache")

    def _freeze_vision_backbone(self):
        """
        Freeze the vision backbone parameters to prevent gradient computation.

        This saves memory and computation when fine-tuning only the decoder/head.
        Also preserves pretrained features which may help maintain tracking ability.
        """
        import logging

        model = self.model
        frozen_count = 0
        total_frozen_params = 0

        # Navigate to vision backbone - SAM3 structure: model.backbone.vision_backbone
        vision_backbone = None
        if hasattr(model, 'backbone') and hasattr(model.backbone, 'vision_backbone'):
            vision_backbone = model.backbone.vision_backbone
        elif hasattr(model, 'module'):  # DDP wrapped
            if hasattr(model.module, 'backbone') and hasattr(model.module.backbone, 'vision_backbone'):
                vision_backbone = model.module.backbone.vision_backbone

        if vision_backbone is not None:
            for name, param in vision_backbone.named_parameters():
                param.requires_grad = False
                frozen_count += 1
                total_frozen_params += param.numel()

            logging.info(f"[_freeze_vision_backbone] Froze {frozen_count} parameters "
                        f"({total_frozen_params / 1e6:.1f}M params) in vision backbone")
        else:
            logging.warning("[_freeze_vision_backbone] Could not find vision backbone to freeze")

        # Log trainable vs frozen parameter counts
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        logging.info(f"[_freeze_vision_backbone] Trainable: {trainable_params/1e6:.1f}M / "
                    f"Total: {total_params/1e6:.1f}M parameters")

    def _setup_dataloaders(self):
        """
        Override to handle pre-instantiated datasets from Hydra _convert_="all".

        When using _convert_="all", datasets may already be TorchDataset objects
        instead of config dicts. This also converts OmegaConf DictConfig to plain
        dict, so we use dict-style access.
        """
        from sam3.train.utils.train_utils import Phase

        self.train_dataset = None
        self.val_dataset = None

        if self.mode in ["train", "val"]:
            # data_conf may be dict or DictConfig - use .get() for both
            val_conf = self.data_conf.get(Phase.VAL, None) if hasattr(self.data_conf, 'get') else self.data_conf.get('val', None)
            self.val_dataset = self._maybe_instantiate(val_conf)

        if self.mode in ["train", "train_only"]:
            # data_conf may be dict or DictConfig - access 'train' appropriately
            if hasattr(self.data_conf, 'train'):
                train_conf = self.data_conf.train
            else:
                train_conf = self.data_conf.get('train', self.data_conf['train'])
            self.train_dataset = self._maybe_instantiate(train_conf)

    def _construct_optimizers(self):
        """
        Override to handle pre-instantiated partial functions from Hydra.

        When using `_convert_="all"` with Hydra, configs with `_partial_: true`
        become functools.partial objects. The parent's construct_optimizer tries
        to instantiate them again, which fails. This override handles both cases.
        """
        from sam3.train.optim.optimizer import Optimizer
        from sam3.train.optim.optimizer import (
            get_module_cls_to_param_names,
            _unix_pattern_to_parameter_names,
            set_default_parameters,
            map_scheduler_cfgs_to_param_groups,
            validate_param_group_params,
        )
        import hydra

        model = self.model
        optimizer_conf = self.optim_conf.optimizer
        options_conf = self.optim_conf.options
        param_group_modifiers_conf = self.optim_conf.param_group_modifiers

        # Build param allowlist and named parameters dict
        param_allowlist = {name for name, _ in model.named_parameters()}
        named_parameters = {
            name: param
            for name, param in model.named_parameters()
            if name in param_allowlist
        }

        # Get all parameter names
        all_parameter_names = {
            name for name, _ in model.named_parameters() if name in param_allowlist
        }
        module_cls_to_all_param_names = get_module_cls_to_param_names(
            model, param_allowlist
        )

        # Build scheduler configs
        scheduler_cfgs_per_option = hydra.utils.instantiate(options_conf)
        all_scheduler_cfgs = []
        for option, scheduler_cfgs in scheduler_cfgs_per_option.items():
            for config in scheduler_cfgs:
                config.option = option
                config.parameter_names = _unix_pattern_to_parameter_names(
                    config, all_parameter_names, module_cls_to_all_param_names
                )
            set_default_parameters(scheduler_cfgs, all_parameter_names)
            all_scheduler_cfgs.append(scheduler_cfgs)

        # Apply param group modifiers - handle both config dicts and pre-instantiated partials
        if param_group_modifiers_conf:
            for custom_param_modifier in param_group_modifiers_conf:
                # Check if already a callable (functools.partial from Hydra pre-instantiation)
                if callable(custom_param_modifier) and not isinstance(custom_param_modifier, type):
                    # Already instantiated as a partial - just call it
                    pass
                else:
                    # Config dict - need to instantiate
                    custom_param_modifier = hydra.utils.instantiate(custom_param_modifier)
                all_scheduler_cfgs = custom_param_modifier(
                    scheduler_cfgs=all_scheduler_cfgs, model=model
                )

        # Build param groups and optimizer
        schedulers, param_groups = map_scheduler_cfgs_to_param_groups(
            all_scheduler_cfgs, named_parameters
        )
        validate_param_group_params(param_groups, model)

        # Handle pre-instantiated partial optimizer (from Hydra _convert_="all" + _partial_: true)
        if callable(optimizer_conf) and not isinstance(optimizer_conf, type):
            # Already a functools.partial - call it directly with param_groups
            optimizer = optimizer_conf(param_groups)
        else:
            # Config dict - use Hydra to instantiate
            optimizer = hydra.utils.instantiate(optimizer_conf, param_groups)

        self.optim = Optimizer(optimizer, schedulers)

    def run_train(self):
        """
        Override to wrap the train dataloader with gradient accumulation batching.

        SAM3's trainer expects batches to be pre-grouped into lists when
        gradient_accumulation_steps > 1. This wraps the dataloader to group
        consecutive batches into lists.
        """
        import logging

        for self.epoch in range(self.epoch, self.max_epochs):
            # Get the base dataloader
            base_loader = self.train_dataset.get_loader(epoch=int(self.epoch))

            # Wrap with gradient accumulation if needed
            if self.gradient_accumulation_steps > 1:
                logging.info(f"[run_train] Wrapping dataloader with gradient accumulation (steps={self.gradient_accumulation_steps})")
                dataloader = GradientAccumulationDataLoader(base_loader, self.gradient_accumulation_steps)
            else:
                dataloader = base_loader

            outs = self.train_epoch(dataloader)
            self.logger.log_dict(outs, self.epoch)  # Log training metrics
            self.save_checkpoint(self.epoch + 1)  # Save checkpoint after each epoch

            if self.mode == "train" and self.val_dataset is not None:
                if self.epoch % self.val_epoch_freq == 0:
                    val_dataloader = self.val_dataset.get_loader(epoch=int(self.epoch))
                    self.val_epoch(val_dataloader, "val")
                    if self.empty_gpu_mem_cache_after_eval:
                        import torch
                        torch.cuda.empty_cache()

    def _run_step(
        self,
        batch,
        phase,
        loss_mts,
        extra_loss_mts,
        raise_on_error=True,
    ):
        """
        Override to fix gradient accumulation: AVERAGE gradients instead of summing.

        SAM3's default implementation sums gradients across accumulation steps,
        which effectively multiplies the learning rate by accumulation_steps.
        This override divides the loss by the number of accumulation steps
        to properly average the gradients.

        Also handles partial batches at the end of epochs gracefully.
        Additionally catches Hungarian matcher errors from degenerate boxes.
        """
        import contextlib
        import logging
        import math
        import torch
        from sam3.train.utils.train_utils import AverageMeter, get_amp_type

        # Zero gradients once at start
        self.optim.zero_grad(set_to_none=True)

        if self.gradient_accumulation_steps > 1:
            if not isinstance(batch, list):
                # Single batch passed when expecting accumulated batches
                logging.warning(f"Expected list of batches for gradient accumulation, got {type(batch)}")
                batch = [batch]
            accum_steps = len(batch)
            # Handle partial batches at end of epoch
            if accum_steps != self.gradient_accumulation_steps:
                logging.info(f"[_run_step] Partial batch: {accum_steps}/{self.gradient_accumulation_steps} micro-batches")
        else:
            accum_steps = 1
            batch = [batch]

        valid_micro_batches = 0  # Track how many micro-batches succeeded

        for i, chunked_batch in enumerate(batch):
            # Use no_sync for all but the last micro-batch (DDP optimization)
            ddp_context = (
                self.model.no_sync()
                if i < accum_steps - 1
                else contextlib.nullcontext()
            )
            with ddp_context:
                with torch.amp.autocast(
                    device_type="cuda",
                    enabled=self.optim_conf.amp.enabled,
                    dtype=get_amp_type(self.optim_conf.amp.amp_dtype),
                ):
                    try:
                        loss_dict, batch_size, extra_losses = self._step(
                            chunked_batch,
                            self.model,
                            phase,
                        )
                    except ValueError as e:
                        # Catch Hungarian matcher errors from degenerate boxes
                        # "matrix contains invalid numeric entries" means NaN/Inf in cost matrix
                        if "invalid numeric entries" in str(e):
                            logging.warning(f"[_run_step] Skipping micro-batch {i}: Hungarian matcher error "
                                          f"(likely degenerate boxes producing NaN/Inf). Error: {e}")
                            continue
                        else:
                            raise

                assert len(loss_dict) == 1
                loss_key, loss = loss_dict.popitem()

                if not math.isfinite(loss.item()):
                    error_msg = f"Loss is {loss.item()}, attempting to skip micro-batch"
                    logging.warning(error_msg)
                    continue  # Skip this micro-batch instead of crashing

                valid_micro_batches += 1

                # CRITICAL FIX: Divide loss by accumulation steps to AVERAGE gradients
                # This ensures effective learning rate stays consistent regardless of
                # accumulation steps (standard practice in gradient accumulation)
                loss = loss / accum_steps

                self.scaler.scale(loss).backward()

                # Log the UN-scaled loss for metrics (multiply back for correct reporting)
                loss_mts[loss_key].update(loss.item() * accum_steps, batch_size)
                for extra_loss_key, extra_loss in extra_losses.items():
                    if extra_loss_key not in extra_loss_mts:
                        extra_loss_mts[extra_loss_key] = AverageMeter(
                            extra_loss_key, self.device, ":.2e"
                        )
                    extra_loss_mts[extra_loss_key].update(extra_loss.item(), batch_size)

        # If no micro-batches succeeded, skip the optimizer step
        if valid_micro_batches == 0:
            logging.warning(f"[_run_step] All {accum_steps} micro-batches failed, skipping optimizer step")

    def _step(self, batch, model, phase):
        """
        Override to add prediction sanitization and manual matching for validation.

        This version:
        - Training: Forward pass with prediction sanitization before loss
        - Validation: Manual _compute_matching call since SAM3 skips it in eval mode

        The prediction sanitization prevents NaN cascades by clamping degenerate
        box predictions before they reach the Hungarian matcher.

        Args:
            batch: Input batch
            model: Model to run
            phase: Phase string ('train' or 'val')

        Returns:
            Tuple of (loss_dict, batch_size, step_losses)
        """
        import os
        from sam3.train.utils.train_utils import Phase
        from sam3.model.utils.misc import copy_data_to_device
        from sam3.model.model_misc import SAM3Output

        # Extract batch data
        key, batch_data = batch.popitem()
        batch_data = copy_data_to_device(batch_data, self.device, non_blocking=True)

        # Forward pass
        find_stages = model(batch_data)

        # DEFENSIVE FIX: Sanitize predictions to prevent NaN in loss computation
        # This clamps degenerate boxes and replaces NaN/Inf values
        # Can be disabled via skip_prediction_sanitization flag when using
        # aggressive gradient clipping as the primary defense
        if not self.skip_prediction_sanitization:
            find_stages, had_issues = self._sanitize_predictions(find_stages)
        else:
            had_issues = False

        # Get targets
        find_targets = [
            unwrap_ddp_if_wrapped(model).back_convert(x) for x in batch_data.find_targets
        ]

        # For validation, manually compute matching (SAM3 skips this in eval mode)
        # For training, SAM3 computes matching during forward pass
        if phase == Phase.VAL:
            for stage_out in find_stages:
                for target in find_targets:
                    unwrap_ddp_if_wrapped(model)._compute_matching(stage_out, target)

        # Compute losses with indices now available
        batch_size = len(batch_data.img_batch)
        loss = self._find_loss(key)(find_stages, find_targets)

        # Increment step counter for training
        if phase == Phase.TRAIN:
            self.global_train_step += 1

        loss_str = f"Losses/{phase}_{key}_loss"
        loss_log_str = os.path.join("Step_Losses", loss_str)

        # Handle multi-component losses
        step_losses = {}
        if isinstance(loss, dict):
            step_losses.update(
                {f"Losses/{phase}_{key}_{k}": v for k, v in loss.items()}
            )
            # For validation, skip logging and just extract core loss
            # For training, use parent's method which logs to wandb
            if phase == Phase.VAL:
                # Extract core loss without logging (validation will be logged once per epoch)
                loss = loss.get("loss", sum(loss.values()))
            else:
                loss = self._log_loss_detailed_and_return_core_loss(
                    loss, loss_log_str, self.steps[phase]
                )

        self.steps[phase] += 1

        ret_tuple = {loss_str: loss}, batch_size, step_losses

        if phase not in self.meters:
            return ret_tuple

        # Update meters if configured
        meters_dict = self._find_meter(phase, key)
        if meters_dict is None:
            return ret_tuple

        for _, meter in meters_dict.items():
            meter.update(
                find_stages=find_stages,
                find_metadatas=batch_data.find_metadatas,
                model=model,
                batch=batch_data,
                key=key,
            )

        # Cleanup memory
        if isinstance(find_stages, SAM3Output):
            for fs in find_stages:
                for k in list(fs.keys()):
                    del fs[k]

        return ret_tuple

    def train_epoch(self, train_loader):
        """
        Override to fix GradScaler bug: always call unscale_() before step().

        The SAM3 base trainer only calls scaler.unscale_() when gradient_clipper is not None,
        but scaler.step() is always called. This causes an assertion error in multi-GPU
        training when AMP is enabled: "No inf checks were recorded for this optimizer."

        Fix: Always call scaler.unscale_() before scaler.step() when AMP is enabled.
        """
        import logging
        import os

        # Init stat meters
        batch_time_meter = AverageMeter("Batch Time", self.device, ":.2f")
        data_time_meter = AverageMeter("Data Time", self.device, ":.2f")
        mem_meter = MemMeter("Mem (GB)", self.device, ":.2f")
        data_times = []
        phase = Phase.TRAIN

        iters_per_epoch = len(train_loader)

        loss_names = []
        for batch_key in self.loss.keys():
            loss_names.append(f"Losses/{phase}_{batch_key}_loss")

        loss_mts = OrderedDict(
            [(name, AverageMeter(name, self.device, ":.2e")) for name in loss_names]
        )
        extra_loss_mts = {}

        progress = ProgressMeter(
            iters_per_epoch,
            [
                batch_time_meter,
                data_time_meter,
                mem_meter,
                self.time_elapsed_meter,
                *loss_mts.values(),
            ],
            self._get_meters([phase]),
            prefix="Train Epoch: [{}]".format(self.epoch),
        )

        # Model training loop
        self.model.train()
        end = time.time()

        # Track consecutive skipped steps to detect NaN cascade
        consecutive_skips = 0
        MAX_CONSECUTIVE_SKIPS = 10  # If we skip 10+ batches in a row, model is likely broken

        for data_iter, batch in enumerate(train_loader):
            # measure data loading time
            data_time_meter.update(time.time() - end)
            data_times.append(data_time_meter.val)

            try:
                self._run_step(batch, phase, loss_mts, extra_loss_mts)

                # compute gradient and do optim step
                exact_epoch = self.epoch + float(data_iter) / iters_per_epoch
                self.where = float(exact_epoch) / self.max_epochs
                assert self.where <= 1 + self.EPSILON
                if self.where < 1.0:
                    self.optim.step_schedulers(
                        self.where, step=int(exact_epoch * iters_per_epoch)
                    )
                else:
                    logging.warning(
                        f"Skipping scheduler update since the training is at the end, i.e, {self.where} of [0,1]."
                    )

                # Log schedulers
                if data_iter % self.logging_conf.log_scalar_frequency == 0:
                    for j, param_group in enumerate(self.optim.optimizer.param_groups):
                        for option in self.optim.schedulers[j]:
                            optim_prefix = (
                                "" + f"{j}_"
                                if len(self.optim.optimizer.param_groups) > 1
                                else ""
                            )
                            self.logger.log(
                                os.path.join("Optim", f"{optim_prefix}", option),
                                param_group[option],
                                self.steps[phase],
                            )

                # FIX: Check if any parameters have gradients before calling scaler operations
                # In multi-GPU DDP, some steps may rarely have no gradients due to sync issues
                has_grads = any(
                    p.grad is not None
                    for group in self.optim.optimizer.param_groups
                    for p in group["params"]
                )

                if not has_grads:
                    # Log diagnostic info and skip entire optimizer step
                    # Note: Cannot call scaler.update() either - it also requires inf checks
                    consecutive_skips += 1
                    logging.warning(f"Step {data_iter}: No gradients found after backward()! Skipping optimizer step entirely. (consecutive_skips={consecutive_skips})")
                    for i, group in enumerate(self.optim.optimizer.param_groups):
                        total = len(group["params"])
                        with_grad = sum(1 for p in group["params"] if p.grad is not None)
                        req_grad = sum(1 for p in group["params"] if p.requires_grad)
                        logging.warning(f"  Group {i}: {with_grad}/{total} have grads, {req_grad}/{total} require grad")

                    # Check for NaN cascade - if too many consecutive skips, model is likely broken
                    if consecutive_skips >= MAX_CONSECUTIVE_SKIPS:
                        raise RuntimeError(
                            f"Model entered NaN cascade: {consecutive_skips} consecutive batches failed. "
                            f"Model weights are likely corrupted. Training cannot continue."
                        )

                    # Skip all scaler operations (unscale, step, update) and continue
                    batch_time_meter.update(time.time() - end)
                    end = time.time()
                    continue

                # Unscale gradients (required before gradient clipping and optimizer step)
                self.scaler.unscale_(self.optim.optimizer)

                # DEFENSIVE: Check gradient health for early warning of explosion
                grad_norm, is_exploding = self._check_gradient_health()

                # Log gradient norm periodically for monitoring
                if data_iter % self.logging_conf.log_scalar_frequency == 0:
                    self.logger.log(
                        os.path.join("Step_Stats", phase, "grad_norm"),
                        grad_norm,
                        self.steps[phase],
                    )

                # Clipping gradients (now after unscale, which is the correct order)
                if self.gradient_clipper is not None:
                    self.gradient_clipper(model=self.model)

                if self.gradient_logger is not None:
                    self.gradient_logger(
                        self.model, rank=self.distributed_rank, where=self.where
                    )

                # Optimizer step: the scaler will skip if gradients are infinite
                self.scaler.step(self.optim.optimizer)
                self.scaler.update()

                # Reset consecutive skip counter on successful step
                consecutive_skips = 0

                # measure elapsed time
                batch_time_meter.update(time.time() - end)
                end = time.time()

                self.time_elapsed_meter.update(
                    time.time() - self.start_time + self.ckpt_time_elapsed
                )

                mem_meter.update(reset_peak_usage=True)
                if data_iter % self.logging_conf.log_freq == 0:
                    progress.display(data_iter)

                if data_iter % self.logging_conf.log_scalar_frequency == 0:
                    # Log progress meters.
                    for progress_meter in progress.meters:
                        self.logger.log(
                            os.path.join("Step_Stats", phase, progress_meter.name),
                            progress_meter.val,
                            self.steps[phase],
                        )

            # Catching NaN/Inf errors in the loss
            except FloatingPointError as e:
                raise e

        self.est_epoch_time[Phase.TRAIN] = batch_time_meter.avg * iters_per_epoch
        self._log_timers(Phase.TRAIN)
        self._log_sync_data_times(Phase.TRAIN, data_times)

        out_dict = self._log_meters_and_save_best_ckpts([Phase.TRAIN])
        return out_dict

    def val_epoch(self, val_loader, phase):
        """
        Override to disable per-step Wandb logging during validation, then log once at end.

        The parent's val_epoch logs at every step during validation, causing monotonic
        step violations. This override temporarily disables Wandb logging during the
        validation loop, then logs all metrics once at the end using global_train_step.

        Args:
            val_loader: Validation data loader
            phase: Phase string ('val')

        Returns:
            Dictionary of metrics
        """
        import logging
        from sam3.train.utils.train_utils import Phase

        # Temporarily disable Wandb logging during validation loop
        original_wandb_logger = None
        if hasattr(self.logger, 'wandb_logger') and self.logger.wandb_logger is not None:
            original_wandb_logger = self.logger.wandb_logger
            self.logger.wandb_logger = None
            logging.info(f"[VAL_EPOCH] Disabled Wandb logging during validation loop")

        try:
            # Call parent to compute metrics and losses for the whole epoch
            # (TensorBoard will still log, but Wandb won't)
            out_dict = super().val_epoch(val_loader, phase)
        finally:
            # Re-enable Wandb logging
            if original_wandb_logger is not None:
                self.logger.wandb_logger = original_wandb_logger
                logging.info(f"[VAL_EPOCH] Re-enabled Wandb logging")

        # Extract validation losses and metrics to log once per epoch
        to_log = {}

        for key, value in out_dict.items():
            # Extract validation losses (e.g., "Losses/val_all_loss")
            if key.startswith("Losses/val_"):
                to_log[key] = value
            # Extract validation metrics (e.g., "Meters_train/val_all/cell_metrics/mAP")
            elif key.startswith("Meters_train/val_"):
                metric_parts = key.split("/")
                if len(metric_parts) >= 4:
                    metric_name = metric_parts[-1]  # e.g., "mAP", "precision_05", etc.
                    # Use "metrics/" prefix for separate group in Wandb
                    wandb_key = f"metrics/{metric_name}"
                    to_log[wandb_key] = value

        # Log all validation losses and metrics once per epoch to Wandb
        # Use global_train_step to ensure monotonic sequence with training logs
        if to_log and original_wandb_logger is not None:
            logging.info(f"[VAL_EPOCH] Logging {len(to_log)} validation items to Wandb at global_step {self.global_train_step} (epoch {self.epoch})")
            self.logger.log_dict(to_log, step=self.global_train_step)
        else:
            logging.info(f"[VAL_EPOCH] No validation data to log (keys: {list(out_dict.keys())})")

        return out_dict
