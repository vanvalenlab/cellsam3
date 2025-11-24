"""
CellSAM3 Trainer - extends SAM3's Trainer to add Wandb support and fix validation.
"""

from sam3.train.trainer import Trainer, unwrap_ddp_if_wrapped
from wandb_logger import ExtendedLogger


class CellSAM3Trainer(Trainer):
    """
    Extended SAM3 Trainer with Wandb logging support and validation fix.

    Overrides:
    1. Logger initialization to use ExtendedLogger (TensorBoard + Wandb)
    2. _step to manually compute matching indices during validation
    3. val_epoch to explicitly log metrics to Wandb
    """

    def _setup_components(self):
        """Override to use ExtendedLogger instead of Logger"""
        import logging
        import torch
        import torch.nn as nn
        from hydra.utils import instantiate
        from sam3.train.utils.train_utils import Phase
        from sam3.train.utils.train_utils import collect_dict_keys
        from sam3.train.trainer import print_model_summary

        # Skip dict_keys collection - we use a simple single-dataset setup
        # The parent class validation can be handled elsewhere if needed

        logging.info("Setting up components: Model, loss, optim, meters etc.")
        self.epoch = 0
        self.steps = {Phase.TRAIN: 0, Phase.VAL: 0}

        # Track global cumulative training steps for Wandb (never resets)
        self.global_train_step = 0

        # Use ExtendedLogger instead of Logger
        self.logger = ExtendedLogger(self.logging_conf)

        self.model = instantiate(self.model_conf, _convert_="all")
        print_model_summary(self.model)

        self.loss = None
        if self.loss_conf:
            self.loss = {
                key: el
                for (key, el) in instantiate(self.loss_conf, _convert_="all").items()
            }
            self.loss = nn.ModuleDict(self.loss)

        self.meters = {}
        self.best_meter_values = {}
        if self.meters_conf:
            self.meters = instantiate(self.meters_conf, _convert_="all")

        self.scaler = torch.amp.GradScaler(
            self.device,
            enabled=self.optim_conf.amp.enabled if self.optim_conf else False,
        )

        self.gradient_clipper = (
            instantiate(self.optim_conf.gradient_clip) if self.optim_conf else None
        )
        self.gradient_logger = (
            instantiate(self.optim_conf.gradient_logger) if self.optim_conf else None
        )

        logging.info("Finished setting up components: Model, loss, optim, meters etc.")

    def _step(self, batch, model, phase):
        """
        Override to manually compute matching indices during validation.

        SAM3 only computes matching when training=True, but we need indices
        for validation loss computation. This uses conditional delegation:
        - Training: use parent's _step (matching computed automatically)
        - Validation: custom implementation with manual _compute_matching call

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

        # Training: use parent's implementation
        # NOTE: We delegate to parent which should log training losses,
        # but we'll also log them explicitly to ensure consistency
        if phase == Phase.TRAIN:
            result = super()._step(batch, model, phase)
            # Increment global training step counter for Wandb
            self.global_train_step += 1
            # Parent already logged, just return the result
            return result

        # Validation: custom implementation with manual matching
        key, batch_data = batch.popitem()
        batch_data = copy_data_to_device(batch_data, self.device, non_blocking=True)

        # Forward pass (in eval mode, no indices computed yet)
        find_stages = model(batch_data)

        # Manually compute matching for loss calculation
        # find_stages is a SAM3Output (list of stage outputs)
        # We need to compute matching for each stage
        find_targets = [
            unwrap_ddp_if_wrapped(model).back_convert(x) for x in batch_data.find_targets
        ]

        # Compute matching for each stage
        for stage_out in find_stages:
            for target in find_targets:
                unwrap_ddp_if_wrapped(model)._compute_matching(stage_out, target)

        # Compute losses with indices now available
        batch_size = len(batch_data.img_batch)
        loss = self._find_loss(key)(find_stages, find_targets)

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
