"""
Simple CellSAM3 Training Loop

A clean, minimal training loop that properly handles gradient accumulation.
Avoids the complexity of SAM3's trainer while reusing its model and loss functions.
"""

import os
import sys
import yaml
import logging
import contextlib
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.amp import GradScaler, autocast
from omegaconf import OmegaConf
from hydra.utils import instantiate
from tqdm import tqdm

# SAM3 imports
from sam3.model_builder import build_sam3_image_model
from sam3.train.data.collator import collate_fn_api
from sam3.train.loss.loss_fns import CORE_LOSS_KEY
from sam3.model.utils.misc import copy_data_to_device

# Local imports
from cellsam3_dataset import CellSAM3Dataset

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Training configuration"""
    # Data paths
    data_dir: str
    experiment_dir: str
    bpe_path: str

    # Dataset settings
    data_prefix: str = "combined"
    use_label_types: bool = True
    text_prompt: str = "wholecell"
    max_objects_per_image: int = 256
    min_mask_area: int = 100
    image_size: tuple = (1008, 1008)
    train_augmentation: bool = True
    augmentation_type: str = "simple"

    # Training hyperparameters
    num_epochs: int = 16
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    num_workers: int = 4

    # Learning rates
    lr_transformer: float = 8.0e-5
    lr_vision_backbone: float = 2.5e-5
    lr_language_backbone: float = 5.0e-6
    weight_decay: float = 0.1
    max_grad_norm: float = 0.1

    # LR scheduler
    scheduler_warmup_steps: int = 5
    scheduler_timescale: int = 5

    # Mixed precision
    use_amp: bool = True
    amp_dtype: str = "bfloat16"

    # Logging
    log_freq: int = 10
    val_freq: int = 1  # Validate every N epochs
    save_freq: int = 1  # Save checkpoint every N epochs

    # Distributed
    seed: int = 123


class SimpleTrainer:
    """
    Simple training loop for CellSAM3.

    Key features:
    - Proper gradient accumulation (averages gradients, not sums)
    - DDP with no_sync() for efficient gradient accumulation
    - Mixed precision training with bfloat16
    - Clear logging and checkpointing
    """

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = None
        self.rank = 0
        self.world_size = 1
        self.is_main_process = True

        # Will be initialized later
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.scaler = None
        self.loss_fn = None
        self.train_loader = None
        self.val_loader = None

        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_metric = float('inf')

    def setup(self):
        """Initialize distributed training, model, optimizer, etc."""
        self._setup_distributed()
        self._setup_model()
        self._setup_loss()
        self._setup_optimizer()
        self._setup_data()
        self._setup_amp()
        self._setup_logging()

    def _setup_distributed(self):
        """Initialize distributed training"""
        if dist.is_initialized():
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
            self.device = torch.device(f"cuda:{self.rank % torch.cuda.device_count()}")
        else:
            # Initialize if not already done
            if "RANK" in os.environ:
                dist.init_process_group(backend="nccl")
                self.rank = dist.get_rank()
                self.world_size = dist.get_world_size()
                local_rank = int(os.environ.get("LOCAL_RANK", 0))
                self.device = torch.device(f"cuda:{local_rank}")
            else:
                self.device = torch.device("cuda:0")

        self.is_main_process = self.rank == 0
        torch.cuda.set_device(self.device)

        # Set seed for reproducibility
        torch.manual_seed(self.config.seed + self.rank)

        if self.is_main_process:
            logger.info(f"Distributed setup: rank={self.rank}, world_size={self.world_size}")
            logger.info(f"Device: {self.device}")

    def _setup_model(self):
        """Build SAM3 model"""
        if self.is_main_process:
            logger.info("Building SAM3 model...")

        self.model = build_sam3_image_model(
            bpe_path=self.config.bpe_path,
            device=self.device,
            eval_mode=False,
            load_from_HF=True,
            enable_segmentation=True,
        )

        # Explicitly move model to device (in case build_sam3_image_model doesn't fully do it)
        self.model = self.model.to(self.device)

        # Wrap in DDP
        if self.world_size > 1:
            self.model = DDP(
                self.model,
                device_ids=[self.device.index] if self.device.type == "cuda" else None,
                find_unused_parameters=True,
                gradient_as_bucket_view=True,
                static_graph=True,
            )

        if self.is_main_process:
            logger.info("Model built and wrapped in DDP")

    def _setup_loss(self):
        """Setup SAM3 loss function"""
        if self.is_main_process:
            logger.info("Setting up loss function...")

        # Load config to get loss settings
        config_path = Path(__file__).parent / "configs" / "cellsam3_combined_v2.yaml"
        with open(config_path, 'r') as f:
            cfg_dict = yaml.safe_load(f)
        cfg = OmegaConf.create(cfg_dict)

        # Instantiate loss from config
        self.loss_fn = instantiate(cfg.cellsam_config.loss, _convert_="all")
        self.loss_fn = self.loss_fn.to(self.device)

        if self.is_main_process:
            logger.info("Loss function ready")

    def _setup_optimizer(self):
        """Setup optimizer with per-parameter learning rates"""
        if self.is_main_process:
            logger.info("Setting up optimizer...")

        # Get the base model (unwrap DDP if needed)
        base_model = self.model.module if hasattr(self.model, 'module') else self.model

        # Group parameters by component
        vision_backbone_params = []
        language_backbone_params = []
        other_params = []

        for name, param in base_model.named_parameters():
            if not param.requires_grad:
                continue
            if 'backbone.vision_backbone' in name:
                vision_backbone_params.append(param)
            elif 'backbone.language_backbone' in name:
                language_backbone_params.append(param)
            else:
                other_params.append(param)

        param_groups = [
            {'params': other_params, 'lr': self.config.lr_transformer},
            {'params': vision_backbone_params, 'lr': self.config.lr_vision_backbone},
            {'params': language_backbone_params, 'lr': self.config.lr_language_backbone},
        ]

        self.optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=self.config.weight_decay,
        )

        if self.is_main_process:
            logger.info(f"Optimizer groups: transformer={len(other_params)}, "
                       f"vision={len(vision_backbone_params)}, "
                       f"language={len(language_backbone_params)}")

    def _setup_data(self):
        """Setup data loaders"""
        if self.is_main_process:
            logger.info("Setting up data loaders...")

        # Training dataset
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

        # Validation dataset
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

        # Samplers for distributed training
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=True,
            seed=self.config.seed,
        ) if self.world_size > 1 else None

        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=False,
        ) if self.world_size > 1 else None

        # Collate function - reuse SAM3's collator
        def collate_fn(batch):
            return collate_fn_api(
                batch,
                dict_key="all",
                with_seg_masks=True,
                repeats=1,
            )

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=self.config.num_workers,
            pin_memory=True,
            drop_last=True,
            collate_fn=collate_fn,
        )

        self.val_loader = DataLoader(
            val_dataset,
            batch_size=1,  # Validation with batch size 1
            shuffle=False,
            sampler=val_sampler,
            num_workers=self.config.num_workers,
            pin_memory=True,
            drop_last=False,
            collate_fn=collate_fn,
        )

        if self.is_main_process:
            logger.info(f"Training samples: {len(train_dataset)}")
            logger.info(f"Validation samples: {len(val_dataset)}")
            logger.info(f"Steps per epoch: {len(self.train_loader)}")

    def _setup_amp(self):
        """Setup automatic mixed precision"""
        if self.config.use_amp:
            self.scaler = GradScaler('cuda')
            self.amp_dtype = torch.bfloat16 if self.config.amp_dtype == "bfloat16" else torch.float16
        else:
            self.scaler = None
            self.amp_dtype = torch.float32

        if self.is_main_process:
            logger.info(f"AMP enabled: {self.config.use_amp}, dtype: {self.amp_dtype}")

    def _setup_logging(self):
        """Setup experiment directory and logging"""
        if self.is_main_process:
            exp_dir = Path(self.config.experiment_dir)
            exp_dir.mkdir(parents=True, exist_ok=True)
            (exp_dir / "checkpoints").mkdir(exist_ok=True)
            (exp_dir / "logs").mkdir(exist_ok=True)

            # Try to setup wandb
            try:
                import wandb
                wandb.init(
                    project="cellsam3",
                    name="simple_trainer_v1",
                    config=vars(self.config),
                    tags=["simple-trainer", "cell-segmentation"],
                )
                self.use_wandb = True
                logger.info("Wandb initialized")
            except Exception as e:
                logger.warning(f"Wandb init failed: {e}")
                self.use_wandb = False
        else:
            self.use_wandb = False

    def train_epoch(self) -> Dict[str, float]:
        """Run one training epoch"""
        self.model.train()

        # Set epoch for sampler (important for shuffling)
        if hasattr(self.train_loader.sampler, 'set_epoch'):
            self.train_loader.sampler.set_epoch(self.epoch)

        total_loss = 0.0
        num_batches = 0
        accum_steps = self.config.gradient_accumulation_steps

        self.optimizer.zero_grad()

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {self.epoch}",
            disable=not self.is_main_process,
        )

        for batch_idx, batch in enumerate(pbar):
            # collate_fn_api returns {"all": BatchedDatapoint}, extract the BatchedDatapoint
            if isinstance(batch, dict):
                batch = batch["all"]

            # Move batch to device
            batch = self._move_to_device(batch)

            # Determine if this is an accumulation step (don't sync gradients)
            is_accumulation_step = (batch_idx + 1) % accum_steps != 0
            is_last_batch = (batch_idx + 1) == len(self.train_loader)
            should_sync = not is_accumulation_step or is_last_batch

            # Context manager for gradient sync
            if self.world_size > 1:
                sync_context = self.model.no_sync() if not should_sync else contextlib.nullcontext()
            else:
                sync_context = contextlib.nullcontext()

            with sync_context:
                # Forward pass with AMP
                with autocast(device_type='cuda', dtype=self.amp_dtype, enabled=self.config.use_amp):
                    outputs = self.model(batch)

                    # Compute loss
                    # Convert BatchedFindTarget to dict format using model's back_convert method
                    # back_convert adds boxes_xyxy and other fields needed by the loss function
                    unwrapped_model = self.model.module if hasattr(self.model, 'module') else self.model
                    find_targets = [unwrapped_model.back_convert(t) for t in batch.find_targets]
                    losses = self.loss_fn(outputs, find_targets)
                    loss = losses[CORE_LOSS_KEY]

                    # CRITICAL: Divide by accumulation steps to AVERAGE gradients
                    loss = loss / accum_steps

                # Backward pass with scaling
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

            # Track loss (multiply back to get actual loss value for logging)
            total_loss += loss.item() * accum_steps
            num_batches += 1

            # Optimizer step when we've accumulated enough gradients
            if should_sync:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm
                    )
                    self.optimizer.step()

                self.optimizer.zero_grad()
                self.global_step += 1

                # Log periodically
                if self.is_main_process and self.global_step % self.config.log_freq == 0:
                    avg_loss = total_loss / num_batches
                    pbar.set_postfix({'loss': f'{avg_loss:.4f}', 'step': self.global_step})

                    if self.use_wandb:
                        import wandb
                        wandb.log({
                            'train/loss': avg_loss,
                            'train/step': self.global_step,
                            'train/epoch': self.epoch,
                        }, step=self.global_step)

        avg_loss = total_loss / max(num_batches, 1)
        return {'loss': avg_loss}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation"""
        self.model.eval()

        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(
            self.val_loader,
            desc="Validation",
            disable=not self.is_main_process,
        )

        for batch in pbar:
            # collate_fn_api returns {"all": BatchedDatapoint}, extract the BatchedDatapoint
            if isinstance(batch, dict):
                batch = batch["all"]

            batch = self._move_to_device(batch)

            with autocast(device_type='cuda', dtype=self.amp_dtype, enabled=self.config.use_amp):
                outputs = self.model(batch)
                # Convert BatchedFindTarget to dict format using model's back_convert method
                unwrapped_model = self.model.module if hasattr(self.model, 'module') else self.model
                find_targets = [unwrapped_model.back_convert(t) for t in batch.find_targets]
                losses = self.loss_fn(outputs, find_targets)
                loss = losses[CORE_LOSS_KEY]

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)

        # Sync across processes
        if self.world_size > 1:
            loss_tensor = torch.tensor([avg_loss], device=self.device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
            avg_loss = loss_tensor.item()

        return {'val_loss': avg_loss}

    def _move_to_device(self, batch):
        """Move batch tensors to device using SAM3's recursive copy function"""
        return copy_data_to_device(batch, self.device, non_blocking=True)

    def save_checkpoint(self, metrics: Dict[str, float]):
        """Save model checkpoint"""
        if not self.is_main_process:
            return

        checkpoint_dir = Path(self.config.experiment_dir) / "checkpoints"

        # Get base model state
        model_state = (
            self.model.module.state_dict()
            if hasattr(self.model, 'module')
            else self.model.state_dict()
        )

        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': model_state,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'config': vars(self.config),
        }

        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        # Save latest
        torch.save(checkpoint, checkpoint_dir / "latest.pt")

        # Save epoch checkpoint
        torch.save(checkpoint, checkpoint_dir / f"epoch_{self.epoch}.pt")

        # Save best if improved
        val_loss = metrics.get('val_loss', float('inf'))
        if val_loss < self.best_metric:
            self.best_metric = val_loss
            torch.save(checkpoint, checkpoint_dir / "best.pt")
            logger.info(f"New best model saved (val_loss: {val_loss:.4f})")

    def load_checkpoint(self, checkpoint_path: str):
        """Load checkpoint"""
        if self.is_main_process:
            logger.info(f"Loading checkpoint from {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Load model state
        if hasattr(self.model, 'module'):
            self.model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint['model_state_dict'])

        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_metric = checkpoint.get('metrics', {}).get('val_loss', float('inf'))

        if self.is_main_process:
            logger.info(f"Resumed from epoch {self.epoch}, step {self.global_step}")

    def train(self):
        """Main training loop"""
        if self.is_main_process:
            logger.info("Starting training...")
            logger.info(f"Config: {vars(self.config)}")

        for epoch in range(self.epoch, self.config.num_epochs):
            self.epoch = epoch

            # Train
            train_metrics = self.train_epoch()

            if self.is_main_process:
                logger.info(f"Epoch {epoch} train metrics: {train_metrics}")

            # Validate
            if (epoch + 1) % self.config.val_freq == 0:
                val_metrics = self.validate()
                train_metrics.update(val_metrics)

                if self.is_main_process:
                    logger.info(f"Epoch {epoch} val metrics: {val_metrics}")

                    if self.use_wandb:
                        import wandb
                        wandb.log({
                            'val/loss': val_metrics['val_loss'],
                            'epoch': epoch,
                        }, step=self.global_step)

            # Save checkpoint
            if (epoch + 1) % self.config.save_freq == 0:
                self.save_checkpoint(train_metrics)

            # Synchronize
            if self.world_size > 1:
                dist.barrier()

        if self.is_main_process:
            logger.info("Training complete!")
            if self.use_wandb:
                import wandb
                wandb.finish()


def init_distributed():
    """Initialize distributed process group (required by SAM3 loss functions)"""
    if not dist.is_initialized():
        # Check if running under torchrun (multi-GPU)
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            # torchrun sets these, use them for multi-GPU
            rank = int(os.environ["RANK"])
            world_size = int(os.environ["WORLD_SIZE"])
            dist.init_process_group(backend="nccl")
            if rank == 0:
                logger.info(f"Initialized multi-GPU training: world_size={world_size}")
        else:
            # Single-GPU mode - set up fake distributed for SAM3 loss compatibility
            os.environ.setdefault("MASTER_ADDR", "localhost")
            os.environ.setdefault("MASTER_PORT", "12355")
            os.environ.setdefault("RANK", "0")
            os.environ.setdefault("LOCAL_RANK", "0")
            os.environ.setdefault("WORLD_SIZE", "1")
            dist.init_process_group(backend="nccl", rank=0, world_size=1)
            logger.info("Initialized single-process distributed backend for SAM3 loss compatibility")


def main():
    """Main entry point"""
    import argparse

    # Initialize distributed (required by SAM3 loss functions)
    init_distributed()

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, help="Path to YAML config file")
    parser.add_argument("--data_dir", type=str, default="/data1/cellsam/compiled_v3")
    parser.add_argument("--experiment_dir", type=str, default="/workspace/experiments/simple_v1")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    # Create config
    config = TrainingConfig(
        data_dir=args.data_dir,
        experiment_dir=args.experiment_dir,
        bpe_path="/workspace/sam3/assets/bpe_simple_vocab_16e6.txt.gz",
    )

    # Override from YAML if provided
    if args.config:
        with open(args.config, 'r') as f:
            yaml_config = yaml.safe_load(f)
        # Update config from YAML
        for key, value in yaml_config.items():
            if hasattr(config, key):
                setattr(config, key, value)

    # Create trainer
    trainer = SimpleTrainer(config)
    trainer.setup()

    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Train
    trainer.train()


if __name__ == "__main__":
    main()
