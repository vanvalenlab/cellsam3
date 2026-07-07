"""
Training script for CellSAM3.

Fine-tunes SAM3 on cell segmentation data with mask and bbox metrics tracking.

This is a minimal example demonstrating:
1. Loading compiled cell segmentation data
2. Computing mask metrics (IoU, Dice)
3. Computing bbox metrics (IoU, GIoU)
4. Logging to Wandb

Note: This uses a simplified training loop. For production, integrate with
SAM3's full Trainer class (sam3.train.trainer.Trainer) and Hydra configs.
"""

import os
import torch
import wandb
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, List
from tqdm import tqdm

# SAM3 imports
from sam3.model_builder import build_sam3_image_model
from sam3.train.loss.loss_fns import dice_loss, sigmoid_focal_loss
from sam3.model import box_ops

# CellSAM3 imports
from compiled_dataset import CompiledCellDataset, CompiledCellDatasetConfig, collate_fn


@dataclass
class TrainingConfig:
    """Configuration for CellSAM3 training"""
    # Data paths
    data_dir: str = "/data1/cellsam/compiled"
    checkpoint_dir: str = "/workspace/checkpoints"
    log_dir: str = "/workspace/logs"

    # Dataset settings
    text_prompt: str = "wholecell"  # Fallback if not using label_types
    data_prefix: Optional[str] = None  # File prefix (e.g., "combined" -> combined_train_images.npy)
    use_label_types: bool = False  # Load per-sample text prompts from label_types.npy
    max_objects_per_image: int = 50
    min_mask_area: int = 100
    image_size: tuple = (1024, 1024)

    # Augmentation settings
    apply_augmentation: bool = True
    augmentation_type: str = "simple"  # "simple" or "advanced"

    # Training hyperparameters
    num_epochs: int = 10
    batch_size: int = 2
    learning_rate: float = 1e-4
    weight_decay: float = 0.1

    # Loss weights (following SAM3's roboflow config)
    loss_bbox_weight: float = 5.0
    loss_giou_weight: float = 2.0
    loss_mask_weight: float = 200.0
    loss_dice_weight: float = 10.0
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0

    # Optimization settings
    amp_enabled: bool = True  # Automatic Mixed Precision
    amp_dtype: str = "bfloat16"
    gradient_clip_max_norm: float = 0.1

    # Logging
    log_freq: int = 10
    save_freq: int = 1  # Save checkpoint every N epochs

    # Wandb
    wandb_project: str = "cellsam3"
    wandb_name: Optional[str] = None
    wandb_enabled: bool = True

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 4


class CellSAM3Trainer:
    """Trainer for CellSAM3 model"""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device(config.device)

        # Create directories
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        os.makedirs(config.log_dir, exist_ok=True)

        # Initialize Wandb
        if config.wandb_enabled:
            wandb.init(
                project=config.wandb_project,
                name=config.wandb_name,
                config=vars(config),
            )

        # Build model
        print("Loading SAM3 model...")
        self.model = build_sam3_image_model(
            device=config.device,
            eval_mode=False,
            enable_segmentation=True,  # Enable mask prediction
        )
        self.model.to(self.device)
        self.model.train()

        # Setup optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        # Setup AMP scaler
        self.scaler = torch.amp.GradScaler(
            self.device,
            enabled=config.amp_enabled,
        )

        # Setup datasets
        print("Loading datasets...")
        train_config = CompiledCellDatasetConfig(
            data_dir=config.data_dir,
            split="train",
            text_prompt=config.text_prompt,
            data_prefix=config.data_prefix,
            use_label_types=config.use_label_types,
            max_objects_per_image=config.max_objects_per_image,
            min_mask_area=config.min_mask_area,
            image_size=config.image_size,
            apply_augmentation=config.apply_augmentation,
            augmentation_type=config.augmentation_type,
        )
        self.train_dataset = CompiledCellDataset(train_config)

        val_config = CompiledCellDatasetConfig(
            data_dir=config.data_dir,
            split="val",
            text_prompt=config.text_prompt,
            data_prefix=config.data_prefix,
            use_label_types=config.use_label_types,
            max_objects_per_image=config.max_objects_per_image,
            min_mask_area=config.min_mask_area,
            image_size=config.image_size,
            apply_augmentation=False,  # No augmentation for validation
        )
        self.val_dataset = CompiledCellDataset(val_config)

        # Setup dataloaders
        self.train_loader = torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
        )

        self.val_loader = torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
        )

        print(f"✓ Train dataset: {len(self.train_dataset)} samples")
        print(f"✓ Val dataset: {len(self.val_dataset)} samples")

        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')

    def compute_mask_iou(self, pred_masks: torch.Tensor, gt_masks: torch.Tensor) -> float:
        """
        Compute IoU between predicted and ground truth masks.

        Args:
            pred_masks: (N, H, W) binary masks
            gt_masks: (N, H, W) binary masks

        Returns:
            Mean IoU across all masks
        """
        if pred_masks.shape[0] == 0:
            return 0.0

        # Binarize predictions
        pred_binary = (pred_masks.sigmoid() > 0.5).float()

        # Compute intersection and union
        intersection = (pred_binary * gt_masks).sum(dim=(1, 2))
        union = ((pred_binary + gt_masks) > 0).float().sum(dim=(1, 2))

        # IoU = intersection / union
        iou = intersection / (union + 1e-6)
        return iou.mean().item()

    def compute_bbox_iou(self, pred_boxes: torch.Tensor, gt_boxes: torch.Tensor) -> float:
        """
        Compute IoU between predicted and ground truth bounding boxes.

        Args:
            pred_boxes: (N, 4) boxes in xyxy format
            gt_boxes: (N, 4) boxes in xyxy format

        Returns:
            Mean IoU across all boxes
        """
        if pred_boxes.shape[0] == 0:
            return 0.0

        # Compute box IoU using SAM3's function
        iou = box_ops.fast_diag_box_iou(pred_boxes, gt_boxes)
        return iou.mean().item()

    def compute_dice_score(self, pred_masks: torch.Tensor, gt_masks: torch.Tensor) -> float:
        """
        Compute Dice score between predicted and ground truth masks.

        Args:
            pred_masks: (N, H, W) logit masks
            gt_masks: (N, H, W) binary masks

        Returns:
            Mean Dice score across all masks
        """
        if pred_masks.shape[0] == 0:
            return 0.0

        # Sigmoid prediction
        pred_sigmoid = pred_masks.sigmoid().flatten(1)
        gt_flat = gt_masks.flatten(1)

        # Compute Dice: 2 * intersection / (pred + gt)
        numerator = 2 * (pred_sigmoid * gt_flat).sum(1)
        denominator = pred_sigmoid.sum(1) + gt_flat.sum(1)
        dice = (numerator + 1) / (denominator + 1)

        return dice.mean().item()

    def compute_losses(self, outputs, targets):
        """
        Compute bbox and mask losses.

        Note: This is a simplified version. Production should use SAM3's
        Hungarian matcher for proper pred-gt assignment.

        Args:
            outputs: Model predictions
            targets: Ground truth from batch

        Returns:
            Dictionary of losses
        """
        losses = {}

        # TODO: Integrate SAM3's Hungarian matcher
        # For now, using dummy losses to demonstrate the structure

        losses['loss_bbox'] = torch.tensor(0.0, device=self.device, requires_grad=True)
        losses['loss_giou'] = torch.tensor(0.0, device=self.device, requires_grad=True)
        losses['loss_mask'] = torch.tensor(0.0, device=self.device, requires_grad=True)
        losses['loss_dice'] = torch.tensor(0.0, device=self.device, requires_grad=True)

        return losses

    def compute_metrics(self, pred_masks, pred_boxes, gt_masks, gt_boxes):
        """
        Compute evaluation metrics for masks and bboxes.

        Args:
            pred_masks: (N, H, W) predicted masks (logits)
            pred_boxes: (N, 4) predicted boxes (xyxy)
            gt_masks: (N, H, W) ground truth masks (binary)
            gt_boxes: (N, 4) ground truth boxes (xyxy)

        Returns:
            Dictionary of metrics
        """
        metrics = {}

        # Mask metrics
        metrics['mask_iou'] = self.compute_mask_iou(pred_masks, gt_masks)
        metrics['mask_dice'] = self.compute_dice_score(pred_masks, gt_masks)

        # Bbox metrics
        metrics['bbox_iou'] = self.compute_bbox_iou(pred_boxes, gt_boxes)

        # GIoU (Generalized IoU)
        if pred_boxes.shape[0] > 0:
            giou = box_ops.fast_diag_generalized_box_iou(pred_boxes, gt_boxes)
            metrics['bbox_giou'] = giou.mean().item()
        else:
            metrics['bbox_giou'] = 0.0

        return metrics

    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        epoch_losses = {
            'loss_total': 0.0,
            'loss_bbox': 0.0,
            'loss_giou': 0.0,
            'loss_mask': 0.0,
            'loss_dice': 0.0,
        }

        for batch_idx, batch in enumerate(self.train_loader):
            # Forward pass with AMP
            with torch.amp.autocast(
                device_type='cuda',
                enabled=self.config.amp_enabled,
                dtype=torch.bfloat16 if self.config.amp_dtype == 'bfloat16' else torch.float16,
            ):
                # TODO: Implement proper forward pass through SAM3 model
                # For now, this is a placeholder

                # outputs = self.model(batch)
                # losses = self.compute_losses(outputs, batch)

                # Placeholder loss
                loss_total = torch.tensor(0.0, device=self.device, requires_grad=True)

            # Backward pass
            self.optimizer.zero_grad()
            self.scaler.scale(loss_total).backward()

            # Gradient clipping
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.gradient_clip_max_norm,
            )

            # Optimizer step
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Update metrics
            # epoch_losses['loss_total'] += loss_total.item()

            self.global_step += 1

            # Logging
            if batch_idx % self.config.log_freq == 0:
                print(f"Epoch {self.epoch} [{batch_idx}/{len(self.train_loader)}] "
                      f"Loss: {loss_total.item():.4f}")

                if self.config.wandb_enabled:
                    wandb.log({
                        'train/loss_total': loss_total.item(),
                        'train/step': self.global_step,
                        'train/epoch': self.epoch,
                    })

        # Return average losses
        num_batches = len(self.train_loader)
        for key in epoch_losses:
            epoch_losses[key] /= num_batches

        return epoch_losses

    @torch.no_grad()
    def validate(self):
        """Validate on validation set"""
        self.model.eval()
        val_losses = {
            'loss_total': 0.0,
            'loss_bbox': 0.0,
            'loss_giou': 0.0,
            'loss_mask': 0.0,
            'loss_dice': 0.0,
        }
        val_metrics = {
            'mask_iou': 0.0,
            'bbox_ap': 0.0,
        }

        for batch_idx, batch in enumerate(self.val_loader):
            # TODO: Implement validation forward pass
            # outputs = self.model(batch)
            # losses = self.compute_losses(outputs, batch)
            # metrics = self.compute_metrics(outputs, batch)

            pass

        # Average metrics
        num_batches = len(self.val_loader)
        for key in val_losses:
            val_losses[key] /= num_batches
        for key in val_metrics:
            val_metrics[key] /= num_batches

        print(f"\nValidation - Loss: {val_losses['loss_total']:.4f}, "
              f"Mask IoU: {val_metrics['mask_iou']:.4f}, "
              f"Bbox AP: {val_metrics['bbox_ap']:.4f}")

        if self.config.wandb_enabled:
            wandb.log({
                **{f'val/{k}': v for k, v in val_losses.items()},
                **{f'val/{k}': v for k, v in val_metrics.items()},
                'val/epoch': self.epoch,
            })

        return val_losses, val_metrics

    def save_checkpoint(self, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'config': vars(self.config),
            'best_val_loss': self.best_val_loss,
        }

        # Save latest checkpoint
        latest_path = Path(self.config.checkpoint_dir) / "checkpoint_latest.pt"
        torch.save(checkpoint, latest_path)
        print(f"✓ Saved checkpoint to {latest_path}")

        # Save epoch checkpoint
        if self.epoch % self.config.save_freq == 0:
            epoch_path = Path(self.config.checkpoint_dir) / f"checkpoint_epoch_{self.epoch}.pt"
            torch.save(checkpoint, epoch_path)
            print(f"✓ Saved epoch checkpoint to {epoch_path}")

        # Save best checkpoint
        if is_best:
            best_path = Path(self.config.checkpoint_dir) / "checkpoint_best.pt"
            torch.save(checkpoint, best_path)
            print(f"✓ Saved best checkpoint to {best_path}")

    def train(self):
        """Full training loop"""
        print(f"\n{'='*60}")
        print(f"Starting training for {self.config.num_epochs} epochs")
        print(f"{'='*60}\n")

        for epoch in range(self.config.num_epochs):
            self.epoch = epoch

            print(f"\nEpoch {epoch}/{self.config.num_epochs-1}")
            print("-" * 60)

            # Train
            train_losses = self.train_epoch()

            # Validate
            val_losses, val_metrics = self.validate()

            # Check if best model
            is_best = val_losses['loss_total'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_losses['loss_total']
                print(f"✓ New best validation loss: {self.best_val_loss:.4f}")

            # Save checkpoint
            self.save_checkpoint(is_best=is_best)

        print(f"\n{'='*60}")
        print("Training complete!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print(f"{'='*60}\n")

        if self.config.wandb_enabled:
            wandb.finish()


def parse_args():
    """Parse command-line arguments"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Train CellSAM3 model for cell segmentation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required paths
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Path to compiled dataset directory"
    )

    # Optional paths
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="./checkpoints",
        help="Directory to save checkpoints"
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="./logs",
        help="Directory for logs"
    )

    # Dataset settings
    parser.add_argument(
        "--text-prompt",
        type=str,
        default="wholecell",
        help="Text prompt for cell segmentation"
    )
    parser.add_argument(
        "--data-prefix",
        type=str,
        default=None,
        help="Prefix for data files (e.g., 'combined' -> combined_train_images.npy). "
             "If not specified, uses --text-prompt as prefix"
    )
    parser.add_argument(
        "--use-label-types",
        action="store_true",
        help="Load per-sample text prompts from {prefix}_{split}_label_types.npy. "
             "Use this for combined datasets with mixed label types (e.g., wholecell, nucleus)"
    )
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        default=[1024, 1024],
        help="Image size (height width)"
    )
    parser.add_argument(
        "--max-objects",
        type=int,
        default=50,
        help="Maximum objects per image"
    )

    # Augmentation
    parser.add_argument(
        "--augmentation",
        action="store_true",
        help="Enable data augmentation during training"
    )
    parser.add_argument(
        "--augmentation-type",
        type=str,
        default="simple",
        choices=["simple", "advanced"],
        help="Type of augmentation to use"
    )

    # Training hyperparameters
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Batch size for training"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.1,
        help="Weight decay for optimizer"
    )

    # Logging
    parser.add_argument(
        "--log-freq",
        type=int,
        default=10,
        help="Log every N batches"
    )
    parser.add_argument(
        "--save-freq",
        type=int,
        default=1,
        help="Save checkpoint every N epochs"
    )

    # Wandb
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="cellsam3",
        help="Wandb project name"
    )
    parser.add_argument(
        "--wandb-name",
        type=str,
        default=None,
        help="Wandb run name"
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable Wandb logging"
    )

    # Hardware
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of data loading workers"
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable automatic mixed precision"
    )

    return parser.parse_args()


def main():
    """Main training function"""
    args = parse_args()

    # Create config from command-line arguments
    config = TrainingConfig(
        # Paths
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        # Dataset
        text_prompt=args.text_prompt,
        data_prefix=args.data_prefix,
        use_label_types=args.use_label_types,
        max_objects_per_image=args.max_objects,
        image_size=tuple(args.image_size),
        # Augmentation
        apply_augmentation=args.augmentation,
        augmentation_type=args.augmentation_type,
        # Training
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        # Logging
        log_freq=args.log_freq,
        save_freq=args.save_freq,
        # Wandb
        wandb_project=args.wandb_project,
        wandb_name=args.wandb_name,
        wandb_enabled=not args.no_wandb,
        # Hardware
        num_workers=args.num_workers,
        amp_enabled=not args.no_amp,
    )

    # Create trainer
    trainer = CellSAM3Trainer(config)

    # Train
    trainer.train()


if __name__ == "__main__":
    main()
