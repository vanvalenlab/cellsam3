#!/usr/bin/env python3
"""
Launch CellSAM3 training with HuggingFace Accelerate.

Usage:
    # Single GPU:
    python run_accelerate_training.py --config configs/cellsam3_accelerate.yaml

    # Multi-GPU with accelerate (recommended):
    accelerate launch --num_processes=8 run_accelerate_training.py \
        --config configs/cellsam3_accelerate.yaml

    # Multi-GPU with accelerate config file:
    accelerate launch --config_file configs/accelerate_launch.yaml \
        run_accelerate_training.py --config configs/cellsam3_accelerate.yaml

    # Resume from checkpoint:
    accelerate launch --num_processes=8 run_accelerate_training.py \
        --config configs/cellsam3_accelerate.yaml \
        --resume experiments/accelerate_v1/checkpoints/latest.pt

    # Using Hydra config:
    accelerate launch --num_processes=8 run_accelerate_training.py \
        --hydra-config configs/cellsam3_v12_8gpu_unfrozen_amp.yaml
"""

import os
import sys
import argparse
import logging

import torch
import torch.distributed as dist

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def init_distributed():
    """Initialize distributed process group (required by SAM3 loss functions).

    SAM3's loss functions use torch.distributed.all_reduce even in single-GPU mode,
    so we must initialize a process group.
    """
    if dist.is_initialized():
        return

    # Check if running under torchrun/accelerate (multi-GPU)
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        # Multi-GPU mode - let Accelerate handle it
        logger.info("Multi-GPU mode detected, distributed will be initialized by Accelerate")
        return

    # Single-GPU mode - initialize fake distributed for SAM3 loss compatibility
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "12355")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    dist.init_process_group(backend="nccl", rank=0, world_size=1)
    logger.info("Initialized single-process distributed backend for SAM3 loss compatibility")


def apply_patches():
    """Apply necessary patches to SAM3 code before importing.

    These patches fix numerical stability issues in the loss computation.
    Must be applied before any SAM3 imports.
    """
    # Add debug directory to path for patch files
    debug_dir = os.path.join(os.path.dirname(__file__), 'debug')
    if debug_dir not in sys.path:
        sys.path.insert(0, debug_dir)

    try:
        from box_ops_patch import apply_patch as apply_box_ops_patch
        apply_box_ops_patch()
        logger.info("Applied box_ops_patch")
    except ImportError as e:
        logger.warning(f"Could not apply box_ops_patch: {e}")

    try:
        from matcher_patch import apply_patch as apply_matcher_patch
        apply_matcher_patch()
        logger.info("Applied matcher_patch")
    except ImportError as e:
        logger.warning(f"Could not apply matcher_patch: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="CellSAM3 training with HuggingFace Accelerate",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        "--config", type=str,
        help="Path to simple YAML config file"
    )
    parser.add_argument(
        "--hydra-config", type=str,
        help="Path to Hydra YAML config file (alternative to --config)"
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume training from"
    )
    args = parser.parse_args()

    # Validate arguments
    if not args.config and not args.hydra_config:
        parser.error("Either --config or --hydra-config must be specified")

    # Initialize distributed backend (required by SAM3 loss functions)
    init_distributed()

    # Apply patches before importing SAM3 code
    apply_patches()

    # Now import the trainer (after patches are applied)
    from accelerate_trainer import AccelerateTrainer, TrainingConfig

    # Load config
    if args.hydra_config:
        # Load Hydra config and convert
        import yaml
        from omegaconf import OmegaConf

        logger.info(f"Loading Hydra config from {args.hydra_config}")
        with open(args.hydra_config, 'r') as f:
            cfg_dict = yaml.safe_load(f)
        cfg = OmegaConf.create(cfg_dict)
        config = TrainingConfig.from_hydra(cfg)

        # Also get the loss config for Hydra configs
        from hydra.utils import instantiate
        loss_config = cfg.cellsam_config.loss
    else:
        # Load simple YAML config
        logger.info(f"Loading config from {args.config}")
        config = TrainingConfig.from_yaml(args.config)
        loss_config = None

    # Create trainer
    trainer = AccelerateTrainer(config, loss_config=loss_config)
    trainer.setup()

    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Train
    trainer.train()


if __name__ == "__main__":
    main()
