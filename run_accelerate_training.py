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

# B300 (sm_103a) Triton ptxas fix must be set before torch/Triton initialize.
# (The rest of the B300 patches are applied in main(), before the model is built.)
import b300_patch
b300_patch.configure_triton_ptxas()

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
    parser.add_argument(
        "--max-steps", type=int, default=None,
        help="Stop after this many optimizer steps (debug/smoke; overrides config)"
    )
    args = parser.parse_args()

    # Validate arguments
    if not args.config and not args.hydra_config:
        parser.error("Either --config or --hydra-config must be specified")

    # Initialize distributed backend (required by SAM3 loss functions)
    init_distributed()

    # Enable FA3 on Hopper/Blackwell GPUs. Self-gates on hardware + library
    # availability, so this is a no-op on Ada / Ampere and on images that
    # don't ship flash_attn_interface. MUST run before importing the trainer,
    # since the trainer imports build_sam3_image_model at module top.
    import fa3_patch
    fa3_patch.apply()

    from accelerate_trainer import AccelerateTrainer, TrainingConfig

    # B300 compatibility: differentiable addmm_act + checkpoint download fallback.
    # Must run before trainer.setup() builds the SAM3 model. (ptxas was already
    # configured at import, above.)
    b300_patch.apply()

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

    # Optional step cap (debug/smoke) overrides the config value.
    if args.max_steps is not None:
        config.max_train_steps = args.max_steps
        logger.info(f"max_train_steps overridden via CLI: {args.max_steps}")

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
