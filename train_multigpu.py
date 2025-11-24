#!/usr/bin/env python
"""
Multi-GPU training script for CellSAM3.
Uses SAM3's built-in distributed training infrastructure.

Usage:
    python train_multigpu.py --config cellsam3_a549_toy.yaml --num-gpus 2
    python train_multigpu.py --config configs/cellsam3_wholecell.yaml --num-gpus 2
"""

import os
import sys
import argparse
import torch
import torch.multiprocessing as mp
from pathlib import Path
from hydra import initialize_config_dir, compose
from hydra.utils import instantiate
from omegaconf import OmegaConf

# Add SAM3 to path
sys.path.insert(0, '/workspace/sam3')


def single_proc_run(local_rank, main_port, cfg, world_size):
    """
    Run training on a single GPU process.

    Args:
        local_rank: GPU rank (0, 1, 2, ...)
        main_port: Master port for distributed communication
        cfg: Hydra config object
        world_size: Total number of GPUs
    """
    # Set environment variables for distributed training
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(main_port)
    os.environ['RANK'] = str(local_rank)
    os.environ['LOCAL_RANK'] = str(local_rank)
    os.environ['WORLD_SIZE'] = str(world_size)

    # Register OmegaConf resolvers (needed for SAM3 configs)
    from sam3.train.utils.train_utils import register_omegaconf_resolvers
    try:
        register_omegaconf_resolvers()
    except Exception as e:
        print(f'[Rank {local_rank}] Resolver registration: {e}')

    # Instantiate trainer (handles distributed init internally)
    print(f'[Rank {local_rank}] Instantiating trainer...')
    trainer = instantiate(cfg.trainer, _recursive_=False)

    # Run training
    print(f'[Rank {local_rank}] Starting training...')
    trainer.run()

    print(f'[Rank {local_rank}] Training complete!')


def launch_multi_gpu(cfg, num_gpus, main_port=29500):
    """
    Launch multi-GPU training using torch.multiprocessing.

    Args:
        cfg: Hydra config object
        num_gpus: Number of GPUs to use
        main_port: Master port for distributed communication
    """
    if num_gpus == 1:
        # Single GPU - run directly (easier for debugging)
        print("Running single-GPU training...")
        single_proc_run(local_rank=0, main_port=main_port, cfg=cfg, world_size=1)
    else:
        # Multi-GPU - spawn processes
        print(f"Launching {num_gpus}-GPU distributed training...")
        torch.multiprocessing.set_start_method('spawn', force=True)
        mp.spawn(
            single_proc_run,
            args=(main_port, cfg, num_gpus),
            nprocs=num_gpus,
            join=True
        )


def main():
    parser = argparse.ArgumentParser(description='Multi-GPU training for CellSAM3')
    parser.add_argument('--config', '-c', type=str, required=True,
                       help='Config file name (e.g., cellsam3_a549_toy.yaml)')
    parser.add_argument('--num-gpus', type=int, default=None,
                       help='Number of GPUs (overrides config). Default: use config value')
    parser.add_argument('--port', type=int, default=29500,
                       help='Master port for distributed communication (default: 29500)')
    args = parser.parse_args()

    # Determine config path
    config_path = Path(args.config)
    if not config_path.exists():
        # Try in /workspace
        config_path = Path('/workspace') / args.config
    if not config_path.exists():
        # Try removing .yaml and searching
        config_name = args.config.replace('.yaml', '')
        print(f"Loading config '{config_name}' from SAM3 config directory...")

    # Load config using Hydra
    config_dir = str(config_path.parent.absolute()) if config_path.exists() else '/workspace'
    config_name = config_path.stem if config_path.exists() else args.config.replace('.yaml', '')

    print(f"Loading config from: {config_dir}/{config_name}.yaml")

    with initialize_config_dir(config_dir=config_dir, version_base='1.2'):
        cfg = compose(config_name=config_name)

    # Override num_gpus if specified
    if args.num_gpus is not None:
        cfg.launcher.gpus_per_node = args.num_gpus
        print(f"Overriding gpus_per_node to {args.num_gpus}")

    num_gpus = cfg.launcher.gpus_per_node

    # Print training info
    print("=" * 80)
    print(f"CellSAM3 Multi-GPU Training")
    print("=" * 80)
    print(f"Config: {config_name}")
    print(f"GPUs: {num_gpus}")
    print(f"Max epochs: {cfg.trainer.max_epochs}")
    print(f"Batch size per GPU: {cfg.scratch.train_batch_size}")
    print(f"Effective batch size: {cfg.scratch.train_batch_size * num_gpus}")
    print(f"Checkpoint dir: {cfg.trainer.checkpoint.save_dir}")
    print(f"Wandb enabled: {cfg.trainer.logging.wandb_writer is not None}")
    if cfg.trainer.logging.wandb_writer is not None:
        print(f"Wandb project: {cfg.trainer.logging.wandb_writer.project}")
        print(f"Wandb run name: {cfg.trainer.logging.wandb_writer.name}")
    print("=" * 80)

    # Launch training
    launch_multi_gpu(cfg, num_gpus, main_port=args.port)

    print("\n" + "=" * 80)
    print("Training complete!")
    print("=" * 80)


if __name__ == '__main__':
    main()
