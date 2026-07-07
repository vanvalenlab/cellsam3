"""
Simple training launcher that bypasses Hydra config loading issues.
Loads the YAML config directly and instantiates the trainer.
"""

import argparse
import os
import sys
import yaml
import logging

# Configure logging early
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# CRITICAL: Apply patches BEFORE any SAM3 imports
# This fixes numerical instability in the Hungarian matcher that causes
# "matrix contains invalid numeric entries" errors

# 1. GIoU epsilon patch - adds epsilon to prevent division by zero
from box_ops_patch import apply_patch as apply_box_ops_patch, verify_patch
apply_box_ops_patch()

# 2. Matcher inspection patch - logs which cost component has NaN/Inf
from matcher_patch import apply_matcher_patch
apply_matcher_patch()

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from hydra.utils import instantiate

# Set environment for distributed training (only if not already set by torchrun)
if "MASTER_ADDR" not in os.environ:
    os.environ["MASTER_ADDR"] = "localhost"
if "MASTER_PORT" not in os.environ:
    os.environ["MASTER_PORT"] = str(12355)
if "RANK" not in os.environ:
    os.environ["RANK"] = "0"
if "LOCAL_RANK" not in os.environ:
    os.environ["LOCAL_RANK"] = "0"
if "WORLD_SIZE" not in os.environ:
    os.environ["WORLD_SIZE"] = "1"


def init_distributed():
    """Initialize the distributed process group before Hydra instantiation."""
    if not dist.is_initialized():
        print("Initializing process group...")
        dist.init_process_group(backend="nccl")
        print(f"Process group initialized. Rank: {dist.get_rank()}, World size: {dist.get_world_size()}")


def parse_args():
    parser = argparse.ArgumentParser(description="Run CellSAM3 training")
    parser.add_argument(
        "--config",
        type=str,
        default="/workspace/configs/cellsam3_a549_toy.yaml",
        help="Path to config YAML file"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Verify the GIoU patch is working correctly
    if not verify_patch():
        logging.warning("GIoU patch verification failed - numerical instability may occur")
    else:
        logging.info("GIoU numerical stability patch verified and active")

    # Load config
    config_path = args.config
    print(f"Loading config from {config_path}")

    with open(config_path, 'r') as f:
        cfg_dict = yaml.safe_load(f)

    cfg = OmegaConf.create(cfg_dict)

    print("Config loaded successfully!")
    print(f"Max epochs: {cfg.trainer.max_epochs}")
    print(f"Wandb enabled: {cfg.trainer.logging.wandb_writer is not None}")
    print(f"Semantic losses: {cfg.cellsam_config.loss.loss_fn_semantic_seg}")

    # Initialize process group BEFORE instantiating trainer
    # This is required because TorchDataset creates DistributedSampler in __init__
    init_distributed()

    print("\nInstantiating trainer...")
    trainer = instantiate(cfg.trainer, _convert_="all")

    print("\nStarting training...")

    # Enable anomaly detection to trace NaN/Inf sources in backward pass
    # This will print the full forward traceback when NaN first appears
    print("Enabling torch.autograd.detect_anomaly() for NaN tracing...")
    torch.autograd.set_detect_anomaly(True)

    trainer.run()

    print("\nTraining complete!")

if __name__ == "__main__":
    main()
