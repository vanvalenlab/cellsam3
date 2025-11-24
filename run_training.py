"""
Simple training launcher that bypasses Hydra config loading issues.
Loads the YAML config directly and instantiates the trainer.
"""

import os
import sys
import yaml
import torch
from omegaconf import OmegaConf
from hydra.utils import instantiate

# Set environment for distributed training
os.environ["MASTER_ADDR"] = "localhost"
os.environ["MASTER_PORT"] = str(12355)
os.environ["RANK"] = "0"
os.environ["LOCAL_RANK"] = "0"
os.environ["WORLD_SIZE"] = "1"

def main():
    # Load config
    config_path = "/workspace/configs/cellsam3_a549_toy.yaml"
    print(f"Loading config from {config_path}")

    with open(config_path, 'r') as f:
        cfg_dict = yaml.safe_load(f)

    cfg = OmegaConf.create(cfg_dict)

    print("Config loaded successfully!")
    print(f"Max epochs: {cfg.trainer.max_epochs}")
    print(f"Wandb enabled: {cfg.trainer.logging.wandb_writer is not None}")
    print(f"Semantic losses: {cfg.cellsam_config.loss.loss_fn_semantic_seg}")

    # Initialize distributed
    torch.distributed.init_process_group(
        backend="nccl",
        init_method="env://",
        world_size=1,
        rank=0
    )

    print("\nInstantiating trainer...")
    trainer = instantiate(cfg.trainer, _convert_="all")

    print("\nStarting training...")
    trainer.run()

    print("\nTraining complete!")

if __name__ == "__main__":
    main()
