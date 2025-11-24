#!/usr/bin/env python
"""
Verify that checkpoint paths are correctly configured.
"""

import sys
import yaml
from pathlib import Path
from omegaconf import OmegaConf

sys.path.insert(0, '/workspace/sam3')

def verify_config(config_path):
    """Load config and verify checkpoint path resolution"""
    print(f"\n{'='*80}")
    print(f"Verifying: {config_path}")
    print('='*80)

    # Load config
    with open(config_path, 'r') as f:
        cfg_dict = yaml.safe_load(f)

    cfg = OmegaConf.create(cfg_dict)

    # Print path configuration
    print("\n📁 Path Configuration:")
    print(f"  paths.data_dir:               {cfg.paths.data_dir}")
    print(f"  paths.experiment_log_dir:     {cfg.paths.experiment_log_dir}")
    print(f"  launcher.experiment_log_dir:  {cfg.launcher.experiment_log_dir}")

    # Resolve variables
    resolved = OmegaConf.to_container(cfg, resolve=True)
    resolved_cfg = OmegaConf.create(resolved)

    print("\n✅ Resolved Paths:")
    print(f"  launcher.experiment_log_dir:  {resolved_cfg.launcher.experiment_log_dir}")
    print(f"  checkpoint.save_dir:          {resolved_cfg.trainer.checkpoint.save_dir}")
    print(f"  tensorboard log_dir:          {resolved_cfg.trainer.logging.tensorboard_writer.log_dir}")
    print(f"  logging log_dir:              {resolved_cfg.trainer.logging.log_dir}")

    # Check if paths are inside /workspace (will be persisted)
    checkpoint_path = Path(resolved_cfg.trainer.checkpoint.save_dir)

    print("\n🔍 Path Analysis:")
    if str(checkpoint_path).startswith('/workspace'):
        print(f"  ✅ Checkpoint path is in /workspace (will persist to host)")
        host_path = str(checkpoint_path).replace('/workspace', '/home/vanvalen/libraries/cellsam3')
        print(f"  📍 Host location: {host_path}")
    else:
        print(f"  ⚠️  WARNING: Checkpoint path is NOT in /workspace!")
        print(f"  ⚠️  Checkpoints may not persist outside Docker container!")

    # Check if directory exists on host
    host_checkpoint_dir = str(checkpoint_path).replace('/workspace', '/home/vanvalen/libraries/cellsam3')
    if Path(host_checkpoint_dir).exists():
        print(f"  ✅ Directory exists on host")
    else:
        print(f"  ℹ️  Directory does not exist yet (will be created during training)")

    print(f"\n{'='*80}\n")

    return resolved_cfg.trainer.checkpoint.save_dir


if __name__ == '__main__':
    configs = [
        '/workspace/cellsam3_a549_toy.yaml',
        '/workspace/configs/cellsam3_wholecell.yaml'
    ]

    print("\n🔍 CellSAM3 Checkpoint Path Verification")
    print("="*80)

    checkpoint_dirs = {}
    for config in configs:
        try:
            checkpoint_dirs[config] = verify_config(config)
        except Exception as e:
            print(f"❌ Error verifying {config}: {e}")
            import traceback
            traceback.print_exc()

    print("\n📊 Summary:")
    print("="*80)
    for config, checkpoint_dir in checkpoint_dirs.items():
        config_name = Path(config).stem
        print(f"{config_name}:")
        print(f"  → {checkpoint_dir}")
        host_path = checkpoint_dir.replace('/workspace', '/home/vanvalen/libraries/cellsam3')
        print(f"  → Host: {host_path}")
    print("="*80)
