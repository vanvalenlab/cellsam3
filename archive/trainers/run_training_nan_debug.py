#!/usr/bin/env python3
"""
Training script with NaN detection diagnostics.
Adds:
1. torch.autograd.detect_anomaly() for backward pass NaN detection
2. Forward hooks on all modules to detect first NaN appearance
"""

import os
import sys
import argparse
import logging
import torch
import torch.nn as nn
from collections import defaultdict

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global state for NaN tracking
nan_detection_state = {
    'first_nan_module': None,
    'first_nan_step': None,
    'nan_counts': defaultdict(int),
    'enabled': True,
    'current_step': 0,
}


def make_nan_forward_hook(name):
    """Create a forward hook that detects NaN in module outputs."""
    def hook(module, input, output):
        if not nan_detection_state['enabled']:
            return

        step = nan_detection_state['current_step']

        def check_tensor(t, tensor_name):
            if isinstance(t, torch.Tensor):
                nan_count = torch.isnan(t).sum().item()
                inf_count = torch.isinf(t).sum().item()

                if nan_count > 0 or inf_count > 0:
                    nan_detection_state['nan_counts'][name] += 1

                    # Log first occurrence
                    if nan_detection_state['first_nan_module'] is None:
                        nan_detection_state['first_nan_module'] = name
                        nan_detection_state['first_nan_step'] = step
                        logger.error(f"[FIRST NaN DETECTED] Step {step}")
                        logger.error(f"  Module: {name}")
                        logger.error(f"  Tensor: {tensor_name}")
                        logger.error(f"  Shape: {t.shape}, Dtype: {t.dtype}")
                        logger.error(f"  NaN count: {nan_count}, Inf count: {inf_count}")

                        # Try to get some valid stats
                        valid_mask = ~(torch.isnan(t) | torch.isinf(t))
                        if valid_mask.any():
                            valid_vals = t[valid_mask]
                            logger.error(f"  Valid values - min: {valid_vals.min():.6f}, max: {valid_vals.max():.6f}, mean: {valid_vals.mean():.6f}")
                        else:
                            logger.error(f"  All values are NaN/Inf!")

                        # Print input stats too
                        for i, inp in enumerate(input):
                            if isinstance(inp, torch.Tensor):
                                inp_nan = torch.isnan(inp).sum().item()
                                inp_inf = torch.isinf(inp).sum().item()
                                logger.error(f"  Input[{i}]: shape={inp.shape}, NaN={inp_nan}, Inf={inp_inf}")
                    else:
                        # Just count subsequent occurrences
                        if nan_detection_state['nan_counts'][name] <= 3:
                            logger.warning(f"[NaN PROPAGATED] Step {step}, Module: {name}, NaN={nan_count}, Inf={inf_count}")

        # Check output
        if isinstance(output, torch.Tensor):
            check_tensor(output, "output")
        elif isinstance(output, (tuple, list)):
            for i, o in enumerate(output):
                if isinstance(o, torch.Tensor):
                    check_tensor(o, f"output[{i}]")
                elif isinstance(o, dict):
                    for k, v in o.items():
                        if isinstance(v, torch.Tensor):
                            check_tensor(v, f"output[{i}][{k}]")
        elif isinstance(output, dict):
            for k, v in output.items():
                if isinstance(v, torch.Tensor):
                    check_tensor(v, f"output[{k}]")

    return hook


def make_nan_backward_hook(name):
    """Create a backward hook that detects NaN in gradients."""
    def hook(module, grad_input, grad_output):
        if not nan_detection_state['enabled']:
            return

        step = nan_detection_state['current_step']

        def check_grad(g, grad_name):
            if g is not None and isinstance(g, torch.Tensor):
                nan_count = torch.isnan(g).sum().item()
                inf_count = torch.isinf(g).sum().item()

                if nan_count > 0 or inf_count > 0:
                    logger.error(f"[NaN in GRADIENT] Step {step}")
                    logger.error(f"  Module: {name}")
                    logger.error(f"  Gradient: {grad_name}")
                    logger.error(f"  Shape: {g.shape}, Dtype: {g.dtype}")
                    logger.error(f"  NaN count: {nan_count}, Inf count: {inf_count}")

        if grad_output is not None:
            for i, g in enumerate(grad_output):
                check_grad(g, f"grad_output[{i}]")

        if grad_input is not None:
            for i, g in enumerate(grad_input):
                check_grad(g, f"grad_input[{i}]")

    return hook


def register_nan_hooks(model, include_backward=False):
    """Register NaN detection hooks on all modules."""
    hooks = []

    for name, module in model.named_modules():
        # Skip container modules that don't do computation
        if isinstance(module, (nn.Sequential, nn.ModuleList, nn.ModuleDict)):
            continue

        # Register forward hook
        hook = module.register_forward_hook(make_nan_forward_hook(name))
        hooks.append(hook)

        # Optionally register backward hook (can be slow)
        if include_backward:
            hook = module.register_full_backward_hook(make_nan_backward_hook(name))
            hooks.append(hook)

    logger.info(f"Registered NaN detection hooks on {len(hooks)} modules")
    return hooks


def remove_nan_hooks(hooks):
    """Remove all registered hooks."""
    for hook in hooks:
        hook.remove()


def init_distributed():
    """Initialize distributed process group (required by SAM3 loss functions)."""
    import torch.distributed as dist
    if dist.is_initialized():
        return

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        logger.info("Multi-GPU mode detected, distributed will be initialized by Accelerate")
        return

    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "12355")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    dist.init_process_group(backend="nccl", rank=0, world_size=1)
    logger.info("Initialized single-process distributed backend")


def apply_patches():
    """Apply necessary patches to SAM3 code before importing."""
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
    parser = argparse.ArgumentParser(description='Training with NaN detection')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--resume', type=str, help='Path to checkpoint to resume from')
    parser.add_argument('--detect-anomaly', action='store_true', default=True,
                        help='Enable torch.autograd.detect_anomaly()')
    parser.add_argument('--backward-hooks', action='store_true', default=False,
                        help='Also add backward hooks (slower)')
    args = parser.parse_args()

    # Enable anomaly detection FIRST before any other imports
    if args.detect_anomaly:
        logger.info("Enabling torch.autograd.detect_anomaly()")
        torch.autograd.set_detect_anomaly(True)

    # Initialize distributed backend (required by SAM3 loss functions)
    init_distributed()

    # Apply patches before importing SAM3 code
    apply_patches()

    # Import trainer after setting up anomaly detection and patches
    from accelerate_trainer import AccelerateTrainer, TrainingConfig

    # Load config
    logger.info(f"Loading config from {args.config}")
    config = TrainingConfig.from_yaml(args.config)
    loss_config = None

    # Override resume path if provided
    if args.resume:
        config.resume_from = args.resume

    # Create trainer
    logger.info("Creating trainer...")
    trainer = AccelerateTrainer(config, loss_config)
    trainer.setup()

    # Resume if checkpoint specified via command line
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)

    # Register NaN hooks on the model
    logger.info("Registering NaN detection hooks...")
    hooks = register_nan_hooks(trainer.model, include_backward=args.backward_hooks)

    # The forward hooks will track NaN - we just need to update step counter
    # We'll do this by wrapping the model's forward
    original_forward = trainer.model.forward

    def patched_forward(*args, **kwargs):
        nan_detection_state['current_step'] = getattr(trainer, 'global_step', 0)
        return original_forward(*args, **kwargs)

    trainer.model.forward = patched_forward

    # Run training
    logger.info("Starting training with NaN detection enabled...")
    logger.info(f"  detect_anomaly: {args.detect_anomaly}")
    logger.info(f"  backward_hooks: {args.backward_hooks}")

    try:
        trainer.train()
    except RuntimeError as e:
        if "nan" in str(e).lower() or "anomaly" in str(e).lower():
            logger.error(f"Training stopped due to NaN/anomaly: {e}")
            logger.error(f"First NaN module: {nan_detection_state['first_nan_module']}")
            logger.error(f"First NaN step: {nan_detection_state['first_nan_step']}")
            logger.error(f"NaN counts by module:")
            for name, count in sorted(nan_detection_state['nan_counts'].items(), key=lambda x: -x[1])[:20]:
                logger.error(f"  {name}: {count}")
        raise
    finally:
        # Clean up hooks
        remove_nan_hooks(hooks)

    logger.info("Training completed!")
    if nan_detection_state['first_nan_module']:
        logger.warning(f"NaN was detected during training!")
        logger.warning(f"First NaN module: {nan_detection_state['first_nan_module']}")
        logger.warning(f"First NaN step: {nan_detection_state['first_nan_step']}")


if __name__ == '__main__':
    main()
