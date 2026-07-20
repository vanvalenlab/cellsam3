#!/usr/bin/env python3
"""THE launcher. Every training run in this repo goes through this file.

    accelerate launch --num_processes=8 -m cellsam3.training.train \
        --config cellsam3/training/configs/cellsam3_v4_baseline_short.yaml \
        --patches mxfp8,mask_chunk

It replaces the eleven `run_accelerate_training*.py` files, which shared a 59-line skeleton
and differed only in which patches they applied. What used to be a new file is now a flag.

WHAT THIS FILE GUARANTEES (the reason it is not just a convenience)
------------------------------------------------------------------
1. ptxas is repointed at CUDA 12.9 BEFORE torch is imported. Get this wrong on B300 and Triton
   compiles nothing. It is the very first thing below, above `import torch`, on purpose.
2. A distributed process group always exists -- SAM3's losses call all_reduce even on 1 GPU.
3. fa3_patch lands BEFORE the trainer is imported (the trainer imports build_sam3_image_model
   at module top, so patching after that is too late).
4. The E0.8 perf bundle is ALWAYS on. It used to be enabled in one slurm of twenty-one.
5. Arm patches are applied in ONE canonical order, defined once in patch_registry.py, and the
   caller cannot get that order wrong because the caller does not choose it.

Never run accelerate_trainer.py directly: it skips 1-4 and dies on B300.

    --patches            comma-separated, from patch_registry.available()
    --config             flat YAML  (see configs/README.md)
    --hydra-config       Hydra YAML (alternative to --config)
    --resume             full checkpoint: weights + optimizer + step
    --pretrained-weights weights ONLY -- fresh optimizer (E2.2 stage-2 reset)
    --max-steps          stop after N optimizer steps (smoke)
"""
import argparse
import logging
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# MUST BE FIRST. b300_patch repoints Triton's ptxas at the CUDA 12.9 toolchain, and that has
# to happen before torch (and therefore Triton) initializes. Do not move this below `import
# torch`, and do not "tidy" it into main().
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cellsam3.training.patches import b300_patch  # noqa: E402
b300_patch.configure_triton_ptxas()

import torch.distributed as dist  # noqa: E402

from cellsam3.training.patches import registry as patch_registry  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def init_distributed():
    """SAM3's loss functions call torch.distributed.all_reduce even on a single GPU, so a
    process group must exist. Under accelerate/torchrun, Accelerate builds it; standalone,
    we fake a 1-process group."""
    if dist.is_initialized():
        return
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        logger.info("Multi-GPU: Accelerate will initialize the process group.")
        return
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "12355")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    dist.init_process_group(backend="nccl", rank=0, world_size=1)
    logger.info("Initialized a single-process group for SAM3's all_reduce.")


def parse_args():
    p = argparse.ArgumentParser(
        description="CellSAM3 training (the only launcher).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="available patches: " + ", ".join(patch_registry.available()),
    )
    p.add_argument("--config", help="Flat YAML config (see configs/README.md)")
    p.add_argument("--hydra-config", help="Hydra YAML config (alternative to --config)")
    p.add_argument("--patches", default="",
                   help="Comma-separated arm patches, e.g. 'mxfp8,muon'. Applied in the "
                        "canonical order from patch_registry.py, not the order given.")
    p.add_argument("--resume", default=None,
                   help="Resume a full checkpoint: weights + optimizer + step.")
    p.add_argument("--pretrained-weights", default=None,
                   help="Load WEIGHTS ONLY and start a fresh optimizer (E2.2 stage-2 reset).")
    p.add_argument("--resume-optimizer", action="store_true",
                   help="With --pretrained-weights, also restore the optimizer state.")
    p.add_argument("--validate-only", action="store_true",
                   help="Load weights, run ONE validation pass, log it, exit. No training. "
                        "Uses the trainer's own validate() -- the SAME code path the anchor runs "
                        "-- which is the whole point: it is the only way to score two checkpoints "
                        "on a provably identical protocol.")
    p.add_argument("--max-steps", type=int, default=None,
                   help="Stop after N optimizer steps (smoke/debug; overrides the config).")
    args = p.parse_args()

    if not args.config and not args.hydra_config:
        p.error("one of --config or --hydra-config is required")
    if args.resume and args.pretrained_weights:
        p.error("--resume and --pretrained-weights are mutually exclusive: --resume continues a "
                "run (optimizer + step), --pretrained-weights starts a new one from old weights")
    return args


def load_config(args, TrainingConfig):
    if args.hydra_config:
        import yaml
        from omegaconf import OmegaConf
        logger.info(f"Loading Hydra config: {args.hydra_config}")
        with open(args.hydra_config) as f:
            cfg = OmegaConf.create(yaml.safe_load(f))
        return TrainingConfig.from_hydra(cfg), cfg.cellsam_config.loss

    logger.info(f"Loading config: {args.config}")
    return TrainingConfig.from_yaml(args.config), None


def _check_mxfp8_batch_size(args, config):
    """MXFP8 + batch_size % 32 != 0 is a guaranteed crash. Say so now, not 300 lines deep.

    torchao's MXFP8 *training* path requires every quantized GEMM dim -- including the runtime
    M = batch x tokens in the weight-gradient GEMM -- to be divisible by 32, and it does not
    pad (unchanged from torchao 0.12.0 through 0.17.0). SAM3's batch-only heads then produce
    M = batch_size, so a batch of 16 dies on the FIRST BACKWARD with

        AssertionError: the last dimension of shape torch.Size([256, 16])
                        must be divisible by block_size 32

    ...which says nothing about the actual cause. Worse, the MXFP8 hardware preflight PASSES
    and the layer swap SUCCEEDS, so the job looks healthy right up until it doesn't. The
    campaign's batch_size=32 / grad_accum=2 recipe exists to satisfy this by construction.
    """
    patches = [p.strip() for p in args.patches.split(",") if p.strip()]
    mxfp8_on = "mxfp8" in patches and os.environ.get("MXFP8_ENABLE", "1") not in ("0", "")
    if not mxfp8_on:
        return

    block = int(os.environ.get("MXFP8_BLOCK_SIZE", "32"))
    if config.batch_size % block != 0:
        raise SystemExit(
            f"[train] --patches names mxfp8, but batch_size={config.batch_size} is not "
            f"divisible by the MXFP8 block size ({block}).\n"
            f"        torchao's MXFP8 training path does not pad, so SAM3's batch-only heads "
            f"give M={config.batch_size} and this WILL crash on the first backward with an "
            f"opaque assertion about a tensor dimension.\n"
            f"        Use batch_size: {block} (the campaign recipe is batch 32 / grad_accum 2), "
            f"or drop mxfp8 from --patches to train in bf16."
        )


def main():
    args = parse_args()

    init_distributed()

    # Before the trainer import: the trainer pulls in build_sam3_image_model at module top, so
    # a patch that swaps attention has to land first. Self-gates on hardware, so it is a no-op
    # off Hopper/Blackwell.
    from cellsam3.training.patches import fa3_patch
    fa3_patch.apply()

    from cellsam3.training.accelerate_trainer import AccelerateTrainer, TrainingConfig

    # Differentiable addmm_act + HF checkpoint-download fallback. Must precede model build.
    b300_patch.apply()

    # The E0.8 bundle: grad_sync + compile_coverage + rope_real + epoch_propagation.
    # Measured 4.26 s/it vs 5.03 (-15%). ALWAYS on -- it used to be on in 1 slurm of 21.
    # Must run after b300_patch and before mxfp8 (it compiles the graph mxfp8 then swaps).
    from cellsam3.training.patches import perf_bundle
    perf_bundle.apply()

    # Arm patches, in the one canonical order. See patch_registry.py.
    patch_registry.apply_patches(args.patches.split(","))

    config, loss_config = load_config(args, TrainingConfig)

    _check_mxfp8_batch_size(args, config)

    if args.max_steps is not None:
        config.max_train_steps = args.max_steps
        logger.info(f"max_train_steps overridden from CLI: {args.max_steps}")

    trainer = AccelerateTrainer(config, loss_config=loss_config)
    trainer.setup()

    if args.resume:
        trainer.load_checkpoint(args.resume)
    elif args.pretrained_weights:
        if args.resume_optimizer:
            trainer.load_model_and_optimizer(args.pretrained_weights)
        else:
            trainer.load_pretrained_weights(args.pretrained_weights)

    if args.validate_only:
        # ONE validation pass on the loaded weights, through the trainer's OWN validate().
        #
        # Why not `compute_validation_metrics.py`? Because it is a DIFFERENT PROTOCOL (audit G9):
        # different val set, different loader, no halo tiling, no core-ownership filter. Scoring
        # two checkpoints on two protocols answers nothing. The entire value of this mode is that
        # the code below is byte-for-byte the code the anchor runs at every val_freq.
        logger.info("=" * 78)
        logger.info("VALIDATE-ONLY: one pass, no training.")
        logger.info("=" * 78)
        metrics = trainer.validate()

        if trainer.accelerator.is_main_process:
            for k in sorted(metrics):
                if k.startswith("Metrics/macro/") or k == "val_loss":
                    logger.info("  %-42s %s", k, metrics[k])

            # Cache the full metrics dict (macro AND per-dataset) so scripts/model_report.py can
            # build a comparison without re-running a 12-minute validation per model.
            import json
            out = Path(config.experiment_dir) / "metrics.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "checkpoint": args.pretrained_weights or args.resume,
                "config": args.config,
                "patches": args.patches,
                "metrics": {k: float(v) for k, v in metrics.items()
                            if isinstance(v, (int, float))},
            }
            out.write_text(json.dumps(payload, indent=2))
            logger.info("metrics -> %s", out)

            if trainer.use_wandb:
                import wandb
                wandb.log({k: v for k, v in metrics.items()
                           if k.startswith("Metrics/") or k == "val_loss"}, step=0)
                wandb.finish()
        trainer.accelerator.wait_for_everyone()
        return

    trainer.train()


if __name__ == "__main__":
    main()
