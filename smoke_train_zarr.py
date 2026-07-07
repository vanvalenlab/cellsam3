#!/usr/bin/env python3
"""
End-to-end smoke test for the zarr + instance_map (GPU one-hot) training path.

Builds the real AccelerateTrainer (SAM3 model + loss + zarr loader), then runs a
handful of real forward -> back_convert -> decode_rle_targets (GPU one-hot) ->
loss -> backward -> optimizer steps. Confirms losses are finite and gradients
flow. Does NOT run a full epoch.

Run in container (1 GPU):
  apptainer exec --nv \
    --bind /resnick/scratch/vanvalen/data/cellsam:/data1/cellsam \
    --bind $PWD:$PWD --env PYTHONPATH=$PWD/.devdeps:$PWD \
    cellsam3_b300.sif python smoke_train_zarr.py \
      --config configs/smoke_zarr_instance_map.yaml --steps 3
"""
import argparse
import logging
import os

import torch

from run_accelerate_training import init_distributed

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("smoke")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--num-points", type=int, default=None,
                    help="Override mask_num_sample_points (<0 forces dense). "
                         "Omit to use the config value.")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="Override config batch_size (for memory sweeps).")
    args = ap.parse_args()

    init_distributed()

    import fa3_patch
    fa3_patch.apply()

    # All B300 compatibility fixes via the shared module the real entrypoint uses:
    #   - TRITON_PTXAS_PATH (fused sigmoid_focal_loss compiles on sm_103a)
    #   - differentiable addmm_act (trainable ViT MLP)
    #   - checkpoint download fallback (SAM3_CKPT / urllib, around broken hf_hub)
    import b300_patch
    b300_patch.apply()
    assert os.environ.get("TRITON_PTXAS_PATH"), "ptxas path not configured"

    from accelerate_trainer import TrainingConfig, AccelerateTrainer
    from accelerate_trainer import decode_rle_targets, CORE_LOSS_KEY
    from sam3.model.utils.misc import copy_data_to_device

    config = TrainingConfig.from_yaml(args.config)
    assert config.use_zarr and config.segment_format == "instance_map", \
        "smoke expects use_zarr + instance_map"

    if args.num_points is not None:
        config.mask_num_sample_points = None if args.num_points < 0 else args.num_points
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    logger.info("batch_size = %d | mask_num_sample_points = %s",
                config.batch_size, config.mask_num_sample_points)

    trainer = AccelerateTrainer(config)
    trainer.setup()
    logger.info("Trainer setup complete; running %d smoke steps", args.steps)

    model = trainer.model
    accel = trainer.accelerator
    device = accel.device
    model.train()

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Trainable params: %.1fM", n_trainable / 1e6)

    it = iter(trainer.train_loader)
    ok = 0
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(args.steps):
        batch = next(it)
        if isinstance(batch, dict):
            batch = batch["all"]
        batch = copy_data_to_device(batch, device, non_blocking=True)

        # Confirm the instance-map recipe rode through to GPU as expected.
        seg = batch.find_targets[0].segments
        assert isinstance(seg, dict), f"expected recipe dict, got {type(seg)}"
        assert seg["instance_maps"].is_cuda and seg["pixel_ids"].is_cuda, \
            "recipe tensors should be on GPU after copy_data_to_device"
        n_obj = int(seg["pixel_ids"].shape[0])

        with torch.amp.autocast(device_type="cuda", dtype=trainer.amp_dtype,
                                enabled=trainer.amp_enabled):
            outputs = model(batch)
        outputs, _ = trainer._sanitize_predictions(outputs)

        unwrapped = accel.unwrap_model(model)
        find_targets = [unwrapped.back_convert(t) for t in batch.find_targets]

        # The path under test: RLE/instance-map -> dense on GPU.
        decode_rle_targets(find_targets, batch.img_batch.shape[-2:], device=device)
        masks = find_targets[0]["masks"]
        assert torch.is_tensor(masks) and masks.is_cuda and masks.shape[0] == n_obj, \
            f"masks not materialized correctly: {type(masks)}"

        losses = trainer.loss_fn(outputs, find_targets)
        loss = losses[CORE_LOSS_KEY]
        assert torch.isfinite(loss), f"non-finite loss at step {step}: {loss.item()}"

        trainer.optimizer.zero_grad(set_to_none=True)
        accel.backward(loss)

        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               config.max_grad_norm)
        trainer.optimizer.step()

        logger.info(
            "step %d | objs=%d | masks=%s | loss=%.4f | grad_norm=%.3e",
            step, n_obj, tuple(masks.shape), loss.item(), float(gnorm))
        ok += 1

    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    logger.info("peak GPU memory: %.2f GB | mask_num_sample_points=%s",
                peak_gb, config.mask_num_sample_points)

    print(f"\nSMOKE PASSED: {ok}/{args.steps} steps ran end-to-end "
          f"(forward -> GPU one-hot decode -> loss -> backward -> step). "
          f"peak_gpu={peak_gb:.2f}GB points={config.mask_num_sample_points}")


if __name__ == "__main__":
    main()
