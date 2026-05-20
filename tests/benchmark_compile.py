"""Benchmark torch.compile=True vs compile=False on the SAM 3.1 image model.

Builds two copies of the model (one compiled, one not), runs a few forward
passes on real cellsam validation data, and reports per-batch wall-clock.
Also confirms compiled forward still produces 'pred_logits' in the stage
outputs (so the clamp anchor stays viable under compile).

Local notes:
  - Skip the first compiled call from the timed average — that's the
    compilation cost, not steady-state.
  - Compile recompiles on shape changes; we feed identical shapes throughout.
  - Runs entirely in eval mode; no backward pass. A separate test should
    exercise the training path with backward if we want to validate that.
"""
import logging
import sys
import time

sys.path.insert(0, "/workspace")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("bench")

import triton_patch  # noqa: F401

import torch
from torch.utils.data import DataLoader

from dataset import CellSAM3Dataset
from sam3.model_builder import build_sam3_image_model
from sam3.train.data.collator import collate_fn_api


def collate_fn(batch):
    return collate_fn_api(batch, dict_key="all", with_seg_masks=True, repeats=1)


def to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    if hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            setattr(obj, k, to_device(v, device))
        return obj
    if isinstance(obj, list):
        return [to_device(x, device) for x in obj]
    if isinstance(obj, tuple):
        return tuple(to_device(x, device) for x in obj)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    return obj


log.info("Loading dataset...")
ds = CellSAM3Dataset(
    data_dir="/data1/cellsam/compiled",
    split="val",
    data_prefix="combined",
    text_prompt="wholecell",
    apply_augmentation=False,
    image_size=(1008, 1008),
)
loader = DataLoader(ds, batch_size=1, collate_fn=collate_fn, num_workers=0)

# Prefetch a few batches so timing isn't dataloader-bound.
batches = []
it = iter(loader)
for _ in range(4):
    b = next(it)
    if isinstance(b, dict):
        b = b["all"]
    batches.append(to_device(b, "cuda"))
log.info("Cached %d batches on GPU.", len(batches))


def time_model(compile_flag: bool, label: str, warmup: int = 1, runs: int = 3):
    log.info("=" * 60)
    log.info("Building model with compile=%s ...", compile_flag)
    t0 = time.perf_counter()
    model = build_sam3_image_model(
        bpe_path="/workspace/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz",
        device="cpu",
        eval_mode=True,
        load_from_HF=True,
        enable_segmentation=True,
        compile=compile_flag,
    )
    model = model.cuda().eval()
    log.info("Build time: %.2fs", time.perf_counter() - t0)

    times = []
    pred_logits_seen = 0
    with torch.no_grad():
        for i, batch in enumerate(batches[: warmup + runs]):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                out = model(batch)
            # Force materialization to time real work, not lazy ops.
            for stage in out:
                items = stage if isinstance(stage, (list, tuple)) else [stage]
                for s in items:
                    if isinstance(s, dict) and "pred_logits" in s:
                        _ = s["pred_logits"].float().mean().item()
                        pred_logits_seen += 1
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tag = "warmup" if i < warmup else "run"
            log.info("[%s] forward %d (%s): %.3fs", label, i, tag, dt)
            if i >= warmup:
                times.append(dt)

    avg = sum(times) / len(times)
    log.info("[%s] avg forward (excl. warmup): %.3fs over %d runs", label, avg, len(times))
    log.info("[%s] pred_logits keys seen across all calls: %d", label, pred_logits_seen)
    assert pred_logits_seen > 0, f"[{label}] no pred_logits emitted — clamp anchor broken"

    del model
    torch.cuda.empty_cache()
    return avg


eager_avg = time_model(compile_flag=False, label="EAGER")
compiled_avg = time_model(compile_flag=True, label="COMPILED")

log.info("=" * 60)
log.info("RESULTS")
log.info("  eager    avg = %.3fs", eager_avg)
log.info("  compiled avg = %.3fs", compiled_avg)
if compiled_avg > 0:
    log.info("  speedup  = %.2fx", eager_avg / compiled_avg)
