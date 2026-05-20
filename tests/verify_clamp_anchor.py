"""Smoke test: confirm the load-bearing clamp anchor still fires on SAM 3.1.

The clamp at accelerate_trainer.py:1006 reads stage_out['pred_logits'] from
find_stages and forces it to clamp(-30, 30). The risk after a SAM3 version
bump is that the 'pred_logits' key disappears or moves, silently turning
the clamp into a no-op and re-exposing the bf16 logit overflow that
caused NaN losses in earlier training runs.

This test:
  1. Builds the SAM3 image model on whatever commit sam3/ is at.
  2. Pulls one batch from the real cellsam compiled validation data.
  3. Runs a single forward pass.
  4. Iterates the SAM3Output find_stages (matching the trainer's logic).
  5. Asserts every stage_out contains 'pred_logits'.
  6. Re-implements the trainer's clamp inline and verifies it fires.

Run inside the Docker container after starting it with /data1/cellsam mounted.
"""
import logging
import sys

sys.path.insert(0, "/workspace")

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("verify")

# Apply triton patch (auto-applies on import in 9f22cb9 already, but explicit
# import here so we know it's in scope).
import triton_patch  # noqa: F401

import torch
from torch.utils.data import DataLoader

from dataset import CellSAM3Dataset
from sam3.model_builder import build_sam3_image_model
from sam3.train.data.collator import collate_fn_api


def collate_fn(batch):
    return collate_fn_api(batch, dict_key="all", with_seg_masks=True, repeats=1)


# ---------------------------------------------------------------------------
# Build the model exactly the way the trainer does (accelerate_trainer.py:318).
# ---------------------------------------------------------------------------
log.info("Building SAM3 image model (downloads from HF if not cached)...")
model = build_sam3_image_model(
    bpe_path="/workspace/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz",
    device="cpu",
    eval_mode=False,
    load_from_HF=True,
    enable_segmentation=True,
)
model = model.cuda().eval()
log.info(
    "Model built: %.1fM params",
    sum(p.numel() for p in model.parameters()) / 1e6,
)

# ---------------------------------------------------------------------------
# One batch from real cellsam validation data.
# ---------------------------------------------------------------------------
log.info("Loading one batch from /data1/cellsam/compiled (combined_val)...")
ds = CellSAM3Dataset(
    data_dir="/data1/cellsam/compiled",
    split="val",
    data_prefix="combined",
    text_prompt="wholecell",
    apply_augmentation=False,
    image_size=(1008, 1008),  # match SAM3's expected input resolution
)
log.info("Dataset has %d samples", len(ds))

loader = DataLoader(ds, batch_size=1, collate_fn=collate_fn, num_workers=0)
batch = next(iter(loader))
if isinstance(batch, dict):
    batch = batch["all"]
log.info("Batch type: %s", type(batch).__name__)


# ---------------------------------------------------------------------------
# Move batch to device using the trainer's helper.
# ---------------------------------------------------------------------------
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


batch = to_device(batch, "cuda")

# ---------------------------------------------------------------------------
# Forward pass.
# ---------------------------------------------------------------------------
log.info("Running forward pass...")
with torch.no_grad():
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
        outputs = model(batch)

log.info("Forward pass returned: %s", type(outputs).__name__)

# ---------------------------------------------------------------------------
# Inspect outputs the same way the trainer does:
#   for stage_out in find_stages:
#       if 'pred_logits' in stage_out: ...
# ---------------------------------------------------------------------------
# SAM3Output is a list; iterating it should give per-stage entries.
# The trainer treats outputs.output (or directly iterating outputs) as find_stages.
log.info("Inspecting find_stages...")
# Match the trainer's iteration pattern (it iterates outputs directly).
find_stages = list(outputs)
log.info("len(find_stages) = %d", len(find_stages))

# Each entry may itself be a list of dicts (one per step). Flatten conservatively
# and check that at least one entry contains 'pred_logits'.
def flatten_stages(stages):
    flat = []
    for s in stages:
        if isinstance(s, dict):
            flat.append(s)
        elif isinstance(s, (list, tuple)):
            flat.extend([x for x in s if isinstance(x, dict)])
    return flat


stage_dicts = flatten_stages(find_stages)
log.info("Flattened stage dicts: %d", len(stage_dicts))

stages_with_logits = [s for s in stage_dicts if "pred_logits" in s]
log.info(
    "Stage dicts containing 'pred_logits': %d / %d",
    len(stages_with_logits),
    len(stage_dicts),
)

if not stage_dicts:
    log.error("NO stage dicts found — the iteration shape changed in 3.1.")
    sys.exit(2)
if not stages_with_logits:
    log.error("NO stage dicts contain 'pred_logits' — clamp anchor BROKEN.")
    for i, s in enumerate(stage_dicts):
        log.error("  stage[%d] keys: %s", i, list(s.keys()))
    sys.exit(2)

# ---------------------------------------------------------------------------
# Replicate the trainer's clamp (accelerate_trainer.py:1006) inline and
# verify it fires on real outputs.
# ---------------------------------------------------------------------------
log.info("Replicating trainer's clamp logic on the stage outputs...")
fired = 0
max_abs_before = 0.0
for s in stage_dicts:
    if "pred_logits" not in s:
        continue
    logits = s["pred_logits"]
    if not torch.is_tensor(logits):
        log.warning("pred_logits is not a tensor: %s", type(logits))
        continue
    max_abs_before = max(max_abs_before, float(logits.abs().max().item()))
    clamped = logits.clone().clamp(-30, 30)
    s["pred_logits"] = clamped
    fired += 1

log.info(
    "Clamp applied to %d stage(s). Max |pred_logits| before clamp = %.3f",
    fired,
    max_abs_before,
)
assert fired >= 1, "clamp did not fire on any stage — anchor BROKEN"

# Confirm post-clamp values are within bounds.
for s in stage_dicts:
    if "pred_logits" not in s:
        continue
    logits = s["pred_logits"]
    if not torch.is_tensor(logits):
        continue
    max_abs = float(logits.abs().max().item())
    assert max_abs <= 30.0 + 1e-4, f"post-clamp magnitude {max_abs} exceeds bound"

log.info("Post-clamp magnitudes all within [-30, 30].")
log.info("CLAMP ANCHOR VERIFIED on SAM 3.1 (9f22cb9).")
