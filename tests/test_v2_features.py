"""CPU-only unit tests for the v2 trainer features (no GPU, no model load).

Validates: inverse-sqrt LR schedule shape, ViT layer-wise decay grouping, and
per-dataset sqrt-tempered sampling weights (on the REAL train zarr metadata).
Run in-container WITHOUT --nv so it never touches the GPUs the baseline is using.
"""
import numpy as np
import torch

from accelerate_trainer import (
    _inverse_sqrt_lr_lambda,
    _vit_layer_id,
    _build_vit_param_groups,
    compute_dataset_sample_weights,
    EpochSeededWeightedSampler,
)

ok = True

# ---------------------------------------------------------------- inverse-sqrt
print("=== inverse_sqrt LR schedule (warmup=2000, ts=2000, cooldown=6500, total=65536) ===")
fn = _inverse_sqrt_lr_lambda(2000, 2000, 6500, 65536)
pts = {s: fn(s) for s in [0, 1000, 2000, 4000, 8000, 32768, 59036, 62000, 65536]}
for s, v in pts.items():
    print(f"  step {s:6d}: mult={v:.4f}")
# checks
assert abs(fn(0)) < 1e-9, "warmup should start at ~0"
assert abs(fn(2000) - 1.0) < 1e-6, f"peak at end of warmup should be 1.0, got {fn(2000)}"
assert fn(1000) < fn(2000), "warmup must be increasing"
assert fn(8000) < fn(4000) < fn(2000), "must decay after peak (1/sqrt)"
# 1/sqrt: at 4000 (2x timescale past peak region) ~ 1/sqrt(2)
assert abs(fn(4000) - (1/np.sqrt(2))) < 0.02, f"~1/sqrt(2) at 4000, got {fn(4000)}"
assert fn(65536) <= 1e-9, f"cooldown should hit ~0 at end, got {fn(65536)}"
assert fn(62000) < fn(59036), "cooldown region must be decreasing to 0"
print("  inverse_sqrt: PASS\n")

# ---------------------------------------------------------------- layer decay
print("=== ViT layer-wise decay grouping (32 blocks, decay=0.9, base=2.5e-5) ===")
names = (
    ["backbone.vision_backbone.trunk.patch_embed.proj.weight",
     "backbone.vision_backbone.trunk.pos_embed"]
    + [f"backbone.vision_backbone.trunk.blocks.{i}.attn.qkv.weight" for i in range(32)]
    + ["backbone.vision_backbone.trunk.norm.weight"]
)
named = [(n, torch.zeros(1, requires_grad=True)) for n in names]
groups = _build_vit_param_groups(named, base_lr=2.5e-5, layer_decay=0.9)
lrs = {g["name"]: g["lr"] for g in groups}
print(f"  n_groups={len(groups)} (expect 34: embed + 32 blocks + post)")
print(f"  embeddings (L0): {lrs['vit_trunk.L0']:.3e}")
print(f"  block 0   (L1):  {lrs['vit_trunk.L1']:.3e}")
print(f"  block 31  (L32): {lrs['vit_trunk.L32']:.3e}")
print(f"  post-trunk(L33): {lrs['vit_trunk.L33']:.3e}")
assert len(groups) == 34, f"expected 34 groups, got {len(groups)}"
assert abs(lrs["vit_trunk.L33"] - 2.5e-5) < 1e-12, "post-trunk should get full base lr"
assert abs(lrs["vit_trunk.L32"] - 2.5e-5 * 0.9) < 1e-12, "last block = base*0.9"
assert lrs["vit_trunk.L0"] < lrs["vit_trunk.L1"] < lrs["vit_trunk.L32"], "must be monotone"
assert abs(lrs["vit_trunk.L0"] - 2.5e-5 * 0.9**33) < 1e-15, "embeddings = base*0.9^33"
# off switch
g_off = _build_vit_param_groups(named, base_lr=2.5e-5, layer_decay=1.0)
assert len(g_off) == 1 and abs(g_off[0]["lr"] - 2.5e-5) < 1e-12, "decay=1.0 -> single group"
assert _vit_layer_id("....blocks.7.mlp.fc1.weight", 32) == 8
print("  layer_decay: PASS\n")

# ---------------------------------------------------------- dataset weighting
print("=== sqrt-tempered dataset weighting on REAL train zarr ===")
import zarr
g = zarr.open_group("/data1/cellsam/compiled_zarr_256/combined_train.zarr", mode="r")
labels = np.asarray(g["dataset_labels"][:])
cc = np.asarray(g["cell_counts"][:])
w, summary = compute_dataset_sample_weights(
    labels, scheme="sqrt_tempered", temperature=0.5, basis="cell_count", cell_counts=cc,
)
print(f"  N={len(w)} datasets={summary['num_datasets']} "
      f"weight mean={w.mean():.3f} min={w.min():.3e} max={w.max():.3f}")
print("  dataset                       natural% -> target%")
for row in summary["per_dataset"][:6]:
    print(f"    {row['dataset']:28s} {row['natural_frac']*100:5.1f} -> {row['target_frac']*100:5.1f}")
tn = [r for r in summary["per_dataset"] if r["dataset"].startswith("tissuenet")]
tn_nat = sum(r["natural_frac"] for r in tn)
tn_tgt = sum(r["target_frac"] for r in tn)
print(f"  tissuenet (both): {tn_nat*100:.1f}% -> {tn_tgt*100:.1f}%")
assert abs(sum(r["target_frac"] for r in summary["per_dataset"]) - 1.0) < 1e-6, "targets must sum to 1"
assert tn_tgt < tn_nat, "tempering must REDUCE tissuenet share"
assert tn_tgt < 0.30, f"sqrt-temper should pull tissuenet well under 30%, got {tn_tgt*100:.1f}%"
assert abs(w.mean() - 1.0) < 1e-6, "weights normalized to mean ~1"
print("  dataset_weighting: PASS\n")

# ---------------------------------------------------------- sampler reseeding
print("=== EpochSeededWeightedSampler: weighting + per-epoch reseed ===")
W = torch.tensor([10.0, 1.0, 1.0, 1.0], dtype=torch.double)  # index 0 heavily favored
s = EpochSeededWeightedSampler(W, num_samples=4000, base_seed=123)
s.set_epoch(0); e0 = list(iter(s))
s.set_epoch(0); e0b = list(iter(s))
s.set_epoch(1); e1 = list(iter(s))
frac0 = np.mean(np.array(e0) == 0)
print(f"  P(index0) ~ {frac0:.2f} (expect ~0.77 = 10/13)")
assert 0.70 < frac0 < 0.84, f"weighting off: {frac0}"
assert e0 == e0b, "same epoch -> identical order (deterministic resume)"
assert e0 != e1, "different epoch -> different order (reshuffle)"
print("  sampler: PASS\n")

print("ALL v2 FEATURE TESTS PASSED" if ok else "FAILURES")
