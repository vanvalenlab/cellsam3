# FP8 Fine-Tuning Plan — Transformer Engine on 8×B300 (Blackwell)

**Status:** Proposed · **Target hardware:** 8× B300 (Blackwell Ultra, sm_100) · **Decision:** Transformer Engine (TE), direct.
**Author note:** times in PST.

## 1. Goal & rationale

Enable fp8 fine-tuning of CellSAM3 to exploit Blackwell's ~4× fp8-over-bf16 throughput. bf16 on B300 is only modestly faster than H100; the low-precision tensor cores are where the cluster pays off.

We commit to **Transformer Engine** rather than torchao because:
- We want the peak Blackwell fp8 throughput (NVIDIA-tuned sm_100 kernels).
- `torch.compile` on the B300 cluster is **unverified** (it was broken in the local RTX Ada container). torchao's perf leans heavily on compile to fuse cast/scale overhead; TE does not. With compile uncertain, TE is the lower-variance bet for performance.

## 2. Where the fp8 win actually is (repo findings)

| Component | Source | Dims | fp8 priority |
|---|---|---|---|
| **ViT trunk** (32 blocks, unfrozen) | `sam3/sam3/model/vitdet.py` | `embed_dim=1024, heads=16`; per block `qkv 1024→3072`, `proj 1024→1024`, `mlp.fc1 1024→4096`, `mlp.fc2 4096→1024` — all 16-divisible ✓ | **HIGH — dominant FLOPs, this is the target** |
| Attention (all blocks) | FA3 wrapper via `fa3_patch.py` | — | **Already fp8** on sm_90+. Do not touch. |
| Transformer encoder/decoder | `sam3/sam3/model/encoder.py`, `decoder.py` | `d_model=256, ff=2048`, 384 queries | LOW — small GEMMs, little fp8 benefit, more numerical risk. **Keep bf16.** |
| SAM3 neck (convs), heads | `vitdet`/`necks.py` | conv | Out of scope (TE Linear-focused). Keep bf16. |

**Scope: fp8 only the ViT trunk Linears.** Maximizes benefit (where the FLOPs and the 4× live), minimizes numerical surface area.

### Confirmed integration facts
- **Training is fully unfrozen** — `configs/tissuenet_unfrozen.yaml` sets `freeze_vision_backbone: false`, ViT trunk trains at `lr_vision_backbone: 2.5e-5`. (Note: the dataclass default `freeze_vision_backbone=True` at `accelerate_trainer.py:108` and CLAUDE.md's "freeze image encoder" are misleading — the real recipe trains everything.)
- **Optimizer param groups match by name substring** (`accelerate_trainer.py:584-602`). In-place `nn.Linear→te.Linear` swap preserves module paths (`...trunk.blocks.N.mlp.fc1.weight`), so `vit_trunk` grouping keeps working. TE's fp8 buffers are not in `named_parameters()` → groups stay clean. ✓
- **Manual bf16 AMP** at `accelerate_trainer.py:1211` / `:1431` (`torch.amp.autocast`). TE's `fp8_autocast` must nest *inside* this.
- **Norm layers forced fp32** (`_force_norm_layers_fp32`, `:294`) and **logit clamp** (`logit_clamp_value`, `:538`) are load-bearing against the known bf16 overflow → NaN failure mode. Keep both; fp8 is numerically tighter, so they matter more.

## 3. The landmine: `addmm_act` in the ViT MLP

The ViT MLP does **not** call `self.fc1(x)`. It calls a custom fused op:

```python
# sam3/sam3/model/vitdet.py:71
x = addmm_act(type(self.act), self.fc1, x)   # perflib/fused.py
```

`addmm_act` reads `linear.weight`/`.bias` directly and runs the `aten._addmm_activation` bf16 kernel; it **raises if grad is enabled** (inference-only). The trunk uses non-reentrant activation checkpointing (`vitdet.py:983`), so the exact training-time grad state must be confirmed empirically (Phase 0).

**Consequence:** TE (like any fp8 lib) intercepts `module.forward()`. The `fc1` GEMM — one of the two largest in each block — is bypassed by `addmm_act` and will **not** go fp8 unless we patch `Mlp.forward` to call `self.fc1(x)` + activation when fp8 is enabled. `fc2`, `qkv`, `proj` use normal `self.xxx(x)` and convert automatically.

**Fix:** a hardware-gated monkeypatch (`fp8_patch.py`) in the style of `fa3_patch.py`/`triton_patch.py` that, when fp8 is on, replaces `vitdet.Mlp.forward` with a plain `act(self.fc1(x))` path. Cost: lose the bf16 addmm fusion on `fc1`; gain fp8 on it (net win on Blackwell).

## 4. Implementation phases

### Phase 0 — Measure & probe (½ day)
- bf16 baseline throughput (tokens/s, step time) on a single B300, then 8×.
- Confirm matmul-bound, not dataloader-bound (`num_workers:8` = 1/GPU; watch GPU util).
- **Probe the MLP path:** instrument whether the training step hits `addmm_act` or `self.fc1` (counter/log in `fused.addmm_act` and `Mlp.forward`). Decides whether the `Mlp.forward` patch is required.
- Note `torch.compile` status on B300 (for future torchao comparison / TE+compile).
- TE install: pin a TE wheel built for CUDA/cuDNN matching the cluster and sm_100 (TE ≥ 2.x for Blackwell MXFP8).

### Phase 1 — fp8 plumbing (1–2 days)
- Add to `TrainingConfig` (`accelerate_trainer.py`):
  ```python
  fp8_enabled: bool = False
  fp8_recipe: str = "mxfp8"        # mxfp8 (block scaling) | delayed | current
  fp8_modules: str = "vit_trunk"   # scope
  ```
- New `fp8_patch.py` (hardware-gated like `fa3_patch`, requires sm_100):
  1. Walk `model.backbone.vision_backbone.trunk`, swap `nn.Linear → te.Linear` in place, copying weights/bias. Skip if not sm_100.
  2. Patch `vitdet.Mlp.forward` → `act(self.fc1(x))` so `fc1` routes through TE.
  3. Leave encoder/decoder/neck untouched.
- **Convert AFTER loading pretrained bf16 weights**, so weights copy into TE's high-precision master weight; `_extra_state` initializes fresh.
- Wrap forward in `te.fp8_autocast(enabled=cfg.fp8_enabled, fp8_recipe=...)`, nested inside the existing bf16 autocast (`:1211`, `:1431`). Use the `accelerator`'s process group as `fp8_group` if using a recipe that needs amax reduction.

**Recipe choice: MXFP8 block scaling** (`MXFP8BlockScaling`, sm_100). Per-32-element-block scale tolerates outliers (matches our clamp-sensitive logits) **and** needs no cross-rank amax sync → simpler on 8 GPUs than DelayedScaling.

### Phase 2 — Numerics validation (1–2 days)
- Keep norms fp32 (`:294`) and logit clamp (`:538`).
- Short overfit run (few batches) → loss must match bf16 closely; watch NaN/Inf detectors already in the trainer (`_detect_nan_source`, `:1071`).
- Compare loss curve vs bf16 baseline over ~200 steps. Tighten clamp / fall back specific layers to bf16 if instability appears.

### Phase 3 — Checkpoint compatibility (TE-specific, 1 day)
- `te.Linear` adds `_extra_state` keys to `state_dict()` (`save_checkpoint`, `:1757`). `load_state_dict` is `strict=True` (`:1799`).
- Handle:
  - **bf16 ckpt → TE model** (e.g. `load_pretrained_weights`, `:1886`): load with `strict=False` *before* TE conversion, or convert after load. Pretrained SAM3 weights have no `_extra_state`.
  - **TE ckpt → TE model** (resume, `:1787`): works as-is once both have `_extra_state`.
  - **TE ckpt → bf16 inference**: strip `_extra_state` keys (the weights are stored in high precision and load fine).
- Add a small `state_dict` filter helper; cover with a round-trip test.

### Phase 4 — Scale & accept (1 day)
- Full 8×B300 run of `tissuenet_unfrozen` with fp8 on.
- Accept criteria: throughput ↑ meaningfully vs bf16 (target approaching the GEMM-bound fraction of the 4×), **and** final val F1 within noise of the bf16 baseline.
- Log what's fp8 vs bf16 explicitly (no silent partial coverage).

## 5. Risks & mitigations
- **`Mlp.forward` patch fragility** — vendored sam3 is a separate git repo; patch at runtime (don't edit vendored files), assert the function signature on apply (fail loud like `fa3_patch`).
- **fp8 divergence on clamp-sensitive logits** — MXFP8 + retained clamp/fp32-norms; Phase 2 gates before scaling.
- **TE ↔ Accelerate ↔ activation-checkpointing interplay** — TE recommends `te.checkpoint` for fp8 amax correctness; with MXFP8 (no amax history) torch's `checkpoint(use_reentrant=False)` should be fine — verify in Phase 2.
- **Checkpoint key mismatch** — Phase 3 round-trip test is mandatory before any long run.
- **TE wheel/CUDA mismatch on Blackwell** — pin versions in Phase 0; this is the most common TE setup failure.

## 6. Estimated effort
~5–7 engineering days to a validated 8×B300 run, dominated by Phases 1–3. The module-swap harness (param-group naming, `Mlp.forward` patch, ViT-only filter) is reusable if we later A/B against torchao once compile status on B300 is known.
