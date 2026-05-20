# SAM 3.1 Upgrade Plan

**Scope:** Parity + perf. Bump the vendored SAM3 from `2d1cbae` (2025-11-24) to `9f22cb9` (SAM 3.1 Release, 2026-03-27), then enable FlashAttention 3 and improved `torch.compile`. **Object Multiplex is intentionally deferred** — it lives in the video tracking pipeline and does not speed up image-only training/inference (see `memory/sam3_1_relevance.md`). It becomes relevant when the upcoming video work begins.

**Vendoring:** keep `sam3/` as an in-tree clone of `facebook/sam3`, so the later multiplex/video pull-in needs only a checkout, not re-vendoring.

---

## Load-bearing invariant

The clamp at `accelerate_trainer.py:1006`
```python
stage_out['pred_logits'] = logits.clone().clamp(-30, 30)
```
must continue to fire on every stage output. If 3.1 renames or relocates `pred_logits` in the model output dict, this anchor moves with it. Verifying this is **the first thing** to check after the bump. See `memory/nan_root_cause.md`.

---

## Phase 0 — Investigate (no code changes) [COMPLETE — 2026-05-20]

### Findings

**API surface around our trainer call sites is unchanged.**
- `build_sam3_image_model(bpe_path, device, eval_mode, checkpoint_path, load_from_HF, enable_segmentation, enable_inst_interactivity, compile=False)` — **identical signature in 2d1cbae and 9f22cb9**. The `compile=False` flag is not new; it was already in 2d1cbae. Our call at `accelerate_trainer.py:318` requires zero changes.
- Diff stat for the key modules:
  | module | change |
  |---|---|
  | `sam3/model/sam3_image.py` | +37 lines (minor: `use_fa3` plumbing in internals, `id_mapping`, `**kwargs` widening) |
  | `sam3/model_builder.py` | +567 lines (almost entirely new multiplex/video builders, not image) |
  | `sam3/model/decoder.py` | +430 lines (FA3-aware internals, called via the image builder) |
  | `sam3/model/model_misc.py` | +689 lines (FA3, attention wrappers; `SAM3Output` class unchanged) |
  | `sam3/model/box_ops.py` | +2 lines (essentially identical) |
  | `sam3/train/loss/loss_fns.py` | +5 lines (`sigmoid_focal_loss(..., triton=True)` signature unchanged) |

**`pred_logits` clamp anchor will keep firing.**
- `SAM3Output` class and `IterMode.LAST_STEP_PER_STAGE` unchanged in 3.1 (`sam3/model/model_misc.py:956–1105`).
- `pred_logits` key still emitted at the same sites in `Sam3Image` (`sam3/model/sam3_image.py:355, 427, 502, 508, 511`).
- Sibling keys `pred_logits_o2m` and `multi_pred_logits` exist in 3.1 — **but they already existed in 2d1cbae**, so no new NaN-exposure surface introduced by the bump. Our clamp at `accelerate_trainer.py:1006` covers `pred_logits` only and that has been sufficient.

**`triton_patch.py` survives unchanged.**
- `sam3.train.loss.loss_fns.sigmoid_focal_loss(..., triton: bool = True, ...)` exists at `sam3/train/loss/loss_fns.py:125` in 9f22cb9 with the same signature. The monkey-patch import path and kwarg name are identical.

**HuggingFace `facebook/sam3.1` only ships the multiplex video checkpoint.**
- Only `.pt` file in the repo is `sam3.1_multiplex.pt` (3.5 GB).
- Other files are config / tokenizer (`config.json`, `tokenizer.json`, `vocab.json`, `merges.txt`, `processor_config.json`, plus license/README).
- **Consequence:** `build_sam3_image_model()` in 3.1 still calls `download_ckpt_from_hf(version="sam3")` by default, i.e. loads the same `facebook/sam3` checkpoint we use today. No image-side checkpoint migration is required or possible.

**FA3 is plumbed through 3.1 internals but NOT exposed in `build_sam3_image_model`.**
- `_create_vit_backbone`, `_create_transformer_encoder`, `_create_transformer_decoder`, `_create_segmentation_head`, `_create_sam3_transformer` all accept `use_fa3=False`.
- The image builder calls these *without* forwarding `use_fa3`, so today FA3 is effectively off for the image model in upstream 3.1.
- **To enable FA3 in Phase 2**, we need to either (a) patch our vendored `build_sam3_image_model` to thread `use_fa3` down to `_create_vision_backbone` / `_create_sam3_transformer` / `_create_segmentation_head`, or (b) skip the convenience builder and construct components manually.
- Recommendation: small in-tree patch to the vendored `sam3/sam3/model_builder.py` adding a `use_fa3=False` kwarg to `build_sam3_image_model` and threading it through. Diff is ~5 lines. Document in `CLAUDE.md`.

**Side note — `pkg_resources` path:** 3.1 switched `bpe_path` discovery from `os.path.join(...)` to `pkg_resources.resource_filename("sam3", ...)`. **This does not affect us** because `accelerate_trainer.py:319` passes an explicit `bpe_path="./sam3/assets/bpe_simple_vocab_16e6.txt.gz"`, sidestepping the new lookup.

### Net assessment

Phase 1 is **lower risk than expected** — no trainer-side signature changes, the clamp anchor holds, `triton_patch` survives, and there is no checkpoint migration. The only delta worth a code review is whatever rides in via `sam3_image.py`'s +37 lines and the larger refactors in `decoder.py` / `model_misc.py` that the image model now calls into.

Phase 2 has a **new small task**: patch the vendored builder to expose `use_fa3` for image models (upstream chose not to).

## Phase 1 — Bump the pin (parity) [COMPLETE — 2026-05-20]

- [x] Branch: `sam3.1-upgrade` created in `/home/vanvalen/libraries/cellsam3`.
- [x] `sam3/` checked out at `9f22cb9` ("SAM 3.1 Release"). Vendored bump is local-only since `sam3/` is gitignored from the outer repo.
- [x] `accelerate_trainer.py:318` requires **no code change** — Phase 0 confirmed `build_sam3_image_model` signature is byte-identical between 2d1cbae and 9f22cb9.
- [x] HF checkpoint: **no change required**. `facebook/sam3.1` only ships the multiplex video checkpoint; the image builder still defaults to `download_ckpt_from_hf(version="sam3")` and loads the existing `facebook/sam3` weights. The smoke test below downloaded `sam3.pt` and built an 840.5M-param image model from it.
- [x] `triton_patch.py` verified inside the container against 9f22cb9: `sigmoid_focal_loss(..., triton=True)` signature unchanged, `apply()` succeeds, and the wrapper forces `triton=False` even when callers explicitly pass `True`. (`_verify_triton_patch.py`)
- [x] `fa3_patch.py` re-verified against 9f22cb9: all 5 helpers expose `use_fa3` in their signatures, `apply()` wraps `build_sam3_image_model`, spy confirms helpers are invoked with `use_fa3=True` inside the wrapped builder. Idempotent. (`_verify_fa3_patch.py`)
- [x] Deleted dangling `apply_patches()` function + call in `run_accelerate_training.py` (was importing the moved/archived `box_ops_patch` and `matcher_patch`; `use_clamped_loss=True` + `configs/loss_clamped.yaml` already cover that defense-in-depth). The slot is the natural home for `fa3_patch.apply()` in Phase 2.
- [x] **Clamp-anchor smoke test passed end-to-end** on real cellsam validation data (`_verify_clamp_anchor.py`):
  - Model built from HF `facebook/sam3` weights (840.5M params).
  - One batch from `/data1/cellsam/compiled` (combined_val), 1008×1008 inputs via the trainer's `collate_fn_api(dict_key="all")`.
  - Forward pass succeeded; returned a `SAM3Output`.
  - Iterated `find_stages` matching the trainer's pattern; each stage dict contains the `pred_logits` key.
  - Replicated the `accelerate_trainer.py:1006` clamp inline: fired on every stage with `pred_logits`, post-clamp magnitudes all within `[-30, 30]`. Max `|pred_logits|` pre-clamp on this batch was 3.42 (well within bf16 range, no overflow seen here — but the anchor is the safety net for cases that do drift).

**Verification helpers** (`_verify_*.py` in repo root) are ad-hoc and should either be moved under a `tests/` directory or deleted before this branch is merged. Decision deferred to the user.

## Local hardware caveat (discovered 2026-05-20)

Local dev box is 2× **NVIDIA RTX 6000 Ada Generation** (sm_89). Two implications for Phase 2:

1. **FA3 is hardware-incompatible locally.** SAM3's FA3 wrapper (`sam3/sam3/perflib/fa3.py`) casts q/k/v to `torch.float8_e4m3fn` before calling `flash_attn_func`. FP8 is Hopper-only on NVIDIA (sm_90+). On sm_89 the first attention call would crash on the dtype cast. `fa3_patch.py` is hardware-gated to skip cleanly on sm < 90.
2. **`torch.compile` benchmark blocked by the container's torch/triton pairing.** The image installs a triton 3.7.0 nightly (from Microsoft's PublicPackages index) to add B200 sm_100 support, but torch 2.7.0+cu126's inductor expects `triton_key` which the nightly doesn't export. Dynamo fails with `ImportError: cannot import name 'triton_key' from 'triton.compiler.compiler'`. Compile=True wiring is shipped; benchmark deferred to a Hopper/Blackwell instance with matching torch/triton.

## Phase 2 — Enable FA3 + torch.compile (separate commits each)

- [x] **FA3 monkey-patch written: `fa3_patch.py`** (2026-05-20). Defensive — detects whether the vendored SAM3 exposes `use_fa3` on the image helpers and no-ops with a warning otherwise. Surgical — only affects `build_sam3_image_model` callers; legacy SAM3 video paths unchanged. Requires explicit `fa3_patch.apply()` (does not auto-apply on import). Syntax-checked; defensive ImportError path verified on the current 2d1cbae checkout. **Full version-check path needs verification inside Docker against either pin.**
- [ ] **(deferred to H100)** Add FlashAttention 3 to `requirements.txt` and Dockerfile (FA3 install needs `flash_attn_interface` from facebookresearch/flash-attention; pin to a version compatible with the container's torch). Verify install. `triton_patch.py` may still be needed on B200.
- [x] **Hardware-gated FA3 wiring landed** (`86ed8a6`): `fa3_patch.apply()` called between `init_distributed()` and the trainer import in `run_accelerate_training.py`. Skips automatically on sm < 90 and when `flash_attn_interface` isn't installed; activates on H100/B200 deploys. No-op on local Ada.
- [x] **`compile_model` knob added to `TrainingConfig`** with `compile_model: bool = False` default. Forwarded to `build_sam3_image_model(compile=...)` at `accelerate_trainer.py:318`. Existing configs that don't set the flag get eager mode (no behavior change). Verified the clamp-anchor smoke test still passes in eager mode (`tests/verify_clamp_anchor.py`).
- [ ] **(deferred)** Run `tests/benchmark_compile.py` end-to-end on Hopper/Blackwell to quantify the compile speedup. Locally blocked by torch/triton ABI mismatch (see caveat above).
- [ ] **(deferred)** Verify compile + DDP + Accelerate gradient flow on multi-GPU H100. Locally we have multi-GPU but compile path doesn't even reach inductor cleanly.

## Phase 3 — Smoke + parity tests

- [ ] Single-GPU short run (~50 steps) on `configs/loss_clamped.yaml`. Pass criterion: no NaN in loss, loss curve matches the pre-upgrade baseline within noise for the first 50 steps.
- [ ] Multi-GPU short run (1 epoch on a small dataset). Pass criterion: throughput ≥ pre-upgrade, no DDP/Accelerate errors.
- [ ] Inference smoke test via `inference/run_inference_and_save.py` on a held-out TissueNet sample.
- [ ] Record before/after H100 step time in `docs/` so we know what FA3 + compile actually bought us.

## Phase 4 — Cleanup

- [ ] Decide the fate of `archive/patches/box_ops_patch.py` and `archive/patches/matcher_patch.py`. If `use_clamped_loss=True` is the canonical path and Phase 3 was clean, delete them.
- [ ] If FA3 made `triton_patch.py` redundant on B200, delete it.
- [ ] Update `CLAUDE.md` to reflect the SAM 3.1 pin and current patch surface.
- [ ] Open PR with before/after benchmark numbers in the description.

---

## Risks & rollback

| Risk | Likelihood | Mitigation |
|---|---|---|
| `pred_logits` key moved → clamp no-ops → NaN regression | medium | Phase 0 investigation; Phase 1 verification step |
| `triton_patch.py` target signature changed → loss explodes on B200 | medium | Phase 0 inspection of `loss_fns.sigmoid_focal_loss` signature |
| FA3 install fails on the target CUDA / GPU combo | medium | Keep FA3 behind a config flag; can ship Phase 1 without Phase 2 |
| `torch.compile` breaks DDP gradient sync | low | Standard Accelerate guidance; if needed, compile only the forward and leave loss uncompiled |
| HF doesn't ship an image-only 3.1 checkpoint | unknown | Phase 0 check; fall back to loading `facebook/sam3` weights into 3.1 arch if shapes line up |

Rollback is `git checkout main` on the cellsam3 branch and `git checkout 2d1cbae` inside `sam3/`. No data migrations or training-state changes are involved.

---

## Explicitly out of scope

- Object Multiplex (video tracking). Defer to the video-work track.
- Switching from in-tree vendored SAM3 to a pip-installed upstream. Decided to keep vendoring to preserve patch surface and easy multiplex pull-in later.
- New training datasets or loss changes. This is a model-version bump, not a recipe change.
