# Deploy the latest CellSAM3 model (segmentation + tracking)

Source: `cellsam3-training` @ `ee6072d3`. Branch: `deploy-latest-model`.

## Goal
Run the dev repo's current best model from this repo, for (1) single-image segmentation and
(2) movie tracking with lineage, through one CLI and one pinned manifest. Inference only.

## Model definition (from the dev repo's CTC package v3, `cleanroom/make_sw.py`)
- Detector weights: `ckpt_ddp_full_s0_step03500.pt` (dev02 recipe, step 3500).
- Backbone: `soup17.pt` (flagship v8 line). Tracker memory: `sam3.1_multiplex.pt`.
- Tracking: default `track` command line + lineage v3 fold F parent links.
Weights are not committed. The manifest records names, sizes and sha256.

## Layout
- `inference/` — tiled predictors (identical to dev), plus `load_model()` that applies runtime patches.
- `tracking/` — the default tracking path only, pruned from `cleanroom/` (research knobs, training
  hooks and sweep code removed; no cluster paths; comments rewritten for a public reader).
- `cellsam3_infer.py` — CLI: `segment IMAGE`, `track MOVIE_DIR`; `--checkpoint` overrides.
- `deploy_manifest.json`, `docs/DEPLOYMENT.md`.
- `tests/` — import test, synthetic tiling test, tracking smoke on synthetic data, golden-output
  check that is skipped when weights are absent.

## Constraints
- Cherry-pick, never merge. Record the source hash in the manifest.
- Public-facing: no internal job ids, cluster paths, experiment logs or KEEP/DO-NOT comments.
- Meta SAM terms apply to the weights; DEPLOYMENT.md says so. Weights are not redistributed here.
- Parity with dev numbers (NeurIPS mSA/F1@0.50, dev02 TRA 0.7726) cannot be claimed without weights.
- Tracking was developed for 141 GB GPUs; this host has 48 GB. DEPLOYMENT.md states the limit.
