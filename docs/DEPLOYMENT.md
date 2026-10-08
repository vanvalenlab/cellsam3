# Deploying the latest CellSAM3 model

Inference only. Two modes: single-image segmentation and movie tracking with lineage.
Source code was ported from `vanvalenlab/cellsam3-training` at commit `ee6072d3`
(see `deploy_manifest.json`). To refresh, re-port from a newer commit and update the manifest.

## Requirements
- Linux, CUDA GPU, PyTorch, the SAM 3 package (`sam3`; set `CELLSAM3_SAM3_PATH` if it is a checkout).
- Weights (not in this repository): see `deploy_manifest.json` for names, sizes and sha256.
  Meta's SAM 3 license terms apply. Mapping to CLI arguments:

  | manifest key | file | `segment` | `track` |
  |---|---|---|---|
  | `detector` | `soup_15_34.pt` | `--checkpoint` | `--backbone-ckpt` |
  | `tracker` | `ckpt_final_step03500.pt` | - | `--weights` |
  | `sam3_multiplex` | `sam3.1_multiplex.pt` (gated, from `facebook/sam3.1`) | - | `--tracker-ckpt` |
  | `lineage` (optional) | `final_transformer/ckpt.pt` | - | `--lineage-ckpt` |
- Tracking was developed on a 141 GB GPU. On a 48 GB card the memory guard refuses long
  sequences; use a smaller `--max-num-objects`/chunk setting or `--max-gpu-gib` to override.

## Install
```bash
git clone -b deploy-latest-model https://github.com/vanvalenlab/cellsam3.git && cd cellsam3
git clone https://github.com/facebookresearch/sam3.git ../sam3 && git -C ../sam3 checkout 9f22cb9   # SAM 3.1 release
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install "torch==2.10.0" "torchvision==0.25.0" --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
uv pip install -e ../sam3 einops iopath ftfy regex timm numpy scikit-image opencv-python-headless pytest
```
Install torch first, matched to your CUDA driver: installing the other packages first can pull a
newer torch built for a CUDA version your driver does not support. Check with
`python -c "import torch; print(torch.cuda.is_available())"`.
`sam3.1_multiplex.pt` (needed only for `track`) is gated: accept the license at
huggingface.co/facebook/sam3.1, run `hf auth login`, then
`hf download facebook/sam3.1 sam3.1_multiplex.pt --local-dir .`.

## Segment an image
```bash
python cellsam3_infer.py segment image.tif --checkpoint soup_15_34.pt --diameter 30
```
Images up to 1008 px run as one window; larger images are tiled with halo stitching.
Output is an int32 label map: `.npy` by default (`IMAGE_labels.npy`), or a TIFF when `-o` ends in `.tif`.

## Track a movie
```bash
python cellsam3_infer.py track DATA/Fluo-N2DL-HeLa/01 DATA/Fluo-N2DL-HeLa/01_RES \
    --weights ckpt_final_step03500.pt --backbone-ckpt soup_15_34.pt --tracker-ckpt sam3.1_multiplex.pt \
    --lineage-ckpt lineage.pt --dataset Fluo-N2DL-HeLa
```
Input is a folder of `t*.tif` frames; output is a CTC RES folder. Presets exist for the nine
2D Cell Tracking Challenge sets; for other data pass `--diameter` and `--prompt`.
Without `--lineage-ckpt`, every track has parent 0.

## Verification status
The detector checkpoint `soup_15_34.pt` loads into the SAM 3.1 image model with no missing-key warning and
segments a synthetic image (smoke test only, no accuracy measured). Tracking has not run on the real model.
Unit tests use stub models and synthetic data (tests/test_segment_loader.py, tests/test_tracking_*.py).
Not yet verified against the real model: SAM 3 forward, weight loading, and numerical parity
with the training repo. Known unknowns in the segmentation path: the public release API
(`cellsam3/model.py`) was not available, so `inference/loader.py` is reconstructed from the
training repo's validation code; check two-channel input handling, CLAHE tile grid (64x64),
score threshold (0.5) and overlap order against it.
