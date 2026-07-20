# CellSAM3

**CellSAM3** fine-tunes Meta's [SAM 3](https://github.com/facebookresearch/sam3) for **instance segmentation of cells in microscopy images**. It segments whole cells or nuclei from a text prompt, at any image size, and ships a single flagship model that scores **0.902 macro F1@0.5** on the held-out validation set.

> ⚠️ **Pre-release.** This repository is being prepared for public release. The
> [LICENSE](LICENSE) is not finalized and the model download URL is not yet
> live — see the notes in each section below. Do not distribute yet.

## License

CellSAM3 is released under the license in [LICENSE](LICENSE). The model is a
fine-tune of Meta's SAM 3, whose license terms flow through to the CellSAM3
weights — see [NOTICE](NOTICE). Commercial use questions: `vanvalenlab@gmail.com`.

## Installation

CellSAM3 needs Meta's SAM 3 package and PyTorch. We recommend a fresh
environment with Python ≥ 3.11:

```bash
# 1. PyTorch — match your CUDA (see https://pytorch.org). CUDA 12.x example:
pip install torch --index-url https://download.pytorch.org/whl/cu129

# 2. SAM 3 (not on PyPI — installed from Meta's GitHub)
pip install "sam3 @ git+https://github.com/facebookresearch/sam3.git"

# 3. CellSAM3
pip install "cellsam3 @ git+https://github.com/vanvalenlab/cellsam3-public.git"
```

> `numpy` is pinned `<2` for SAM 3 compatibility. On Blackwell/newer GPUs, use
> the PyTorch build that ships `sm_100` kernels rather than reinstalling torch.

## Download the model

```bash
python scripts/download_model.py -o cellsam3_flagship.pt
```

> 📦 **Weights host TBD.** The flagship checkpoint (~5 GB, weights-only) will be
> hosted on HuggingFace Hub / a public bucket. Until then, set
> `CELLSAM3_WEIGHTS_URL` or pass `--url`. See
> [scripts/download_model.py](scripts/download_model.py).

## Running inference

```python
import numpy as np
from skimage.io import imread
from cellsam3 import load_model, segment

model = load_model("cellsam3_flagship.pt", device="cuda")

image = imread("my_image.tif")          # (H, W) or (H, W, C)
labels = segment(model, image, text_prompt="wholecell")   # or "nuclear"
# labels: (H, W) int32 — 0 = background, 1..N = individual cells
print(labels.max(), "cells")
```

If you know the approximate cell size, pass `cell_diameter=<px>` to
scale-normalize the way the model was trained (cells → ~80 px):

```python
labels = segment(model, image, text_prompt="wholecell", cell_diameter=40)
```

## Large images (tiling)

Images larger than one 1008×1008 tile are segmented tile-by-tile and stitched
into a single seamless instance map — no cell dropped or double-counted across
seams (halo tiling with interior-centroid ownership):

```python
from cellsam3 import segment_large

labels = segment_large(model, big_image, text_prompt="wholecell")
```

See [docs/tutorials/02_large_images.md](docs/tutorials/02_large_images.md) for
how the tiling works and how to tune `halo` / `batch_size`. The tiling utilities
in [`cellsam3.tiling`](cellsam3/tiling) depend only on numpy/scipy and can be
used with any per-tile predictor.

## Tutorials

- [01 — Quickstart](docs/tutorials/01_quickstart.md): load the model, segment one image, visualize.
- [02 — Large images & tiling](docs/tutorials/02_large_images.md): whole-slide / gigapixel inference.

## Results

The shipped flagship model, evaluated with the training protocol
(threshold 0.6 + mask-IoU NMS) on the held-out validation set:

| Model                 | macro F1@0.5 | micro F1 | macro IoU |
| --------------------- | :----------: | :------: | :-------: |
| **CellSAM3 flagship** |  **0.902**   |  0.916   |   0.820   |

## Training

The training code ships under [`cellsam3/training/`](cellsam3/training) and
installs with the `[train]` extra, but reproducing the flagship is cluster- and
container-bound (multi-GPU + Meta's SAM3 + the compiled dataset):

```bash
accelerate launch --num_processes=8 -m cellsam3.training.train \
    --config cellsam3/training/configs/cellsam3_v4_baseline_short.yaml \
    --patches mxfp8,mask_chunk
```

See [docs/training.md](docs/training.md) for the layout, the flagship recipe,
and the runtime constraints.

## Citation

If you use CellSAM3, please cite it (see [CITATION.cff](CITATION.cff)):

```bibtex
@software{cellsam3,
  title  = {CellSAM3: SAM3 fine-tuned for cell segmentation in microscopy},
  author = {Tsou, Edmund and {The Van Valen Lab}},
  year   = {2026},
  url    = {https://github.com/vanvalenlab/cellsam3-public}
}
```
