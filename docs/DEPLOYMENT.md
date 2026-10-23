# Deploying the latest CellSAM3 model

This package does inference only. It has two modes: segmentation of one image, and tracking of
a movie with lineage. The source code comes from `vanvalenlab/cellsam3-training` at commit
`ee6072d3` (see `cellsam3/deploy_manifest.json`). To refresh the code, port it again from a newer
commit and update the manifest.

## Requirements

- Linux and a CUDA GPU. The package does not support CPU or MPS.
- PyTorch, built for your CUDA version.
- The SAM 3 package (`sam3`) at commit `9f22cb9` (the SAM 3.1 release). SAM 3 is not on PyPI.
  If you use a source checkout without installing it, set `CELLSAM3_SAM3_PATH` to that checkout.
- The weights. This repository does not include them. `cellsam3 manifest` prints their names,
  sizes and sha256 checksums. Meta's SAM 3 license terms apply to the weights.

## Install

Install the packages in this order.

1. Install torch first. Match the build to your CUDA driver. If you install the other packages
   first, they can pull a newer torch that your driver does not support.
2. Install SAM 3 at commit `9f22cb9`.
3. Install `cellsam3` with the `local` extra.

```bash
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install "torch==2.10.0" "torchvision==0.25.0" --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
git clone https://github.com/facebookresearch/sam3.git ../sam3 && git -C ../sam3 checkout 9f22cb9
uv pip install -e ../sam3
uv pip install "cellsam3[local] @ git+https://github.com/vanvalenlab/cellsam3.git@deploy-latest-model"
```

To install from a clone, use an editable install:

```bash
git clone -b deploy-latest-model https://github.com/vanvalenlab/cellsam3.git && cd cellsam3
uv pip install -e ".[local]"        # add ",dev" for pytest and ruff
```

Check that torch sees the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

The base install (`pip install cellsam3` without extras) needs no torch. It is sufficient to
import the package, read the manifest and parse the CLI. To run the model, install the `local`
extra. The `local` extra pins `numpy<2` and `opencv-python-headless<4.10`, because SAM 3
requires `numpy<2`. It also installs the packages that SAM 3 imports but does not declare:
`einops`, `psutil`, `pycocotools` and `setuptools<81` (for `pkg_resources`).

`sam3.1_multiplex.pt` is gated. Only tracking needs it. To get it:

1. Accept the license at huggingface.co/facebook/sam3.1.
2. Run `hf auth login`.
3. Run `hf download facebook/sam3.1 sam3.1_multiplex.pt --local-dir .`.

## Weights

The manifest uses different names than the Python API. This table gives the mapping.

| manifest key | file | `load_model` | `load_video_model` kwarg | `cellsam3 segment` | `cellsam3 track` |
|---|---|---|---|---|---|
| `detector` | `soup_15_34.pt` | `path` | `backbone=` | `--checkpoint` | `--backbone-ckpt` |
| `tracker` | `ckpt_final_step03500.pt` | - | `detector=` | - | `--weights` |
| `sam3_multiplex` | `sam3.1_multiplex.pt` (gated, from `facebook/sam3.1`) | - | `tracker=` | - | `--tracker-ckpt` |
| `lineage` (optional) | `final_transformer/ckpt.pt` | - | `lineage=` | - | `--lineage-ckpt` |

Note: the manifest key `detector` is the `backbone=` argument, and the manifest key `tracker` is
the `detector=` argument. Use the file names to make sure that you give the correct file.

## Python API

### Segment an image

```python
import cellsam3

model  = cellsam3.load_model("soup_15_34.pt")
labels = cellsam3.segment(model, image, cell_diameter=30)    # (H, W) int32
```

- `cell_diameter` is the cell diameter in pixels, if you know it.
- `text_prompt` is `"wholecell"` (default) or `"nuclear"`.
- The model runs an image of 1008 px or less as one window. It tiles a larger image and
  stitches the tiles with halo stitching.
- The output is an int32 label map: 0 is background, and 1, 2, 3, ... are cells.

### Track a movie

```python
from cellsam3.video import load_video_model, track_video, write_ctc

demo = load_video_model(
    detector="ckpt_final_step03500.pt",
    backbone="soup_15_34.pt",
    tracker="sam3.1_multiplex.pt",
    lineage="lineage.pt",            # optional
)
result = track_video(demo, frames, cell_diameter=30, text_prompt="nuclear")   # or preset=NAME
result.labels    # (T, H, W) int32, the ids stay the same across frames
result.tracks    # {id: (first, last)}
result.parents   # {id: parent_id}, 0 = no parent
result.report    # run report (dict)
write_ctc(result, "01_RES")        # mask<NNN>.tif + res_track.txt
```

The full signature is:

```python
track_video(demo, frames, *, preset=None, cell_diameter=None, text_prompt=None, config=None,
            lineage=None, lineage_config=None, verbose=True, **overrides)
```

- `config` is a full `TrackingConfig`. If you give `config`, the function uses it as it is.
- If you do not give `config`, the function starts from `preset(name)` or from
  `TrackingConfig()`. Then it applies `cell_diameter`, `text_prompt` and `overrides`.
- `overrides` are `TrackingConfig` fields, for example `max_num_objects`, `chunk_frames`,
  `chunk_when_capped`, `capped_pool`, `limit_frames` and `max_gpu_gib`.
- The function raises an error if the result has no cell diameter.
- Lineage runs when you give `lineage=` (a lineage checkpoint) to `track_video`, or when you
  load `demo` with a `lineage` checkpoint. The `track_video` argument has priority. Without a
  checkpoint, every track has parent 0. `lineage_config` is a `LineageConfig`.
- The run uses the object pool of the config (`max_num_objects`; a preset can set it). After
  the run, the model gets its initial pool again.

Presets exist for the nine 2D Cell Tracking Challenge sets: `Fluo-N2DL-HeLa`,
`Fluo-N2DH-SIM+`, `Fluo-N2DH-GOWT1`, `PhC-C2DL-PSC`, `DIC-C2DH-HeLa`, `Fluo-C2DL-MSC`,
`PhC-C2DH-U373`, `BF-C2DL-HSC` and `BF-C2DL-MuSC`. For other data, give `cell_diameter` and
`text_prompt`.

#### Frame input

- `frames` is a `(T, H, W)` array, or a list or iterator of `(H, W)` arrays. Any dtype is
  permitted. The function reads an iterator into a list one time.
- The function scales each frame to gray values in [0, 1]:
  - Integer frames are divided by the maximum value of their dtype.
  - Float frames are not changed if their maximum is 1.5 or less. Otherwise they are divided
    by 255, or by 65535 if the maximum is more than 255.
- A frame with more than two dimensions causes a `ValueError`. Give one channel per frame.
- The lineage step uses the raw frames, not the scaled frames, for its node features.

#### Output files

`write_ctc(result, out_dir)` writes one `mask<NNN>.tif` (uint16, zlib) per frame and one
`res_track.txt`. This is the Cell Tracking Challenge RES format. The number of digits is
`max(3, len(str(T - 1)))`. The `cellsam3 track` command uses the number of digits in the input
file names.

#### Memory

`result.labels` holds the full volume in host memory. For example, 1000 frames of 1024 x 1024
need approximately 4 GB as int32. The CLI has the same cost.

Tracking was developed on a 141 GB GPU. On a 48 GB card, the memory guard refuses long
sequences. To track them, set a smaller `max_num_objects` or a chunk setting
(`chunk_frames`, `chunk_when_capped`). To override the guard, set `max_gpu_gib`
(0 = 95% of device 0).

## Command line

The package installs one command, `cellsam3`. It has three subcommands.

### `cellsam3 segment`

```bash
cellsam3 segment image.tif --checkpoint soup_15_34.pt --diameter 30
```

| flag | meaning |
|---|---|
| `--checkpoint` | detector checkpoint (`soup_15_34.pt`), required |
| `--diameter` | cell diameter in pixels, if known |
| `--prompt` | `wholecell` (default) or `nuclear` |
| `--device` | torch device, default `cuda` |
| `-o`, `--output` | output path |

The input can be a `.npy` file or an image file. The output is an int32 label map. By default
the command writes `IMAGE_labels.npy`. If `-o` ends in `.tif` or `.tiff`, it writes a TIFF.

### `cellsam3 track`

```bash
cellsam3 track DATA/Fluo-N2DL-HeLa/01 DATA/Fluo-N2DL-HeLa/01_RES \
    --weights ckpt_final_step03500.pt --backbone-ckpt soup_15_34.pt \
    --tracker-ckpt sam3.1_multiplex.pt --lineage-ckpt lineage.pt --dataset Fluo-N2DL-HeLa
```

The input is a folder of `t*.tif` frames. The output is a CTC RES folder. The command reads the
folder, runs the same code as `track_video` and writes the result with `write_ctc`.

| flag | meaning |
|---|---|
| `--weights` | `ckpt_final_step03500.pt`, required |
| `--backbone-ckpt` | `soup_15_34.pt`, required |
| `--tracker-ckpt` | `sam3.1_multiplex.pt`, required |
| `--lineage-ckpt` | lineage checkpoint; enables parent links |
| `--lineage-bias` | decode bias for the lineage scorer |
| `--dataset` | CTC dataset name that selects a preset. Default: the name of the input folder's parent, if it is a preset name |
| `--diameter` | median cell diameter in pixels (overrides the preset) |
| `--prompt` | `wholecell` or `nuclear` (default: from the dataset name) |
| `--max-num-objects` | tracker object pool |
| `--chunk-frames` | start the tracker again every N frames in every window |
| `--chunk-when-capped` | track a window again in chunks of N frames when its object pool fills |
| `--capped-pool` | object pool for that second pass |
| `--limit-frames` | debug: track only the first N frames |
| `--max-gpu-gib` | override the GPU memory guard (0 = 95% of device 0) |
| `--no-auto-fit` | do not fit the run to the GPU: keep the config as given; a run predicted above the budget is refused |
| `--offload` | keep the video and the tracker state in host memory; slower, fits a smaller GPU |
| `--work-dir` | not used; accepted for old command lines |
| `--report` | write the run report (JSON) to this path |

For data that has no preset, give `--diameter` and `--prompt`. Without `--lineage-ckpt`, every
track has parent 0.

### `cellsam3 manifest`

```bash
cellsam3 manifest
```

This command prints the pinned model manifest: the source commit, the checkpoint files, their
sizes and their sha256 checksums.

## Verification status

- The detector checkpoint `soup_15_34.pt` loads into the SAM 3.1 image model with no
  missing-key warning. It segments a synthetic image. This is a smoke test only. We did not
  measure accuracy.
- On 2026-10-20 the install steps above ran in a new Python 3.10 venv (torch 2.10.0+cu128,
  SAM 3 at `9f22cb9`, `cellsam3[local]`) on an RTX 6000 Ada. `cellsam3.segment` found 36 of 36
  synthetic discs in a 512 x 512 image and 324 of 324 in a tiled 1536 x 1536 image.
- Tracking has not run on the real model.
- The unit tests use stub models and synthetic data (`tests/`). A parity test compares
  `track_video` and `write_ctc` with saved outputs of the folder tracker before the package
  change (`tests/fixtures/golden_tracking.npz`). These outputs also come from stub models.
- Numerical parity with the training repo is not verified. Parity with `public-release` is
  (see below).
- SAM 3's batched forward is not independent across images. On four different tiles, one
  batched pass moved single query scores by up to 0.62 against four single passes. So
  `segment` runs one tile per forward pass (`tile_batch_size` only groups the tiles).
- Segmentation parity with `public-release` (`cellsam3/model.py`) was measured on 2026-10-20
  with `soup_15_34.pt`, on crops of a real multiplexed tissue image (HOECHST1, and HOECHST1 +
  CD45). The script is `tests/verify_segment_parity.py`.
  - Single window (1008 px, one channel and two channels): the preprocessed window, all 1024
    query scores, the mask logits and the label maps are identical. So the two-channel layout,
    the CLAHE settings and the paint order agree.
  - `soup_15_34.pt` is a SAM 3.1 (Tri neck) checkpoint. `load_model` builds SAM 3's Dual neck,
    which leaves `backbone.vision_backbone.convs.3` (4 tensors) at random values. The outputs
    above are identical to those of the public release's Tri-neck build, so detection does not
    use that level.
  - Tiled (2000 px): 668 against 669 cells. The only cause is paint order. The public release
    paints a tile's masks in query order. `segment` paints the higher score first in both paths,
    as the public release does for one window.
  - The default score threshold is different: 0.5 here and 0.6 in `public-release`. The
    public-release value was tuned for its own flagship model. No threshold was tuned for
    `soup_15_34.pt`. Give `score_threshold=` to change it.
