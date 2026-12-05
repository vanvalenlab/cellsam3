# CellSAM3

CellSAM3 is SAM 3.1 fine-tuned for 2D cell segmentation, video cell tracking, and division
lineage reconstruction in microscopy images.

The image model segments individual cells. The video model tracks them across frames, and an
optional lineage model identifies divisions and links daughter cells to their parents.

The [CellSAM3 model repository](https://huggingface.co/vanvalenlab/cellsam3) hosts the weights.
Accept the access terms and run `hf auth login` in your installed environment. The loader
downloads the checkpoint for each task on first use and caches it in `~/.cache/cellsam3`.
For offline use, download the files in advance and set the paths you need.

```bash
export CELLSAM3_WEIGHTS=/path/to/cellsam3.pt
export CELLSAM3_VIDEO_WEIGHTS=/path/to/cellsam3_video.pt
export CELLSAM3_LINEAGE_WEIGHTS=/path/to/cellsam3_lineage.pt
```

## Quickstart

```bash
# Install torch and torchvision for your CUDA first, then SAM 3 at commit 9f22cb9 (see docs/DEPLOYMENT.md).
uv pip install "cellsam3[local] @ git+https://github.com/vanvalenlab/cellsam3.git"
# Optional: use "cellsam3[local,overlay]" to write .mp4 overlays (otherwise .gif).
```

Segment one image:

```python
import cellsam3

model  = cellsam3.load_model()                                      # resolves the image checkpoint
labels = cellsam3.segment(model, image, cell_diameter="auto")       # (H, W) int32
```

```bash
cellsam3 segment image.tif --diameter auto -o image_labels.tif
```

To segment a 2D image in napari, install the local and napari extras in the same environment:

```bash
uv pip install "cellsam3[local,napari] @ git+https://github.com/vanvalenlab/cellsam3.git"
napari image.tif
```

Open **Plugins → Segment an image (CellSAM3)**, select a 2D image layer, and click
**Segment selected image**. The widget uses the image checkpoint configured above and adds
a labels layer aligned to the source. It supports single-resolution grayscale and RGB images
(alpha is ignored). Pick the nuclear or whole-cell prompt for your stain. Set the diameter in
pixels if automatic estimation fails on a sparse field. Images larger than one model window
after diameter scaling use halo tiling automatically.

Track a movie (with cell division lineage):

```python
import cellsam3
from cellsam3.video import load_video_model, track_video, write_ctc

demo   = load_video_model(weights="video", lineage="lineage")       # or local .pt paths; lineage is optional
frames = cellsam3.read_movie("fov1.tiff", channel=0)                # (T, H, W)
result = track_video(demo, frames, text_prompt="wholecell")         # result.labels: (T, H, W) int32
write_ctc(result, "fov1_RES")
```

Choose a new or empty output directory. Run one command to write `fov1_out/RES/` (CTC format), `fov1_out/labels.tif`,
`fov1_out/report.json`, and `fov1_out/overlay.mp4` (`overlay.gif` without the `overlay` extra):

```bash
cellsam3 track-movie fov1.tiff fov1_out --lineage-ckpt lineage \
    --channel 0 --prompt wholecell --overlay
```

### Which settings do I need?

For your own data, only these:

| setting | when |
|---|---|
| `text_prompt` (`--prompt`) | always: `"wholecell"` or `"nuclear"`, to match your stain |
| `cell_diameter` (`--diameter`) | optional: the cell diameter in pixels. Without it, the diameter is measured from the frames; give it on a sparse field, where the measurement can fail |
| `lineage="lineage"` (`--lineage-ckpt lineage`) | optional: when you want division links (parent and daughter cells) |
| `channel` (`--channel`) | when the movie has more than one channel |

Leave all other settings at their defaults. The output keeps one id per cell for as long as
the tracker follows it. The other settings are of two types:

- **GPU memory** (window size, frame batch, chunks, object pool): the run fits itself to your
  GPU. See [Which GPU do I need](docs/DEPLOYMENT.md#which-gpu-do-i-need).
- **Benchmark settings** (`preset`, `--dataset`, `df_no_det`, `objects`, the lineage config):
  these reproduce the Cell Tracking Challenge results. They were chosen per dataset, and some of
  them make identity tracking worse on other data. See [docs/BENCHMARK.md](docs/BENCHMARK.md).

Track only the cells that you click (`cell,frame,y,x[,label]` CSV; `--points clicks.csv` on the
CLI; see [Track the cells you click](docs/DEPLOYMENT.md#track-the-cells-you-click)):

```python
points = cellsam3.read_points("clicks.csv")
result = track_video(demo, frames, points=points, cell_diameter=23.3)  # the clicked cells only
result.prompt_labels                                                    # {cell: [CTC labels]}
```

Add `detect=True` (`--detect` on the CLI) to track all cells found by the text prompt plus the
clicked cells.

## Automatic Scale & GPU Fitting

- **Scale estimation**: `track_video`, `cellsam3 track-movie`, and `segment(..., cell_diameter="auto")`
  (`cellsam3 segment --diameter auto`) measure the median cell diameter directly from the image or
  movie using the deployed detector. At least 6 cells must be detected in one probed window; on a
  sparse field, pass `cell_diameter=` (`--diameter` on the CLI) explicitly.
- **Smaller GPUs**: For full movie tracking, try `--frame-batch-size 4 --chunk-frames 0`.
  See the [release-checkpoint measurements and example](docs/DEPLOYMENT.md#full-tracking-on-a-smaller-gpu)
  for the 23 GiB test, including track and parent-link agreement.
- **GPU memory fitting**: tracking automatically chunks long sequences to fit the visible GPU's
  memory budget. See [Which GPU do I need](docs/DEPLOYMENT.md#which-gpu-do-i-need).
- **Manifest & licenses**: run `cellsam3 manifest` to inspect pinned filenames, byte sizes, and
  SHA-256 checksums. The code and weights are licensed for non-commercial academic use under
  the [Van Valen Lab Modified Apache License](LICENSE). Meta’s [SAM License](licenses/SAM_LICENSE.txt)
  also applies to derived weights. See [NOTICE](NOTICE) for attribution.

## Documentation

Read [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for installation, weights, Python API, CLI
(`cellsam3 segment|track|track-movie|manifest`), GPU sizing, and verification details.
[docs/examples/macrophages.md](docs/examples/macrophages.md) walks through seven macrophage movies.
[docs/BENCHMARK.md](docs/BENCHMARK.md) describes the Cell Tracking Challenge presets, the object
step and its measured effect.
