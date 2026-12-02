# CellSAM3

CellSAM3 is SAM 3.1 fine-tuned for 2D cell segmentation, video cell tracking, and division
lineage reconstruction in microscopy images.

This branch (`deploy-v6-system`) ships the production inference package:
- **2D segmentation (`cellsam3.pt`)**: 55-dataset CellSAM 3.1 image model with automatic scale
  estimation and halo tiling for arbitrarily large images.
- **Video tracking & lineage (`cellsam3_video.pt` + `cellsam3_lineage.pt`)**: the 4-stage CTC v6
  system (grafted stage-2 detector + fine-tuned SAM 3.1 multiplex tracker, detection fusion, and
  15-member P5 division lineage ensemble). No separate `facebook/sam3.1` download is required.

For a fresh machine, copy the release checkpoints listed in the [deployment manifest](cellsam3/deploy_manifest.json)
and verify their SHA-256 hashes. Set the paths for the tasks you use before running the examples.

```bash
export CELLSAM3_WEIGHTS=/path/to/soup17.pt
export CELLSAM3_VIDEO_WEIGHTS=/path/to/ckpt_l140_graft_Ffinal.pt
export CELLSAM3_LINEAGE_WEIGHTS=/path/to/lineage_p5_final_vis_milp.pt
```

With no local override, the loader requests the manifest filename from
[`vanvalenlab/cellsam3`](https://huggingface.co/vanvalenlab/cellsam3) and caches it in
`~/.cache/cellsam3`. This requires that exact artifact to be published and accessible.

## Quickstart

```bash
# Install torch and torchvision for your CUDA first, then SAM 3 at commit 9f22cb9 (see docs/DEPLOYMENT.md).
uv pip install "cellsam3[local] @ git+https://github.com/vanvalenlab/cellsam3.git@deploy-v6-system"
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
uv pip install "cellsam3[local,napari] @ git+https://github.com/vanvalenlab/cellsam3.git@deploy-v6-system"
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

Or run one command to write `fov1_out/RES/` (CTC format), `fov1_out/labels.tif`,
`fov1_out/report.json`, and `fov1_out/overlay.mp4` (`overlay.gif` without the `overlay` extra):

```bash
cellsam3 track-movie fov1.tiff fov1_out --lineage-ckpt lineage \
    --channel 0 --prompt wholecell --overlay
```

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
  See the [release-checkpoint measurements and example](docs/DEPLOYMENT.md#full-v6-tracking-on-a-smaller-gpu)
  for the 23 GiB test, including track and parent-link agreement.
- **GPU memory fitting**: tracking automatically chunks long sequences to fit the visible GPU's
  memory budget. See [Which GPU do I need](docs/DEPLOYMENT.md#which-gpu-do-i-need).
- **Manifest & licenses**: run `cellsam3 manifest` to inspect pinned filenames, byte sizes, and
  SHA-256 checksums. Meta's SAM License (`licenses/SAM_LICENSE.txt`, see `NOTICE`) applies to the
  derived model weights alongside this repository's `LICENSE`.

## Documentation

Read [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for installation, weights, Python API, CLI
(`cellsam3 segment|track|track-movie|manifest`), GPU sizing, and verification details.
[docs/examples/macrophages.md](docs/examples/macrophages.md) walks through seven macrophage movies.
