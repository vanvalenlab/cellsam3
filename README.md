# CellSAM3 (latest model, inference)

CellSAM3 is SAM 3 fine-tuned for cell segmentation and tracking in microscopy images.
This branch (`deploy-latest-model`) contains inference code for the latest model only: the v6
system (the graft detector, the SAM 3.1 tracker, detection fusion and the P5 lineage).
The `public-release` branch is the full package: napari plugin, server and training.

## Quickstart

```bash
# Install torch for your CUDA first, then SAM 3 at commit 9f22cb9 (see docs/DEPLOYMENT.md).
pip install "cellsam3[local] @ git+https://github.com/vanvalenlab/cellsam3.git@deploy-latest-model"
# Optional: use "cellsam3[local,overlay]" to write .mp4 overlays. Without it, overlays are .gif.
```

Track a movie:

```python
import cellsam3
from cellsam3.video import load_video_model, track_video, write_ctc

demo   = load_video_model(weights="ckpt_l140_graft_Ffinal.pt", tracker="sam3.1_multiplex.pt",
                          lineage="lineage_p5_final_vis_milp.pt")  # lineage is optional
frames = cellsam3.read_movie("fov1.tiff", channel=0)               # (T, H, W)
result = track_video(demo, frames, text_prompt="wholecell")        # result.labels: (T, H, W)
write_ctc(result, "fov1_RES")
```

`track_video` tracks the cells, fuses the tracks with the detections, finds the divisions with
the lineage bundle, and checks the result with the CTC rules. Without the lineage bundle, every
parent is 0. `objects=False` gives the tracker labels only (see
[The four stages](docs/DEPLOYMENT.md#the-four-stages)).

Or use one command. It writes `fov1_out/RES/` (CTC format), `fov1_out/labels.tif`,
`fov1_out/report.json` and `fov1_out/overlay.mp4` (`overlay.gif` without the `overlay` extra):

```bash
cellsam3 track-movie fov1.tiff fov1_out --weights ckpt_l140_graft_Ffinal.pt \
    --tracker-ckpt sam3.1_multiplex.pt --lineage-ckpt lineage_p5_final_vis_milp.pt \
    --channel 0 --prompt wholecell --overlay
```

Track only the cells that you click. The CSV has the columns `cell,frame,y,x[,label]`; on the
command line, give `--points clicks.csv` (see
[Track the cells you click](docs/DEPLOYMENT.md#track-the-cells-you-click)):

```python
points = cellsam3.read_points("clicks.csv")
result = track_video(demo, frames, points=points, cell_diameter=23.3)  # the clicked cells only
result.prompt_labels                                                    # {cell: [CTC labels]}
```

Add `detect=True` and a text prompt (`--detect` on the command line) to track all the cells
that the text prompt finds, plus the clicked cells. The click runs give the tracker labels:
they do not run the detection fusion and the lineage.

Segment one image:

```python
model  = cellsam3.load_model("ckpt_l140_graft_Ffinal.pt")          # the graft's stage-2 detector (F_final);
                                                                   # soup_15_34.pt (the stage-1 detector) also loads
labels = cellsam3.segment(model, image, cell_diameter="auto")      # (H, W) int32
```

You do not need to know the cell diameter. `track_video`, `cellsam3 track-movie` and
`segment(..., cell_diameter="auto")` measure it from the frames (or the image) with the same
model that segments and tracks, and print it. The estimate needs at least 6 detected cells at
one window size. On a sparse field, with few cells per frame, the estimate can fail. Then the
call raises `ValueError`, and the message ends with
`pass cell_diameter=<median cell diameter in pixels>`. There is no default diameter and no
prior. For a sparse field, give `cell_diameter=` (`--diameter` on the command line): the median
cell diameter in pixels.

The run also fits itself to the GPU that it runs on. Read "Which GPU do I need" in
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md#which-gpu-do-i-need).

The weights are not in this repository. Run `cellsam3 manifest` to see the files and checksums.

## Documentation

Read [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for the install steps, the weights, the Python API,
the CLI (`cellsam3 segment|track|track-movie|manifest`), the GPU sizes and the verification
status. [docs/examples/macrophages.md](docs/examples/macrophages.md) is a worked example on seven
macrophage movies.
