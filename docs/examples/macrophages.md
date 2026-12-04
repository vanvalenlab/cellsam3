# Example: track macrophages in seven movies

This example tracks macrophages in seven movies. It uses only the public API and the CLI.
Nothing in the package is specific to these movies. Read
[docs/DEPLOYMENT.md](../DEPLOYMENT.md) first for the install steps and the weights.

The commands below use the release weights (`cellsam3_video.pt`).
The measurements in this file (the diameters and the GPU peaks) were made on one H200 with an
earlier video checkpoint and the tracker output only, before the package had the object step.
With the release weights the diameter estimates and the masks can be different. The object
step (on by default) runs without the detection maps on these movies (`df_no_det`, the default
without a preset), so its output keeps the tracker masks and ids; with a lineage bundle it adds
the division links. With the detection maps (`--no-df-no-det`), the detection fusion replaces
tracker masks and adds objects that only the detector found: `3t3_death_1/fov1` then had 403
tracks against 119 of the tracker, 64% of them shorter than 5 frames, and one cell often got
several labels. Give `--no-objects` (`objects=False`) to get the tracker output.

## The movies

Each movie is one TIFF file. `read_movie` reads all seven files and finds the same layout:

- tifffile reports the axes as `QYXS`, with shape `(64, H, W, 3)`. `Q` is the page stack,
  which `read_movie` reads as time. `S` is the sample axis (3 samples), which `read_movie`
  reads as the channel axis.
- Each movie has 64 frames of uint16.
- The macrophages are in sample 0. Give `channel=0` (`--channel 0`).
- The prompt is `wholecell`.

| movie | frames | frame size, height x width (px) |
|---|---|---|
| `3t3_death_1/fov1` | 64 | 2867 x 2867 |
| `3t3_death_1/fov2` | 64 | 2867 x 2867 |
| `3t3_death_2/fov1` | 64 | 2867 x 2867 |
| `3t3_death_2/fov2` | 64 | 2867 x 2867 |
| `3t3_death_2/fov3` | 64 | 1945 x 1946 |
| `no_death/fov1` | 64 | 2867 x 2868 |
| `no_death/fov2` | 64 | 2867 x 2867 |

### The cell diameters

The estimates of this package (`estimate_diameter`, on one H200), in native pixels.
"Direct call" is `estimate_diameter(demo, frames, "wholecell")`; "track path" is
what `track_video` and `cellsam3 track-movie` do before they track (the whole movie is
normalized first), and it is the number that they print.

| movie | estimate, direct call | estimate, track path |
|---|---|---|
| `3t3_death_1/fov1` | 117.8 | 117.8 |
| `3t3_death_1/fov2` | 124.1 | 125.4 |
| `3t3_death_2/fov1` | 107.6 | 105.8 |
| `3t3_death_2/fov2` | 106.1 | 106.1 |
| `3t3_death_2/fov3` | 113.6 | 119.6 |
| `no_death/fov1` | 101.6 | 103.7 |
| `no_death/fov2` | 118.7 | 117.2 |

- The two estimates differ by 5% or less.
- Thus a run without `--diameter` tracks `3t3_death_1/fov1` at approximately 118 px.
- The GPU measurements below use a fixed diameter, `--diameter 99.2`, for
  `3t3_death_1/fov1`. This diameter gives a window side of 1250 px.

## One command

```bash
cellsam3 track-movie /path/to/fov1.tiff fov1_out \
    --weights video --channel 0 --prompt wholecell --overlay
```

The command writes:

- `fov1_out/RES/`: the CTC RES folder (`mask000.tif` ... `mask063.tif` and `res_track.txt`)
- `fov1_out/labels.tif`: the `(64, 2867, 2867)` int32 label stack
- `fov1_out/report.json`: the run report, with the diameter estimate (`scale`) and the GPU fit
  (`fit`)
- `fov1_out/overlay.mp4`: the outlines and the track ids on the frames (`overlay.gif` without
  the `overlay` extra)

The first line that the command prints tells how it read the movie:

```text
movie: axes QYXS shape (64, 2867, 2867, 3) -> 64 frames of 2867x2867, channel 0
```

Later, it prints the estimated diameter (`scale: d_native=...`). For this movie, compare it with
the track-path estimate in the table above (117.8 px, measured with the earlier checkpoint). To skip
the estimate, give a diameter, for example `--diameter 99.2`, the diameter of the GPU
measurements below. Add `--no-objects` to write the tracker output only (no detection fusion).

If you omit `--channel`, the command stops before it loads the model:

```text
ValueError: the movie has 3 channels; pass channel=<index>
```

## Python

```python
import cellsam3
from cellsam3.video import load_video_model, track_video, write_ctc, write_overlay

demo = load_video_model(weights="video")  # or local /path/to/cellsam3_video.pt

frames = cellsam3.read_movie("/path/to/fov1.tiff", channel=0)    # (64, 2867, 2867) uint16
result = track_video(demo, frames, text_prompt="wholecell")      # diameter estimated
write_ctc(result, "fov1_out/RES")
write_overlay(frames, result, "fov1_out/overlay.mp4")
```

- `result.report["scale"]` holds the diameter estimate.
- `result.report["fit"]` holds the GPU budget and the levers that the fitter applied.
- To skip the estimate, give `cell_diameter=99.2` to `track_video`.
- `result.report["objects"]` holds the record of the object step. `track_video(...,
  objects=False)` gives the tracker output only.

## GPU

At a diameter of 99.2 px, the window side is 1250 px, and a 2867 x 2867 frame has 16 windows.
On one H200 (141 GB), `3t3_death_1/fov1` at the default pool 768, without chunks
or offload, peaked at 33.9 to 35.9 GiB per window. The run took 8.5 minutes: 2 minutes of
tracking on the GPU and 6 minutes to assemble the label volume on the host.

The prediction for this movie is 37.2 GiB (36.0 + 0.019 x 64 frames). It does not use the
window side: the measured peak did not change from a side of 294 px to 1250 px.

Without `--diameter`, the diameter estimate runs first, and the fit does not include it. It
peaked at 19.6 GiB on `3t3_death_1/fov1` and at 41.7 GiB on the densest movie,
`3t3_death_2/fov1` (all seven: 11.5 to 41.7 GiB). On a GPU with less free memory, give
`--diameter`.

On a smaller GPU, the run fits itself to the GPU (see
[Which GPU do I need](../DEPLOYMENT.md#which-gpu-do-i-need)). To see what it does on a smaller
card, give `--max-gpu-gib` the budget of that card.

## What a 48 GB run prints

The H200 was capped at 45 GiB (`scripts/run_capped.py`), which is the budget of a
48 GB card, and `cellsam3 track` ran on the CTC copy of `3t3_death_1/fov1` with
`--diameter 99.2 --prompt wholecell --max-gpu-gib 45`. It printed (windows 1 to
14 left out):

```text
  prompt='wholecell'  2867x2867  64 frames
  d_native=99.2  side=1250  windows=16  apparent=80.0  label store 2.98 GiB
  predicted per-window GPU peak ~37 GiB (budget 45 GiB)
    win   0 @(    0,    0) side=1250  objects=   23  per-frame med=   9  overlap_px=0  peak=34.4GiB
    ...
    win  15 @( 1617, 1617) side=1250  objects=   26  per-frame med=  14  overlap_px=0  peak=35.5GiB
  stitch: 461 tracklets over 64 seams -> 148 global tracks (313 merges, 30 refused as co-existing)
  assembled 64 frames, 139 tracks (148 ids -> 138 after 10 bridges, 1 residual gap fragments, 5471958 seam-conflict px)
```

- There is no `fit:` line. The prediction (37 GiB) is less than the budget, so the fitter
  changes nothing. `report["fit"]` is `{"budget_gib": 45.0, "estimate_gib_before": 37.216,
  "estimate_gib_after": 37.216, "levers": [], "over_budget": false, "oom_retries": []}`
  (and `device`).
- The peaks were 33.9 to 35.9 GiB per window. The run took 8.3 minutes.
- The masks and the tracks are identical to those of the uncapped run (earlier checkpoint,
  tracker output only).
- `cellsam3 track-movie` without `--diameter` first prints the `movie:` line and the
  `scale: d_native=...` line, and then tracks at approximately 118 px. That run was not done
  on the capped GPU.
