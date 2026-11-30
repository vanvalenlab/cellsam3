# Example: track macrophages in seven movies

This example tracks macrophages in seven MSK movies. It uses only the public API and the CLI.
Nothing in the package is specific to these movies. Read
[docs/DEPLOYMENT.md](../DEPLOYMENT.md) first for the install steps and the weights.

The commands below use the v6 weights (`ckpt_l140_graft_Ffinal.pt` and `sam3.1_multiplex.pt`).
The measurements in this file (the diameters, the GPU peaks and the 2026-10-06 comparisons) were
made on 2026-10-23 with the older weights (`ckpt_final_step03500.pt` with `soup_15_34.pt`) and
the tracker output only, before the package had the object step. With the v6 weights the
diameter estimates and the masks can be different. The object step (detection fusion, on by
default) also changes the masks: it adds objects that only the detector found and replaces
tracker masks. Give `--no-objects` (`objects=False`) to get the tracker output.

## The movies

Each movie is one TIFF file. On 2026-10-23, `read_movie` read all seven files and found the
same layout:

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

The estimates of this package (`estimate_diameter`, job 5324408 on one H200, 2026-10-23), in
native pixels. "Direct call" is `estimate_diameter(demo, frames, "wholecell")`; "track path" is
what `track_video` and `cellsam3 track-movie` do before they track (the whole movie is
normalized first), and it is the number that they print.

| movie | reference: pre-polish, 2026-10-06 | estimate, direct call | estimate, track path | ratio to the reference (direct / track) | tracked at on 2026-10-06 (polished) |
|---|---|---|---|---|---|
| `3t3_death_1/fov1` | 117.8 | 117.8 | 117.8 | 1.000 / 1.000 | 99.2 |
| `3t3_death_1/fov2` | 125.4 | 124.1 | 125.4 | 0.989 / 1.000 | 108.9 |
| `3t3_death_2/fov1` | 105.8 | 107.6 | 105.8 | 1.017 / 1.000 | 93.0 |
| `3t3_death_2/fov2` | 106.1 | 106.1 | 106.1 | 1.000 / 1.000 | 98.7 |
| `3t3_death_2/fov3` | 119.6 | 113.6 | 119.6 | 0.950 / 1.000 | 98.3 |
| `no_death/fov1` | 103.7 | 101.6 | 103.7 | 0.979 / 1.000 | 97.2 |
| `no_death/fov2` | 117.2 | 118.7 | 117.2 | 1.013 / 1.000 | 117.2 |

- The reference is the result of the training repository's estimator on 2026-10-06 before its
  last step, a density polish. This package ports the estimator without the polish (the
  training repository also removed it later that day, because it mis-scales sparse fields).
  The 2026-10-06 run tracked these movies at the polished diameters in the last column.
- The verification gate is that each estimate is within 10% of the reference, in both columns.
  It passes: the worst ratio is 0.950. On the track path, the estimates are the reference.
- Thus a run without `--diameter` tracks `3t3_death_1/fov1` at approximately 118 px, not at
  99.2 px. The masks are then not the same as the masks of the 2026-10-06 run. With the older
  weights, the tracker output only and `--diameter 99.2`, the masks were identical pixel for
  pixel to those of the 2026-10-06 run (H200, 2026-10-23). The v6 weights and the object step
  give other masks.

The data: [docs/superpowers/specs/2026-10-22-real-model-runs/](../superpowers/specs/2026-10-22-real-model-runs/)
(`diameters.json`).

## One command

```bash
cellsam3 track-movie /path/to/fov1.tiff fov1_out \
    --weights /path/to/ckpt_l140_graft_Ffinal.pt \
    --tracker-ckpt /path/to/sam3.1_multiplex.pt \
    --channel 0 --prompt wholecell --overlay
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
the track-path estimate in the table above (117.8 px, measured with the older weights). To skip
the estimate, give a diameter, for example `--diameter 99.2`, the diameter of the 2026-10-06
run. Add `--no-objects` to write the tracker output only (no detection fusion).

If you omit `--channel`, the command stops before it loads the model:

```text
ValueError: the movie has 3 channels; pass channel=<index>
```

## Python

```python
import cellsam3
from cellsam3.video import load_video_model, track_video, write_ctc, write_overlay

demo = load_video_model(weights="/path/to/ckpt_l140_graft_Ffinal.pt",
                        tracker="/path/to/sam3.1_multiplex.pt")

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
On one H200 (141 GB), on 2026-10-23, `3t3_death_1/fov1` at the default pool 768, without chunks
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

On 2026-10-23 the H200 was capped at 45 GiB (`scripts/run_capped.py`), which is the budget of a
48 GB card, and `cellsam3 track` ran on the CTC copy of `3t3_death_1/fov1` with
`--diameter 99.2 --prompt wholecell --max-gpu-gib 45` (job 5329629). It printed (windows 1 to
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
- The masks and the tracks are identical to those of the 2026-10-06 run (older weights, tracker
  output only).
- `cellsam3 track-movie` without `--diameter` first prints the `movie:` line and the
  `scale: d_native=...` line, and then tracks at approximately 118 px. That run was not done
  on the capped GPU.
