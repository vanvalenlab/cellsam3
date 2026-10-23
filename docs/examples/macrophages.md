# Example: track macrophages in seven movies

This example tracks macrophages in seven MSK movies. It uses only the public API and the CLI.
Nothing in the package is specific to these movies. Read
[docs/DEPLOYMENT.md](../DEPLOYMENT.md) first for the install steps and the weights.

## The movies

Each movie is one TIFF file:

- tifffile reports the axes as `QYXS`. `Q` is the page stack, which `read_movie` reads as time.
  `S` is the sample axis, which `read_movie` reads as the channel axis.
- Each movie has 64 frames of uint16.
- The macrophages are in sample 0. Give `channel=0` (`--channel 0`).
- The prompt is `wholecell`.

| movie | frames | frame size (px) | recorded diameter (px) |
|---|---|---|---|
| `3t3_death_1/fov1` | 64 | 2867 x 2867 | 99.2 |
| `3t3_death_1/fov2` | 64 | 2867 x 2867 | 108.9 |
| `3t3_death_2/fov1` | 64 | 2867 x 2867 | 93.0 |
| `3t3_death_2/fov2` | 64 | 2867 x 2867 | 98.7 |
| `3t3_death_2/fov3` | 64 | 1945 x 1945 | 98.3 |
| `no_death/fov1` | 64 | 2867 x 2867 | 97.2 |
| `no_death/fov2` | 64 | 2867 x 2867 | 117.2 |

The recorded diameters come from the training repository's runs on these movies. They were
measured with the estimator that `estimate_diameter` ports. Use them as a sanity check. The
verification gate is that each estimate of this package is within 10% of the recorded value.

Estimates of this package: _(filled by Task 6)_

## One command

```bash
cellsam3 track-movie /path/to/fov1.tiff fov1_out \
    --weights /path/to/ckpt_final_step03500.pt \
    --backbone-ckpt /path/to/soup_15_34.pt \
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
99.2 px in the table above. To skip the estimate, give `--diameter 99.2`.

If you omit `--channel`, the command stops before it loads the model:

```text
ValueError: the movie has 3 channels; pass channel=<index>
```

## Python

```python
import cellsam3
from cellsam3.video import load_video_model, track_video, write_ctc, write_overlay

demo = load_video_model(detector="/path/to/ckpt_final_step03500.pt",
                        backbone="/path/to/soup_15_34.pt",
                        tracker="/path/to/sam3.1_multiplex.pt")

frames = cellsam3.read_movie("/path/to/fov1.tiff", channel=0)    # (64, 2867, 2867) uint16
result = track_video(demo, frames, text_prompt="wholecell")      # diameter estimated
write_ctc(result, "fov1_out/RES")
write_overlay(frames, result, "fov1_out/overlay.mp4")
```

- `result.report["scale"]` holds the diameter estimate.
- `result.report["fit"]` holds the GPU budget and the levers that the fitter applied.
- To skip the estimate, give `cell_diameter=99.2` to `track_video`.

## GPU

At a diameter of 99.2 px, the window side is 1250 px, and a 2867 x 2867 frame has 16 windows.
On one H200 (141 GB), on 2026-10-23, `3t3_death_1/fov1` at the default pool 768, without chunks
or offload, peaked at 34 to 36 GiB per window. The run finished in 9 minutes.

On a smaller GPU, the run fits itself to the GPU (see
[Which GPU do I need](../DEPLOYMENT.md#which-gpu-do-i-need)). To see what it does on a smaller
card, give `--max-gpu-gib` the budget of that card.

## What a 48 GB run prints

_(filled by Task 6)_
