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

The `overlay` extra installs `imageio[ffmpeg]`. `write_overlay` and `cellsam3 track-movie
--overlay` need it to write an `.mp4`. Without it, they write a `.gif` with Pillow.

`sam3.1_multiplex.pt` is gated. Only tracking needs it. To get it:

1. Accept the license at huggingface.co/facebook/sam3.1.
2. Run `hf auth login`.
3. Run `hf download facebook/sam3.1 sam3.1_multiplex.pt --local-dir .`.

## Weights

The manifest uses different names than the Python API. This table gives the mapping.

| manifest key | file | `load_model` | `load_video_model` kwarg | `cellsam3 segment` | `cellsam3 track`, `track-movie` |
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
labels = cellsam3.segment(model, image, cell_diameter="auto")    # (H, W) int32
```

- `cell_diameter` is the median cell diameter in pixels. `segment` zooms the image so that the
  cells are approximately 80 px, the size that the model was trained at. `None` (the default)
  keeps the native scale.
- `cell_diameter="auto"` measures the diameter from the image with the same model. It prints
  one line (`scale: d=<d> px (<m> cells, converged)`), then segments as if you gave that number.
  If the estimate fails, `segment` raises `ValueError`. The message ends with
  `pass cell_diameter=<median cell diameter in pixels>`.
- To get the estimate only, call `cellsam3.model.estimate_image_diameter(model, image,
  text_prompt)`. It returns a dict with `ok`, `d_native` (None on failure), `trail` and
  `reason`.
- `text_prompt` is `"wholecell"` (default) or `"nuclear"`.
- An image that is 1008 px or less after the zoom runs as one window: the model stretches it
  to 1008 x 1008. Thus, for such an image, the diameter does not change what the model sees.
  The model tiles a larger image and stitches the tiles with halo stitching.
- The output is an int32 label map: 0 is background, and 1, 2, 3, ... are cells.

### Read a movie

```python
import cellsam3

frames = cellsam3.read_movie("fov1.tiff", channel=0)    # (T, H, W), in the dtype of the file
```

The full signature is `read_movie(path, channel=None, time_axis=None, verbose=True)`. The input
is a `.tif`, `.tiff` or `.npy` file.

- TIFF: the axes of the first series (tifffile's axis codes) decide. The time axis is `T`,
  else `Q`, else `I`. tifffile reports a plain page stack as `Q`. The channel axis is `C` or
  `S`. Other axes of length 1 are removed.
- If the movie has more than one channel, you must give `channel`. If you do not, `read_movie`
  raises `ValueError: the movie has 3 channels; pass channel=<index>` (here for 3 channels).
  There is no default channel, because a wrong channel tracks the wrong structure.
- A stack that has no time axis and one other long axis is a movie. For example, ImageJ saves
  a plain stack as `ZYX`. `read_movie` reads `Z` as time and prints
  `movie: no time axis in ZYX; reading Z as time`.
- A `Z` axis gives plane 0 only when the movie also has a time axis (for example `TZYX`).
  `read_movie` then prints a note.
- tifffile reports an unlabelled stack of 3 or 4 frames, `(3, H, W)` or `(4, H, W)`, as planar
  RGB (`SYX`). To read it as a movie, give `time_axis="S"`. The CLI has no flag for this: use
  the Python API's `time_axis=`.
- Any other axis longer than 1 causes a `ValueError`. If it is the time axis, give
  `time_axis=<letter>`.
- `.npy`: a 3D array is `(T, H, W)`. A 4D array has its channel on the last axis when that axis
  has 4 entries or fewer, `(T, H, W, C)`. Otherwise the channel is axis 1, `(T, C, H, W)`.
  `time_axis` does not apply.
- The reader maps the file when the file permits it. Then it copies only the selected channel
  and plane into memory.
- It prints one line, for example
  `movie: axes QYXS shape (64, 2867, 2867, 3) -> 64 frames of 2867x2867, channel 0`.

### Track a movie

```python
from cellsam3.video import load_video_model, track_video, write_ctc

demo = load_video_model(
    detector="ckpt_final_step03500.pt",
    backbone="soup_15_34.pt",
    tracker="sam3.1_multiplex.pt",
    lineage="lineage.pt",            # optional
)
result = track_video(demo, frames, text_prompt="nuclear")   # or cell_diameter=30, or preset=NAME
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

- `config` is a full `TrackingConfig`. You cannot give both `config` and `preset`.
- The function starts from `config`, from `preset(name)` or from `TrackingConfig()`. Then it
  applies `cell_diameter`, `text_prompt` and `overrides`.
- `overrides` are `TrackingConfig` fields, for example `max_num_objects`, `chunk_frames`,
  `chunk_when_capped`, `capped_pool`, `limit_frames`, `max_gpu_gib`, `offload_video`,
  `offload_state` and `auto_fit`.
- A field that you set is final: the GPU fitter does not change it (see
  [Which GPU do I need](#which-gpu-do-i-need)).
- Lineage runs when you give `lineage=` (a lineage checkpoint) to `track_video`, or when you
  load `demo` with a `lineage` checkpoint. The `track_video` argument has priority. Without a
  checkpoint, every track has parent 0. `lineage_config` is a `LineageConfig`.
- The run uses the object pool of the config (`max_num_objects`; a preset or the GPU fitter can
  set it). After the run, the model gets its initial pool again.

Presets exist for the nine 2D Cell Tracking Challenge sets: `Fluo-N2DL-HeLa`,
`Fluo-N2DH-SIM+`, `Fluo-N2DH-GOWT1`, `PhC-C2DL-PSC`, `DIC-C2DH-HeLa`, `Fluo-C2DL-MSC`,
`PhC-C2DH-U373`, `BF-C2DL-HSC` and `BF-C2DL-MuSC`. For other data, give `text_prompt`. The
function then estimates the diameter, or you give `cell_diameter`.

#### Cell diameter

The function gets the cell diameter in this order:

1. `cell_diameter` (or the `diameter` of `config`) is more than 0: the function uses it. The
   estimator does not run.
2. `preset` is given: the function uses the diameter of the preset.
3. Otherwise, the function estimates the diameter from the frames with `estimate_diameter`
   (below). `cell_diameter=0` also selects the estimate, with or without a preset. The function
   prints one line, `scale: d_native=<d> px (<n> frames, <m> cells, converged)`. It stores the
   estimate in `result.report["scale"]`.

If the estimate fails, the function raises `ValueError`. The message tells what was searched and
ends with `pass cell_diameter=<median cell diameter in pixels>`. There is no default diameter
and no dataset prior, because a guessed scale gives masks, and masks look like a result. The
estimate fails when no probed window size sees at least 6 cells (pooled over a few positions and
frames), for example on a sparse or empty field. Then give `cell_diameter`.

#### Estimate the diameter only

```python
from cellsam3.video import estimate_diameter

est = estimate_diameter(demo, frames, "wholecell")
est.ok, est.d_native, est.n_instances, est.converged, est.reason
```

The full signature is:

```python
estimate_diameter(demo, frames, text_prompt, n_frames=2, verbose=True, *, prepared=False)
```

- The function runs the tracking detector on `n_frames` frames, spread over the movie (the
  first and the last frame included).
- If that fails, it tries one more time on `min(8, T)` frames, when that is more frames than
  the first try used. It records the retry in `trail` and `reason`.
- It does not raise for a failed estimate. It returns a `ScaleEstimate` with `ok=False`.
- `ScaleEstimate` has `d_native` (native pixels, None on failure), `ok`, `n_instances`,
  `converged`, `probe_calls`, `trail` (the search and refine steps), `reason`, `n_frames` and
  `to_dict()`.
- `frames` are raw frames. The function normalizes the selected frames only. `track_video`
  gives it the frames that the tracker will see (`prepared=True`).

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

```python
from cellsam3.video import write_labels_tif, write_overlay

write_labels_tif(result, "labels.tif")             # one (T, H, W) int32 TIFF
write_overlay(frames, result, "overlay.mp4")       # outlines and track ids on the frames
```

- `write_labels_tif(result, path)` writes `result.labels` as one `(T, H, W)` int32 TIFF (zlib,
  axes `TYX`). Use it for analysis tools that read a stack. A CTC mask is uint16; int32 holds
  any id.
- `write_overlay(frames, result, path, fps=8, ids=True)` draws the outline and the id of each
  track on the frames. `frames` are the frames that you tracked. The colour depends on the id
  only. Thus a track keeps its colour, and an id switch shows as a colour switch.
- `write_overlay` writes an `.mp4` when `imageio[ffmpeg]` is installed (the `overlay` extra).
  Otherwise it writes a `.gif` with Pillow, scaled to 1024 px or less on the longest side, and
  prints why. It returns the path that it wrote.

#### Host memory

`result.labels` holds the full volume in host memory. For example, 1000 frames of 1024 x 1024
need approximately 4 GB as int32. The CLI has the same cost.

For GPU memory, read [Which GPU do I need](#which-gpu-do-i-need).

## Command line

The package installs one command, `cellsam3`. It has four subcommands.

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

This `--diameter` takes a number only. Without it, the command segments at the native scale. To
estimate the diameter of an image, use `segment(..., cell_diameter="auto")` in Python.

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
| `--diameter` | median cell diameter in pixels (overrides the preset), or `auto` to estimate it from the frames |
| `--prompt` | `wholecell` or `nuclear` (default: from the dataset name) |
| `--max-num-objects` | tracker object pool |
| `--chunk-frames` | start the tracker again every N frames in every window |
| `--chunk-when-capped` | track a window again in chunks of N frames when its object pool fills |
| `--capped-pool` | object pool for that second pass |
| `--limit-frames` | debug: track only the first N frames |
| `--max-gpu-gib` | GPU memory budget in GiB that the run is fitted to (0 = 95% of device 0) |
| `--no-auto-fit` | keep the config as given; a run predicted above the budget is refused |
| `--offload` | keep the video and the tracker state in host memory; slower, fits a smaller GPU |
| `--work-dir` | not used; accepted for old command lines |
| `--report` | write the config and the run report (JSON) to this path |

The diameter:

- If you omit `--diameter` and a preset applies (`--dataset`, or the name of the parent
  folder), the command uses the diameter of the preset.
- If you omit `--diameter` and no preset applies, the command estimates the diameter from the
  frames.
- `--diameter auto` always estimates the diameter, also when a preset applies.

For data that has no preset, give `--prompt`. Without `--lineage-ckpt`, every track has
parent 0.

The `config` in the `--report` file is the config before the estimate and the GPU fit. The
estimated diameter is in `report.scale`, and the levers that the fitter applied are in
`report.fit.levers`.

### `cellsam3 track-movie`

```bash
cellsam3 track-movie fov1.tiff fov1_out \
    --weights ckpt_final_step03500.pt --backbone-ckpt soup_15_34.pt \
    --tracker-ckpt sam3.1_multiplex.pt --channel 0 --prompt wholecell --overlay
```

The input is one `.tif`, `.tiff` or `.npy` movie. The command reads it with `read_movie`, runs
`track_video` and writes these files:

| file | contents |
|---|---|
| `OUT_DIR/RES/` | the CTC RES folder (`write_ctc`) |
| `OUT_DIR/labels.tif` | the `(T, H, W)` int32 label stack (`write_labels_tif`) |
| `OUT_DIR/report.json` | the run report |
| `OUT_DIR/overlay.mp4` | with `--overlay` only (`write_overlay`); `overlay.gif` without `imageio[ffmpeg]` |

The command takes the weight, tracking and run flags of `cellsam3 track`: `--weights`,
`--backbone-ckpt`, `--tracker-ckpt`, `--lineage-ckpt`, `--lineage-bias`, `--diameter`,
`--max-num-objects`, `--chunk-frames`, `--chunk-when-capped`, `--capped-pool`,
`--limit-frames`, `--max-gpu-gib`, `--no-auto-fit`, `--offload` and `--report`. It has no
`--dataset` and no `--work-dir`. These flags are different or new:

| flag | meaning |
|---|---|
| `--channel` | channel to track; required when the movie has more than one |
| `--prompt` | `wholecell` (default) or `nuclear` |
| `--overlay` | also write `overlay.mp4` (`overlay.gif` without `imageio[ffmpeg]`) |
| `--fps` | overlay frame rate, default 8 |

- A movie has no preset. Without `--diameter`, or with `--diameter auto`, the command
  estimates the diameter from the frames.
- The command reads the movie before it loads the model. Thus a missing `--channel` fails at
  once.
- There is no time-axis flag. To read a 3- or 4-frame stack that tifffile reports as `SYX`,
  use the Python API's `time_axis=` (see [Read a movie](#read-a-movie)).

### `cellsam3 manifest`

```bash
cellsam3 manifest
```

This command prints the pinned model manifest: the source commit, the checkpoint files, their
sizes and their sha256 checksums.

## Which GPU do I need

The run fits itself to the GPU that it runs on. This applies to `track_video`, `cellsam3 track`
and `cellsam3 track-movie`.

### The budget and the estimate

The run tracks the windows one at a time, and it empties the CUDA cache between them. Thus the
GPU peak of a run is the peak of one window. Before tracking, the run predicts that peak and
prints it:

```text
  predicted per-window GPU peak ~<E> GiB (budget <B> GiB)
```

- The budget is `max_gpu_gib` (`--max-gpu-gib`). If it is 0 (the default), the budget is 95% of
  the memory of CUDA device 0.
- The prediction is `BASE_GIB + PEAK_K_GIB x frames per pass x max_num_objects x side^2`.
  `side` is the native window side, which follows from the cell diameter. The constants are in
  `cellsam3/video/fit.py`.
- The constants are placeholders until the calibration refits them. Fitted values:
  _(filled by Task 6)_
- The prediction does not include the saving of the offload lever yet.

### The levers, in order

If the prediction is more than the budget, the fitter changes the config. It applies these
levers in this order, and it stops when the prediction fits:

1. A smaller object pool: `max_num_objects` 768 -> 384. `capped_pool` follows, so it is never
   larger than the pool. The pool limits the tracklets that one window can hold. The capped
   re-track (`chunk_when_capped`) stays the safety net for a window that fills its pool.
2. Offload: `offload_video=True` and `offload_state=True`. The video frames and the tracker
   state stay in host memory. The output is the same, but the run is slower. The prediction
   does not include this saving yet. Thus, when lever 1 is not sufficient, lever 3 follows.
3. Chunks: `chunk_frames` = the largest multiple of 8 frames that fits, but not less than 16.
   This sets `chunk_when_capped=0`, because the two settings are exclusive. At a chunk seam,
   identities can switch. Thus chunks are the last lever.
4. If the prediction is still more than the budget at 16 frames, the run continues. It prints
   a warning (`fit: over budget even at chunk 16 ...`) and relies on the out-of-memory retry
   below.

A field that you set is final. The fitter does not change a field that you gave as a keyword
or a CLI flag. It also does not change a field of a `config=` or a preset whose value is not the
default. The fitter skips a lever whose field is final.

The run prints one line for each lever that it applies:

```text
  fit: <field> <old> -> <new> (est <E1> -> <E2> GiB, budget <B> GiB)
```

It stores the record in `report["fit"]`: `budget_gib`, `device`, `estimate_gib_before`,
`estimate_gib_after`, `levers` (each with `field`, `old`, `new` and `estimate_gib`),
`over_budget` and `oom_retries`.

### Out-of-memory retry

The prediction is a model. One window can need more memory than predicted, for example a dense
region. If a window runs out of GPU memory, the run empties the cache and tracks that window
again with half the frames per pass. It prints:

```text
    win <i>: CUDA OOM at <n> frames/pass -> retry at <n/2>
```

- The run halves the frames per pass of a window two times at most, and never to less than 8.
  After that, it raises `RuntimeError`. The message names the levers to set.
- Only the window that ran out of memory gets the extra seams.
- The retries are recorded in `report["fit"]["oom_retries"]`.

### Turn the fitter off

Give `auto_fit=False` (`--no-auto-fit`). The run then uses the config as given. If the
prediction is more than the budget, the run raises `MemoryError` before tracking. The message
lists the options. An out-of-memory error is not caught.

### Measured sizes

On one H200 (141 GB), on 2026-10-23, the macrophage movie `3t3_death_1/fov1` (64 frames of
2867 x 2867, diameter 99.2 px, window side 1250, 16 windows) at the default pool 768, without
chunks or offload, peaked at 34 to 36 GiB per window. The run finished in 9 minutes. See
[docs/examples/macrophages.md](examples/macrophages.md).

| movie | frames per pass | pool | offload | window side | peak per window (GiB) |
|---|---|---|---|---|---|
| _(filled by Task 6)_ | | | | | |

| GPU memory | what the fitter does on the macrophage movie |
|---|---|
| _(filled by Task 6)_ | |

## Verification status

- The detector checkpoint `soup_15_34.pt` loads into the SAM 3.1 image model with no
  missing-key warning. It segments a synthetic image. This is a smoke test only. We did not
  measure accuracy.
- On 2026-10-20 the install steps above ran in a new Python 3.10 venv (torch 2.10.0+cu128,
  SAM 3 at `9f22cb9`, `cellsam3[local]`) on an RTX 6000 Ada. `cellsam3.segment` found 36 of 36
  synthetic discs in a 512 x 512 image and 324 of 324 in a tiled 1536 x 1536 image.
- On 2026-10-23 the folder tracker (`cellsam3 track`) ran with the real weights on one H200
  (141 GB). It tracked the macrophage movie `3t3_death_1/fov1` (64 frames of 2867 x 2867,
  `--diameter 99.2`, window side 1250, 16 windows) at the default pool 768, without chunks or
  offload. The peak was 34 to 36 GiB per window. The run finished in 9 minutes.
- `estimate_diameter` on the seven macrophage movies, against the recorded diameters in
  [docs/examples/macrophages.md](examples/macrophages.md) (gate: each within 10%):
  _(filled by Task 6)_
- Parity of `cellsam3 track` on `3t3_death_1/fov1` (`--diameter 99.2`) with the stored result
  of the training repo (gate: mean matched IoU per frame of 0.95 or more, and the same track
  count within 5%): _(filled by Task 6)_
- The same movie with `--max-gpu-gib 45` and the fitter on (gate: the run completes, and
  `report["fit"]["levers"]` is not empty): _(filled by Task 6)_
- The GPU calibration (the table in [Which GPU do I need](#which-gpu-do-i-need)), with job
  ids: _(filled by Task 6)_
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
