# Deploying the latest CellSAM3 model

The image model segments 2D microscopy images. The video model tracks cells over time
and combines detector and tracker masks. Add the lineage checkpoint to identify divisions.

## Requirements

- Linux and a CUDA GPU. The package does not support CPU or MPS.
- PyTorch, built for your CUDA version.
- The SAM 3 package (`sam3`) at commit `9f22cb9` (the SAM 3.1 release). SAM 3 is not on PyPI.
  If you use a source checkout without installing it, set `CELLSAM3_SAM3_PATH` to that checkout.
- The weights, hosted at [`vanvalenlab/cellsam3`](https://huggingface.co/vanvalenlab/cellsam3)
  and downloaded automatically into `~/.cache/cellsam3` (`CELLSAM3_CACHE` overrides), or passed
  as local `.pt` files. `cellsam3 manifest` prints their names, byte sizes and sha256 checksums.
  The code and weights are licensed for non-commercial academic use under the lab’s
  [Modified Apache License](../LICENSE). Meta’s [SAM License](../licenses/SAM_LICENSE.txt)
  also applies to derived weights.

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
uv pip install "cellsam3[local] @ git+https://github.com/vanvalenlab/cellsam3.git"
```

To install from a clone, use an editable install:

```bash
git clone https://github.com/vanvalenlab/cellsam3.git && cd cellsam3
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

To download from Hugging Face Hub, accept the terms on the repository page
and run `hf auth login` (or set `HF_TOKEN`) once before auto-downloading weights.

## Running the CPU test suite

From a source checkout, run:

```bash
uv sync --extra dev
uv run --no-sync pytest
```

The real-checkpoint integration test requires CUDA. Tests for optional GUI and video export
features run when their dependencies are installed.

## Weights

The manifest names three release checkpoints for [`vanvalenlab/cellsam3`](https://huggingface.co/vanvalenlab/cellsam3).
The default aliases download from the immutable Hub commit in each entry’s `hf_revision` field and verify the file’s SHA-256.
Local `.pt` paths always take precedence over remote aliases or `hf://` URIs.

| manifest key | public file | alias | `load_model` | `load_video_model` kwarg | `cellsam3 segment` | `cellsam3 track`, `track-movie` |
|---|---|---|---|---|---|---|
| `image` | `cellsam3.pt` | `"image"` | default `checkpoint` | `backbone=` (optional) | `--checkpoint` (default) | `--backbone-ckpt` (optional) |
| `weights` | `cellsam3_video.pt` | `"video"` | `checkpoint` | `weights=` (default) | `--checkpoint video` | `--weights` (default) |
| `lineage` (optional) | `cellsam3_lineage.pt` | `"lineage"` | - | `lineage=` | - | `--lineage-ckpt` |
| `sam3_multiplex` (optional) | `sam3.1_multiplex.pt` (from `facebook/sam3.1`) | - | - | `tracker=` (optional) | - | `--tracker-ckpt` (optional) |

- `cellsam3.pt` (3.49 GB) is the primary 55-dataset 2D segmentation model on SAM 3.1's
  Tri neck (1024 queries). `load_model` detects SAM 3.1 Tri-neck checkpoints automatically from
  their state dict and builds `SAM3VLBackboneTri`.
- `cellsam3_video.pt` (3.50 GB) is one assembled file in tracker
  format (keys `detector.*` and `tracker.model.*`): the cell detector paired with
  the fine-tuned SAM 3.1 tracker. Because it already contains all `tracker.*` and `detector.*`
  weights, **no separate `sam3.1_multiplex.pt` (`tracker=` / `--tracker-ckpt`) is needed**.
  `load_model` (`cellsam3 segment`) can also load `cellsam3_video.pt` by mapping its `detector.*`
  keys to the image model. If a combined video checkpoint embeds a `"lineage_bundle"` entry,
  `load_video_model` attaches it automatically.
- `cellsam3_lineage.pt` (107 MB) is the lineage bundle (15
  models). Its `params_key` (`a33373fa51cb`) must agree with the candidate settings of the
  packaged `cellsam3/video/lineage/lineage.json`, checked before the lineage runs.
- `tracker=` (`--tracker-ckpt`) is needed only if you pass a bare image-format detector (such as
  `cellsam3.pt`) as `weights=` and want to pair it with Meta's stock `sam3.1_multiplex.pt`.

The released files hold only the weights (key `model_state_dict`; the lineage bundle holds
its 15 members), with no optimizer or training state, so `torch.load(..., weights_only=True)`
reads them. All byte sizes and full sha256 values are recorded in `cellsam3/deploy_manifest.json` (`cellsam3
manifest`). `cellsam3.resolve_weights()` handles local paths, `hf://<owner>/<repo>/<file>`,
`https://` URLs, and manifest aliases (`"image"`, `"video"`, `"lineage"`), caching downloads in
`~/.cache/cellsam3` (override with `CELLSAM3_CACHE`, or point at local files via
`CELLSAM3_WEIGHTS`, `CELLSAM3_VIDEO_WEIGHTS`, `CELLSAM3_LINEAGE_WEIGHTS`).

## Python API

### Segment an image

```python
import cellsam3

model  = cellsam3.load_model()                                   # cellsam3.pt (or pass a local .pt path)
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
  RGB (`SYX`). To read it as a movie, give `time_axis="S"` (on the CLI, `--time-axis S`). If you
  do not give a channel, the error message for `SYX` tells you to do this.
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
    weights="video",       # cellsam3_video.pt
    lineage="lineage",     # optional: cellsam3_lineage.pt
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
            lineage=None, lineage_config=None, objects=True, df_no_det=None,
            strict_objects=False, points=None, detect=False, verbose=True, **overrides)
```

- `config` is a full `TrackingConfig`. You cannot give both `config` and `preset`.
- The function starts from `config`, from `preset(name)` or from `TrackingConfig()`. Then it
  applies `cell_diameter`, `text_prompt` and `overrides`.
- `overrides` are `TrackingConfig` fields, for example `max_num_objects`, `frame_batch_size`,
  `max_window_side`, `chunk_frames`, `chunk_when_capped`, `capped_pool`, `limit_frames`,
  `max_gpu_gib`, `offload_video`, `offload_state` and `auto_fit`.
- A field that you set is final: the GPU fitter does not change it (see
  [Which GPU do I need](#which-gpu-do-i-need)).
- The run has four stages (see [The four stages](#the-four-stages)). `objects=False` stops
  after the tracking: the result is the tracker labels, and every track has parent 0.
- The lineage stage runs when you give `lineage=` (the lineage bundle) to `track_video`, or when you
  load `demo` with a `lineage` bundle. The `track_video` argument has priority. Without a
  bundle, the result is the detection-fusion objects, and every track has parent 0.
- `lineage_config` is the lineage config: a dict or the path of a JSON file. `None` uses the
  packaged `lineage.json`.
- `df_no_det=True` fuses with empty detection maps (see the stages below). The default
  (`None`) is on without a preset and for `BF-C2DL-HSC` and `BF-C2DL-MuSC`, and off for the
  other presets. `True` or `False` overrides it.
- If the object stages (2 to 4) fail, the run does not lose the tracking. It prints a
  `WARNING: object step failed at stage ...` line and returns the tracker labels (every parent
  0), and `report["objects"]` is `{"mode": "failed", "stage": ..., "error": ...}`. Give
  `strict_objects=True` to raise the error instead.
- The run uses the object pool of the config (`max_num_objects`; a preset can set it). After
  the run, the model gets its initial pool again.
- `points` gives clicks. Then the function tracks only the clicked cells (see
  [Track the cells you click](#track-the-cells-you-click)). With `detect=True`, it also tracks
  the cells that the text prompt finds (see
  [Text tracking plus clicks](#text-tracking-plus-clicks)).

Presets exist for the nine 2D Cell Tracking Challenge sets: `Fluo-N2DL-HeLa`,
`Fluo-N2DH-SIM+`, `Fluo-N2DH-GOWT1`, `PhC-C2DL-PSC`, `DIC-C2DH-HeLa`, `Fluo-C2DL-MSC`,
`PhC-C2DH-U373`, `BF-C2DL-HSC` and `BF-C2DL-MuSC`. For other data, give `text_prompt`. The
function then estimates the diameter, or you give `cell_diameter`.

#### The four stages

1. **Tracking.** The windowed SAM 3.1 tracker gives the tracker labels (TRK). During the
   tracking, the package also records the detections that the detector keeps on each frame of
   each window (`TrackingConfig.save_detections`, on by default). The recording does not
   change the tracks.
2. **Objects.** The detections of the windows become one detection map per frame (DET).
   Terminal-frame admission adds DET objects to the last two frames of TRK (the term stack).
   Plain detection fusion (DF) fuses TRK and DET on every frame.
3. **Lineage.** On the term stack: the division candidates (a hypergraph with image crops),
   the 15 models of the bundle (on the CPU, one thread), and the decode, which selects the
   divisions and makes a legal CTC lineage.
4. **Output.** The hybrid: the DF objects everywhere, and the term objects with the decoded
   lineage at the division sites. The package checks the result with the CTC rules
   (`objects.validate_ctc`). A FATAL problem raises `RuntimeError`.

Stages 2 to 4 are `cellsam3.video.objects_and_lineage(trk, trk_rows, det, raw, bundle=...)`,
for arrays that you already have. Some facts:

- Without a lineage bundle, the output is the plain DF objects, and every parent is 0. On the
  test sequences, this has the same objects and tracks as the hybrid with no division (only
  the label numbers are different), so the package does not run the admission and the
  hybrid then.
- The default lineage decoder uses greedy packing with an event bias of 0.0.
- `df_no_det=True` (`--df-no-det`) gives empty detection maps to the plain DF and the hybrid.
  The admission and the lineage use the real maps. Thus no object that only the detector
  found goes into the output. It is on by default without a preset and for `BF-C2DL-HSC` and
  `BF-C2DL-MuSC` (`--no-df-no-det`, or `df_no_det=False`, turns it off). Without it, on
  macrophage movies the detection-only objects made 3 to 6 times more tracks than the tracker,
  most of them 1 frame long, and the same cell got several labels.
- The object stages need the recorded detections. `objects=True` with
  `save_detections=False` raises `ValueError` before the tracking.
- The click runs (`points`, with or without `detect=True`) do not run stages 2 to 4: the
  detection fusion replaces masks and changes every label, so the map from a clicked cell to
  its labels has no value after it. Their result is the tracker labels, every parent 0.
- `result.report["objects"]` holds the record of the stages (no arrays): the mode
  (`hybrid`, `plain_df`, `skipped` or `failed`), the admission, the DF, the lineage counts, the hybrid
  counts, the CTC check and the times.
- The lineage stage runs on the CPU. It sets torch to one thread (`CELLSAM3_LINEAGE_THREADS`, default
  1) and, when `threadpoolctl` is installed, BLAS to one thread. `cellsam3` (the
  CLI) also sets `MKL_CBWR=AVX2,STRICT` and `DNNL_MAX_CPU_ISA=AVX2` before numpy and torch
  load, so that the CPU numbers are the same on different CPUs. In your own Python
  process, set these two variables before you import numpy if you need that.

#### Recovery during text tracking

SAM 3.1 can raise `No points are provided` during propagation even while cells remain
visible. CellSAM3 retains the masks already emitted for the window and tries to seed a fresh
tracker on subsequent frames. A successful restart increments `result.report["restarts_total"]`.
The new state assigns fresh local track IDs, so check identity continuity around a restart.
If all remaining seeds fail, `result.report["windows_truncated"]` lists the window and the
last frame it emitted. Its later frames contribute no tracker masks.

For forward text tracking, `preserve_conditioning=True` (CLI `--preserve-conditioning`)
can preserve the IDs of cells that shared a conditioning frame with a removed cell. Before
SAM removes the last anchor, CellSAM3 looks for a recent non-input frame with encoded memory
and a nonempty mask for every survivor in the same multiplex bucket. If none qualifies,
SAM uses its usual restart behavior. The option defaults to off. With `detect=True` it
applies only to the text pass. A click-only run requires the option to be off.

When enabled, `result.report["conditioning"]` lists removal events at risk of losing an
anchor, including attempted passes that were later retried. Each record gives the window,
removed owner, surviving object IDs, and previous and new anchor indices. The indices use
the tracker state's frame coordinates (relative to the chunk for a chunked pass).
`new_anchor_local=None` means the existing recovery path was retained.

In a paired L40S diagnostic on Fluo-N2DL-HeLa/01 window 16 (92 frames, release weights),
preserving conditioning reduced restarts from two to zero. All four IDs present at the two
protected removals remained visible five frames later. The detection maps matched on every
frame. The tracker masks changed, with aggregate foreground IoU 0.9697 between the two runs.
Across the full 24-window movie, `track_video` recorded four restarts with defaults
and zero with preservation enabled. Both runs completed every window. No ground
truth was used to score segmentation or identity accuracy in this comparison.

In a separate 49-frame nuclear macrophage movie, three windows selected for prior
restarts and density had three restarts with the default model batch size and zero
with conditioning preservation. Across the three restart boundaries, 64 mask pairs
matched at IoU of at least 0.5 across frames and could be identified in both runs.
All 64 retained their IDs with preservation enabled. With four-frame detector batches,
the same windows had two restarts with preservation off and one with it on.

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
  `max_per_window`, `converged`, `probe_calls`, `trail` (the search and refine steps), `reason`,
  `n_frames` and `to_dict()`.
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
- The object and lineage stages use the raw frames, not the scaled frames: each frame as
  float32 (a 3-D frame is averaged over its last axis), with no normalisation. `cellsam3 track`
  reads the same `t*.tif` files again for this, in the same order as the tracker (name order).
  A folder whose name order is not its frame-number order (for example the unpadded names
  `t1.tif, t2.tif, t10.tif`) causes a `ValueError` before the model loads: zero-pad the
  numbers.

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
need approximately 4 GB as int32. The CLI has the same cost. The object stages hold more
volumes of the same size at the same time: the tracker labels, the detection maps, the raw
frames (float32), the term stack, the plain DF and the hybrid. Plan for approximately five
times the size of `result.labels`.

During the tracking, the recorded detections are a second label store of the same size as the
windows' label stores (the label store guard `max_store_gib` counts both). The windows' label
stores are freed after the assembly; only the detections are kept until the detection maps
are made. The detection maps are assembled into one preallocated volume, frame by frame.

For GPU memory, read [Which GPU do I need](#which-gpu-do-i-need).

### Track the cells you click

You can select the cells to track with clicks (point prompts). Then the tracker tracks only the
clicked cells. It does not track the other cells. To track the other cells too, read
[Text tracking plus clicks](#text-tracking-plus-clicks).

```python
import cellsam3
from cellsam3.video import track_video

points = cellsam3.read_points("clicks.csv")        # (N, 5): cell, frame, y, x, label
result = track_video(demo, frames, points=points, cell_diameter=23.3)
result.labels           # (T, H, W) int32, the clicked cells only
result.prompt_labels    # {cell: [CTC labels]}, in time order
result.report["prompts"]
```

#### The clicks

- `points` is an `(N, 5)` array of `(cell, frame, y, x, label)`, or an `(N, 4)` array without
  `label`. Then `label` is 1.
- `cell` is your id for the cell: an integer of 1 or more. The ids can have gaps, for example
  7 and 70000.
- `frame` is the frame index, from 0. With `limit_frames`, it must be less than `limit_frames`.
- `y` and `x` are the row and the column in native pixels. A fraction is permitted.
- `label` 1 puts the point on the cell. `label` 0 puts the point on the background, near the
  cell.
- On each frame where a cell has clicks, at least one click must have `label` 1. A click with
  `label` 0 only refines the clicks with `label` 1 on the same frame.
- A cell can have more than one click on a frame, and clicks on more than one frame.
- All clicks of a cell on one frame must fit in one window. Clicks that are far apart raise
  `ValueError`, because they cannot be on one cell.
- The function checks each click (the cell id, the frame, the position and the label) before
  it uses the model. A bad click causes a `ValueError` that names the row.
- Two other errors come later, but before the function tracks: no window holds all the clicks
  of a cell on a frame (the error names the cell and the frame), or a window gets more
  clicked cells than its pool (the error names the window). The windows come from the
  diameter. Thus, if the function estimates the diameter, these errors come after the
  estimate, and the estimate uses the GPU.

The CSV file has a header line. The columns are `cell`, `frame`, `y`, `x` and, if necessary,
`label`, in any sequence. Each row must have one value for each column. A row with more or
fewer values causes a `ValueError` that names the line. `cellsam3.read_points(path)` reads the
file. It accepts a UTF-8 file with a byte order mark, as Excel writes it.

```text
cell,frame,y,x,label
1,0,120.5,88,1
1,0,126,95,0
2,40,300,410,1
```

#### The text prompt and the diameter

- The tracker does not use a text prompt for the clicked cells.
- The diameter estimate uses the text detector. Thus `text_prompt` is necessary only when the
  function estimates the diameter. With `cell_diameter` or a preset, you can omit
  `text_prompt`.
- With `detect=True`, the text prompt is always necessary (see
  [Text tracking plus clicks](#text-tracking-plus-clicks)).

#### How the run works

- The function tracks each clicked cell forward, from its first click to the last frame. It
  also tracks the cell backward, from its first click to frame 0. With `detect=True`, it
  tracks the cell forward only (see [Text tracking plus clicks](#text-tracking-plus-clicks)).
- The function decides for each cell and frame (all the clicks of that cell on that frame)
  which windows get them: each window in which all these clicks are at least half a cell
  diameter from a seam. If no window qualifies, the window where the clicks are farthest from
  a seam gets them (a fallback window, listed in the report). If no window holds all the
  clicks, the run stops before it tracks, with an error that names the cell and the frame
  (not the row). The function tracks only the windows that get a click.
- A window has a pool of `max_num_objects` cells. If a window gets more clicked cells, the run
  stops before it tracks, with an error that names the window.
- A cell has the same id in all windows. Thus a cell in two windows is one track.
- The function does not remove a clicked cell for its size. `min_area` and `min_area_canvas`
  do not apply.
- The run uses the same GPU fit and the same out-of-memory retry as a run with a text prompt
  (see [Which GPU do I need](#which-gpu-do-i-need)).

#### The labels

- `result.labels` has the CTC labels 1, 2, 3 and so on, not your cell ids. Use
  `result.prompt_labels` to find the labels of a cell.
- If a cell has no mask on some frames, the function fills a gap of `bridge_max_gap` frames
  (default 8) or less with the last mask. A longer gap stays empty, and the cell gets one more
  label after the gap.
- The function never joins two cells into one track.
- A cell that has no mask on any frame gets `[]`. The run prints a warning for it.
- The object and lineage stages do not run (see [The four stages](#the-four-stages)). The
  result is the tracker labels, and every parent is 0, also when you give a lineage bundle.

#### The report

`result.report["prompts"]` has these fields:

| field | contents |
|---|---|
| `cells`, `clicks` | the number of clicked cells and the number of clicks |
| `windows` | `{window: [cells]}`: each window that got clicks, and its cells |
| `routing_fallback` | the clicks of a cell on a frame that no window held at half a diameter from each seam. Each entry has `cell`, `frame`, `window` (the window that got the clicks) and `seam_distance` |
| `per_cell` | `{cell: {first_click, frames, lost, labels}}`: the frame of the first click, the number of frames with a mask, the losses and the CTC labels in time order |
| `passes` | `{window: [pass]}`: each tracker pass, with `sweep` (`forward` or `reverse`), `segment`, `group_frame`, `cells` and `lost` |

`per_cell[cell]["lost"]` has one entry `{window, sweep, frame}` for each pass that lost the
cell. `frame` is the first frame of that pass on which the cell has no mask. The tracker can
find the cell again later in the same pass. Thus, use `frames` and `labels` to see where the
cell is in the result. In `report.json` the keys of `windows`, `per_cell` and `passes` are
strings, because JSON keys are strings.

#### On the command line

Give `--points FILE.csv` to `cellsam3 track` or `cellsam3 track-movie`:

```bash
cellsam3 track-movie fov1.tiff fov1_out --weights video \
    --channel 0 --diameter 23.3 --points clicks.csv
```

`--prompt` is necessary only when the command estimates the diameter. The command writes the
`prompts` fields in `report.json` (`track-movie`) and in the `--report` file.

#### Text tracking plus clicks

Give `detect=True` with `points` to track all the cells that the text prompt finds, and also the
cells that you click. Use it when the text tracking misses some cells, or when it tracks some
cells badly.

```python
result = track_video(demo, frames, points=points, detect=True, text_prompt="nuclear")
result.labels           # (T, H, W) int32: the text tracks and the clicked cells
result.prompt_labels    # {cell: [CTC labels]}, in time order
result.report["prompts"]["merge"]
```

- `detect=True` needs `points`. Without `points`, the function raises `ValueError`.
- `detect=True` needs a text prompt: `text_prompt`, or a preset. `cell_diameter` does not
  remove this need.
- Without `detect=True`, nothing changes: with `points` the run is click-only, and without
  `points` it is the normal text tracking.

The function first tracks the text prompt as in a run without points, to the final text
labels: it joins the text tracks across short gaps and fills the gaps as in a run without
points. Then it tracks the clicked cells as in click-only mode, but forward only: from the
first click of each cell to the last frame. Then it merges the clicked cells onto the text
labels, one frame at a time. After the merge, the function does not join tracks across gaps.
Thus a text label that no clicked mask touches keeps the same masks as the tracker labels of
a run without points. (A run without points then runs the object stages, which change the
masks and the labels; this mode does not.)

The function does not track a clicked cell backward in this mode. With `detect=True` you
usually click the cells that the text tracking misses, and many of these cells have just
divided. From such a cell, a backward track goes into its mother cell before the division.
Then the merge gives the mother cell the label of the clicked cell. The frames before the
first click come from the text labels. If a text label found the cell on these frames, the
clicked cell can keep them under its label (adoption, see the merge rules). If the text
tracking also misses the cell on these frames, click the cell on an earlier frame.

The merge has these rules:

- A clicked cell and a text label are the same cell on a frame (a match) in one of these
  conditions, in this order:
  1. The text label was the match of the cell on the previous frame, and the clicked mask
     covers at least half of it.
  2. You clicked the cell on this frame, and a positive click point of the cell is on the
     text label. Thus a text mask that is too small for the clicked mask is still the cell.
  3. Their IoU is `stitch_iou` (default 0.5) or more.

  Each clicked cell has one match at most, and each text label is the match of one clicked
  cell at most.
- The clicked mask replaces the text mask of its match. A clicked cell with no match is
  added: the detector did not find it. A text mask that is not a match is not replaced, also
  when it is in the clicked mask, and it can cut the clicked mask (see "Clip" below). To make
  a text mask in the clicked mask the match of the cell, put a click point on it.
- Adoption: the text label that is the first match of a clicked cell gives its frames before
  that match to the clicked cell. This occurs only when that text label ends before the first
  frame of the clicked cell, and only when no other clicked cell replaced that text label
  before. These frames get the label of the clicked cell. Thus a cell that the text tracking
  found before your click stays one track, also when the text tracking joined two parts of the
  cell across a gap. A text label is one unbroken run of frames. Thus it ends before the
  first frame of the clicked cell only when the cell matches it on the first frame of the
  cell. In all other conditions, the text label and the clicked cell are both on a frame
  before the match. On such a frame, the run cannot tell if the text label is the clicked cell
  or an adjacent cell. Then the text label keeps a label of its own on its frames before the
  match, and the clicked cell starts a new label. The report gives the reason (see below).
- Clip: the clicked masks go on top of the other text masks, with one exception. A text mask
  stays where a clicked mask covers at least half of it, when that text label has 3 or more
  frames (from its first to its last frame) and its area is at least a quarter of the size of
  the clicked cell. The size of the clicked cell is the area of its match on that frame or
  half the area of the clicked mask, whichever is larger. Then the clicked mask has grown
  over an adjacent cell, and the clicked mask is clipped. The merge reads the finished text
  labels, so this rule applies from the first frame of a text label. The rule also applies
  to the match of another clicked cell, but only when the clicked cell has a match of its
  own: then the pixels go to the other clicked cell where its clicked mask is, and stay empty
  where it is not. A clicked cell with no match is not clipped on the match of another
  clicked cell, because the text tracking can put two adjacent cells in one text label.
- When the tracker loses a clicked cell and its match continues, the text label continues
  with the label of the clicked cell. This stops when the clicked cell comes back, when the
  text label ends, or when another clicked cell matches the text label. If the text label
  changes to a different cell during this time, the label of the clicked cell goes with it.
- A text label that a clicked cell replaced on some frames gets a new label when it comes
  back.
- After the merge, the run does not join tracks across gaps. Thus it never joins a part that
  the merge cut off (the part of a text label before a clicked cell replaced it, a text label
  that comes back with a new label, a lost clicked cell) to another track. The only join is
  adoption: it joins the part to the clicked cell that matched the text label. If that match
  is wrong, the label of the clicked cell holds one cell before the match and another cell
  after it. A clicked mask can also grow over an adjacent cell (see [Limits](#limits)).
- A gap inside a clicked cell that no text label continues is filled as in click-only mode:
  only when it is `bridge_max_gap` frames (default 8) or less. A longer gap stays empty, and
  the cell gets one more label after the gap. A text label is one unbroken run of frames.
  After the merge, it has a gap only where a clicked mask covered all of it on a frame and did
  not match it. The fill holds the last mask of the text label only on pixels that no other
  label holds. Usually the clicked mask also covers these pixels. Then the fill writes
  nothing, and the text label splits into two labels.
- The object and lineage stages do not run: the result is the merged tracker labels, and
  every parent is 0.

`result.report` has the fields of a run without points (`stitch`, `write`, `windows_*` and
the others) and the `prompts` fields of click-only mode. `report["write"]` is the record of
the last assembly, after the merge: `bridged` is always 0, and `total_conflict_px` counts the
seam conflicts of the click windows. `report["prompts"]["text_write"]` is the record of the
text tracking, the same as `report["write"]` of a run without points.
`report["prompts"]["sweeps"]` is `forward`: the click tracking has no backward sweep, and
`passes` has only `forward` passes. `report["seconds"]["text_assemble"]` is the time to stitch
and assemble the text windows to the text labels, between the two tracking steps;
`report["seconds"]["track"]` does not include it. Each entry of `report["fit"]["oom_retries"]`
also has `path`: `text` (a text window) or `click` (a click window), because a text window and
a click window can have the same number. `per_cell[cell]` also has `adopted_text_track`:
`[first, last]`, the first and the last frame that the cell adopted from a text label, or
`None` (`null` in `report.json`) if the cell adopted no text label. `frames` and `labels`
include the adopted frames. `per_cell[cell]["clipped"]` is the number of times that the merge
clipped the mask of the cell (one for each frame and text label).
`per_cell[cell]["why_not_adopted"]` is `None` if the cell adopted frames. If not, it is one of
these reasons:

| reason | meaning |
|---|---|
| `the cell matched no text label` | no text label was the match of the cell on any frame, for example because the detector did not find the cell |
| `the first matched text label has no frames before the match` | that text label starts on the frame where the cell matched it |
| `the first matched text label does not end before the first frame of the cell` | that text label and the clicked cell are both on a frame before the match |
| `another clicked cell took the first matched text label before` | another clicked cell replaced that text label on an earlier frame |

`report["prompts"]["merge"]` has these fields:

| field | contents |
|---|---|
| `auto_dropped` | the number of times that a clicked mask replaced a text mask (one for each frame and text label) |
| `auto_split` | the number of times that a text label got a new label: after a clicked cell replaced it, or after it continued a lost clicked cell |
| `clipped` | the number of times that a clicked mask was clipped on another cell (one for each frame, clicked cell and text label). `per_cell[cell]["clipped"]` gives the number for each cell |
| `hand_overs` | the number of times that a text label continued a lost clicked cell |
| `handed_over` | `[cells]`: the clicked cells that a text label continued after a loss |
| `cells_added` | the clicked cells that matched no text label on any frame: on no frame did a text mask agree with the clicked mask, or have a positive click point of the cell on it. A text mask in the clicked mask of such a cell is not replaced, and it can cut the clicked mask (see "Clip") |
| `conflict_px` | the number of text-mask pixels that the clicked masks took |

During the merge, the run keeps three label volumes in host memory: the text labels, the
clicked cells and the result. It keeps the text labels from the end of the text tracking,
through all of the click tracking, to the end of the merge. It keeps the click volume from the
end of the click tracking to the end of the merge. Each volume is T x H x W x 4 bytes, for
example 4 GB for 1000 frames of 1024 x 1024. The label store guard (`max_store_gib`) counts
the three volumes.

On the command line, give `--detect` together with `--points`. Without `--points`, the command
stops with a usage error. `cellsam3 track-movie` uses `--prompt wholecell` by default;
`cellsam3 track` takes the prompt from the dataset name or from `--prompt`.

#### Limits

These limits apply to click-only mode and to `detect=True`, except where an item tells you
otherwise.

- A cell that moves out of all windows that got its click is lost. Click it again on a later
  frame, at its new position. With `detect=True`, if a text label matched the cell when it was
  lost, that text label continues it.
- Each window tracks a cell backward only from the cell's first click in that window. When a
  later click goes only to windows that also got an earlier click of the cell, the frames
  between the loss and the later click stay empty. A later click in a new window fills them
  backward. With `detect=True`, there is no backward tracking: a later click does not fill
  the frames before it (a text label can continue the cell there, see the first item), and
  the frames before the first click of a cell have only the text labels. The cell keeps these
  frames under its label only when it adopts the text label that found it there (see
  [Text tracking plus clicks](#text-tracking-plus-clicks)). If it does not adopt that text
  label, the text label keeps a label of its own on these frames, and the cell starts a new
  label.
- A cell that is lost and found again can split into two labels. This occurs when the gap is
  longer than `bridge_max_gap` frames. With `detect=True`, the frames on which a text label
  continues the cell are not part of the gap.
- In click-only mode there are no daughter cells: the tracker starts no new track. The track
  of a clicked cell ends when the cell divides. With `detect=True`, the text tracks find the
  daughter cells as in a run without points. The click runs give no parent links.
- The mask of a clicked cell can grow over an adjacent cell, most often a sister cell soon
  after a division. The ids do not merge, but on those frames one label covers two cells. On
  `Fluo-N2DL-HeLa/01` this occurred for 2 of 35 cells clicked on frame 45 (5 frames), and for
  0 of 43 cells clicked on frame 0. Click the two sisters on the same frame, or use text
  tracking for dense, dividing cells. With `detect=True`, the merge clips the clicked mask
  where it covers half or more of the text label of an adjacent cell. It does not clip when
  that text label has fewer than 3 frames or is smaller than a quarter of the size of the
  clicked cell. Thus in `detect=True` mode too, one label can cover two adjacent cells: when
  the text tracking did not find the adjacent cell on that frame, when its text label is too
  short or too small, or when the clicked mask covers less than half of it.
- The mask that SAM 3.1 makes from a click can be smaller than the cell. On
  `Fluo-N2DL-HeLa/01` with `detect=True`, 2 of 28 clicked cells that the text tracking had
  missed were covered to less than half on their click frame (0.38 and 0.21 of the cell). Put
  more than one positive click on the cell on the same frame.
- With `detect=True`, if the text tracking puts two adjacent cells in one text label and you
  click only one of them, the clicked cell can match that text label. Then the other cell has
  no mask on these frames. Click both cells.
- With `detect=True`, a held mask of the text tracking can stay as a short extra label. The
  text tracking fills a gap in a track with the last mask before the gap. If you click that
  cell and it moves during the gap, the held mask is not the match of the cell on some
  frames. Then it stays beside the clicked cell, and `auto_split` counts its new label.
- The time increases with the number of clicked cells, because the tracker keeps one state for
  each clicked cell.
- A window gets one tracker pass for each different first-click frame of its cells. Clicks on
  the same frame are thus the fastest.
- The labels are renumbered. Use `result.prompt_labels` (or `per_cell[cell]["labels"]` in the
  report) to find your cells.

## Command line

The package installs one command, `cellsam3`. It has four subcommands.

### `cellsam3 segment`

```bash
cellsam3 segment image.tif --diameter auto -o image_labels.tif
```

| flag | meaning |
|---|---|
| `--checkpoint` | local `.pt` path, `hf://` URI, or alias (`image` default -> `cellsam3.pt`; `video` -> `cellsam3_video.pt`) |
| `--diameter` | cell diameter in pixels, or `auto` to estimate from the image; omitted keeps native scale |
| `--prompt` | `wholecell` (default) or `nuclear` |
| `--device` | torch device, default `cuda` |
| `-o`, `--output` | output path |

The input can be a `.npy` file or an image file. The output is an int32 label map. By default
the command writes `IMAGE_labels.npy`. If `-o` ends in `.tif` or `.tiff`, it writes a TIFF.

### `cellsam3 track`

```bash
cellsam3 track DATA/Fluo-N2DL-HeLa/01 DATA/Fluo-N2DL-HeLa/01_RES \
    --weights video --lineage-ckpt lineage --dataset Fluo-N2DL-HeLa
```

The input is a folder of `t*.tif` frames. The output is a CTC RES folder. The command reads the
folder, runs the same code as `track_video` (the four stages) and writes the result with
`write_ctc`.

| flag | meaning |
|---|---|
| `--weights` | assembled video checkpoint (`video` default -> `cellsam3_video.pt`, or local `cellsam3_video.pt`) |
| `--tracker-ckpt` | optional stock `sam3.1_multiplex.pt` (needed only when `--weights` is a bare image-format detector) |
| `--backbone-ckpt` | optional; an image-format checkpoint loaded first (it sets only the query count) |
| `--lineage-ckpt` | `lineage` (`cellsam3_lineage.pt`) or local `cellsam3_lineage.pt`; enables parent links |
| `--lineage-config` | lineage config JSON (default: the packaged `lineage.json`) |
| `--no-objects` | write the tracker labels only: no detection fusion, no lineage |
| `--df-no-det` | fuse with empty detection maps: no object that only the detector found goes into the output. On by default without a preset and for the `BF-C2DL-HSC` and `BF-C2DL-MuSC` presets; `--no-df-no-det` turns it off |
| `--strict-objects` | stop with the error when the object stages fail. Without it, the command prints a warning, writes the tracker labels, exits 0, and the report records `objects.mode = "failed"` with the stage and the error |
| `--dataset` | CTC dataset name that selects a preset. Default: the name of the input folder's parent, if it is a preset name |
| `--diameter` | median cell diameter in pixels (overrides the preset), or `auto` to estimate it from the frames |
| `--prompt` | `wholecell` or `nuclear` (default: from the dataset name) |
| `--max-num-objects` | tracker object pool |
| `--frame-batch-size` | frames per detector and mask postprocessing batch within each tracking pass; text and `--detect` runs consider `(8, 4, 2, 1)` automatically before temporal chunking |
| `--max-window-side` | maximum tracking window side in pixels before rescaling frames to working resolution (default `1008`; `0` keeps native-resolution windows) |
| `--preserve-conditioning` | preserve eligible surviving cell tracks during forward text tracking (opt-in; see [recovery](#recovery-during-text-tracking)) |
| `--chunk-frames` | start the tracker again every N frames in every window |
| `--chunk-when-capped` | track a window again in chunks of N frames when its object pool fills |
| `--capped-pool` | object pool for that second pass |
| `--limit-frames` | debug: track only the first N frames |
| `--max-gpu-gib` | GPU memory budget in GiB that the run is fitted to (0 = 95% of available GPU capacity) |
| `--no-auto-fit` | keep the config as given; a run predicted above the budget is refused |
| `--offload` | keep the video and the tracker state in host memory; slower. It lowered the GPU peak by only 1% (measured) |
| `--points` | CSV file of clicks (`cell,frame,y,x[,label]`); tracks only the clicked cells (see [Track the cells you click](#track-the-cells-you-click)). With `--detect`, it also tracks the cells that the text prompt finds |
| `--detect` | with `--points`: also track every cell that the text prompt finds; the clicked cells replace or add to them (see [Text tracking plus clicks](#text-tracking-plus-clicks)) |
| `--work-dir` | not used; accepted for old command lines |
| `--report` | write the config and the run report (JSON) to this path |

The diameter:

- If you omit `--diameter` and a preset applies (`--dataset`, or the name of the parent
  folder), the command uses the diameter of the preset.
- If you omit `--diameter` and no preset applies, the command estimates the diameter from the
  frames.
- `--diameter auto` always estimates the diameter, also when a preset applies.

For data that has no preset, give `--prompt`. Without `--lineage-ckpt`, the output is the
detection-fusion objects and every track has parent 0.

The command sets `MKL_CBWR=AVX2,STRICT` and `DNNL_MAX_CPU_ISA=AVX2` (if they are not set)
before numpy and torch load for its CPU lineage step. It does not set the thread
counts, because one thread would make the tracking slow.

The `config` in the `--report` file is the config before the estimate and the GPU fit. The
estimated diameter is in `report.scale`, and the levers that the fitter applied are in
`report.fit.levers`.

### `cellsam3 track-movie`

```bash
cellsam3 track-movie fov1.tiff fov1_out \
    --weights video --lineage-ckpt lineage --channel 0 --prompt wholecell --overlay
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
`--backbone-ckpt`, `--tracker-ckpt`, `--lineage-ckpt`, `--lineage-config`, `--no-objects`,
`--df-no-det`, `--no-df-no-det`, `--strict-objects`, `--diameter`,
`--max-num-objects`, `--frame-batch-size`, `--max-window-side`, `--preserve-conditioning`, `--chunk-frames`, `--chunk-when-capped`, `--capped-pool`,
`--limit-frames`, `--max-gpu-gib`, `--no-auto-fit`, `--offload`, `--points`, `--detect` and
`--report`. It has no `--dataset` and no `--work-dir`. These flags are different or new:

| flag | meaning |
|---|---|
| `--channel` | channel to track; required when the movie has more than one |
| `--time-axis` | TIFF axis to read as time (`read_movie(time_axis=)`), for example `S` for a 3- or 4-frame stack that tifffile reports as `SYX` |
| `--prompt` | `wholecell` (default) or `nuclear` |
| `--overlay` | also write `overlay.mp4` (`overlay.gif` without `imageio[ffmpeg]`) |
| `--fps` | overlay frame rate, default 8 |

- A movie has no preset. Without `--diameter`, or with `--diameter auto`, the command
  estimates the diameter from the frames.
- The command reads the movie before it loads the model. Thus a missing `--channel` fails at
  once.
- To read a 3- or 4-frame stack that tifffile reports as `SYX`, give `--time-axis S` (see
  [Read a movie](#read-a-movie)).

### `cellsam3 manifest`

```bash
cellsam3 manifest
```

This command prints the pinned model manifest: the source commit, the checkpoint files, their
sizes and their sha256 checksums.

## Which GPU do I need

### Release image checkpoint

On an NVIDIA L40S with PyTorch 2.8.0+cu129, `cellsam3.pt` segmented the 700 × 1100
HeLa/01 frame `t000.tif` under 8, 12 and 16 GiB CUDA allocator caps and uncapped. Peak memory including loading was 4.55 GiB allocated and 4.72 GiB
reserved. Under each cap, the full label images were identical to the uncapped labels for
normal inference, a dense stress test accepting all 1,024 queries, and automatic
diameter estimation (66, 384 and 79 instances respectively). These are allocator measurements on
one GPU and image. CUDA context and driver memory sit outside these allocator counters.
Use `scripts/verify_image_memory.py` to check the target GPU and workload.

### Full tracking on a smaller GPU

Cell scale and GPU memory are decoupled: keep the measured native `diameter` rather than
shrinking it to save memory. Shrinking `diameter` narrows the field of view and magnifies
the cells above the ~80 px apparent diameter the detector was trained at. Two independent
mechanisms bound window resolution and detector batch memory while preserving apparent cell
scale:

- **Working-resolution rescaling for large cells (`diameter > 80` px):** The native window
  side that puts cells at 80 px is `round(1008 * diameter / 80)` (about 1250 px for a
  99.2 px cell). By default (`max_window_side=1008`, `--max-window-side 1008`), whenever
  that native window side exceeds `1008` px, `track_video` area-downscales working frames by
  `zoom = 1008 / native_side` so cells stay at the trained ~80 px apparent diameter inside
  `<= 1008 × 1008` windows, runs tracking and the object and lineage stages in working
  coordinates, and nearest-neighbour upsamples the final integer labels back to native
  `(H, W)` (`report["plan"]` records `work_zoom` and `native_side`). Use
  `--max-window-side 0` (`max_window_side=0`) to force native-pixel windows. Likewise,
  `estimate_diameter`'s `Prober` area-downsamples crops wider than `1008` px to
  `1008 × 1008` before running the detector and scales mask areas by `(side / 1008)^2` back
  to native pixels².
- **Detector microbatching (`--frame-batch-size`):** Changes how many frames the detector
  grounding and mask postprocessing steps handle together while preserving window geometry,
  apparent cell size, and pass length. On text and `--detect` runs, `fit_config` steps
  `frame_batch_size` across `(8, 4, 2, 1)` automatically before temporal chunking, with no
  92-frame pass-length cutoff.

For a 24 GB-class machine, automatic fitting steps `frame_batch_size` down on text runs, or
you can start explicitly with four frames per detector and mask postprocessing batch.
Explicitly setting `--chunk-frames 0` keeps the fitter from shortening the tracking pass in
advance while retaining per-window OOM retry. Set the checkpoint paths as described in the
README. For a movie of nuclei:

```bash
cellsam3 track-movie movie.tif results --prompt nuclear --diameter auto \
    --frame-batch-size 4 --chunk-frames 0 --lineage-ckpt lineage --strict-objects
```

The equivalent Python overrides to `track_video` are `frame_batch_size=4`,
`chunk_frames=0`, and `strict_objects=True`, with the lineage bundle loaded. A known
diameter in native pixels avoids the scale probe. Explicit `frame_batch_size` and
`max_window_side` settings take precedence over automatic fitting.

The following runs used the video and lineage checkpoints, all 92 HeLa/01
frames, and the preset diameter of 23.3 px. The reference is an uncapped run on an NVIDIA
H200, with 771 tracks and 260 parent links. Matched links are counted after mapping
track IDs one-to-one by the number of matched frames.

| L40S configuration | Peak allocated / reserved (GiB) | Tracks | Matched links / predicted links | Mean matched mask IoU |
|---|---:|---:|---:|---:|
| Uncapped, default batch | 34.36 / 38.95 | 774 | 258 / 264 | 0.9965 |
| 30 GiB cap, automatic chunking | 24.84 / 27.35 | 818 | 218 / 234 | 0.9919 |
| 23 GiB cap, automatic chunking | 22.27 / 22.47 | 897 | 180 / 204 | 0.9911 |
| 23 GiB cap, batches of 4 and full passes | 15.12 / 15.99 | 768 | 254 / 260 | 0.9967 |

These measurements include loading, tracking and any failed attempts. All runs used an
L40S with 44.39 GiB visible to PyTorch. The three capped runs constrain its allocator.
The process used about 7.7 GiB of host RAM for this sequence. Longer movies and larger
fields also need space for the movie, detection maps and output labels on the host.
For the full-pass L40S run, the window with two re-detections peaked at 33.4 GiB.

With automatic diameter, the same 23 GiB L40S command estimated 25.68 px and completed
without an OOM retry in 583 seconds. Peak allocated/reserved memory was
15.32/16.29 GiB. Compared with uncapped L40S automatic diameter, mean matched mask IoU
was 0.9971, with 702 versus 705 tracks and 255 matched parent links out of 258 predicted
and 256 reference links. With the preset diameter, the same command took 737 seconds.
On H200 at a 45 GiB allocator cap, both diameter modes reproduced all 92 decoded
masks and the complete track table of the uncapped H200 run with the same diameter mode. Peak allocated memory was 34.39 GiB with the preset
diameter and 34.47 GiB with automatic diameter.

#### Large cells at their measured diameter

In an L40S benchmark measured at native window resolution (equivalent to
`--max-window-side 0`), the release weights tracked all 64 frames of macrophage movie
`3t3_death_1/fov1` (2867 × 2867 pixels) at a native diameter of 99.2 px. Both L40S runs used
the same 16 native-pixel windows of 1250 × 1250 pixels, with a median of 12 visible objects
per window per frame. Both completed without OOM retries or temporal chunking.

| L40S configuration | Peak allocated / reserved (GiB) | Peak host RAM during tracking and serialization (GiB) | Tracking and serialization time | Final tracks | Parent links |
|---|---:|---:|---:|---:|---:|
| Uncapped, default batch | 36.01 / 38.95 | 44.79 | 620 s | 531 | 0 |
| 23 GiB allocator cap, batches of 4 | 16.81 / 17.71 | 20.71 | 607 s | 506 | 2 |

The CPU object and lineage stages ran separately on the saved tracking outputs.
Each took about 21 minutes and peaked near 14 GiB of host RAM. Across 3,880 matched
instance pairs, mean mask IoU was 0.9814. Counting the 170 unmatched capped and
169 unmatched uncapped instances as zero gave 0.9026. The capped run produced two
daughter links for one division. Ground truth was unavailable for this comparison.

With the default `max_window_side=1008` and the two-regime GPU fitter, full four-stage
tracking (scale probe, tracker, detection fusion, and lineage) was measured on an L40S
under enforced CUDA allocator caps:

| Workload | Native shape & scale | Cap (GiB) | Automatic settings | Peak allocated / reserved (GiB) | Peak host RSS (GiB) | End-to-end time | Output |
|---|---|---:|---|---:|---:|---:|---|
| `3t3_death_1/fov1` (uncapped native windows, `--max-window-side 0`) | 64 × 2867 × 2867, `d = 99.2` px | none | `side = 1250`, default batch | 36.01 / 38.95 | 48.18 | 1573 s | 531 tracks |
| `3t3_death_1/fov1` (default working-resolution cap) | 64 × 2867 × 2867, `d = 99.2` px | 22.0 | `work = 2312²`, `side = 1008`, `batch = 4` | 15.94 / 16.90 | 16.49 | 1069 s | 527 tracks (mean matched IoU 0.8904 over 3,817 pairs) |
| `3t3_death_2/fov1` (dense macrophages, `--diameter auto`) | 64 × 2867 × 2867, `d = 107.4` px (~240 cells/f) | 22.0 | `work = 2136²`, `side = 1008`, `batch = 4`, `chunk = 48` | 17.19 / 17.76 | 16.26 | 1705 s | 1,577 tracks, 6 parent links |
| 2× upscaled `3t3_death_2/fov1` (giant cells, `--diameter auto`) | 16 × 5734 × 5734, `d = 205.2` px | 22.0 | `work = 2235²`, `side = 1008`, `batch = 4` | 13.20 / 14.03 | 13.28 | 455 s | 412 tracks, 2 parent links (uncapped native `side = 2685` exceeded 64 GiB host RAM in window 0) |
| `Fluo-N2DL-HeLa/01` (`--diameter auto`, 16 GB GPU class) | 92 × 700 × 1100, `d = 25.7` px | 16.5 | `side = 324`, `batch = 2`, `chunk = 16` | 13.86 / 15.73 | 7.82 | 568 s | 772 tracks, 222 parent links (mean matched IoU 0.9335 vs uncapped reference) |

On `3t3_death_2/fov1` (2867 × 2867), `Prober(max_side=1008)` reduced `estimate_diameter`
peak allocated GPU memory from 41.12 GiB (`max_side=0`, 16.2 s, `d = 108.0` px) to
11.60 GiB (5.8 s, `d = 106.6` px).

#### Dense macrophage windows

On an L40S with a 23 GiB allocator cap, two runs used the same release weights, measured
diameter and windows as an uncapped reference. One split the movie into shorter passes
with the original fitter. The other used four-frame detector batches and full passes.
The comparison covers tracker outputs before stitching and lineage inference.

| Movie and sample | Measured diameter | Peak allocated GiB, chunked / four-frame batch | Reference ID links retained, chunked / four-frame batch |
|---|---:|---:|---:|
| Nuclear, three windows over 49 frames | 27.5 px | 22.28 / 14.00 | 3,036 / 3,333 of 3,510 |
| Whole cell, one window over 64 frames | 106.7 px | 22.36 / 22.12 | 2,045 / 2,206 of 2,358 |

A reference link joins two consecutive frames containing the same local track ID. It counts
as retained when the same comparison ID matches in both frames at mask IoU of at least 0.5.
The four-frame runs reached 40 and 50 visible objects per window respectively. The nuclear
windows were selected using historical restarts and density, and the whole-cell window for
density. These are comparisons to the uncapped tracker. Biological ground truth was unavailable.

### Tracking memory budget

`track_video`, `cellsam3 track` and `cellsam3 track-movie` fit each run to the GPU it runs
on (`auto_fit=True` by default). The macrophage calibration figures below were measured on an
H200 with an earlier video checkpoint, before the package had the object stages:

- Text and `--detect` runs first step `frame_batch_size` across `(8, 4, 2, 1)` to lower
  detector memory while keeping full-pass track continuity without chunk seams. Temporal
  chunking (`chunk_frames`) is applied only when the pass still exceeds the budget (for
  example on long movies, dense windows where multiplex tracker bucket memory dominates, or
  click-only runs). A smaller `max_num_objects` pool and `--offload` do not lower the peak.
- By default (`max_window_side=1008`), large-cell runs (`diameter > 80` px) downscale
  working frames to keep windows at `<= 1008 × 1008` px, and `estimate_diameter`
  area-downsamples crops wider than `1008` px before running the detector (after a CUDA OOM
  during scale search, larger probes are skipped in favour of smaller crops). Supply a known
  diameter with `--diameter` (`cell_diameter=`) to bypass scale probing.

In the October 2026 H200 calibration of the earlier chunk-only tracker (default 16-frame
detector batch, native-pixel windows, before `1008` px crop downsampling in
`estimate_diameter`):

- The default 16-frame batch needed approximately 36 GiB of free GPU memory for a pass of 32
  to 92 frames, plus approximately 0.02 GiB per frame of one propagation pass.
- A GPU with approximately 40 GiB or more of free memory tracked the 64-frame macrophage
  movie with the default config and no fitter changes (measured on the H200 uncapped and
  capped at 45 GiB; the 40 GB and 80 GB cases below are computed, not measured).
- With chunks of 16 frames (at the 16-frame batch), a window of the macrophage movie peaked
  at 28.3 GiB against the 36.3 GiB formula. On the H200 capped at 30 GiB, the run printed
  that the budget was below the estimate, tried, and completed, with 168 tracks against 139.
- On the H200 capped at 23 GiB without detector microbatching, window 0 ran out of memory at
  16 frames per pass and again at 8 frames per pass, stopping with exit code 1.
- Whole-frame first probes in `estimate_diameter` (before crop downsampling) peaked at 11.5
  to 41.7 GiB across seven macrophage movies: six 2867 × 2867 movies saw 101 to 240 cells
  (19.6 to 41.7 GiB), and one 1945 × 1946 movie (`3t3_death_2/fov3`) saw 82 cells
  (11.5 GiB).

### The budget and the estimate

The run tracks one window at a time and empties the CUDA cache between windows. The
estimate covers one tracking window. Loading and diameter estimation have separate peaks.
The run prints it:

```text
  predicted per-window GPU peak ~<E> GiB (budget <B> GiB)
```

- The budget is `max_gpu_gib` (`--max-gpu-gib`). If it is 0 (the default), the budget is 95%
  of the current CUDA device's free memory plus this process's PyTorch-reserved memory
  (capped at total device memory).
- Per-window peak memory (`estimate_window_gib` in `cellsam3/video/fit.py`) is
  `max(detector_gib, tracker_gib)` over the pass length `frames` (`min(n_frames,
  chunk_frames)` when `chunk_frames > 0`, else `n_frames`) and microbatch `batch`
  (`frame_batch_size`, default `16`):
  - **Detector and postprocessing regime:**
    `11.5 + 1.53125 * batch + upsample_gib + 0.019 * frames` GiB. At the default 16-frame
    batch with `upsample_gib = 0`, this equals `36.0 + 0.019 * frames` GiB (base `23.75`,
    `17.625`, `14.5625`, and `13.03125` GiB at `batch = 8, 4, 2, 1`). When native-pixel
    windows exceed `1008` px (`side > 1008`, for example with `--max-window-side 0`) and
    `objects_per_window` is provided,
    `upsample_gib = batch * objects_per_window * (side^2 - 1008^2) * 8 / 2^30` accounts for
    high-resolution mask upsampling; with the default `max_window_side=1008`, `side <= 1008`
    and `upsample_gib = 0`.
  - **Multiplex tracker regime:**
    `10.6 + 2.4 * buckets + (0.019 + 0.005 * (buckets - 1)) * frames` GiB, where
    `buckets = ceil(objects_per_window / 16)` (minimum `1`, at 16 objects per SAM 3.1
    multiplex bucket; `13.0 + 0.019 * frames` GiB at 1 bucket, and ~22.4 GiB at 4 buckets
    and 64 frames, matching the 22.12 GiB L40S dense macrophage measurement).
    `objects_per_window` is fed automatically from `estimate_diameter`'s `max_per_window`
    when diameter is estimated, or from the busiest window's routed clicks in click-only
    mode (`points` without `detect`); otherwise `objects_per_window` is `None` (`buckets = 1`,
    `upsample_gib = 0`).
- At the default 16-frame batch, 120 calibrated windows measured approximately 35 GiB (33.9
  to 36.9 GiB, plus 0.9 GiB in chunked runs for `BASE_GIB = 36.0`), independent of window
  side (294 to 1250 px), frames per pass (32 to 92), objects in a window (16 to 169), object
  pool (384 or 768) and offload.
- Two windows that lost all their objects and detected them again peaked at 39.7 and
  43.9 GiB. The prediction does not include such spikes; the out-of-memory retry below is
  for them.
- The `0.019` GiB/frame term comes from one long run (`BF-C2DL-HSC/02`, 1764 frames per pass,
  side 243, peaking at 68.4 GiB).

### GPU sizes for the macrophage movie (earlier video checkpoint)

Measured and computed for the earlier chunk-only fitter at the default 16-frame detector
batch (`36.0 + 0.019 * frames`):

| GPU memory | budget (GiB, approximately) | the 64-frame macrophage movie (prediction 37.2 GiB) | source | longest pass without chunks (computed) |
|---|---|---|---|---|
| 24 GB | 22.8 | does not fit: the run stopped at window 0, exit 1 | measured, 23 GiB cap | none |
| 32 GB | 30.1 | the fitter chunks to 16 frames; the run completes, but the result changes | measured, 30 GiB cap | none |
| 40 GB | 38.0 | fits, the fitter changes nothing; give `--diameter` (the estimate of a dense frame can need more) | computed from the estimate | ~105 frames |
| 48 GB | 45.6 | fits, the fitter changes nothing | measured, 45 GiB cap | ~505 frames |
| 80 GB | 75.6 | fits, the fitter changes nothing | computed from the estimate | ~2080 frames |
| 141 GB (H200) | 133.4 | fits, the fitter changes nothing | computed from the estimate (the 64-frame movie also ran on an uncapped H200) | ~5100 frames |

The last column is computed for every row: (budget - 36.0) / 0.019 frames. We did not measure
it. A longer movie is tracked in chunks.

### How the fitter chooses settings

When the predicted per-window peak exceeds the budget, `fit_config` (`cellsam3/video/fit.py`)
applies levers in this order:

1. **Detector microbatch (`frame_batch_size`):** For text and `detect=True` (`--detect`) runs
   where the model exposes grounding and postprocess batch sizes and `frame_batch_size` was
   not set by the user, `fit_config` steps `frame_batch_size` across `(8, 4, 2, 1)` below the
   model's batch size, with no 92-frame cutoff. It selects the largest microbatch whose
   full-pass estimate fits the budget, keeping full-pass track continuity without chunk
   seams; when multiplex tracker bucket count or pass length still requires chunking, it
   lowers `frame_batch_size` so the detector term fits the budget (or down to `1`) before
   chunking. Click-only runs (`points` without `detect`) skip this lever.
2. **Temporal chunks (`chunk_frames`):** If still over budget, `chunk_frames` becomes the
   largest multiple of 8 frames shorter than the pass that fits, down to 16
   (`chunk_when_capped=0`, because the two settings are exclusive). At a chunk seam,
   identities can switch, so the fitter uses the longest chunk that fits.
3. **Over budget at 16 frames (`over_budget=True`):** If the prediction is still above the
   budget at 16 frames (or when user-set fields block chunking), the run continues. Before
   it tracks, it prints this line:

   ```text
     fit: GPU budget <B> GiB is below the <E> GiB estimate even in chunks of 16 frames. The estimate is conservative for short passes (16-frame passes measured 28 GiB). The run will try, and it stops at the first window that does not fit. Short passes can change the tracks across the chunk seams.
   ```

   At the default 16-frame batch, 16-frame passes of the macrophage movie peaked at 28.3 GiB
   rather than 36.3 GiB, so a run near that budget can complete after this line. If a window
   does not fit, the out-of-memory retry below stops the run at that window. Short chunks
   can change tracks across seams (168 tracks against 139 without chunks on the macrophage
   movie).

The fitter does not change the object pool (`max_num_objects`) or offload (`offload_video`,
`offload_state`). The calibration measured that they do not decrease the peak: pool 384 and
pool 768 gave the same peak in 40 of 40 windows, and offload decreased it by only 1.0 to 1.4%.
You can set them yourself.

A field that you set is final. The fitter does not change a field that you gave as a keyword
or a CLI flag. It also does not change a field of a `config=` or a preset whose value is not the
default. Thus the fitter does not change `frame_batch_size` if you set it, and does not chunk
if you set `chunk_frames` or set `chunk_when_capped` to a value that is not 0.

The run prints one line for each field that the fitter changes:

```text
  fit: <field> <old> -> <new> (est <E1> -> <E2> GiB, budget <B> GiB)
```

It stores the record in `report["fit"]`: `budget_gib`, `device`, `estimate_gib_before`,
`estimate_gib_after`, `levers` (each with `field`, `old`, `new` and `estimate_gib`),
`over_budget` and `oom_retries`.

### Out-of-memory retry

The prediction is a model. One window can need more memory than predicted, for example on
re-detection, a locally denser region, or allocator fragmentation. If a window runs out of
GPU memory, the run empties the cache and retries that window in two stages:

1. **Smaller detector microbatches first (text windows):** For text windows (including the
   text pass of `detect=True`) where `frame_batch_size` was not explicitly set by the user
   and the model's current batch size exceeds `1`, the retry keeps the full pass length `n`
   and steps the window's detector microbatch down (`>4 -> 4 -> 1`) before any temporal
   chunking. It prints:

   ```text
       win <i>: CUDA OOM at <n> frames/pass, batch <b> -> retry at batch <b'>
   ```

   and records `{"window": i, "frames_per_pass": n, "frame_batch_size": b'}` in
   `report["fit"]["oom_retries"]`, restoring the model's batch setting after the window
   completes.
2. **Halving `frames_per_pass`:** Once the microbatch reaches `1` (or on click windows, or
   when `frame_batch_size` was explicitly set by the user), a CUDA OOM halves the frames per
   pass of that window at most twice, and never to less than 8. It prints:

   ```text
       win <i>: CUDA OOM at <n> frames/pass -> retry at <n/2>
   ```

   and records `{"window": i, "frames_per_pass": <n/2>}` in `report["fit"]["oom_retries"]`.

- After all retries are exhausted, the run raises `OutOfGPUMemory` (a `RuntimeError`). The
  message gives the estimate for the pass length that failed and the measured peaks (28 GiB
  at 16 frames, 35 GiB at 32 to 92 frames, up to 44 GiB on re-detection).
- Only the window that ran out of memory uses the smaller microbatch or gets the extra seams.
- `cellsam3 track` and `cellsam3 track-movie` then print the traceback and, as the last line,
  `<command>: stopped: <message>`. The exit code is 1.

### Turn the fitter off

Give `auto_fit=False` (`--no-auto-fit`). The run then uses the config as given. If the
prediction is more than the budget, the run raises `GPUBudgetError` (a `MemoryError`) before
tracking. The message lists the options. An out-of-memory error is not caught. On the command
line, both end with one line `<command>: stopped: <message>` and the exit code 1. A
`MemoryError` of host memory is not a GPU stop: it keeps its traceback.

### Measured sizes

One H200 (141 GB), earlier video checkpoint (16-frame detector batch, native-pixel windows):

| movie | frames per pass | pool | offload | window side | windows | peak per window, min / median / max (GiB) |
|---|---|---|---|---|---|---|
| macrophage `3t3_death_1/fov1` (`--diameter 99.2`) | 64 | 768 | no | 1250 | 16 | 33.9 / 35.1 / 35.9 |
| macrophage | 64 | 384 | no | 1250 | 16 | 33.9 / 35.1 / 35.9 |
| macrophage | 32 (chunks) | 768 | no | 1250 | 16 | 35.4 / 36.4 / 36.9 |
| macrophage | 64 | 384 | yes | 1250 | 16 | 33.6 / 34.7 / 35.5 |
| macrophage | 16 (chunks) | 768 | no | 1250 | 16 | 28.1 / 28.3 / 28.4 |
| `Fluo-N2DL-HeLa/02` (`--diameter 23.3`) | 92 | 768 | no | 294 | 24 | 34.1 / 35.1 / 43.9 |
| HeLa | 92 | 384 | no | 294 | 24 | 34.1 / 35.1 / 43.9 |
| HeLa | 32 (chunks) | 768 | no | 294 | 24 | 35.4 / 35.9 / 36.8 |
| HeLa | 92 | 384 | yes | 294 | 24 | 33.6 / 34.5 / 42.9 |

Run time on one H200: the macrophage movie with the default config took 8.5 minutes (the report
total is 506 s: 123 s of tracking on the GPU and 350 s to assemble the 2867 x 2867 label volume
on the host). HeLa/02 took 6.5 minutes.

The same movie (`--diameter 99.2`) on a simulated smaller GPU: the H200 capped with
`torch.cuda.set_per_process_memory_fraction` (`scripts/run_capped.py`, which first checks that
the cap is enforced):

| GPU cap | flags | result |
|---|---|---|
| 45 GiB (a 48 GB card) | `--max-gpu-gib 45` | Completes in 8.3 minutes. The fitter changes nothing (prediction 37.2 GiB): `report["fit"]["levers"]` is empty. Peaks 33.9 to 35.9 GiB. Identical to the uncapped run (139 tracks, all 64 masks identical). |
| 45 GiB | `--max-gpu-gib 45 --no-auto-fit` | Completes. Identical to the uncapped run. |
| 30 GiB | `--max-gpu-gib 30` | The fitter chunks to 16 frames and prints that the budget is below the 36.3 GiB prediction. Every window fits (28.1 to 28.4 GiB, no retry), and the run completes in 9.6 minutes. The chunks change the result: 168 tracks against 139, mean matched IoU 0.88. |
| 30 GiB | `--max-gpu-gib 500 --no-auto-fit` (64 frames per pass) | Window 0 runs out of memory. The last line is `cellsam3.video.run: stopped: CUDA out of memory outside the per-window retry ...`, exit 1. |
| 23 GiB (a 24 GB card) | `--max-gpu-gib 22.8` | The fitter chunks to 16 frames and prints the same line. Window 0 runs out of memory at 16 and at 8 frames per pass. The last line is `cellsam3.video.run: stopped: window 0 ran out of GPU memory at 8 frames per pass. ...`, exit 1. |

Without the cap, chunks of 16 frames peak at the same 28.1 to 28.4 GiB, and the masks are
identical to those of the capped 30 GiB run. Thus the cap does not change the run; the short
pass decreases the peak.

## Release checkpoint verification

On an NVIDIA H200, tracking the 92 frames of Fluo-N2DL-HeLa/01 with the video and lineage
checkpoints gave 771 tracks, 260 parent links and 130 divisions. An earlier run with the same
checkpoints gave the same masks, pixel for pixel, and the same track table.
