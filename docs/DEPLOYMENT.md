# Deploying the latest CellSAM3 model

This package does inference only. It has two modes: segmentation of one image, and tracking of
a movie with lineage. It runs the v6 system (the system of CTC package v6): the graft detector,
the fine-tuned SAM 3.1 tracker, the detection fusion and the P5 lineage. The source code comes
from `vanvalenlab/cellsam3-training` at commit `4b413174` (see `cellsam3/deploy_manifest.json`).
To refresh the code, port it again from a newer commit and update the manifest.

## Requirements

- Linux and a CUDA GPU. The package does not support CPU or MPS.
- PyTorch, built for your CUDA version.
- The SAM 3 package (`sam3`) at commit `9f22cb9` (the SAM 3.1 release). SAM 3 is not on PyPI.
  If you use a source checkout without installing it, set `CELLSAM3_SAM3_PATH` to that checkout.
- The weights, hosted at [`vanvalenlab/cellsam3`](https://huggingface.co/vanvalenlab/cellsam3)
  and downloaded automatically into `~/.cache/cellsam3` (`CELLSAM3_CACHE` overrides), or passed
  as local `.pt` files. `cellsam3 manifest` prints their names, byte sizes and sha256 checksums.
  Meta's SAM License (`licenses/SAM_LICENSE.txt`, see `NOTICE`) applies to the weights.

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
uv pip install "cellsam3[local] @ git+https://github.com/vanvalenlab/cellsam3.git@deploy-v6-system"
```

To install from a clone, use an editable install:

```bash
git clone -b deploy-v6-system https://github.com/vanvalenlab/cellsam3.git && cd cellsam3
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

If `vanvalenlab/cellsam3` is gated on Hugging Face Hub, accept the terms on the repository page
and run `hf auth login` (or set `HF_TOKEN`) once before auto-downloading weights.

## Weights

The manifest names three release checkpoints for [`vanvalenlab/cellsam3`](https://huggingface.co/vanvalenlab/cellsam3).
Local `.pt` paths always take precedence over remote aliases or `hf://` URIs.

| manifest key | public file (`training_file`) | alias | `load_model` | `load_video_model` kwarg | `cellsam3 segment` | `cellsam3 track`, `track-movie` |
|---|---|---|---|---|---|---|
| `image` | `cellsam3.pt` (`soup17.pt`) | `"image"` | default `checkpoint` | `backbone=` (optional) | `--checkpoint` (default) | `--backbone-ckpt` (optional) |
| `weights` | `cellsam3_video.pt` (`ckpt_l140_graft_Ffinal.pt`) | `"video"` | `checkpoint` | `weights=` (default) | `--checkpoint video` | `--weights` (default) |
| `lineage` (optional) | `cellsam3_lineage.pt` (`lineage_p5_final_vis_milp.pt`) | `"lineage"` | - | `lineage=` | - | `--lineage-ckpt` |
| `sam3_multiplex` (optional) | `sam3.1_multiplex.pt` (from `facebook/sam3.1`) | - | - | `tracker=` (optional) | - | `--tracker-ckpt` (optional) |

- `cellsam3.pt` (`soup17.pt`, 3.49 GB) is the primary 55-dataset 2D segmentation model on SAM 3.1's
  Tri neck (1024 queries). `load_model` detects SAM 3.1 Tri-neck checkpoints automatically from
  their state dict and builds `SAM3VLBackboneTri`.
- `cellsam3_video.pt` (`ckpt_l140_graft_Ffinal.pt`, 3.68 GB) is one assembled file in tracker
  format (keys `detector.*` and `tracker.model.*`): the stage-2 detector `F_final` grafted into
  the fine-tuned SAM 3.1 tracker. Because it already contains all `tracker.*` and `detector.*`
  weights, **no separate `sam3.1_multiplex.pt` (`tracker=` / `--tracker-ckpt`) is needed**.
  `load_model` (`cellsam3 segment`) can also load `cellsam3_video.pt` by mapping its `detector.*`
  keys to the image model. If a combined video checkpoint embeds a `"lineage_bundle"` entry,
  `load_video_model` attaches it automatically.
- `cellsam3_lineage.pt` (`lineage_p5_final_vis_milp.pt`, 107 MB) is the P5 lineage bundle (15
  models). Its `params_key` (`a33373fa51cb`) must agree with the candidate settings of the
  packaged `cellsam3/video/lineage/lineage_p5.json`, checked before the lineage runs.
- `tracker=` (`--tracker-ckpt`) is needed only if you pass a bare image-format detector (such as
  `cellsam3.pt`) as `weights=` and want to pair it with Meta's stock `sam3.1_multiplex.pt`.

All byte sizes and full sha256 values are recorded in `cellsam3/deploy_manifest.json` (`cellsam3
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
    weights="video",       # cellsam3_video.pt (or local ckpt_l140_graft_Ffinal.pt)
    lineage="lineage",     # optional: cellsam3_lineage.pt (or local lineage_p5_final_vis_milp.pt)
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
- `overrides` are `TrackingConfig` fields, for example `max_num_objects`, `chunk_frames`,
  `chunk_when_capped`, `capped_pool`, `limit_frames`, `max_gpu_gib`, `offload_video`,
  `offload_state` and `auto_fit`.
- A field that you set is final: the GPU fitter does not change it (see
  [Which GPU do I need](#which-gpu-do-i-need)).
- The run has four stages (see [The four stages](#the-four-stages)). `objects=False` stops
  after the tracking: the result is the tracker labels, and every track has parent 0.
- The lineage stage runs when you give `lineage=` (the P5 bundle) to `track_video`, or when you
  load `demo` with a `lineage` bundle. The `track_video` argument has priority. Without a
  bundle, the result is the detection-fusion objects, and every track has parent 0.
- `lineage_config` is the lineage config: a dict or the path of a JSON file. `None` uses the
  packaged `lineage_p5.json`.
- `df_no_det=True` fuses with empty detection maps (see the stages below). The default
  (`None`) uses the setting of the preset: on for `BF-C2DL-HSC` and `BF-C2DL-MuSC` (as in
  v6), off for the other presets and without a preset. `True` or `False` overrides it.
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
- The decode is greedy. The v6 lineage config has `"solver": "highs"`, and the decode uses the
  MILP solver only for `"milp"`. Thus v6 uses the greedy packer, not the HiGHS MILP that its
  description names. The package keeps this, because it is the behaviour of v6. The decode
  bias is the config's `event_bias` (0.0).
- `df_no_det=True` (`--df-no-det`) gives empty detection maps to the plain DF and the hybrid.
  The admission and the lineage use the real maps. Thus no object that only the detector
  found goes into the output. v6 uses this for `BF-C2DL-HSC` and `BF-C2DL-MuSC`, and these
  two presets turn it on by default (`--no-df-no-det`, or `df_no_det=False`, turns it off).
- The object stages need the recorded detections. `objects=True` with
  `save_detections=False` raises `ValueError` before the tracking.
- The click runs (`points`, with or without `detect=True`) do not run stages 2 to 4: the
  detection fusion replaces masks and changes every label, so the map from a clicked cell to
  its labels has no value after it. Their result is the tracker labels, every parent 0.
- `result.report["objects"]` holds the record of the stages (no arrays): the mode
  (`hybrid`, `plain_df`, `skipped` or `failed`), the admission, the DF, the lineage counts, the hybrid
  counts, the CTC check and the times.
- The lineage stage runs on the CPU. It sets torch to one thread (`P4_BUNDLE_THREADS`, default
  1) and, when `threadpoolctl` is installed, BLAS to one thread, as v6 does. `cellsam3` (the
  CLI) also sets `MKL_CBWR=AVX2,STRICT` and `DNNL_MAX_CPU_ISA=AVX2` before numpy and torch
  load, as v6 does, so that the CPU numbers are the same on different CPUs. In your own Python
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

In a paired L40S diagnostic on Fluo-N2DL-HeLa/01 window 16 (92 frames, v6 weights),
preserving conditioning reduced restarts from two to zero. All four IDs present at the two
protected removals remained visible five frames later. The detection maps matched on every
frame. The tracker masks changed, with aggregate foreground IoU 0.9697 between arms.
Across the full 24-window movie, `track_video` recorded four restarts with defaults
and zero with preservation enabled. Both runs completed every window. No ground
truth was used to score segmentation or identity accuracy in this comparison.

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
| `--weights` | assembled video checkpoint (`video` default -> `cellsam3_video.pt`, or local `ckpt_l140_graft_Ffinal.pt`) |
| `--tracker-ckpt` | optional stock `sam3.1_multiplex.pt` (needed only when `--weights` is a bare image-format detector) |
| `--backbone-ckpt` | optional; an image-format checkpoint loaded first (it sets only the query count) |
| `--lineage-ckpt` | `lineage` (`cellsam3_lineage.pt`) or local `lineage_p5_final_vis_milp.pt`; enables parent links |
| `--lineage-config` | lineage config JSON (default: the packaged `lineage_p5.json`) |
| `--no-objects` | write the tracker labels only: no detection fusion, no lineage |
| `--df-no-det` | fuse with empty detection maps: no object that only the detector found goes into the output. On by default for the `BF-C2DL-HSC` and `BF-C2DL-MuSC` presets (as in v6); `--no-df-no-det` turns it off |
| `--strict-objects` | stop with the error when the object stages fail. Without it, the command prints a warning, writes the tracker labels, exits 0, and the report records `objects.mode = "failed"` with the stage and the error |
| `--dataset` | CTC dataset name that selects a preset. Default: the name of the input folder's parent, if it is a preset name |
| `--diameter` | median cell diameter in pixels (overrides the preset), or `auto` to estimate it from the frames |
| `--prompt` | `wholecell` or `nuclear` (default: from the dataset name) |
| `--max-num-objects` | tracker object pool |
| `--frame-batch-size` | frames per detector and postprocessing batch (default uses the model setting). Smaller batches reduce GPU memory while allowing continuous tracking. |
| `--preserve-conditioning` | preserve eligible surviving cell tracks during forward text tracking (opt-in; see [recovery](#recovery-during-text-tracking)) |
| `--chunk-frames` | start the tracker again every N frames in every window |
| `--chunk-when-capped` | track a window again in chunks of N frames when its object pool fills |
| `--capped-pool` | object pool for that second pass |
| `--limit-frames` | debug: track only the first N frames |
| `--max-gpu-gib` | GPU memory budget in GiB that the run is fitted to by chunking (0 = 95% of available GPU capacity) |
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
before numpy and torch load, as v6 does for its CPU lineage step. It does not set the thread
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
`--max-num-objects`, `--frame-batch-size`, `--preserve-conditioning`, `--chunk-frames`, `--chunk-when-capped`, `--capped-pool`,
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

On an NVIDIA L40S with PyTorch 2.8.0+cu129, `soup17.pt` segmented the 700 × 1100
HeLa/01 frame `t000.tif` under 8, 12 and 16 GiB CUDA allocator caps and uncapped
(job 9049802). Peak memory including loading was 4.55 GiB allocated and 4.72 GiB
reserved. The full label images matched the uncapped pre-change implementation for
normal inference, a dense stress test accepting all 1,024 queries, and automatic
diameter estimation (66, 384 and 79 instances respectively). Batching masks reduced
the dense test's peak from 12.44 GiB allocated. These are allocator measurements on
one GPU and image. CUDA context and driver memory sit outside these allocator counters.
Use `scripts/verify_image_memory.py` to check the target GPU and workload.

### Full v6 tracking on a smaller GPU

Keep the measured cell diameter when tuning memory for a dense field or large cells.
The tracker chooses a native window side near `1008 × diameter / 80` and resizes that
window to 1008 pixels. A 99.2 px cell therefore calls for a roughly 1250 px window.
Shrinking the window by giving a smaller diameter magnifies the cells the detector sees.
`--frame-batch-size` changes how many frames the detector and postprocessor handle
together while preserving both the native field of view and the apparent cell size.

For a 24 GB-class machine, start with four frames per detector and mask postprocessing
batch. Explicitly setting `--chunk-frames 0` keeps the fitter from shortening the
tracking pass in advance. It can still retry an individual window after a CUDA OOM.
Set the checkpoint paths as described in the README. For a movie of nuclei:

```bash
cellsam3 track-movie movie.tif results --prompt nuclear --diameter auto \
    --frame-batch-size 4 --chunk-frames 0 --lineage-ckpt lineage --strict-objects
```

The equivalent Python overrides to `track_video` are `frame_batch_size=4`,
`chunk_frames=0`, and `strict_objects=True`, with the lineage bundle loaded. A known
diameter in native pixels avoids the scale probe. The fitter's historical estimate
does not account for detector batch size.

The following runs used the assembled release graft and P5 bundle, all 92 HeLa/01
frames, and the preset diameter of 23.3 px. The uncapped, pre-change H200 reference
produced 771 tracks and 260 parent links. Matched links are counted after mapping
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
without an OOM retry in 583 seconds (job 9050906). Peak allocated/reserved memory was
15.32/16.29 GiB. Compared with uncapped L40S automatic diameter, mean matched mask IoU
was 0.9971, with 702 versus 705 tracks and 255 matched parent links out of 258 predicted
and 256 reference links. With the preset diameter, the public command took 737 seconds
(job 9050905). The 23 GiB and 30 GiB automatic-chunking rows above are jobs 9049805 and
9049808. Use `scripts/verify_capped.slurm` to repeat the measurements and compare RES
outputs on another sequence.
On H200 at a 45 GiB allocator cap, both diameter modes reproduced all 92 decoded
masks and the complete track table of their respective uncapped pre-change references
(jobs 9049827 and 9049832). Peak allocated memory was 34.39 GiB with the preset
diameter and 34.47 GiB with automatic diameter.

#### Large cells at their measured diameter

On macrophage movie `3t3_death_1/fov1`, the release weights tracked all 64 frames
of 2867 × 2867 pixels at a native diameter of 99.2 px. Both L40S runs used the same
16 windows of 1250 × 1250 pixels, with a median of 12 visible objects per window
per frame. Both completed without OOM retries or temporal chunking.

| L40S configuration | Peak allocated / reserved (GiB) | Peak host RAM during tracking and serialization (GiB) | Tracking and serialization time | Final tracks | Parent links |
|---|---:|---:|---:|---:|---:|
| Uncapped, default batch | 36.01 / 38.95 | 44.79 | 620 s | 531 | 0 |
| 23 GiB allocator cap, batches of 4 | 16.81 / 17.71 | 20.71 | 607 s | 506 | 2 |

The CPU object and lineage stages ran separately on the saved tracking outputs.
Each took about 21 minutes and peaked near 14 GiB of host RAM. Across 3,880 matched
instance pairs, mean mask IoU was 0.9814. Counting the 170 unmatched capped and
169 unmatched reference instances as zero gave 0.9026. The capped run produced two
daughter links for one division. Ground truth was unavailable for this comparison.
Fields with substantially more cells per window still need measurement.

### Tracking memory budget

The run fits itself to the GPU that it runs on. This applies to `track_video`, `cellsam3 track`
and `cellsam3 track-movie`. The fitter uses an October 2026 calibration of the earlier tracker.
The macrophage figures below describe that checkpoint, movie and H200 allocator configuration.

- The default config needs approximately 36 GiB of free GPU memory for a pass of 32 to 92
  frames. Each frame of one propagation pass adds approximately 0.02 GiB.
- The estimate says that a GPU with approximately 40 GiB or more of free memory tracks the
  64-frame macrophage movie with the default config, and that the fitter changes nothing. We
  measured this on the H200 (uncapped and capped at 45 GiB). The 40 GB and 80 GB cases are
  computed, not measured.
- For a long movie on a smaller GPU, chunks are the lever: the fitter makes the pass shorter. A
  smaller object pool and offload do not decrease the peak.
- With chunks of 16 frames, a window of the macrophage movie peaked at only 28.3 GiB. The
  prediction does not know this (it says 36.3 GiB). On the H200 capped at 30 GiB, the run said
  that the budget was too small, tried, and completed. But the chunks changed the result: 168
  tracks against 139.
- A 24 GB GPU did not run the macrophage movie (simulated with the H200 capped at 23 GiB).
  Before tracking, the run printed that the budget was below the estimate. Then window 0 ran
  out of memory at 16 frames per pass and again at 8 frames per pass. The run stopped with
  exit code 1.
- The diameter estimate is not part of the fit. If you do not give a diameter, the estimate
  runs before the tracking, and its first probe is the whole frame. On the seven macrophage
  movies it peaked at 11.5 to 41.7 GiB. Six movies have frames of approximately 2867 x 2867,
  and their first probe saw 101 to 240 cells (19.6 to 41.7 GiB). One movie
  (`3t3_death_2/fov3`) has frames of 1945 x 1946, and its first probe saw 82 cells
  (11.5 GiB). After a CUDA OOM the search skips larger probes and tries smaller crops.
  Supply a known diameter with `--diameter` to bypass this step.

### The budget and the estimate

The run tracks one window at a time and empties the CUDA cache between windows. The
estimate covers one tracking window. Loading and diameter estimation have separate peaks. The run
prints it:

```text
  predicted per-window GPU peak ~<E> GiB (budget <B> GiB)
```

- The budget is `max_gpu_gib` (`--max-gpu-gib`). If it is 0 (the default), the budget is 95% of
  the current CUDA device’s free memory plus this process’s PyTorch-reserved memory.
- The prediction is `BASE_GIB + FRAME_GIB x frames per pass`, with `BASE_GIB = 36.0` and
  `FRAME_GIB = 0.019` (`cellsam3/video/fit.py`). The frames per pass are the frames of the
  movie, or `chunk_frames` if that is smaller.
- The calibration measured a per-window peak of approximately 35 GiB (33.9 to 36.9 GiB in 120
  windows). The peak did not change with the window side (294 to 1250 px), the frames per pass
  (32 to 92), the objects in a window (16 to 169), the object pool (384 or 768) or offload.
- Two windows that lost all their objects and detected them again peaked at 39.7 and 43.9 GiB.
  The prediction does not include such peaks. The out-of-memory retry below is for them.
- The frame term comes from a long run of the training repository: 1764 frames per pass peaked
  at 68.4 GiB.

### Earlier tracker calibration on the macrophage movie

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

### The lever

If the prediction is more than the budget, the fitter changes one setting:

1. Chunks: `chunk_frames` = the largest multiple of 8 frames that fits, but not less than 16.
   This sets `chunk_when_capped=0`, because the two settings are exclusive. At a chunk seam,
   identities can switch. Thus the fitter uses the longest chunk that fits.
2. If the prediction is still more than the budget at 16 frames, the run continues. Before it
   tracks, it prints this line:

   ```text
     fit: GPU budget <B> GiB is below the <E> GiB estimate even in chunks of 16 frames. The estimate is conservative for short passes (16-frame passes measured 28 GiB). The run will try, and it stops at the first window that does not fit. Short passes can change the tracks across the chunk seams.
   ```

   The prediction is pessimistic for chunks this short: at 16 frames per pass, a window of the
   macrophage movie peaked at 28.3 GiB, not 36.3 GiB. Thus a run on a budget between
   approximately 29 and 36 GiB can complete after this line. If a window does not fit, the
   out-of-memory retry below stops the run at that window. The chunk seams can change the
   tracks: on the macrophage movie, 168 tracks against 139 without chunks.

The fitter does not change the object pool (`max_num_objects`) or offload (`offload_video`,
`offload_state`). The calibration measured that they do not decrease the peak: pool 384 and
pool 768 gave the same peak in 40 of 40 windows, and offload decreased it by only 1.0 to 1.4%.
You can set them yourself.

A field that you set is final. The fitter does not change a field that you gave as a keyword
or a CLI flag. It also does not change a field of a `config=` or a preset whose value is not the
default. Thus the fitter does not chunk if you set `chunk_frames`, or if you set
`chunk_when_capped` to a value that is not 0.

The run prints one line for each field that the fitter changes:

```text
  fit: <field> <old> -> <new> (est <E1> -> <E2> GiB, budget <B> GiB)
```

It stores the record in `report["fit"]`: `budget_gib`, `device`, `estimate_gib_before`,
`estimate_gib_after`, `levers` (each with `field`, `old`, `new` and `estimate_gib`),
`over_budget` and `oom_retries`.

### Out-of-memory retry

The prediction is a model. One window can need more memory than predicted, for example a window
that detects its cells again. If a window runs out of GPU memory, the run empties the cache and
tracks that window again with half the frames per pass. It prints:

```text
    win <i>: CUDA OOM at <n> frames/pass -> retry at <n/2>
```

- The run halves the frames per pass of a window two times at most, and never to less than 8.
  After that, it raises `OutOfGPUMemory` (a `RuntimeError`). The message gives the estimate
  for the pass length that failed and the measured peaks (28 GiB at 16 frames, 35 GiB at 32 to
  92 frames, up to 44 GiB for a window that detects its cells again).
- Only the window that ran out of memory gets the extra seams.
- The retries are recorded in `report["fit"]["oom_retries"]`.
- `cellsam3 track` and `cellsam3 track-movie` then print the traceback and, as the last line,
  `<command>: stopped: <message>`. The exit code is 1.

### Turn the fitter off

Give `auto_fit=False` (`--no-auto-fit`). The run then uses the config as given. If the
prediction is more than the budget, the run raises `GPUBudgetError` (a `MemoryError`) before
tracking. The message lists the options. An out-of-memory error is not caught. On the command
line, both end with one line `<command>: stopped: <message>` and the exit code 1. A
`MemoryError` of host memory is not a GPU stop: it keeps its traceback.

### Measured sizes

One H200 (141 GB), 2026-10-23, `scripts/calibrate_gpu.slurm` (jobs 5314795 and 5323475):

| movie | frames per pass | pool | offload | window side | windows | peak per window, min / median / max (GiB) |
|---|---|---|---|---|---|---|
| macrophage `3t3_death_1/fov1` (`--diameter 99.2`) | 64 | 768 | no | 1250 | 16 | 33.9 / 35.1 / 35.9 |
| macrophage | 64 | 384 | no | 1250 | 16 | 33.9 / 35.1 / 35.9 |
| macrophage | 32 (chunks) | 768 | no | 1250 | 16 | 35.4 / 36.4 / 36.9 |
| macrophage | 64 | 384 | yes | 1250 | 16 | 33.6 / 34.7 / 35.5 |
| macrophage (jobs 5329629, 5331885) | 16 (chunks) | 768 | no | 1250 | 16 | 28.1 / 28.3 / 28.4 |
| `Fluo-N2DL-HeLa/02` (`--diameter 23.3`) | 92 | 768 | no | 294 | 24 | 34.1 / 35.1 / 43.9 |
| HeLa | 92 | 384 | no | 294 | 24 | 34.1 / 35.1 / 43.9 |
| HeLa | 32 (chunks) | 768 | no | 294 | 24 | 35.4 / 35.9 / 36.8 |
| HeLa | 92 | 384 | yes | 294 | 24 | 33.6 / 34.5 / 42.9 |

Run time on one H200: the macrophage movie with the default config took 8.5 minutes (the report
total is 506 s: 123 s of tracking on the GPU and 350 s to assemble the 2867 x 2867 label volume
on the host). HeLa/02 took 6.5 minutes.

The same movie (`--diameter 99.2`) on a simulated smaller GPU: the H200 capped with
`torch.cuda.set_per_process_memory_fraction` (`scripts/run_capped.py`, which first checks that
the cap is enforced). Jobs 5329629 and 5331885, code `faa6deb`:

| GPU cap | flags | result |
|---|---|---|
| 45 GiB (a 48 GB card) | `--max-gpu-gib 45` | Completes in 8.3 minutes. The fitter changes nothing (prediction 37.2 GiB): `report["fit"]["levers"]` is empty. Peaks 33.9 to 35.9 GiB. Identical to the 2026-10-06 run (139 tracks, all 64 masks identical). |
| 45 GiB | `--max-gpu-gib 45 --no-auto-fit` | Completes. Identical to the 2026-10-06 run. |
| 30 GiB | `--max-gpu-gib 30` | The fitter chunks to 16 frames and prints that the budget is below the 36.3 GiB prediction. Every window fits (28.1 to 28.4 GiB, no retry), and the run completes in 9.6 minutes. The chunks change the result: 168 tracks against 139, mean matched IoU 0.88. |
| 30 GiB | `--max-gpu-gib 500 --no-auto-fit` (64 frames per pass) | Window 0 runs out of memory. The last line is `cellsam3.video.run: stopped: CUDA out of memory outside the per-window retry ...`, exit 1. |
| 23 GiB (a 24 GB card) | `--max-gpu-gib 22.8` | The fitter chunks to 16 frames and prints the same line. Window 0 runs out of memory at 16 and at 8 frames per pass. The last line is `cellsam3.video.run: stopped: window 0 ran out of GPU memory at 8 frames per pass. ...`, exit 1. |

Without the cap, chunks of 16 frames peak at the same 28.1 to 28.4 GiB, and the masks are
identical to those of the capped 30 GiB run. Thus the cap does not change the run; the short
pass decreases the peak.

## Verification status

### The v6 system (2026-11-29)

- The stages after the tracking (detection maps, admission, plain DF, P5 candidates, the
  bundle, the decode and the hybrid) are ports of the v6 code (`l141_challenge.py` of the
  training repo at `4b413174`). Each stage is compared with the reference code on synthetic
  data (`tests/test_v6_*.py`; they skip when the training repo is not present). The comparison
  requires equal arrays: byte-identical masks and equal track tables, and bit-equal logits in
  one process.
- End to end, `tests/test_v6_pipeline.py` runs the v6 driver (`python -m
  cleanroom.l141_challenge`, a separate process) and `objects_and_lineage` on the same
  synthetic tracker RES, detection windows, raw frames and a bundle of random weights: the
  output masks and `res_track.txt` are byte-identical, with and without `--df-no-det`, with 7
  divisions chosen and 14 parent links in the output.
- The tracker with the detection recording gives the same tracks as without it (stub models,
  `tests/test_v6_detections.py`).
- Verified with the real v6 weights on one H200 (2026-11-29, `scripts/verify_v6_cluster.sh`):
  - `cellsam3 track` on `Fluo-N2DL-HeLa/01` (`ckpt_l140_graft_Ffinal.pt` +
    `lineage_p5_final_vis_milp.pt`, **without** `--tracker-ckpt`) matched the CTC v6 submission
    package across **all 93 / 93 files** (`res_track.txt` byte-identical: 771 tracks, 260 parent
    links, 130 divisions; all 92 `uint16` `700 x 1100` masks pixel-for-pixel identical, 0 pixels
    differing).
  - Intermediate stage audit (`DET maps`, `term stack`, `plain DF`, lineage candidate counts,
    chosen splits/clumps, and hybrid output) matched the v6 intermediates 14 / 14.
  - `cellsam3.load_model` + `cellsam3.segment(..., cell_diameter="auto")` built `SAM3VLBackboneTri`
    with zero missing keys and segmented `Fluo-N2DL-HeLa/01/t000.tif` cleanly on both `cellsam3.pt`
    (`soup17.pt`) and `cellsam3_video.pt` (`ckpt_l140_graft_Ffinal.pt`).
- The items below were measured with the earlier weights (`ckpt_final_step03500.pt` +
  `soup_15_34.pt`), before the object and lineage stages. The tracker code did not change.

### Earlier checks

- The detector checkpoint `soup_15_34.pt` loads into the SAM 3.1 image model with no
  missing-key warning. It segments a synthetic image. This is a smoke test only. We did not
  measure accuracy.
- On 2026-10-20 the install steps above ran in a new Python 3.10 venv (torch 2.10.0+cu128,
  SAM 3 at `9f22cb9`, `cellsam3[local]`) on an RTX 6000 Ada. `cellsam3.segment` found 36 of 36
  synthetic discs in a 512 x 512 image and 324 of 324 in a tiled 1536 x 1536 image.
- On 2026-10-23 the folder tracker (`cellsam3 track`) ran with the real weights on one H200
  (141 GB). It tracked the macrophage movie `3t3_death_1/fov1` (64 frames of 2867 x 2867,
  `--diameter 99.2`, window side 1250, 16 windows) at the default pool 768, without chunks or
  offload. The peak was 33.9 to 35.9 GiB per window. The run took 8.5 minutes.
- `estimate_diameter` on the seven macrophage movies (job 5324408, code `fa96ab6`), against
  the pre-polish reference of the training repo (gate: each within 10%, for the direct call
  and for the path that `track_video` takes): **PASS**. The worst ratio is 0.950
  (`3t3_death_2/fov3`, direct call); on the `track_video` path all seven estimates are equal to
  the reference (ratio 0.9997 to 1.0003; the reference has one decimal). The table is in
  [docs/examples/macrophages.md](examples/macrophages.md). Against the diameters that the
  2026-10-06 run tracked at, the estimates are 0 to 22% larger, because that run also applied a
  density polish, which this package does not have.
- Parity of `cellsam3 track` on `3t3_death_1/fov1` (`--diameter 99.2`) with the stored result
  of the training repo (gate: mean matched IoU per frame of 0.95 or more, and the same track
  count within 5%): **PASS**. Mean matched IoU 1.0000 over 4288 pairs, 139 against 139 tracks,
  64 of 64 frames identical pixel for pixel, `res_track.txt` identical. This is true for the
  calibration run (code `aab8571`, job 5314795) and for a second run at `fa96ab6` (job
  5324408). Both ran on an H200. Bit identity on other GPU types is not expected.
- The same movie with `--max-gpu-gib 45` and the fitter on, on the H200 capped at 45 GiB (gate:
  the run completes and matches the stored result): **PASS** (job 5329629, code `faa6deb`).
  The fitter applied no lever, because the prediction (37.2 GiB) is less than 45 GiB:
  `report["fit"]` has `levers` empty, `over_budget` false and no out-of-memory retry. Mean
  matched IoU 1.0000, 139 against 139 tracks, 64 of 64 frames identical. The run with
  `--no-auto-fit` also passes. Under a 30 GiB cap the run was expected to stop, but it
  completed in chunks of 16 frames (see [Measured sizes](#measured-sizes)); under a 23 GiB cap
  it stopped with one clear last line and exit code 1.
- The GPU calibration (the tables in [Which GPU do I need](#which-gpu-do-i-need)): 8 runs on one
  H200 (jobs 5314795 and 5323475).
- The unit tests use stub models and synthetic data (`tests/`). A parity test compares
  `track_video` and `write_ctc` with saved outputs of the folder tracker before the package
  change (`tests/fixtures/golden_tracking.npz`). These outputs also come from stub models.
- Tracking parity with the training repo is verified on one movie (above). Segmentation parity
  with `public-release` is verified (below).
- SAM 3's batched forward is not independent across images. On four different tiles, one
  batched pass moved single query scores by up to 0.62 against four single passes. So
  `segment` runs one tile per forward pass (`tile_batch_size` only groups the tiles).
- Segmentation parity with `public-release` (`cellsam3/model.py`) was measured on 2026-10-20
  with `soup_15_34.pt`, on crops of a real multiplexed tissue image (HOECHST1, and HOECHST1 +
  CD45). The script is `tests/verify_segment_parity.py`.
  - Single window (1008 px, one channel and two channels): the preprocessed window, all 1024
    query scores, the mask logits and the label maps are identical. So the two-channel layout,
    the CLAHE settings and the paint order agree.
  - `load_model` detects SAM 3.1 Tri-neck checkpoints (`cellsam3.pt` / `soup17.pt`,
    `cellsam3_video.pt` / `ckpt_l140_graft_Ffinal.pt`, `soup_15_34.pt`) and builds
    `SAM3VLBackboneTri`, matching every vision neck tensor with zero missing keys.
  - Tiled (2000 px): 668 against 669 cells. The only cause is paint order. The public release
    paints a tile's masks in query order. `segment` paints the higher score first in both paths,
    as the public release does for one window.
  - The default score threshold is different: 0.5 here and 0.6 in `public-release`. The
    public-release value was tuned for its own flagship model. No threshold was tuned for
    `soup_15_34.pt`. Give `score_threshold=` to change it.
