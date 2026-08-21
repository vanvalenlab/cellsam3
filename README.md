# CellSAM3

**CellSAM3** fine-tunes Meta's [SAM 3](https://github.com/facebookresearch/sam3) for **instance
segmentation of cells in microscopy images**. It segments whole cells or nuclei from a text
prompt, at any image size, and ships a single flagship model that scores **0.902 macro F1@0.5**
on the held-out validation set.

This repository is everything needed to *run* the model — the inference API, tiling for large
images, weight download and caching, a CLI, a napari plugin, and a client/server split for
driving a remote GPU — plus the training code that produced it, under
[`cellsam3/training/`](cellsam3/training).

Runs on **NVIDIA (CUDA)**, **Apple Silicon (MPS)** and **CPU**.

> ⚠️ **Pre-release.** The [LICENSE](LICENSE) is not finalized and the public weights are not
> yet hosted. See [Weights](#weights) for how to point this at a checkpoint in the meantime.
> Do not distribute yet.

## License

CellSAM3 is released under the license in [LICENSE](LICENSE). The model is a fine-tune of
Meta's SAM 3, whose license terms flow through to the CellSAM3 weights — see [NOTICE](NOTICE).
Commercial use questions: `vanvalenlab@gmail.com`.

## Install

Needs **Python ≥ 3.11** — but SAM 3's own README asks for **≥ 3.12**, so prefer 3.12 unless you
have a reason not to. Use a fresh environment: SAM 3 pins `numpy<2`, which cascades to
`opencv<4.10`, and dropping that into an existing env tends to break something else.

The short path is the environment file, which pins a known-good combination:

```bash
git clone https://github.com/vanvalenlab/cellsam3-public.git cellsam3
cd cellsam3
conda env create -f environment.yml            # NVIDIA / CUDA 12.8
# on a Mac:
conda env create -f environment-macos.yml      # Apple Silicon / MPS
conda activate cellsam3
```

Edit the three `cu128` strings in `environment.yml` for a different CUDA build. To do it by
hand instead:

```bash
conda create -n cellsam3 python=3.12 -y && conda activate cellsam3

# 1. PyTorch first — match your CUDA (see https://pytorch.org). CUDA 12.x example:
pip install torch --index-url https://download.pytorch.org/whl/cu129
#    on macOS the plain wheel already carries MPS:  pip install torch

# 2. SAM 3 (not on PyPI)
pip install "sam3 @ git+https://github.com/facebookresearch/sam3.git"

# 3. This package. `local` carries torch/opencv and the numpy<2 pin -- i.e. running the
#    model in this process. Omit it on a laptop that only talks to a remote server.
pip install -e ".[local,napari,hf]"      # drop extras you don't need
```

Install torch **before** this package and don't let a later `pip install` replace it — the
build that matches your GPU is not necessarily the one pip would resolve. On a headless
server, omit the `napari` extra entirely and add `server`.

| Extra | What it adds | Who needs it |
| --- | --- | --- |
| *(base)* | numpy, scipy, requests | anyone — enough to drive a remote server |
| `local` | torch, opencv, scikit-image, `numpy<2` | running the model in this process |
| `napari` | napari + Qt | the GUI |
| `hf` | huggingface_hub | downloading weights from HuggingFace |
| `server` | fastapi + uvicorn | running `cellsam3 serve` |
| `train` | accelerate, wandb, torchao, zarr | reproducing the model — see [docs/training.md](docs/training.md) |

Check the install before anything else:

```bash
cellsam3 info
```

That prints your torch/CUDA/MPS status, which device it will pick, whether `sam3` imports, the
weight cache location, and the known models. It is written to work even when torch and sam3 are
missing, so it is safe to run on a half-built environment. **If `sam3` shows `NOT INSTALLED`,
stop and fix that — nothing else here will work.**

## Weights

Weights are resolved by `cellsam3._weights.resolve_weights()`, which accepts four forms. Set
`CELLSAM3_WEIGHTS` once and forget about it, or pass `weights=` explicitly:

| Form | Example |
| --- | --- |
| Local path | `/scratch/experiments/e64/checkpoints/best.pt` |
| HuggingFace | `hf://vanvalenlab/cellsam3/cellsam3_flagship.pt` |
| Direct URL | `https://example.org/cellsam3_flagship.pt` |
| Registry name | `flagship` |

```bash
export CELLSAM3_WEIGHTS=hf://vanvalenlab/cellsam3/cellsam3_flagship.pt
export HF_TOKEN=hf_...          # only while the repo is private
cellsam3 download               # pre-fetch, ~5 GB, cached in <repo>/weights/
```

**Mid-training checkpoints work directly.** `load_model` reads `model_state_dict` and strips any
`module.` prefix, so you can point straight at a live `experiments/<run>/checkpoints/best.pt`
with no export or conversion step. This is the intended way to eyeball a run in progress.
Whether the checkpoint was trained on SAM 3 or SAM 3.1 is detected from the weights themselves —
the two use different necks, and guessing wrong is an unloadable model, so it is not a flag.

**DeepCell is not wired up yet.** The final home for these weights is `users.deepcell.org`,
which is token-gated. `_weights.py` carries the registry fields that backend needs and a stub
(`_fetch_deepcell`) with the call shape sketched out. Switching over is filling in one function
and flipping one `backend` string. See [docs/weights.md](docs/weights.md).

## First run

Do one headless image before opening napari:

```bash
cellsam3 segment some_image.tif --cell-diameter 40
```

This isolates the model from the GUI. If it works, any later napari problem is a GUI problem; if
it fails, you have a stack trace instead of a frozen widget. It prints the cell count and writes
`some_image_labels.tif`.

Set `--cell-diameter` to roughly the mean cell diameter in pixels. It is the single largest
accuracy factor in this model and the most common reason a first run looks bad — see
[Troubleshooting](#troubleshooting).

## Python API

```python
from cellsam3 import get_model, segment, segment_large

model = get_model()                                       # resolves weights + picks a device
labels = segment(model, image, text_prompt="wholecell")   # or "nuclear"
# labels: (H, W) int32 — 0 = background, 1..N = individual cells
```

For a time series rather than a still image, see [Video](#video--segment-and-track-a-time-series)
below.

If you know the approximate cell size, pass it. **This is the single largest accuracy factor in
the model** — it scale-normalizes the way training did (cells → ~80 px), and it is worth far
more than any threshold tuning. On a held-out benchmark, getting the scale right is worth
**+0.13 mSA**; roughly a year of additional training was worth +0.02:

```python
labels = segment(model, image, text_prompt="wholecell", cell_diameter=40)
```

Images past one 1008×1008 tile are segmented tile-by-tile and stitched into a single seamless
instance map — no cell dropped or double-counted across seams (halo tiling with
interior-centroid ownership):

```python
labels = segment_large(model, big_image, text_prompt="wholecell")
```

`segment` routes to the tiled path automatically when needed; call `segment_large` directly when
you want its extra knobs (`halo`, `batch_size`, `discard_border_touching`). See
[docs/tutorials/02_large_images.md](docs/tutorials/02_large_images.md).

### Video — segment and track a time series

`cellsam3.video` runs SAM 3.1's video model over a sequence and keeps cell identities across
it. **The tracking is SAM 3.1's own memory tracker, untouched** — each read window is handed to
`propagate_in_video` and the object ids that come back are the tracker's.

```python
from cellsam3.video import load_video_model, track_video

demo, _ = load_video_model("cellsam3_video.pt")             # one file, nothing else needed
result = track_video(demo, frames, text_prompt="nuclear")   # frames: list of (H, W) arrays

result.labels          # (T, H, W) int32 — id N is the same cell on every frame it appears on
result.tracks          # {track_id: (first_frame, last_frame)}
result.n_tracks
```

**`cellsam3_video.pt` is an assembled checkpoint** carrying both halves of the model: CellSAM3's
detector (trunk, necks, detection head — what a cell *is*) and SAM 3.1's tracker (memory
encoder, memory attention, propagation — what carries identity between frames). CellSAM3
fine-tunes only the first, so the second is Meta's, unmodified.

If you have the two halves separately instead, pass both and they are assembled at load time:

```python
demo, report = load_video_model(cellsam3_weights, base_weights="sam3.1_multiplex.pt")
```

Which form you passed is read from the file, not from an argument.

Either CellSAM3 checkpoint flavour works — SAM 3's Dual neck or SAM 3.1's Tri neck — read from
the weights, not from a flag. `report` says exactly what was loaded and what was left as SAM
3.1 shipped it.

#### Building the assembled file

```bash
python scripts/export_video_weights.py \
    --detector cellsam3_flagship.pt --base sam3.1_multiplex.pt --out cellsam3_video.pt
```

This **builds the model, overlays the detector through the same asserted path the loader uses,
and saves the state dict it ends up with** — rather than merging two files by string prefix,
which produces something that looks right and cannot be checked. It then reloads the result
into a fresh model and compares every tensor, because "it saved" and "it loads back the same"
are different claims. Needs a GPU and `sam3`; run once by whoever publishes the weights.

Redistribution is permitted — SAM License §1.a grants the right to distribute SAM Materials,
§1.b.i requires you do so under the same Agreement and ship a copy of it. The script writes
[licenses/SAM_LICENSE.txt](licenses/SAM_LICENSE.txt) beside its output and exits non-zero if it
cannot find one to write, so that obligation cannot be missed by accident. **Send both files.**

**Scale matters more here than anywhere else, and you cannot fix it after the fact.** SAM 3's
video path resizes every frame to 1008×1008 and takes no diameter argument, so apparent cell
size is pinned by the frame's dimensions — for a whole-frame read the zoom cancels
algebraically and *no* scale factor moves it. A 576×720 frame of 14 px cells arrives at 19 px
against the ~80 px band the model was trained on, and the detector finds nothing at all.
`track_video` sizes a read window to the cells instead, estimating the diameter from a coarse
detector pass. Pass `cell_diameter=` when you know it, and check `result.plan['diameter']`
against a cell you can measure when you don't:

```python
result = track_video(demo, frames, text_prompt="wholecell", cell_diameter=45, verbose=True)
```

Both the scale and the contrast stretch are **frozen for the whole sequence**. Re-deriving
either per frame moves every mask between frames for reasons unrelated to the cells, and that
is precisely the signal a memory tracker keys on.

When the window is smaller than the frame the sequence is tiled, and each tile is a separate
video with its own memory bank — so identity across tile seams is reconciled by overlap
agreement (`cellsam3.video.stitching`), the one part of the pipeline that is not the model. A
sequence that fits in one window never touches it.

See [docs/tutorials/04_video_tracking.ipynb](docs/tutorials/04_video_tracking.ipynb).

### Clicks and boxes

Text answers "find every cell". For "this one, here", prompt SAM 3's interactive branch — which
the CellSAM3 checkpoint carries fine-tuned — with clicks or boxes:

```python
from cellsam3 import InteractiveSession

session = InteractiveSession(model, image)      # embeds once, ~1 s
labels = session.predict(points=[(x, y), ...])  # one cell per click, ~8 ms each
labels = session.predict(boxes=[(x0, y0, x1, y1), ...])
```

Keep the session: embedding is the entire cost, and prompting against a live one is
milliseconds. In napari this is the **Interactive** section — *Add prompt layers*, click cells,
*Segment prompts*. It works over the client/server split too, at ~10 ms per click including the
round trip.

## CLI

```bash
cellsam3 info                                     # environment check
cellsam3 download                                 # pre-fetch weights
cellsam3 segment img.tif -o labels.tif --cell-diameter 40
cellsam3 segment movie.tif -p nuclear             # (T,H,W) stacks handled frame-by-frame
cellsam3 napari img.tif                           # launch the viewer
cellsam3 serve --weights /path/to/checkpoint.pt   # inference server for remote clients
```

## napari

```bash
cellsam3 napari
```

or open napari normally and pick **Plugins → CellSAM3**. Drag in an image or a video, load a
model, hit Segment. Results appear as a Labels layer beside the source.

The widget exposes the weights path (so you can swap checkpoints without restarting), the
device, prompt, cell diameter, thresholds, and the preprocessing toggles. Time series get a
"segment all frames" option and a progress bar; inference runs on a worker thread, so the viewer
stays responsive and long jobs can be cancelled.

Two controls matter more than they look:

- **Channel selectors.** The model reads a fixed 3-channel layout,
  `[0]=empty, [1]=nuclear, [2]=whole-cell`. For multi-channel input, say which channel is which
  — otherwise the stain lands wherever the file happened to store it, and the model quietly
  reads the wrong thing.
- **Training-matched preprocessing** (on by default). Per-channel min-max + CLAHE, reproducing
  the corpus. The model never saw raw microscopy; turning this off feeds it off-distribution
  input.

See [docs/napari.md](docs/napari.md).

### On a remote GPU server

napari is a desktop app and needs a display; the model does not. Four ways to handle that:

- **Client/server mode** — best interactive feel. napari runs natively on your laptop and only
  the `segment()` call crosses the network. See below.
- **`ssh -X`** — works, but gets sluggish once you scrub a video stack.
- **VNC / remote desktop on the server** — noticeably better if the GUI is your main interface.
- **Skip the GUI.** Run `cellsam3 segment` headlessly on the server and open the resulting label
  TIFF in a local napari. No display forwarding, no Qt on the server at all.

#### Client/server

X11 and VNC ship the *interface* over the network, so every pan and scrub is a round-trip. But
only one operation here needs the GPU. Split the program at that line and the viewer stays
local, while the wire carries one image up and one label map down per segmentation:

```bash
# on the GPU box, inside tmux so it outlives your session
pip install -e ".[local,server]"
CUDA_VISIBLE_DEVICES=0 cellsam3 serve --weights /path/to/checkpoint.pt

# on your laptop, in the SAME environment as napari
pip install "cellsam3 @ git+https://github.com/vanvalenlab/cellsam3-public.git"
ssh -f -N -L 8000:localhost:8000 you@gpu-box
curl -s localhost:8000/health        # the one check worth remembering
cellsam3 napari                      # Server: http://localhost:8000   Weights: empty
```

The laptop install is numpy + scipy + requests — no torch, no SAM 3, no checkpoint. The
checkpoint loads **once** and is shared, so a second person's first segmentation is instant
instead of another multi-minute load. `POST /load` swaps the resident checkpoint by name, which
is how you eyeball a training run without copying it anywhere.

The server binds `127.0.0.1` and has no authentication — the SSH tunnel is the access control.
**[docs/server.md](docs/server.md)** has the full walkthrough, the endpoint reference, and a
troubleshooting table of the errors people actually hit.

## Apple Silicon

```bash
conda env create -f environment-macos.yml && conda activate cellsam3
cellsam3 info          # expect: mps available True, device (default) mps
```

Same package, same checkpoint, `device="mps"`. Making that work needed four workarounds for
places where SAM 3 assumes CUDA — the model could not even be *built* without a driver present.
They live in [`cellsam3/_device.py`](cellsam3/_device.py) and are no-ops on CUDA. Costs, limits
and status: **[docs/apple-silicon.md](docs/apple-silicon.md)**.

To check a machine before trusting a result from it — no weights, no download:

```bash
python scripts/check_device_path.py --device mps      # or cuda, or cpu
```

## Layout

```
cellsam3/
  __init__.py          public API — get_model, segment, segment_large, InteractiveSession
  model.py             load / preprocess / forward / NMS / assemble / interactive prompting
  _device.py           device selection + the SAM 3 CUDA workarounds (cuda / mps / cpu)
  _weights.py          weight resolution + caching (local, HF, URL, deepcell stub)
  cli.py               cellsam3 info|download|segment|napari|serve
  server.py            FastAPI inference server
  client.py            RemoteModel — duck-types as the model, over HTTP
  _wire.py             .npy/.npz array serialization for the wire
  napari.yaml          npe2 plugin manifest
  napari_plugin/       the widget
  tiling/              halo tiling + stitching (numpy/scipy only, no torch)
  video/               video inference + tracking — SAM 3.1's memory tracker, windowed
  training/            the training code — not needed to run the model.
                       ALSO EXISTS in the research repo — see docs/REPO_MAP.md.
```

`cellsam3.tiling` depends only on numpy and scipy, so it imports without a GPU or the weights,
and it works with any per-tile predictor — not just this model. The same holds for the geometry,
stitching and frame-preparation half of `cellsam3.video` (`windows`, `stitching`, `frames`); its
model-dependent half (`predictor`, `scale`, `tracker`) is imported lazily, so
`from cellsam3.video import plan_windows` works on a machine with neither torch nor SAM 3.

## Developing

Picking this up to work on rather than to use? Two pages, in this order:

- **[docs/REPO_MAP.md](docs/REPO_MAP.md)** — read first. Much of `cellsam3/training/`,
  `cellsam3/tiling/` and `cellsam3/video/` is a **hand-maintained copy** of code that also
  lives in the research repo (`cellsam3-training`, branch `cleanroom-ctc-tracking`), a
  separate GitHub repository. Which files are shared, which have drifted, how to change one
  safely — and which of this checkout's two remotes to push to.
- **[docs/DEVELOPING.md](docs/DEVELOPING.md)** — how to run the checks
  (`bash scripts/run_checks.sh`), the module layout, and the house style. The short version of
  the style: comments here record **why**, and a comment saying KEEP or DO NOT is load-bearing.

## Tutorials

- [01 — Quickstart](docs/tutorials/01_quickstart.md): load the model, segment one image, visualize.
- [02 — Large images & tiling](docs/tutorials/02_large_images.md): whole-slide / gigapixel inference.
- [03 — End to end](docs/tutorials/03_end_to_end.ipynb): notebook, including the scale section.
- [04 — Video tracking](docs/tutorials/04_video_tracking.ipynb): notebook — segment and track a
  time series, why scale is decisive, and what to check when it goes wrong.

## Results

The shipped flagship model, evaluated with the training protocol (threshold 0.6 + mask-IoU NMS)
on the held-out validation set:

| Model                 | macro F1@0.5 | micro F1 | macro IoU |
| --------------------- | :----------: | :------: | :-------: |
| **CellSAM3 flagship** |  **0.902**   |  0.916   |   0.820   |

## Training

The training code ships under [`cellsam3/training/`](cellsam3/training) and installs with the
`[train]` extra, but reproducing the flagship is cluster- and container-bound (multi-GPU +
Meta's SAM3 + the compiled dataset):

```bash
accelerate launch --num_processes=8 -m cellsam3.training.train \
    --config cellsam3/training/configs/cellsam3_v4_baseline_short.yaml \
    --patches mxfp8,mask_chunk
```

See [docs/training.md](docs/training.md) for the layout, the flagship recipe, and the runtime
constraints.

## Troubleshooting

**`ImportError: CellSAM3 inference requires Meta's SAM3 package on PYTHONPATH`**
`sam3` isn't installed. `cellsam3 info` confirms. Note it is *not* on PyPI — it installs from
GitHub (step 2 of [Install](#install)).

**`RuntimeError: Found no NVIDIA driver on your system`, while *loading* the model**
SAM 3 hardcodes `device="cuda"` in two caches it builds at construction time. `load_model`
works around this (`cellsam3._device.cuda_constructors_redirected`), so seeing it means the
workaround didn't take — most likely those constructors moved in a newer SAM 3. See
[docs/apple-silicon.md](docs/apple-silicon.md).

**`mat1 and mat2 must have the same dtype`, on the first ViT block**
SAM 3's fused ViT-MLP returns bfloat16 while the fp32 checkpoint's `fc2` expects float.
`load_model` patches this automatically (`cellsam3._device.patch_fused_mlp`), so seeing it
means the patch didn't take — most likely `sam3.perflib.fused` moved. That function's docstring
explains the bug and the fix in full.

**Segmentation is far slower than expected, on a machine that has a GPU**
Check what the model is actually on: `next(model.parameters()).device`. SAM 3 only honours the
exact string `"cuda"` when placing the model, so anything else used to leave it on the CPU
silently; `load_model` places it itself now, but a model built by other means may not be.

**Clicks and boxes return meaningless masks**
`load_model` warns (`RuntimeWarning`) when the checkpoint has no weights for the interactive
branch — `strict=False` loading leaves it at its random initialisation. The text-prompted path
is unaffected. Load with `interactive=False` if you don't need clicks.

**Very few or no cells detected**
In order of how often it's the cause:
1. **Cell diameter.** The model was trained with cells normalized to ~80 px. If yours are 20 px
   or 200 px across, the default (no rescale) is working far off-distribution. Fix this before
   touching anything else.
2. **Channel mapping.** Multi-channel images need the nuclear/whole-cell channels identified, or
   they land in `[empty, nuclear, whole-cell]` in file order — a membrane-then-nuclear file is
   then read exactly backwards. Use the napari channel selectors.
3. **Score threshold.** Lower from `0.6` to recover faint cells, at the cost of false positives.
4. **Prompt.** `wholecell` vs `nuclear` — make sure it matches what you're actually staining.

**Thousands of tiny fragments**
Cell diameter set too small, so the image is upscaled and single cells fragment. Also check you
didn't disable preprocessing on raw microscopy.

**Out of memory**
The tiled path is the memory-hungry one. Use `segment_large(..., batch_size=1)`, or a smaller
`halo`. Model load alone is ~5 GB in fp32, so anything under ~12 GB of VRAM will be tight; on a
Mac, 16 GB of unified memory is the floor.

**`numpy` / `opencv` version conflicts**
SAM 3 requires `numpy<2`, which cascades to `opencv<4.10`. This is a hard pin, not a preference.
Use a fresh environment.

**Weight download fails or hangs**
For a private HuggingFace repo, set `HF_TOKEN`. Downloads land in `<repo>/weights/`
(override with `CELLSAM3_CACHE`); a partial transfer leaves a `.part` file that is safe to
delete. Run `cellsam3 download` separately so the ~5 GB fetch isn't happening inside a GUI
callback.

**Model load takes forever**
It's a ~5 GB fp32 checkpoint. Tens of seconds off local disk, considerably longer over NFS —
copy it local if you're reloading often.

## Status

`model.py` was written from an audit of the training repo's inference path, with every SAM 3
call pinned to a source location. It has since been run and fixed against real checkpoints
(preprocessing, `cell_diameter`, the tiled NMS knob, the SAM 3.1 neck, a 7–35× speedup in NMS
and assembly that is bit-identical to what it replaced). It has **not** been re-scored end to
end through this package — confirm macro F1@0.5 reproduces 0.902 before trusting a number that
comes out of it. The MPS backend has not been run on Apple hardware; see
[docs/apple-silicon.md](docs/apple-silicon.md).

## Citation

If you use CellSAM3, please cite it (see [CITATION.cff](CITATION.cff)):

```bibtex
@software{cellsam3,
  title  = {CellSAM3: SAM3 fine-tuned for cell segmentation in microscopy},
  author = {{The Van Valen Lab}},
  year   = {2026},
  url    = {https://github.com/vanvalenlab/cellsam3-public}
}
```
