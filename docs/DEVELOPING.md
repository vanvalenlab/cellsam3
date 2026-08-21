# Developing on CellSAM3

Aimed at someone picking this repository up cold. Start with
[REPO_MAP.md](REPO_MAP.md) — it explains that much of `cellsam3/training/`, `cellsam3/tiling/`
and `cellsam3/video/` exists in a second repository too, which changes how you edit it.

## Run the checks

```bash
bash scripts/run_checks.sh
```

Byte-compile → import every module → `pytest`. On the cluster container it should end with:

```
IMPORT_SUMMARY ok=42 fail=1     # fail = cellsam3.napari_plugin; no napari in the image
68 passed, 3 skipped            # skips = the [napari] and [server] extras
ALL CHECKS PASSED
```

Those two numbers are the contract. Quote both before and after in a PR — a changed *pass*
count is a regression, while a changed *skip* count usually only means a different environment.

The script uses the Apptainer image when it can find one and the active interpreter otherwise,
so a laptop with `pip install -e '.[local,napari,server]'` gets the same three stages with
nothing skipped. On the cluster, submit it rather than running it on a login node:

```bash
sbatch --partition=expansion --cpus-per-task=8 --mem=48G --time=00:30:00 \
       --wrap 'bash scripts/run_checks.sh'
```

## Layout

```
cellsam3/
  __init__.py      The public API. What `from cellsam3 import ...` gives you.
  model.py         Model construction + segment()/segment_large().
  _device.py       cuda | mps | cpu selection, and the SAM 3 non-CUDA workarounds.
  _weights.py      resolve_weights(): local path | hf:// | https:// | registry name -> Path.
  _wire.py         .npy framing for the client/server split.
  cli.py           `cellsam3` entry point (info, download, segment, napari, serve).
  server.py        FastAPI inference server. One model, one lock, requests queue.
  client.py        RemoteModel — duck-types as "the model" for the widget.
  tiling/          Images past one 1008 px tile: plan, predict, stitch.
  video/           Sequences: window plan, SAM 3.1 tracking, cross-window identity.
  napari_plugin/   The docked GUI widget.
  training/        The training code. ALSO LIVES IN THE RESEARCH REPO — see REPO_MAP.md.
```

## House style

The code here explains **why**, not what. That is deliberate and worth keeping: nearly every
comment in this repository marks a place where the obvious thing is wrong, and several mark
bugs that cost real debugging time. Concretely:

- **Do not "clean up" a comment that says KEEP or DO NOT.** They are load-bearing. Three real
  examples: the missing `from __future__ import annotations` in `server.py` and
  `_widget.py` (adding it breaks FastAPI routing and napari's widget injection respectively),
  and the presence-logit clamp in `training/loss.py` (removing it corrupts the language
  embedding table around epoch 8).
- **A deferred import is usually deliberate.** `cli.py` imports `_device` inside a function so
  that `cellsam3 info` still runs on an install with no torch — which is exactly the situation
  where a user needs `info` to work.
- **Report both objectives.** `mSA` and `f1@0.50`, and always name the evaluation set. They
  disagree: `f1@0.50` is nearly blind to boundary quality.

## Making a change that touches `training/`

See [REPO_MAP.md](REPO_MAP.md). Short version: the research repo is where a training change is
developed and benchmarked; port it here by hand, rewrite the imports to package paths, `diff`
the pair, and note the port in both commit messages.
