# Running CellSAM3 on a Mac

CellSAM3 runs on Apple Silicon through PyTorch's **MPS** (Metal) backend. Same package, same
fp32 checkpoint, one different argument:

```python
from cellsam3 import get_model, segment

model = get_model(device="mps")          # or omit device= and let it pick
labels = segment(model, image, text_prompt="wholecell", cell_diameter=40)
```

or from the shell:

```bash
cellsam3 info                            # expect: mps available True, device (default) mps
cellsam3 segment img.tif --cell-diameter 40
```

There is no separate Mac build, no checkpoint conversion, and no second implementation of the
model to keep in step with the CUDA one. `device="mps"` is the whole feature.

## Install

```bash
conda env create -f environment-macos.yml
conda activate cellsam3
cellsam3 info
```

That file is `environment.yml` minus the CUDA package index — the stock PyPI torch wheel for
macOS already carries the Metal backend, so there is nothing to compile and nothing to match
against a driver version. Doing it by hand:

```bash
conda create -n cellsam3 python=3.12 -y && conda activate cellsam3
pip install torch torchvision
pip install "sam3 @ git+https://github.com/facebookresearch/sam3.git"
pip install einops pycocotools
pip install -e ".[local,napari,hf]"
```

**Apple Silicon only.** On an Intel Mac this installs and runs, but `cellsam3 info` reports
`mps available False` and everything falls to the CPU at minutes per tile. Use the
[client/server split](server.md) instead.

## What it costs

| | 1008×1008 tile | Model load | Memory |
| --- | --- | --- | --- |
| A6000 (CUDA) | ~1 s | tens of seconds | ~5 GB VRAM |
| M-series (MPS) | seconds | tens of seconds | ~5 GB of unified memory |
| CPU | minutes | tens of seconds | ~5 GB RAM |

Treat 16 GB of unified memory as the floor and 32 GB as comfortable: the model alone is ~5 GB
in fp32, and a tiled frame needs working room on top of that. If a Mac is your only local
machine but a GPU box is reachable, the [server split](server.md) beats both — napari stays
native on the laptop and only the `segment()` call crosses the network.

MPS results are **not bit-identical to CUDA's**. The fused ViT-MLP runs in fp32 on Metal rather
than bfloat16 (see below), which is marginally more precise, not less; the difference is far
below the score threshold. Do not expect a label map to match a CUDA one pixel for pixel.

## What had to change to make this work

Upstream SAM 3 is written for CUDA. Three things break a Mac, each at a different moment, and
none of them can be fixed by passing a different argument. All three are handled in
[`cellsam3/_device.py`](../cellsam3/_device.py) and applied by `load_model`:

1. **The model could not be built at all.** `PositionEmbeddingSine.__init__` precomputes its
   cache with `torch.zeros(..., device="cuda")`, and the transformer decoder does the same for
   its coordinate cache. Both run unconditionally while building the image model, so on a
   machine with no NVIDIA driver you get

   ```
   RuntimeError: Found no NVIDIA driver on your system.
   ```

   before a single weight is read. `cuda_constructors_redirected` rewrites the `device=`
   argument for the duration of the build — which also puts those caches on the device the
   model will run on, rather than leaving a CUDA-resident cache to be handed to an MPS forward.

2. **The model silently stayed on the CPU.** SAM 3's placement is `if device == "cuda":
   model = model.cuda()` — an exact string comparison. Pass `"mps"` and nothing raises; the
   model is simply on the CPU, running at CPU speed on a device you did not choose.
   `move_model` places it, and also moves the rotary-embedding tables SAM 3 keeps as plain
   attributes rather than registered buffers (`.to()` does not walk those).

3. **A CUDA-only kernel sat in the hot loop.** Every ViT MLP goes through
   `torch.ops.aten._addmm_activation`, which has CPU and CUDA kernels but no Metal one. Without
   `PYTORCH_ENABLE_MPS_FALLBACK` the forward raises; with it, every activation is copied to the
   CPU and back, 24 times per forward — slower than running the whole model on the CPU.
   `patch_fused_mlp` replaces the fused call with the two-line torch equivalent on MPS, and
   keeps the fused kernel (with a dtype cast) on CUDA and CPU.

4. **Pinned host memory, mid-forward.** `geometry_encoders._encode_boxes` does
   `scale.pin_memory().to(device, non_blocking=True)`. Page-locked memory is allocated by the
   CUDA *host* allocator, so with no driver `pin_memory()` raises — after the 5 GB checkpoint
   has finished loading, on the first image. Pinning only exists to make an async host→device
   copy possible, and on unified memory there is nothing to accelerate, so `patch_pin_memory`
   hands the tensor back unchanged when CUDA is absent.

All four are no-ops on CUDA. The cluster path is untouched.

The fourth one is worth a note on method: the first three were found by reading SAM 3's
source, and the fourth was not — it only showed up by running the whole path on a driverless
machine. If you extend this, run it; do not audit it.

## Status

The MPS path is validated **by construction, by unit tests**
([`tests/test_device.py`](../tests/test_device.py)), **and by running the whole path on a
driverless machine** — build, placement, `segment()` and one interactive click, which is the
same code path a Mac takes minus Metal itself. It has **not been run on Apple hardware**.

If you are the first to run it there, start with:

```bash
python scripts/check_device_path.py --device mps
```

That builds the model with random weights (no checkpoint, no 5 GB download) and runs every
stage, reporting which one fails if any does. It is also the right first move after a SAM 3
upgrade, on any device.

If an operator turns out to be missing from Metal in a future SAM 3 release, set

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

**before** starting Python — torch registers the fallback when it is imported, so setting it
afterwards does nothing. It trades a crash for a slow copy to the CPU and back.

## Not MLX

An MLX port was prototyped and is deliberately not part of this package. MPS gets Apple Silicon
support out of the same source tree as CUDA: one model definition, one checkpoint format, one
set of numerics to reason about. A second backend would have to be kept in step with every
change to `model.py` forever, for a speedup that does not change what anyone can do with the
tool.
