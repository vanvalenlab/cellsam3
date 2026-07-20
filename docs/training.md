# Training

The training code ships in this repository under
[`cellsam3/training/`](../cellsam3/training) and installs with the `[train]`
extra. It is, however, **cluster- and container-bound**: reproducing the
flagship needs Meta's SAM3, a multi-GPU node, and the compiled dataset. This
page explains the layout and the constraints.

## Install the training extra

```bash
pip install "cellsam3[train] @ git+https://github.com/vanvalenlab/cellsam3-public.git"
# plus Meta's SAM3 (not on PyPI):
pip install "sam3 @ git+https://github.com/facebookresearch/sam3.git"
```

## What you also need (and why it isn't in pip)

- **A multi-GPU node.** The flagship trained on a full 8-GPU node.
- **Meta's SAM3** on `PYTHONPATH`. SAM3 is external and not vendored; the model
  cannot be built or trained without it.
- **A compiled training dataset** (instance-labeled microscopy) built separately
  and held on group storage — not redistributable here.
- **A container** (Apptainer/Singularity) pinning the CUDA/torch/triton stack for
  the target GPUs. The build recipe is [`cellsam3.def`](../cellsam3.def). (The
  lab's SLURM launchers are cluster-specific and not shipped here — drive the
  launcher directly with `accelerate launch`, below.)

## Layout

```
cellsam3/training/
  train.py              THE launcher — the only entry point (one file, every run).
  accelerate_trainer.py The trainer (a library; do not run it directly).
  loss.py               Clamped SAM3 losses (bf16 NaN defense).
  metrics.py            macro F1@0.5 + COCO AP — the single metric implementation.
  evaluate.py           Offline validation / scoring.
  data/                 The loader pipeline as LAYERS (augment, objects, collate,
                        crop) with three interchangeable loaders on top
                        (scaleinv = live, zarr, flat_npy).
  patches/              SAM3 is external and never forked, so every deviation is a
    registry.py           monkeypatch. registry.py owns the set AND the order.
    b300_patch.py         Repoints Triton ptxas; must run before torch is imported.
    fa3_patch.py          FlashAttention-3 (self-gates on hardware).
    perf_bundle.py        Perf patches (~-15% wall-clock).
    freeze_language_patch.py, mxfp8_patch.py, mask_chunk_patch.py, val_nms_patch.py
  configs/              Flat YAML configs (fields documented in configs/README.md).
```

Only the core + flagship-recipe patches ship publicly. The internal
experiment-arm patches (staged unfreeze, presence trim, boundary/clDice, muon,
EMA, DDP diagnostics) are not part of this repository.

## Running a job

The launcher applies the mandatory runtime patches (ptxas fix before torch, a
faked single-process distributed group so SAM3's `all_reduce` losses work even on
one GPU), then the trainer:

```bash
accelerate launch --num_processes=8 -m cellsam3.training.train \
    --config cellsam3/training/configs/cellsam3_v4_baseline_short.yaml \
    --patches mxfp8,mask_chunk
```

An "arm" is a `--patches` flag plus a config — not a new launcher. The registry
imposes the application order and refuses to launch a patch that would silently
no-op.

## The flagship recipe

- SAM3 image model, decoder query bank expanded 200 → 384.
- Input 1008×1008, cells scale-normalized to ~80 px apparent diameter.
- `--patches mxfp8,mask_chunk`; `use_clamped_loss: true` (bf16 NaN defense).
- Operating point: score threshold 0.6 + greedy mask-IoU NMS (the `val_nms` patch
  in eval) → **0.902 macro F1@0.5** on the held-out validation set.

## Note on paths

The training configs and SLURM launchers carry absolute cluster paths
(`/resnick/...`) from the environment they were developed on. Treat them as
templates — point `data_root`, the checkpoint dir, and the container/HF-cache
binds at your own storage before launching.
