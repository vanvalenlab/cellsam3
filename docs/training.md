# Training

This public repository ships **inference only**. Training CellSAM3 is
cluster-bound and lives in the Van Valen Lab's internal training repository.

## Why it isn't here

Training requires:

- **Multi-GPU hardware** — the flagship trained on a full node of 8 GPUs.
- **An Apptainer/Singularity container** that vendors Meta's SAM 3 at a pinned
  commit with GPU-specific kernels; the model cannot be trained outside it.
- **A compiled training dataset** (instance-labeled microscopy) held on the
  lab's group storage, not redistributable here.
- **SLURM** job orchestration for multi-day runs.

Publishing that stack as-is would give an outside user a pile of cluster paths
and SLURM scripts they can't run. Instead, this repo exposes the trained model
and a clean inference API.

## The flagship model

- **Architecture:** SAM 3 image model, decoder query bank expanded 200 → 384.
- **Input:** 1008×1008, cells scale-normalized to ~80 px apparent diameter.
- **Objective:** macro F1@0.5 on instance masks.
- **Operating point:** score threshold 0.6 + greedy mask-IoU NMS.
- **Result:** 0.902 macro F1@0.5 on the held-out validation set.

## Reproduction / collaboration

If you need the training code, dataset details, or the experiment campaign log,
contact the Van Valen Lab (`vanvalenlab@gmail.com`). The
[`scripts/export_weights.py`](../scripts/export_weights.py) tool in this repo is
what converts an internal training checkpoint into the weights-only file
published here.
