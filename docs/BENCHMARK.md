# The Cell Tracking Challenge benchmark settings

This page is for users who reproduce the Cell Tracking Challenge (CTC) results, or who want to
know what the extra settings do. **For your own data, you do not need anything on this page.**
Use the settings in [Which settings do I need?](../README.md#which-settings-do-i-need).

## Two layers

The package has two layers:

1. **The model**: the fine-tuned SAM 3.1 detector and video tracker. It finds the cells from a
   text prompt and follows each cell over time. It uses no per-dataset settings except the
   cell diameter, which it measures from the frames.
2. **The benchmark layer**: the per-dataset presets and the object step after the tracking
   (detection fusion, terminal-frame admission, and the hybrid output with the division
   lineage). This layer was made to increase the CTC scores. Its settings were chosen per
   dataset, and they do not always transfer to other data (see
   [The metric trade-off](#the-metric-trade-off)).

Without a preset, the package uses the safe setting of the benchmark layer: the output keeps
the tracker masks and ids (`df_no_det=True`), and the lineage adds the division links when a
lineage bundle is loaded.

## Presets

A preset is a fixed group of settings for one of the nine 2D CTC datasets. Select it with
`track_video(..., preset=NAME)` or `cellsam3 track --dataset NAME`. `cellsam3 track` also
selects it from the name of the input folder's parent (`DATA/Fluo-N2DL-HeLa/01`), and then
prints `preset: NAME`. `cellsam3 track-movie` never uses a preset.

| preset | diameter (px) | prompt | memory settings | `df_no_det` |
|---|---:|---|---|---|
| `Fluo-N2DL-HeLa` | 23.3 | nuclear | standard | off |
| `Fluo-N2DH-SIM+` | 47.0 | nuclear | standard | off |
| `Fluo-N2DH-GOWT1` | 67.6 | nuclear | standard | off |
| `PhC-C2DL-PSC` | 12.0 | wholecell | standard | off |
| `DIC-C2DH-HeLa` | 123.6 | wholecell | standard | off |
| `Fluo-C2DL-MSC` | 98.9 | wholecell | standard | off |
| `PhC-C2DH-U373` | 48.3 | wholecell | standard | off |
| `BF-C2DL-HSC` | 18.3 | wholecell | chunks of 294 frames, host offload | **on** |
| `BF-C2DL-MuSC` | 32.0 | wholecell | chunks of 100 frames, host offload | **on** |

- **Diameter**: a fixed cell diameter in native pixels. Without a preset, the package measures
  it from the frames.
- **Prompt**: from the dataset name: `N2D*` is nuclear, `C2D*` is whole cell.
- **Memory settings**: "standard" is an object pool of 768, with a second pass in chunks of
  441 frames (pool 384) for a window whose pool fills. The two brightfield sets have
  thousands of frames, so they chunk every window and keep the video and the tracker state in
  host memory. These settings change how the run fits in memory, not the method.
- **`df_no_det`**: on for the two brightfield sets only. It was turned on after the runs on
  the challenge sequences of these two sets: with the detection maps, the plain detection
  fusion made up to 160,000 tracks, and `BF-C2DL-MuSC` 02 passed the uint16 label limit of the
  CTC format. The challenge sequences have no public ground truth, so no score was used for
  this choice.

The presets are defined in `cellsam3/video/config.py` (`PRESETS`, `DF_NO_DET_PRESETS`).

## Reproduce a CTC run

```bash
cellsam3 track DATA/Fluo-N2DL-HeLa/01 DATA/Fluo-N2DL-HeLa/01_RES \
    --weights video --lineage-ckpt lineage --dataset Fluo-N2DL-HeLa
```

The same in Python:

```python
from cellsam3.video import load_video_model, track_video, write_ctc

demo = load_video_model(weights="video", lineage="lineage")
result = track_video(demo, frames, preset="Fluo-N2DL-HeLa")
write_ctc(result, "01_RES")
```

## The object step

`track_video` runs four stages:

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

- **Detection fusion** matches each detection to a tracker mask (IoU of 0.5 or more). A matched
  detection replaces the tracker mask and keeps the tracker id. A detection with no match
  becomes a new object, and a tracker mask that a detection covers for the most part is
  dropped for that frame. A tracker id that is absent for one frame starts a new track (CTC
  tracks are contiguous).
- **`df_no_det=True`** (`--df-no-det`) gives empty detection maps to the plain DF and the
  hybrid. The admission and the lineage use the real maps. Thus the output keeps the tracker
  masks and ids, and no object that only the detector found goes into the output. It is on by
  default without a preset and for `BF-C2DL-HSC` and `BF-C2DL-MuSC`. `--no-df-no-det` (or
  `df_no_det=False`) turns it off.
- `objects=False` (`--no-objects`) stops after stage 1: the result is the tracker labels, and
  every parent is 0.
- Without a lineage bundle, the output is the plain DF objects, and every parent is 0. On the
  test sequences, this has the same objects and tracks as the hybrid with no division (only
  the label numbers are different), so the package does not run the admission and the
  hybrid then.
- The default lineage decoder uses greedy packing with an event bias of 0.0.
- The object stages need the recorded detections. `objects=True` with
  `save_detections=False` raises `ValueError` before the tracking.
- The click runs (`points`, with or without `detect=True`) do not run stages 2 to 4: the
  detection fusion replaces masks and changes every label, so the map from a clicked cell to
  its labels has no value after it. Their result is the tracker labels, every parent 0.
- If the object stages fail, the run keeps the tracking: it prints a
  `WARNING: object step failed at stage ...` line and returns the tracker labels.
  `strict_objects=True` (`--strict-objects`) raises the error instead.
- `result.report["objects"]` holds the record of the stages (no arrays): the mode
  (`hybrid`, `plain_df`, `skipped` or `failed`), the admission, the DF, the lineage counts, the
  hybrid counts, the CTC check and the times.
- The lineage stage runs on the CPU. It sets torch to one thread (`CELLSAM3_LINEAGE_THREADS`,
  default 1) and, when `threadpoolctl` is installed, BLAS to one thread. `cellsam3` (the CLI)
  also sets `MKL_CBWR=AVX2,STRICT` and `DNNL_MAX_CPU_ISA=AVX2` before numpy and torch load, so
  that the CPU numbers are the same on different CPUs. In your own Python process, set these
  two variables before you import numpy if you need that.

## The metric trade-off

The CTC tracking score (TRA) mostly counts detections, and an identity break costs little.
Detection fusion finds more cells, so it increases TRA. But it also breaks identities, which
matters when you follow cells over time.

Nine labelled macrophage crops (64 frames each, not part of the CTC data), the same weights,
scored with the same scorer. The values are means over the crops; the counts are sums.

| metric | tracker output (the default without a preset) | detection fusion |
|---|---:|---:|
| TRA | 0.917 | 0.943 |
| DET | 0.919 | 0.951 |
| SEG | 0.724 | 0.731 |
| CT (complete tracks) | 0.251 | 0.070 |
| TF (track fractions) | 0.790 | 0.707 |
| IDF1 | 0.851 | 0.751 |
| HOTA | 0.834 | 0.772 |
| ID switches | 65 | 402 |
| false positives / false negatives | 657 / 404 | 1,120 / 150 |

On the full movie `3t3_death_1/fov1` (64 frames of 2867 x 2867, release weights), the tracker
gave 119 tracks (8% shorter than 5 frames), and detection fusion gave 403 tracks (64% shorter
than 5 frames). The extra tracks were mostly cells that the detector found on some frames only,
and tracker ids that started again after a break of one frame.

For data where each cell must keep one id, report CT, IDF1 or HOTA and the ID switches next to
TRA.
