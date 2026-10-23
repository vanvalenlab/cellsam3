# GPU calibration of the per-window memory estimate (2026-10-23)

Plan Task 6 (`cellsam3/video/fit.py`). Measured on 2026-10-23 (PDT) on one NVIDIA H200
(143771 MiB) of this cluster, in the cluster container `cellsam3_b300.sif` (torch 2.8.0+cu129).
The design is `2026-10-22-easy-use-scale-fit-design.md`; its "Calibration amendment
(2026-10-23)" records the rulings below.

## Result

- **The per-window GPU peak is a fixed floor of about 35 GiB.** 120 windows of 6 runs measured
  33.9 to 36.9 GiB (medians 35.1 to 36.4). The floor does not change with the window side
  (294 to 1250 px), the frames per pass (32 to 92), the objects per window (16 to 169) or the
  object pool (384 or 768).
- **Two re-detection windows spike** (a window that lost all its objects and was re-detected):
  HeLa/02 window 4, 43.9 GiB (42.9 with offload) and window 9, 39.7 GiB (38.6 with offload).
  The estimate does not cover them; the per-window out-of-memory retry exists for such
  windows, and a 48 GB card holds 44 GiB.
- **Only a long pass adds to the floor.** The training repo measured the same quantity (the
  per-window `torch.cuda.max_memory_allocated`) on long passes: BF-C2DL-HSC/02, 1764 frames
  per pass, side 243 -> 68.4 GiB; Fluo-N2DH-GOWT1, 92 frames, side 853 -> ~37 GiB
  (`/home/xwang3/Projects/cellsam3-training/cleanroom/log/01_A26.1-A26.79.md:2728`). With the
  floor: (68.4 - 35) / 1764 = 0.019 GiB per frame of one pass.
- **The shipped estimate** (`fit.py`):

      GiB = BASE_GIB + FRAME_GIB * frames_per_pass,   BASE_GIB = 36.0,  FRAME_GIB = 0.019

  `BASE_GIB` is the floor median (35.1 to 36.4) plus the 0.9 GiB that the chunked arms added.
  It is not the 43.9 GiB spike. The pool, the window side and the offload flags are not in the
  formula. `estimate_window_gib(cfg, n_frames, side)` keeps its signature; `side` is unused
  (every window is resized to the 1008 px model input before the tracker sees it).
- **Levers.**
  - The pool lever (768 -> 384) does not lower the peak: ratio 1.000 in 40 of 40 windows.
  - Offload does not lower it either: ratio 0.990 (macrophage) and 0.986 (HeLa). This is
    inside the 0.97 to 1.03 band of "no lever".
  - Both are removed from the automatic sequence. They stay config fields and CLI flags
    (`--max-num-objects`, `--offload`).
  - Chunking (`chunk_frames`) is the one automatic lever, because only the frames of one pass
    add to the floor.
  - At the measured lengths (64 and 92 frames), chunks of 32 did not lower the peak (ratio
    1.02 to 1.04). They changed the result: fov1 had 148 tracks against 139 unchunked, and
    HeLa/02 had 595 against 587. Thus the fitter pulls the chunk only when the estimate says
    that the pass is too long.
  - The check after the calibration (below) found that 16-frame passes peak at only 28 GiB.

## What ran

| arm | sequence | flags (all with `--max-gpu-gib 500`) | job | code |
|---|---|---|---|---|
| 0 | macrophage `MSK-3t3_death_1/fov1`, 64 frames of 2867 x 2867, `--diameter 99.2 --prompt wholecell` (side 1250, 16 windows) | `--max-num-objects 768 --chunk-when-capped 0` | 5314795_0 | aab8571 |
| 1 | same | `--max-num-objects 384 --chunk-when-capped 0` | 5314795_1 | aab8571 |
| 2 | same | `--max-num-objects 768 --chunk-frames 32` | 5314795_2 | aab8571 |
| 3 | `Fluo-N2DL-HeLa/02`, 92 frames, `--diameter 23.3` (side 294, 24 windows) | `--max-num-objects 768 --chunk-when-capped 0` | 5314795_3 | aab8571 |
| 4 | same | `--max-num-objects 384 --chunk-when-capped 0` | 5314795_4 | aab8571 |
| 5 | same | `--max-num-objects 768 --chunk-frames 32` | 5314795_5 | aab8571 |
| 6 | macrophage, as arm 1 | `--max-num-objects 384 --chunk-when-capped 0 --offload` | 5323475_6 | 4356439 |
| 7 | HeLa/02, as arm 4 | `--max-num-objects 384 --chunk-when-capped 0 --offload` | 5323475_7 | 4356439 |

- Launcher: `scripts/calibrate_gpu.slurm` (`sbatch --array=0-5`, then `--array=6-7` from the
  commit with `--offload`). Logs and reports:
  `/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill/_deploy_calib/logs/calib_<job>_<arm>.out`
  and `_deploy_calib/<tag>.json`.
- The peak of a window is `torch.cuda.max_memory_allocated()`, reset before each window and
  printed as `peak=...GiB` on its line (`cellsam3/video/windowtrack.py`). Allocated, not
  reserved: the allocator can hold more.
- Fit: `.venv/bin/python scripts/calib_fit.py --md <file>` (pure numpy, login node). Its output
  is below, verbatim.
- Run time of arm 0 (the default config, one H200): report total 506 s (tracking 123 s,
  assembly of the 2867 x 2867 label volume 350 s); the job took 8 min 35 s with the model
  build.

## The estimate against the measurements

| arm | frames per pass | measured peak min / median / max (GiB) | new estimate (GiB) |
|---|---|---|---|
| 0, 1 (macrophage, pool 768 / 384) | 64 | 33.9 / 35.1 / 35.9 | 37.2 |
| 2 (macrophage, chunks of 32) | 32 | 35.4 / 36.4 / 36.9 | 36.6 |
| 3, 4 (HeLa, pool 768 / 384) | 92 | 34.1 / 35.1 / 43.9 | 37.7 |
| 5 (HeLa, chunks of 32) | 32 | 35.4 / 35.9 / 36.8 | 36.6 |
| 6 (macrophage, offload) | 64 | 33.6 / 34.7 / 35.5 | 37.2 |
| 7 (HeLa, offload) | 92 | 33.6 / 34.5 / 42.9 | 37.7 |
| training repo, HSC/02 | 1764 | 68.4 | 69.5 |
| training repo, GOWT1 | 92 | ~37 | 37.7 |

The estimate is above the median of every arm. It is below the maximum of the two chunked arms
by 0.2 to 0.3 GiB and below the two re-detection spikes of the HeLa arms (39.7 and 43.9 GiB).

## Why the design's model was dropped

The design's model was `BASE + K * frames_per_pass * pool * side^2` (with the pool as an upper
bound of the objects). On these data the constrained fit gives K < 0 (the fit script prints
"negative BASE or K; the model does not describe these data"), and the free fit puts the side
exponent at the edge of its grid. The peak does not grow with the objects, the pool or the
side in the measured ranges: the memory that the tracker holds is at the model resolution, and
a window of 294 px and one of 1250 px are both resized to 1008 px. The placeholder constants
predicted 111 GiB for arm 0 (measured 35.9); a 48 GB card would have refused it.

## What fits which GPU

The budget is 95% of the memory that torch reports for device 0 (or `--max-gpu-gib`). The
longest pass that fits unchunked is (budget - 36.0) / 0.019 frames. This column is computed for
every row.

| GPU memory | budget (GiB, about) | default config, 64-frame macrophage movie (estimate 37.2 GiB) | source | longest unchunked pass (computed) |
|---|---|---|---|---|
| 24 GB | 22.8 | does not fit. The run says so before tracking. It stops at the first window, exit 1. With `--no-auto-fit` it is refused before tracking | measured, 23 GiB cap | none |
| 32 GB | ~30 | the estimate says it does not fit. The fitter chunks to 16 frames, and the run completes with a changed result | measured, 30 GiB cap | none |
| 40 GB | 38.0 | fits, no lever (under 1 GiB of margin on a card that reports 39.5 GiB; the OOM retry covers it) | computed from the estimate | ~105 frames |
| 48 GB | 45.6 | fits, no lever | measured, 45 GiB cap | ~505 frames |
| 80 GB | 75.6 | fits, no lever | computed from the estimate | ~2080 frames |
| 141 GB (H200) | 133.4 | fits, no lever | computed from the estimate (the 64-frame movie also ran on an uncapped H200) | ~5100 frames |

A longer movie on a smaller card is chunked to the longest multiple of 8 frames that fits (not
less than 16). The capped-GPU check of this calibration (one H200 capped at 45, 30 and 23 GiB)
is in `2026-10-22-real-model-runs/README.md`.

## Check after the calibration: 16 frames per pass (jobs 5329629 and 5331885)

The capped-GPU check found a point outside the calibrated range. With the H200 capped at
30 GiB and `--max-gpu-gib 30`, the fitter chunked the macrophage movie to 16 frames (estimate
36.3 GiB, over budget) and printed the over-budget line. Every window then peaked at 28.1 to
28.4 GiB, and the run completed. The same run without the cap (`--chunk-frames 16`) peaked at
the same values (allocator `num_ooms` 0) and wrote identical masks. Thus the short pass, not the
cap, lowers the peak.

| frames per pass | runs | measured peak min / median / max (GiB) | estimate (GiB) |
|---|---|---|---|
| 16 (chunks) | macrophage, c2 and d1 | 28.1 / 28.3 / 28.4 | 36.3 |
| 32 (chunks) | macrophage arm 2 | 35.4 / 36.4 / 36.9 | 36.6 |
| 64 | macrophage arms 0, 1 | 33.9 / 35.1 / 35.9 | 37.2 |

The peak against the frames per pass is not linear. It is ~28 GiB at 16 frames, ~35 to 36 GiB
from 32 to 92 frames, and 68.4 GiB at 1764 frames. The shipped estimate is ~8 GiB pessimistic
at 16 frames. It was not refitted: the ruling above stands until the controller decides.

The effect is on budgets of approximately 29 to 36 GiB. There, the run says that the budget is
below the estimate. Then it completes in chunks of 16 frames. On fov1 the chunks changed the
result: 168 tracks against 139 unchunked, mean matched IoU 0.88. Since fix round 1 the
over-budget line says that the estimate is conservative for short passes and that the chunk
seams can change the tracks.

With the cap at 23 GiB (a 24 GB card), window 0 ran out of memory at 16 frames per pass. It ran
out of memory again at 8 frames per pass, and the run stopped.

## Output of `scripts/calib_fit.py` (2026-10-23, all 8 arms)

This output is verbatim, and most of it describes the rejected multiplicative model. None of
it is shipped, except the measured peaks, the lever twins and the offload factor:

- `placeholder pred` and `fit pred @ n=pool` in the table are the pre-calibration constants and
  the rejected multiplicative fit.
- The "Implied constants" block (`PEAK_K_GIB = -7.919765e-14`, `BASE_GIB = 35.59`, the side
  exponent 3.00, and "Step 2 says set it in `estimate_window_gib`") is the output of that
  rejected fit. `fit.py` has no `PEAK_K_GIB` and no side term. The shipped constants are
  `BASE_GIB = 36.0` and `FRAME_GIB = 0.019` (see "Result").

### GPU calibration fit (/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill/_deploy_calib/logs)

- finished arms used: macro_p768, macro_p384, macro_p768_c32, hela_p768, hela_p384, hela_p768_c32, macro_p384_offload, hela_p384_offload
- **missing / unfinished tags: none**

#### Arms

| arm | tag | job | commit | pool | chunk | offload | frames/pass | windows | side | objects min/max | n_eff max | peak min / median / max (GiB) | placeholder pred | fit pred @ n=pool |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | macro_p768 | 5314795 | aab8571 | 768 | - | no | 64 | 16 | 1250 | 16 / 40 | 40 | 33.9 / 35.1 / 35.9 | 111 | 28.0 |
| 1 | macro_p384 | 5314795 | aab8571 | 384 | - | no | 64 | 16 | 1250 | 16 / 40 | 40 | 33.9 / 35.1 / 35.9 | 55 | 31.8 |
| 2 | macro_p768_c32 | 5314795 | aab8571 | 768 | 32 | no | 32 | 16 | 1250 | 16 / 40 | 40 | 35.4 / 36.4 / 36.9 | 55 | 31.8 |
| 3 | hela_p768 | 5314795 | aab8571 | 768 | - | no | 92 | 24 | 294 | 50 / 169 | 169 | 34.1 / 35.1 / 43.9 | 13 | 35.4 |
| 4 | hela_p384 | 5314795 | aab8571 | 384 | - | no | 92 | 24 | 294 | 50 / 169 | 169 | 34.1 / 35.1 / 43.9 | 7 | 35.5 |
| 5 | hela_p768_c32 | 5314795 | aab8571 | 768 | 32 | no | 32 | 24 | 294 | 51 / 133 | 133 | 35.4 / 35.9 / 36.8 | 5 | 35.5 |
| 6 | macro_p384_offload | 5323475 | 4356439 | 384 | - | yes | 64 | 16 | 1250 | 16 / 40 | 40 | 33.6 / 34.7 / 35.5 | 43 | 31.8 |
| 7 | hela_p384_offload | 5323475 | 4356439 | 384 | - | yes | 92 | 24 | 294 | 50 / 169 | 169 | 33.6 / 34.5 / 42.9 | 13 | 35.5 |

`placeholder pred` = the per-window estimate the run printed (the pre-calibration constants); `fit pred @ n=pool` = the picked fit with n_eff = pool, the upper bound `estimate_window_gib` would use.

#### Fit (non-offload windows)

- 120 windows from 6 arms (hela, macro); model peak = BASE + K * frames^a * n_eff^b * side^c, n_eff = min(pool, objects)
- regressor ranges: frames/pass 32-92, n_eff 16-169, side 294-1250; peak 33.9-43.9 GiB
- **free fit:** BASE = 34.699 GiB, K = 4.2108e-13 GiB, a = -0.285, b = 3.254, c = 2.547 (fixed, not fitted: none)
  - worst residual 19.75% (-8.67 GiB) at hela_p768 win 4 (peak 43.9, f=92, n_eff=91, side=294); RMS 2.92%; largest underprediction 8.67 GiB
- **constrained fit:** BASE = 35.591 GiB, K = -7.9198e-14 GiB, a = 1.000, b = 1.000, c = 3.000 (fixed, not fitted: a, b)
  - worst residual 18.96% (-8.33 GiB) at hela_p768 win 4 (peak 43.9, f=92, n_eff=91, side=294); RMS 3.38%; largest underprediction 8.33 GiB
  - BASE_upper (no calibration window underpredicted at this K) = 43.917 GiB; BASE from the smallest peak minus its model term = 34.058 GiB
  - c is at the edge of its grid [1, 3]: not pinned by these data
  - **WARNING: negative BASE or K; the model does not describe these data**
- constrained worst / free worst = 0.96 (pick constrained if <= 1.5) -> **picked: constrained**

##### Implied constants for `cellsam3/video/fit.py`

- `PEAK_K_GIB = -7.919765e-14`  # constrained fit
- `BASE_GIB = 35.59`
- `BASE_GIB` upper-bound variant = 43.92
- exponent of frames: 1.000 (fixed)
- exponent of pool: 1.000 (fixed)
- exponent of side: 3.000 (fitted)
- side exponent 3.00 is not 2 within 0.3: Step 2 says set it in `estimate_window_gib`

#### Lever twins (same windows, one lever changed)

- macro_p384 vs macro_p768 (pool): 16 windows, peak ratio median 1.000 (min 1.000, max 1.000), difference median +0.00 GiB (min +0.00, max +0.00); same object count in 16/16
- macro_p768_c32 vs macro_p768 (chunk): 16 windows, peak ratio median 1.036 (min 1.025, max 1.044), difference median +1.25 GiB (min +0.90, max +1.50); same object count in 5/16
- hela_p384 vs hela_p768 (pool): 24 windows, peak ratio median 1.000 (min 1.000, max 1.000), difference median +0.00 GiB (min +0.00, max +0.00); same object count in 24/24
- hela_p768_c32 vs hela_p768 (chunk): 24 windows, peak ratio median 1.023 (min 0.813, max 1.051), difference median +0.80 GiB (min -8.20, max +1.80); same object count in 0/24

#### Offload factor (offload peak / non-offload twin, same window)

- macro_p384_offload vs macro_p384: 16 windows, ratio median 0.990 (min 0.988, max 0.992); median saving 0.35 GiB; same object count in 16/16
- hela_p384_offload vs hela_p384: 24 windows, ratio median 0.986 (min 0.972, max 0.986); median saving 0.50 GiB; same object count in 24/24
