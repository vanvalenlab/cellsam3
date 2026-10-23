# Real-model runs (2026-10-23)

Gate 2 of the design (`../2026-10-22-easy-use-scale-fit-design.md`, Part 5): the package with
the real weights on one NVIDIA H200 (143771 MiB) of this cluster, in the cluster container
`cellsam3_b300.sif` (torch 2.8.0+cu129). Reports only, no masks. Outputs on the cluster:
`/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill/_deploy_verify/` (`$OUT` below).

Weights (all runs): detector `ckpt_final_step03500.pt`, backbone `soup_15_34.pt`, tracker
`sam3.1_multiplex.pt` (paths in `scripts/calibrate_gpu.slurm`). Movie of the tracking runs:
`MSK-3t3_death_1/fov1` (CTC copy of the macrophage movie, 64 frames of 2867 x 2867), with
`--diameter 99.2 --prompt wholecell`. The stored result to match is the 2026-10-06 production
RES of the training repo (`$MYOUT/_adhoc/msk_20260911/_res/msk0911_final/MSK-3t3_death_1/fov1`,
139 tracks). The RES of calibration arm 0 (`$MYOUT/_deploy_calib/macro_p768_RES`) is
pixel-identical to it (64 of 64 masks), and its `res_track.txt` is identical.

## Gates and results

| gate | result |
|---|---|
| diameters: all 7 movies within 10% of the pre-polish reference, direct call and track path | **PASS**: worst ratio 0.950 (`3t3_death_2/fov3`, direct call); track path 0.9997 to 1.0003 |
| parity, arm 0 (code `aab8571`) vs production: mean matched IoU >= 0.95, tracks within 5% | **PASS**: IoU 1.0000 over 4288 pairs, 139 vs 139 tracks, 64/64 frames pixel-identical |
| parity, re-track at `fa96ab6` vs production | **PASS**: same numbers |
| c1: `CAP_GIB=45 --max-gpu-gib 45`, fitter on: completes, matches arm 0 | **PASS**: no lever (37.2 < 45), peaks 33.9-35.9 GiB, IoU 1.0000, 139 vs 139, 64/64 pixel-identical |
| c2: `CAP_GIB=30 --max-gpu-gib 30`: stops with one clear last line, exit != 0 | **FAIL as specified**: the run did not stop. The fitter chunked to 16 frames. It printed the over-budget line. Every window then peaked at 28.1-28.4 GiB, less than the cap. The run completed with exit 0: 168 tracks, IoU 0.88 against arm 0. A fixed ~35 GiB floor does not hold at 16 frames per pass |
| c3: `CAP_GIB=45 --max-gpu-gib 45 --no-auto-fit`: completes, matches arm 0 | **PASS**: IoU 1.0000, 139 vs 139, 64/64 pixel-identical |
| (diagnostic) d1: no cap, `--chunk-frames 16 --no-auto-fit` | peaks 28.1-28.4 GiB, pixel-identical to c2: the short pass, not the cap, lowers the peak |
| (diagnostic) d2: `CAP_GIB=30 --no-auto-fit`, 64 frames per pass | window 0 OOM; last line `cellsam3.video.run: stopped: CUDA out of memory outside the per-window retry ...`, exit 1 |
| (diagnostic) d3: `CAP_GIB=23 --max-gpu-gib 22.8` (a 24 GB card), fitter on | The run printed the over-budget line. Window 0 ran out of memory at 16 and at 8 frames per pass. The run printed the traceback and then the last line `cellsam3.video.run: stopped: window 0 ran out of GPU memory at 8 frames per pass. ...`, exit 1. This is the clean stop that c2 was meant to show |

## Job 5324408: diameters and parity (code `fa96ab6`)

`scripts/verify_real_model.slurm`, log `$OUT/logs/verify_5324408.out`.

- `parity.json`: `scripts/verify_real_model.py parity` of the arm-0 RES against production.
- `diameters_job5324408.json`: `estimate_diameter` on the seven raw MSK movies
  (`read_movie(path, channel=0)`), in two modes: `api` (the direct call on the raw frames) and
  `via_track` (whole-movie `preprocess_grays`, then `estimate_diameter(..., prepared=True)`,
  as `track_video` does). The job compared the estimates with the diameters that the
  2026-10-06 run tracked at (99.2 ... 117.2). Against those values the gate failed on 4 of 7
  movies: the estimates were 14 to 22% higher.
- `diameters.json`: the same estimates, re-scored with `verify_real_model.py rescore --logs`
  (no model run).
  - The gate reference (controller ruling of 2026-10-23) is the pre-polish refine fixed
    point of the 2026-10-06 run: the last `refine` line before the first `polish` line of
    `$MYOUT/_adhoc/msk_20260911/logs/msk0911_4042994_<0-6>.out`.
  - The rescore parses those logs and checks that they agree with the reference table.
  - The 2026-10-06 values were polished. This package ports the estimator without the
    polish, as the approved spec says.
  - The polished values stay as `recorded_polished` and `rel_err_polished`, for
    information.
  - The track-path estimates equal the pre-polish values: the trail is the same, line for
    line.
- `parity_frozen.json`, `fov1_track_fa96ab6.json`: `python -m cellsam3.video.run` on fov1 at
  `fa96ab6` (`--no-auto-fit --max-gpu-gib 500`; report total 495 s), and its parity against
  production.

Diameters (px; ratio = estimate / reference):

| movie | reference (pre-polish) | direct call | track path | ratio direct / track | polished, 2026-10-06 |
|---|---|---|---|---|---|
| `3t3_death_1/fov1` | 117.8 | 117.78 | 117.78 | 0.9998 / 0.9998 | 99.2 |
| `3t3_death_1/fov2` | 125.4 | 124.07 | 125.36 | 0.9894 / 0.9997 | 108.9 |
| `3t3_death_2/fov1` | 105.8 | 107.58 | 105.80 | 1.0168 / 1.0000 | 93.0 |
| `3t3_death_2/fov2` | 106.1 | 106.08 | 106.08 | 0.9998 / 0.9998 | 98.7 |
| `3t3_death_2/fov3` | 119.6 | 113.61 | 119.64 | 0.9499 / 1.0003 | 98.3 |
| `no_death/fov1` | 103.7 | 101.56 | 103.68 | 0.9794 / 0.9998 | 97.2 |
| `no_death/fov2` | 117.2 | 118.72 | 117.20 | 1.0130 / 1.0000 | 117.2 |

An auto-diameter run tracks fov1 at ~118 px, not at 99.2 px. Thus the pixel parity with the
2026-10 production masks holds only with `--diameter 99.2`. The parity runs and c1/c3 use
that flag.

## Job 5329629: the fit on a capped GPU (code `faa6deb`)

`scripts/verify_capped.slurm`, log `$OUT/capped/logs/capped_5329629.out`; each run's own
output in `$OUT/capped/logs/<run>_5329629.log`. `scripts/run_capped.py` sets
`torch.cuda.set_per_process_memory_fraction(CAP_GIB / total)` before `cellsam3.video.run.main()`
and first checks that an allocation of `CAP_GIB + 0.5` GiB fails (else it exits 3 and tracks
nothing). The cap was enforced in every run. Files: `capped_5329629_log.txt` (the job log, with
the filtered output of each run), `c1.json`, `c2.json`, `c3.json` (`--report`: config before
the fit, and the run report with `fit`), `c1_parity.json`, `c3_parity.json` (gate parity
against arm 0), `c2_parity_info.json` (c2 against arm 0, for information).

| run | `report["fit"]` | per-window peak (GiB) | tracks | parity vs arm 0 | rc | report total |
|---|---|---|---|---|---|---|
| c1 | budget 45.0, estimate 37.216 before and after, `levers` [], `over_budget` false, `oom_retries` [] | 33.9-35.9 | 139 | IoU 1.0000, 64/64 pixel-identical | 0 | 495 s |
| c2 | budget 30.0, estimate 37.216 -> 36.304, `levers` chunk_frames 0 -> 16 and chunk_when_capped 441 -> 0, `over_budget` true, `oom_retries` [] | 28.1-28.4 | 168 | IoU 0.883 (3734 pairs; 473 / 554 unmatched), 168 vs 139 | 0 | 576 s |
| c3 | none (`--no-auto-fit`); prediction 37 GiB < 45 | 33.9-35.9 | 139 | IoU 1.0000, 64/64 pixel-identical | 0 | 494 s |

c2 printed, before tracking:

```text
  predicted per-window GPU peak ~37 GiB (budget 30 GiB)
  fit: chunk_frames 0 -> 16 (est 37 -> 36 GiB, budget 30 GiB)
  fit: chunk_when_capped 441 -> 0 (est 36 -> 36 GiB, budget 30 GiB)
  fit: GPU budget 30.0 GiB is below the 36.3 GiB this run needs even in chunks of 16 frames; the run will try and stop at the first window that does not fit
```

and then tracked all 16 windows (3 chunk seams each) without an out-of-memory error. This
is the text of the line at `faa6deb`. Fix round 1 changed it: the line now says that the
estimate is conservative for short passes and that the chunk seams can change the tracks
(`docs/DEPLOYMENT.md`, "The lever").

## Job 5331885: diagnostic after c2 (code `faa6deb`)

`diag_capped.slurm` (a copy; it ran from `$OUT/capped/diag/`), log `diag_5331885_log.txt`,
report `diag_d1.json`. A wrapper (`$OUT/capped/diag/diag_run.py`) ran `run_capped.py` or
`cellsam3.video.run` and printed the allocator counters at exit.

- d1, no cap, `--chunk-frames 16 --no-auto-fit --max-gpu-gib 500`: peaks 28.1-28.4 GiB,
  `num_ooms` 0, 168 tracks, pixel-identical to c2 (64/64). The 16-frame pass lowers the peak by
  ~7 GiB against the 64-frame pass (35.1 median), and the cap had no effect on c2. The
  calibration arm with chunks of 32 peaked at 35.4-36.9 GiB, so the peak against frames per
  pass is not linear: it is ~28 GiB at 16 and ~35-36 GiB from 32 to 92.
- d2, `CAP_GIB=30 --no-auto-fit --max-gpu-gib 500` (64 frames per pass): window 0 ran out of
  memory (no retry with the fit off). Last line of the CLI:
  `cellsam3.video.run: stopped: CUDA out of memory outside the per-window retry (the diameter
  estimate, which runs before the GPU fit, or a window with --no-auto-fit); give --diameter,
  leave the fit on, or use a GPU with more free memory`; rc 1.
- d3, `CAP_GIB=23 --max-gpu-gib 22.8` (the budget of a 24 GB card), fitter on: chunk 16, the
  over-budget line, `win 0: CUDA OOM at 16 frames/pass -> retry at 8`, a second OOM, then the
  traceback and the last line `cellsam3.video.run: stopped: window 0 ran out of GPU memory at
  8 frames per pass. Every window needs about 36 GiB plus 0.019 GiB per frame of one pass (a
  smaller max_num_objects or offload does not lower this): use a GPU with more free memory, or
  set chunk_frames lower for a long movie`; rc 1. The wrapper's `diag:` line follows it in
  the log. The CLI's own output ends with the `stopped:` line.
- The d2 and d3 messages are the text at `faa6deb`. Fix round 1 changed both. The d3
  message now gives the estimate for the failed pass length and the measured peaks, and it
  does not suggest a shorter chunk at 8 frames per pass. The d2 text no longer says "give
  --diameter": an out-of-memory error in the diameter estimate now has its own message.

Consequence for the shipped estimate. It is not changed: the calibration ruling stands until
the controller decides.

- `36.0 + 0.019 x frames` is safe at every measured point, except the two re-detection spikes
  and the chunk-32 maximum (+0.3 GiB).
- It is ~8 GiB pessimistic at 16 frames per pass.
- Thus on a budget of ~29 to 36 GiB the run says that the budget is below the estimate. Then
  it completes in chunks of 16 frames, with more seams.
