# `deploy-latest-model` without expert knobs — design

Approved 2026-10-22 (chat). Branch `easy-use-scale-fit`, stacked on `deploy-latest-model`
(after PR #9, commit bd733f25).

## Intent

A user with a movie and a GPU should get tracks with three lines and no knowledge of SAM 3
internals. Today `track_video` requires a cell diameter, has presets only for the nine CTC
datasets, and sizes its GPU guard for the 141 GB card the pipeline was developed on. On a
48 GB card the guard refuses a 64-frame macrophage movie (predicted ~111 GiB), and the user is
pushed to tiny `chunk_frames`, which inserts identity seams and degrades the result. The
origin of this work: the owner of the MSK macrophage movies reported exactly that on a 48 GB
GPU (colossus) on 2026-10-22.

The macrophage movies are ONE user example. Nothing here is specific to them.

## Goals

1. **Automatic cell diameter.** `track_video(demo, frames, text_prompt=...)` with no diameter
   and no preset estimates the diameter from the frames with the same detector the tracker
   uses. `segment(model, image, cell_diameter="auto")` does the same for a still image.
2. **Any GPU.** The run fits the GPU it is on. Memory levers are chosen automatically, in an
   order that protects result quality, and every choice is printed and recorded in the report.
   A real CUDA out-of-memory inside a window is recovered, not fatal.
3. **Movies in, pictures out.** Read a TIFF or `.npy` movie with a channel choice; write the CTC
   folder, a label stack, and an overlay movie, from Python or one CLI command.
4. **Docs a newcomer can follow**, with the macrophage movies as a worked example.
5. **Verified on the real model** once, on this cluster, against a stored result.

## Non-goals

No change to the tracking math, weights, or the CTC presets' values. No CPU or Apple support.
No weight hosting. No napari or server. No lineage change (still off without a checkpoint).

## Anti-goals

- A silent guess. If the diameter cannot be estimated, `track_video` raises and names
  `cell_diameter=`. The user ruled this on 2026-10-22: "require it". No default diameter, no
  dataset prior.
- An automatic choice that changes a user's explicit value. Any `TrackingConfig` field the
  user set is final; the fitter fills only the fields left at their defaults.
- Chunking as the first lever. A seam is where identities switch; it is the LAST lever.

## Evidence the estimator generalises

`cleanroom/scale.py` of `vanvalenlab/cellsam3-training` (branch `cleanroom-ctc-tracking`) was
audited in log 39 (2026-10-06) on 84 validation units across six sources (CTC panel,
CellTRACTR, LFCT, VanVliet, DynamicNuclearNet, MSK), cell diameters 10 to 135 px:

| variant | median ln(est/GT) | more than 1.5x off |
|---|---|---|
| with density polish (old default) | −0.054 | 7 of 84 |
| without polish (adopted, log 40) | −0.024 | 3 of 84 |

The three failures are sparse or thin low-contrast fields with a handful of cells per frame
(CellTRACTR/113 is a 256x32 strip; DNN/207 has 1.5 cells per frame). The estimator needs at
least 6 detected instances and declares failure otherwise. On the seven macrophage movies it
converged in 2 iterations each with d from 93.0 to 117.2 px
(`$MYOUT/_adhoc/msk_20260911/track_report_msk0911_final_*.json`,
`MYOUT=/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill`).

## Part 1 — automatic diameter

### `cellsam3/video/scale.py` (port of `cleanroom/scale.py`)

Port these, adapted to `cellsam3.video.window` (`Window`, `read`, `MIN_SIDE`, `MODEL_INPUT`,
`TARGET_DIAM`): `equivalent_diameters` (with `MIN_AREA = 12`, `rel_floor` kept but default
0.0), `probe_offsets`, `Prober`, `search_ladder`, `estimate`, `pick_frames`. Constants keep
their values (`MIN_INSTANCES 6`, `LADDER_STEP 1.6`, `LADDER_RUNGS 5`, `MAX_GROWTH 6.0`,
`MAX_ITERS 8`, `TOL 0.10`). **Polish is removed entirely**, not made optional: log 40 adopted
no-polish and the phase-3 code is dead weight for a user package. `estimate_with_fallback`'s
dataset prior is NOT ported (anti-goal). Its "more frames" retry IS ported as part of
`estimate_diameter` below.

`Prober(demo, prompt)` runs the detector on one crop through `demo.init_state([pil])` +
`demo.add_prompt(state, 0, text_str=prompt)`, exactly as the training repo does, so the scale
is decided by the same detector weights that will track, and no tracker state exists yet.
`Prober` receives frames in the tracker's preprocessed layout (`frames.preprocess_grays`
output, `(H, W, 3)` uint8), the same frames `run_sequence` will see.

### Public API

```python
from cellsam3.video import estimate_diameter

est = estimate_diameter(demo, frames, text_prompt="wholecell", n_frames=2, verbose=True)
est.d_native      # float, native pixels
est.ok            # bool
est.n_instances   # cells the accepted window saw
est.converged     # bool
est.trail         # list of dicts, the search/refine trajectory
est.probe_calls   # detector calls spent
est.reason        # str when not ok
est.to_dict()
```

`estimate_diameter` is a dataclass-returning wrapper around the ported `estimate`:
1. Pick `n_frames` (default 2) frames spread over the movie (`pick_frames`), preprocess them
   with `preprocess_grays` (the sequence-wide normalisation needs the frames the tracker will
   get, so the caller passes the already-prepared list when it has one; the public function
   accepts raw frames and prepares them).
2. Run `estimate`. On failure, retry once with `min(8, T)` frames (the ported "more frames"
   fallback, declared in `trail` and `reason`). On a second failure return `ok=False` with the
   reason text listing the ladder range searched and the instance count seen.

### `track_video` behaviour

Resolution order of the diameter, in `api._resolve_config` / `track_video`:
1. `config.diameter > 0` or `cell_diameter` given → used, estimator never runs.
2. `preset` given → the preset's diameter.
3. Neither → `estimate_diameter` on the prepared frames. On success, one printed line
   `scale: d_native=99.2 px (2 frames, 47 cells, converged)` and
   `report["scale"] = est.to_dict()`. On failure, `ValueError` whose message states what was
   searched and ends with: `pass cell_diameter=<median cell diameter in pixels>`.

`TrackingConfig.validate()` therefore no longer requires `diameter > 0`; it requires
`diameter >= 0` and `track_video` enforces "a diameter must result" after estimation.
`preset()` configs are unchanged. The folder runner `run.track` and the CLI get the same
behaviour: `--diameter` becomes optional, and `--diameter auto` means "estimate from the
frames". On a folder whose parent is a CTC preset name, `auto` forces an estimate, while an
omitted flag keeps the preset's diameter; on any other folder or a movie, both estimate.
(Ruling from the Task 1 review; an earlier draft said `auto` equals omission.)

### `segment(model, image, cell_diameter="auto")`

Still images use the image model (`cellsam3.model`), not the video model. A second prober,
`ImageProber(model, text_prompt, score_threshold, mask_threshold, device)`, reads a crop with
`window.read`, resizes it to `MODEL_INPUT` x `MODEL_INPUT`, runs `make_predict_fn` once, and
returns the boolean masks resized back to the crop size with nearest-neighbour resampling
(`_resize_labels` on each mask, or on a painted label map then split; the builder chooses, the
diameters only need to be right to a few percent). It is passed to the same `estimate`. The
frames list is `[preprocessed image]`. `cell_diameter="auto"` in `segment` calls
`estimate` with this prober and then proceeds as if the number had been given; on failure it
raises the same `ValueError`. `cell_diameter=None` keeps today's meaning (native scale).

**Amendment (2026-10-23, commits 4356439 and 0ad3525).** A prober now returns the `(N,)`
instance areas in native pixels², not N boolean masks (`scale.mask_areas`;
`equivalent_diameters` takes the areas). The nearest-neighbour resize-back of `ImageProber` is
gone: it counts each mask at model resolution and scales the count by `(side / 1008)²`. The
resize was biased low (cv2 samples each block at its top-left corner: 4 to 9 % less area on the
synthetic test discs), and the first probe is the whole image, so N full-size masks of a large
image needed tens of GB of host memory. The video `Prober` counts the same pixels as before,
so video estimates did not move. On a folder whose parent is a CTC preset name,
`--diameter auto` forces an estimate over the preset's diameter, as ruled above; the
`cellsam3/video/run.py` docstring says so.

## Part 2 — fit any GPU

### Recalibrated per-window estimate

Today `sequence.estimate_gpu_gib` multiplies by `n_windows`, from a whole-run anchor
(36 windows, 1764 frames, pool 768, side 243 → 260 GiB). Windows are tracked one at a time and
the cache is emptied between them, so the peak is per window; the training repo's own
per-window anchor is 68.4 GiB for 1764 frames, pool 768, side 243. The formula becomes

    GiB_per_window = K * frames_per_pass * pool * side_eff^2

with `K` and the meaning of `side_eff` fixed by the calibration task below (the native window
side vs the 1008 px model input is the open question: the memory bank lives at model
resolution, so `side` may be a stand-in for something else, and the calibration must say
which exponent fits). A fixed base term for the model weights and detector (measured, order
10 GiB) is added. The guard keeps `max_gpu_gib` semantics: `0` = 95% of device 0; `> 0` = that
budget. The guard no longer raises; it hands the estimate to the fitter.
(Superseded by the calibration: see "Calibration amendment (2026-10-23)" below.)

### Calibration task (this cluster, one H200 job)

Run the package (`cellsam3 track`) on `$MYOUT/_adhoc/msk_20260911/ctc/MSK-3t3_death_1/fov1`
(64 frames, side 1250, 16 windows) and on one CTC sequence with small cells
(`Fluo-N2DL-HeLa/02` or `PhC-C2DL-PSC/02`, whichever is on disk under the training repo's
CTC root), each at: pool 768 unchunked; pool 384 unchunked; pool 768 `chunk_frames=32`;
pool 384 + both offloads. Read the per-window `peak=…GiB` lines. Fit `K` and the `side`
exponent by least squares on log peak; record the table and the fit in
`docs/superpowers/specs/2026-10-22-gpu-calibration.md` and in the code comment next to `K`.
If the fit is poor (any point off by more than 1.5x), the fitter uses the worst-case point as
`K` and the doc says so.

### `cellsam3/video/fit.py`

```python
fit_config(cfg, *, n_frames, plan, budget_gib, user_set: set[str]) -> (TrackingConfig, dict)
```

Given the resolved config, the window plan, the budget and the set of field names the user set
explicitly, apply levers IN THIS ORDER until the per-window estimate fits the budget, skipping
any lever whose field is in `user_set`:

1. `max_num_objects 768 → 384`. The pool bounds cumulative tracklets per window; the capped
   re-track (`chunk_when_capped`) remains the safety net for a window that fills it.
   `capped_pool` follows: `min(capped_pool, max_num_objects)`.
2. `offload_video=True, offload_state=True`. Same output, slower.
3. `chunk_frames = largest multiple of 8 that fits, not below 16`. Sets `chunk_when_capped=0`
   (the two are exclusive).
4. If still over budget at `chunk_frames=16`, run anyway and rely on the OOM recovery below;
   the report says `fit: over budget even at chunk 16`.

Returns the new config and a `fit` dict: `budget_gib`, `estimate_gib` before and after, the
levers applied with old → new values, and `device`. `run_sequence` prints one line per lever
applied (`fit: max_num_objects 768 -> 384 (est 111 -> 55 GiB, budget 46 GiB)`) and stores the
dict in `report["fit"]`. `auto_fit: bool = True` is a new `TrackingConfig` field; `False`
restores today's refuse-or-run behaviour.

`user_set` comes from `track_video`: the keys of `overrides` plus `cell_diameter`/`text_prompt`
when given, plus every field when `config=` was passed (a full config is the user's).

### OOM recovery

In `sequence.run_sequence`, each `track_window` call is wrapped: on `torch.cuda.OutOfMemoryError`
(or `RuntimeError` containing "out of memory"), empty the cache, halve the frames per pass for
THAT window (start from `chunk_frames` or the movie length; floor 8), print
`win 3: CUDA OOM at 64 frames/pass -> retry at 32`, and retry. Two halvings maximum, then
re-raise with a message naming the levers. The recovery is recorded in `report["fit"]["oom_retries"]`.
`prepare_model` installs `install_chunk_bound_fix` unconditionally so a retry can chunk.

### Calibration amendment (2026-10-23)

The calibration task ran as specified (8 arms on one H200, jobs 5314795 and 5323475; record in
`2026-10-22-gpu-calibration.md`). Its result replaces the model and the lever order above;
the text above stays as the approved record of what was planned.

- **Model.** The per-window peak is a fixed floor of ~35 GiB (33.9 to 36.9 GiB over 120
  windows) for window sides 294 to 1250 px, 32 to 92 frames per pass, 16 to 169 objects and
  pools of 384 and 768. `K * frames * pool * side²` does not describe it (the constrained fit
  gives K < 0). With the training repo's long-pass anchor (1764 frames per pass -> 68.4 GiB)
  the estimate is `GiB = BASE_GIB + FRAME_GIB * frames_per_pass`, `BASE_GIB = 36.0` (floor
  median plus the 0.9 GiB of the chunked arms), `FRAME_GIB = 0.019`. `PEAK_K_GIB` is deleted.
  `estimate_window_gib(cfg, n_frames, side)` keeps its signature; `side` is unused.
- **Levers.** A lever that the data show does nothing is not applied automatically. The pool
  lever is removed (pool 384 against 768: peak ratio 1.000 in 40 of 40 windows). The offload
  lever is removed (ratio 0.990 and 0.986, inside the 0.97 to 1.03 band). `max_num_objects`,
  `capped_pool`, `offload_video`/`offload_state` (`--offload`) and `SMALL_POOL` stay as config
  fields and user knobs, and the capped re-track is unchanged. Chunking (lever 3, with the same
  guards) is the one automatic lever.
- **Nothing fits.** When the estimate at `MIN_CHUNK` is still above the budget, the run keeps
  `over_budget=True` and the OOM retry, and prints one line before tracking: `fit: GPU budget X
  GiB is below the Y GiB this run needs even in chunks of N frames; the run will try and stop
  at the first window that does not fit`. The retry, when it gives up, raises `OutOfGPUMemory`
  (a `RuntimeError`); `cellsam3 track` and `track-movie` print the traceback and then one
  `stopped:` line with the message, and exit 1. A `--no-auto-fit` refusal (`MemoryError`)
  prints only its `stopped:` line. The messages no longer suggest the pool or offload.
- **Verification (c).** The `max_gpu_gib=45` run of Part 5 has no lever to show: 37.2 GiB < 45,
  so `report["fit"]["levers"]` is empty by design. It runs on the H200 capped at 45 GiB
  (`scripts/run_capped.py`), with a 30 GiB twin that must stop cleanly and a `--no-auto-fit`
  twin; see `2026-10-22-real-model-runs/README.md`.

**Amendment (2026-10-23, fix round 1 of Task 6b, controller rulings).** The text above stays as
approved; these lines change it.

- The lever list of "`cellsam3/video/fit.py`" above: levers 1 and 2 are removed by this
  calibration amendment. Lever 3 (chunks) is the only automatic lever.
- The capped check found that 16-frame passes peak at 28 GiB, not ~35 GiB (c2 completed under a
  30 GiB cap; the estimate was not refitted). The "Nothing fits" line is now one line in four
  sentences: `fit: GPU budget X GiB is below the Y GiB estimate even in chunks of N frames. The
  estimate is conservative for short passes (16-frame passes measured 28 GiB). The run will
  try, and it stops at the first window that does not fit. Short passes can change the tracks
  across the chunk seams.` A pass that is not chunked says "at N frames per pass" instead of
  "even in chunks of N frames".
- `OutOfGPUMemory` gives `estimate_window_gib` for the pass length that failed, and the
  measured peaks (28 GiB at 16 frames, 35 GiB at 32-92 frames, spikes to 44 GiB on
  re-detection). It advises a shorter `chunk_frames` only when the failed pass is longer than
  `MIN_CHUNK`.
- The `--no-auto-fit` refusal is `GPUBudgetError` (a `MemoryError`). It gives the estimate at
  `MIN_CHUNK` frames, not "whatever the config". The CLI catches only `GPUBudgetError`, so a
  host-memory `MemoryError` keeps its traceback.
- An out-of-memory error in the diameter estimate (it runs before the fit) is raised as
  `OutOfGPUMemory` with the frame size and "give --diameter (CLI) or cell_diameter= (API)".

**Amendment (2026-10-23, final review).** `user_set` protects a `config=` by value, not every
field. The fitter keeps the fields in `cfg.user_set` (keywords and CLI flags, also at the
default value) and every field whose value is not the `TrackingConfig()` default
(`fit.user_fields`). Reason: a preset run can then still be chunked. The seven standard presets
keep the default `chunk_frames` and `chunk_when_capped`; the two `BF-` presets set
`chunk_frames=441`, and the fitter keeps it.

## Part 3 — movies in, pictures out

### `cellsam3/io.py`

```python
read_movie(path, channel=None, time_axis=None) -> np.ndarray  # (T, H, W)
```

`.npy` → `np.load`. `.tif/.tiff` → `tifffile.TiffFile(path).series[0]`, read lazily
(`asarray(out="memmap")`, zarr fallback as `cleanroom/adhoc_msk0911.py` does). Axis handling:
the series `axes` string decides. Time is the axis labelled `T`, `Q`, or `I` (tifffile reports
page stacks as `Q`); channel is `C` or `S`; `Z` takes plane 0 with a printed note only when a
time axis is also present. A 3D TIFF labelled `ZYX` with no time label is read as a movie
(ImageJ saves plain stacks that way), with a printed note. A 3D array with no axes labels is
`(T, H, W)`, except that tifffile reports an unlabelled `(3|4, H, W)` TIFF stack as planar RGB
`SYX`, so a 3- or 4-frame movie needs `time_axis="S"`. (Ruling from the Task 4 review.) If a
channel axis exists and `channel is None`, raise `ValueError` naming the channel count and the
flag. Always print one line:
`movie: axes QYXS shape (64, 2867, 2867, 3) -> 64 frames of 2867x2867, channel 0`.

### `cellsam3/video/overlay.py`

`write_overlay(frames, result, path, fps=8, ids=True)` writes an `.mp4` (via `imageio[ffmpeg]`
if importable, else a `.gif` via Pillow, and says which) with coloured instance outlines and
the track id at each centroid. Colour = id hashed, stable over time. `write_labels_tif(result,
path)` writes the `(T, H, W)` int32 volume as one zlib TIFF stack.

### CLI `cellsam3 track-movie`

```
cellsam3 track-movie MOVIE.tif OUT_DIR --weights ... --backbone-ckpt ... --tracker-ckpt ... \
    [--channel 0] [--diameter auto|100] [--prompt wholecell] [--lineage-ckpt ...] \
    [--overlay] [--max-gpu-gib 45] [--no-auto-fit] [any TrackingConfig flag of `track`]
```

Writes `OUT_DIR/RES/` (CTC), `OUT_DIR/labels.tif`, `OUT_DIR/report.json`, and with
`--overlay` `OUT_DIR/overlay.mp4` (or `.gif`). Shares the argument group definitions with
`cellsam3 track` (refactor `run.build_parser` so the weight and config groups are reusable).

### Python stays three lines

```python
demo = load_video_model(detector=..., backbone=..., tracker=...)
result = track_video(demo, cellsam3.read_movie("fov1.tiff", channel=0), text_prompt="wholecell")
write_ctc(result, "fov1_RES")
```

## Part 4 — docs

- `README.md`: quickstart = the three lines above plus `cellsam3 track-movie`; one paragraph
  "no diameter needed; pass `cell_diameter=` for sparse fields".
- `docs/DEPLOYMENT.md`: new section "Which GPU do I need" with the calibration table and the
  levers in the order the fitter applies them; `track-movie` in the CLI table; `read_movie`,
  `estimate_diameter`, `write_overlay` in the API section; the "Memory" paragraph rewritten;
  the verification status updated with the real-model runs below.
- `docs/examples/macrophages.md`: the seven MSK movies, their axes, the channel, the measured
  diameters as a sanity table, the command, and what a 48 GB run prints.

## Part 5 — verification (gates for the PR)

1. Unit tests with the existing `FakeDemo`/`ImageDemo`: estimator converges on synthetic discs
   of known diameter within 10% from a wrong start; fails with the named error on an empty
   field; `fit_config` applies levers in order and never touches `user_set`; OOM retry halves
   and re-raises after two; `read_movie` axis cases (QYXS, TYX, TCYX, 3D unlabeled, npy, missing
   channel error); `track-movie` CLI end to end on a tiny fake movie; `write_overlay` writes a
   file. Existing suite stays green.
2. Real model, one H200 (`--partition=gpu --gres=gpu:nvidia_h200:1`, in the cluster
   container): `estimate_diameter` on all seven macrophage movies lands within 10% of the
   recorded d (93.0 to 117.2 px, listed per movie in `docs/examples/macrophages.md`). `cellsam3 track` on `MSK-3t3_death_1/fov1` with
   `cell_diameter=99.2` and the recorded knobs reproduces the stored RES
   (`$MYOUT/_adhoc/msk_20260911/_res/msk0911_final/MSK-3t3_death_1/fov1`) to a per-frame
   label-agreement of at least 0.95 mean IoU over matched objects and the same track count
   within 5% (bit-identity is not expected across GPU types; log 39 notes the estimator is not
   bit-reproducible across runs). `max_gpu_gib=45` run of the same movie completes and its
   `report["fit"]` shows the levers applied. All three runs' reports are committed under
   `docs/superpowers/specs/2026-10-22-real-model-runs/` (reports only, no masks).
3. `docs/DEPLOYMENT.md` verification section states these results with job ids.

**Amendment (2026-10-23, controller ruling).** The "recorded d" of gate 2 (93.0 to 117.2 px,
also in "Evidence" above) are the 2026-10-06 values AFTER the training repo's density polish,
which this design removes (log 40 adopted no-polish later that day, training commit 0b17a31).
Against them the port is 14 to 22 % high on 4 of 7 movies (job 5324408). The gate reference is
therefore the pre-polish refine fixed point of the same 2026-10-06 run (the last `refine` line
before the first `polish` line of `$MYOUT/_adhoc/msk_20260911/logs/msk0911_4042994_<0-6>.out`:
117.8, 125.4, 105.8, 106.1, 119.6, 103.7, 117.2 px); the tolerance stays 10 %. The polished
values are reported for information. The 45 GiB run of gate 2 has no lever to show (see the
calibration amendment in Part 2).

## Constraints

- SAM 3 commit `9f22cb9` is what the package pins; the cluster container
  (`/resnick/groups/vanvalenlab/etsou/cellsam3_b300.sif`) provides SAM 3 and torch for the
  real-model runs. Login nodes have no torch and no GPU; torch-dependent tests run inside the
  container too.
- Weights on this cluster: `$MYOUT/ckpt_final_step03500.pt` (tracker, manifest sha
  6e1c9d20…), `$MYOUT/experiments/retrain_cont_final/soup_15_34.pt` (detector/backbone),
  `/resnick/groups/vanvalenlab/etsou/hf_cache/sam3.1_multiplex.pt`.
- Every sbatch states the GPU type; `--account=vanvalenlab` on the vanvalen partition.
- Style: the branch uses ruff (`dev` extra), 4-space, type hints, docstrings that state the
  WHY. Follow `cellsam3/video/api.py`.

## Left to the builder

Exact dataclass names, the overlay colour scheme, how `make_predict_fn` masks are resized in
`ImageProber`, the least-squares fit code for the calibration, the reusable argparse groups.
