# Point prompts for `track_video` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Track the cells a user clicks (PR 1), and add clicked cells to the normal text-prompt
result (PR 2).

**Architecture:** Clicks are validated and routed to the existing windows
(`video/prompts.py`). Each window with clicks runs a tracker-only SAM 3.1 pass per seed group,
forward and on the reversed frame list (`windowtrack.track_window_points`), and returns a normal
`Shard`. The cell id is the global id, so the stitch step is skipped and `assemble` +
`assemble_labels` build the label volume. PR 2 merges the click volume into the text-path
volume per frame (`video/merge.py`).

**Tech Stack:** Python 3.11 (container), numpy, scipy, torch, SAM 3.1 (`/opt/sam3` in
`cellsam3_b300.sif`), pytest.

**Spec:** `docs/superpowers/specs/2026-10-29-track-point-prompts-design.md` (read it first; the
Step 0 table holds the measured SAM 3.1 behaviour).

## Global Constraints

- No change to any result when `points` is None: `tests/test_tracking_parity.py` passes on
  every commit, and every existing test passes unchanged.
- Test command (login nodes have no torch): copy the runner into your checkout once,
  `cp /resnick/home/xwang3/Projects/cellsam3-deploy/.local-test.sh .` (it is git-ignored and
  tests the folder it lives in), then `bash .local-test.sh -q <tests>`. It runs pytest in
  `cellsam3_b300.sif` on a CPU node and blocks until the job ends. Full suite:
  `bash .local-test.sh -q --ignore=tests/test_halo_tiled_predictor.py`. Pure-numpy tests also
  run on the login node: `.venv/bin/python -m pytest -q -p no:cacheprovider <tests>`.
  Baseline at `5215285` (job 5677948): 204 passed, 2 skipped, 1 failed. The failure is
  `tests/test_tracking_config.py::test_every_module_imports_without_the_model_stack`, which
  fails only in the container (SAM 3 is on the path there); it is not yours to fix.
- Lint every file you change: `.venv/bin/ruff format <files>` and
  `.venv/bin/ruff check --select F,E,I --ignore E501 <files>` must pass. The rest of the repo
  has older lint errors; do not fix unrelated code.
- Style: follow `cellsam3/video/api.py` and `windowtrack.py`: docstrings state the why;
  comments only where the code cannot say it. Docs in ASD-STE100 style, as `docs/DEPLOYMENT.md`.
- SAM 3.1 click calls, exactly as measured in Step 0:
  `demo.add_prompt(state, frame_idx=f, points=torch.tensor([[x / side, y / side], ...],
  dtype=torch.float32), point_labels=torch.tensor([...], dtype=torch.int32), obj_id=cell)`,
  one call per (cell, frame) with all that frame's clicks. Before the first click on a state:
  `state["cached_frame_outputs"].setdefault(f, {})` for every frame of the state.
- Commit messages: what changed and why; end with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and
  `Claude-Session: https://claude.ai/code/session_01LcajH4oPfwS634a3tm9Nyu`.
- Parallel agents in worktrees: a worktree can fork from another branch. First run
  `git merge --ff-only <sha the orchestrator gives you>` and check `git log -1`.

## Review Focus

1. A click on a cell that touches the frame border: the border is not a seam, so the click
   routes to the window at that border (Task 1 test `test_route_frame_border_is_not_a_seam`).
2. Clicks for one cell on one frame that are far apart (more than one window can hold): the
   fallback window, recorded in `Routing.fallback`, never an error
   (Task 1 test `test_route_far_apart_clicks_use_fallback`).
3. A cell lost on the last frame of a segment: no carried seed, no crash, no masks after it
   (Task 2 test `test_lost_on_segment_last_frame_is_not_carried`).
4. `limit_frames` set and a click past it: `ValueError` naming the row, before any model call
   (Task 4 test `test_click_past_limit_frames_raises_before_tracking`).
5. Large, non-contiguous cell ids (e.g. 7 and 70000): labels are renumbered and
   `prompt_labels` still maps each id (Task 4 test `test_prompt_labels_for_sparse_cell_ids`).

---

## PR 1 — click-only (branch `track-point-prompts`)

Tasks 1, 2 and 3 touch different files: run them in parallel, each in its own worktree. Task 4
needs all three. Task 5 needs Task 4.

### Task 1: Validate and route clicks; read them from CSV

**Files:**
- Create: `cellsam3/video/prompts.py`
- Modify: `cellsam3/io.py` (add `read_points`), `cellsam3/__init__.py` (export `read_points`
  next to `read_movie`)
- Test: `tests/test_prompts.py` (pure numpy, runs on the login node)

**Interfaces:**
- Consumes: `cellsam3.video.window.Window`, `SeqPlan`, `plan_windows`.
- Produces:
  - `validate_points(points, n_frames: int, shape: tuple[int, int]) -> np.ndarray` — `(N, 5)`
    float64 `(cell, t, y, x, label)`; `(N, 4)` input gets label 1.
  - `seam_distance(y: float, x: float, w: Window, native_h: int, native_w: int) -> float` —
    native-pixel distance from `(y, x)` to the nearest seam edge of `w`; an edge on the frame
    border is not a seam (`inf`); a point outside `w` gives `-inf`.
  - `@dataclass(frozen=True) class Routing`: `per_window: dict[int, dict[int, list[tuple[int,
    float, float, int]]]]` (window index -> {cell: [(t, wy, wx, label)]}, window pixels:
    `wy = y - w.y`, `wx = x - w.x`), `fallback: list[dict]` (`{"cell", "frame", "window",
    "seam_distance"}`).
  - `route(points: np.ndarray, plan: SeqPlan, d_native: float) -> Routing`.
  - `cellsam3.io.read_points(path) -> np.ndarray` — `(N, 5)` float64.

- [ ] **Step 1: Implement `validate_points`.** Errors are `ValueError`, first bad row only, with
  these messages: `"points is empty"`; `"points must have 4 or 5 columns (cell, frame, y, x[,
  label]), got shape {shape}"`; `"row {i}: cell id {v} must be an integer >= 1"`; `"row {i}:
  frame {v} must be an integer in 0..{n_frames - 1}"`; `"row {i}: (y, x) = ({y}, {x}) is outside
  the {H}x{W} frame"`; `"row {i}: label {v} must be 0 or 1"`; `"cell {c} has no positive click
  (label 1)"`. An integer-valued float (`3.0`) is an integer; `1.5` is not. NaN fails the
  range checks.
- [ ] **Step 2: Implement `seam_distance` and `route`.** Group rows by `(cell, t)`. A group is
  eligible in window `w` when `min(seam_distance)` over its rows is `>= d_native / 2`. The cell
  gets every eligible window for that group. With no eligible window: the window with the
  largest `min(seam_distance)`, plus a `fallback` entry. Within each cell, list rows sorted by
  `t`, in input order on one frame.
- [ ] **Step 3: Implement `read_points(path)`.** CSV with a header; columns by name: `cell`,
  `frame`, `y`, `x` required, `label` optional (default 1), any order; an unknown column or a
  missing required one raises `ValueError` naming it. Standard library `csv` only.
- [ ] **Step 4: Write `tests/test_prompts.py`.**
  - `test_validate_accepts_four_columns_and_adds_label_one`: `(2, 4)` input -> shape `(2, 5)`,
    last column `[1, 1]`.
  - `test_validate_errors_name_the_row` (parametrized): one case per message above; assert
    `match=` on `"row 1:"` and the specific phrase.
  - `test_validate_float_integer_frame_ok_fraction_rejected`: `t=3.0` passes, `t=1.5` raises.
  - `test_validate_negative_only_cell_raises`: cell 4 with only label 0 -> `"cell 4 has no
    positive click"`.
  - `test_seam_distance_conventions`: for a 3x3 plan from `plan_windows(700, 1100, 23.3)`, an
    interior window's center has a finite distance; a point outside the window is `-inf`; the
    top-left window's top and left edges give `inf`.
  - `test_route_single_click_goes_to_every_window_that_holds_it`: a click in the overlap of two
    windows, `>= d/2` from both seams -> both windows; window coordinates equal `y - w.y`,
    `x - w.x`.
  - `test_route_click_near_a_seam_skips_that_window`: `< d/2` from window A's seam, interior in
    window B -> only B.
  - `test_route_frame_border_is_not_a_seam`: a click 2 px from the frame's left border -> routed,
    no fallback.
  - `test_route_far_apart_clicks_use_fallback`: two clicks of one cell on one frame, 800 px
    apart in a 700x1100 frame at `d=23.3` -> exactly one window, one `fallback` entry.
  - `test_route_cell_with_clicks_on_two_frames_in_two_windows`: frame 0 in window A only, frame
    40 in window B only -> A holds the frame-0 rows, B the frame-40 rows.
  - `test_read_points_columns_by_name_and_default_label` and
    `test_read_points_unknown_column_raises` (use `tmp_path`).
- [ ] **Step 5: Run.** `.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_prompts.py`
  -> all pass. Lint the changed files.
- [ ] **Step 6: Commit.** `feat(video): validate clicks and route them to the tracking windows`.

### Task 2: Track one window from clicks

**Files:**
- Modify: `cellsam3/video/windowtrack.py` (add `track_window_points`, `interior_point`)
- Modify: `tests/test_tracking_fakes.py` (add `PointDemo`)
- Test: `tests/test_tracking_window_points.py` (container)

**Interfaces:**
- Consumes: `Shard`, `CACHE_LOOKBACK`, `window.read`, `Window` (all existing).
- Produces:
  - `track_window_points(demo, frames, win: Window, clicks: dict[int, list[tuple[int, float,
    float, int]]], index: int, *, offload_video: bool = False, offload_state: bool = False,
    chunk_frames: int = 0, verbose: bool = True) -> Shard` — `clicks` as `Routing.per_window[i]`
    (window pixels). Positional order matches `track_window(demo, frames, win, prompt, index)`
    so `_track_window_with_retry` can call either.
  - `interior_point(mask: np.ndarray) -> tuple[int, int]` — `(y, x)` of the pixel farthest from
    the mask edge (`scipy.ndimage.distance_transform_edt`, first argmax).
  - Shard contents: `labels` uint16 `[T, side, side]`; `local_to_obj` = sorted cell ids (local
    id `k + 1` is `local_to_obj[k]`); `obj_to_local = {(0, cell): k + 1}`; `init_frame` = the
    earliest click frame; `init_trail` = one dict per pass: `{"sweep": "forward" | "reverse",
    "segment": [a, b], "group_frame": g, "cells": [...], "lost": {cell: frame}}` (frames in
    original time).
  - `PointDemo` (fake): `PointDemo(**kw)`, subclass of `FakeDemo`; records `self.clicks`
    (`(state number, frame, obj_id, points array, labels array)`) and `self.propagations`.

- [ ] **Step 1: Add `PointDemo` to `tests/test_tracking_fakes.py`.** It segments from the
  images, so reversed lists and chunks need no frame bookkeeping:
  - `init_state` keeps the window images (as `ImageDemo` does) and `T`.
  - `add_prompt(state, frame_idx, text_str=None, points=None, point_labels=None, obj_id=None,
    **kw)`: with `text_str`, the existing text behaviour; with `points`, convert `[x, y]` back to
    pixels (`x * width`, `y * height`), take the bright component (blue channel > 200, as
    `ImageDemo`) under the first positive point as the object's mask on that frame, store it in
    `state["objs"][obj_id]`, and return `(frame_idx, out)` with all objects known on that frame.
    Like SAM 3.1, return no masks when `frame_idx` has no entry in
    `state["cached_frame_outputs"]`.
  - `propagate_in_video(state, start_frame_idx, max_frame_num_to_track)`: for each frame, each
    clicked object's mask is the bright component that overlaps its previous mask most; empty if
    none (lost, and it stays lost unless a later click on that object exists in the state);
    yields `(f, {"out_obj_ids", "out_binary_masks"})` for objects with a non-empty mask;
    again no masks on frames without a cache entry.
- [ ] **Step 2: Implement `track_window_points`** per spec Part 1, "Tracking one window":
  forward sweep (all clicks) and reverse sweep (`pils[::-1]`, each cell's clicks on its first
  click frame, only cells whose first click is after frame 0); segments of
  `L = chunk_frames or T` frames that share their boundary frame (`a_{k+1} = a_k + L - 1`;
  require `L >= 2`); segments with no seed are skipped; per segment, seed groups by each cell's
  first seed frame, one fresh state per group, prefill the cache, add the group's seeds in frame
  order, `propagate_in_video(state, start_frame_idx=g - a, max_frame_num_to_track=b - g)`;
  write only the group's cells; a carried cell does not overwrite the shared frame; a cell's
  carried seed is `interior_point` of its mask on the segment's last frame, label 1; an empty
  mask marks the cell lost in this sweep (no carry). Forward output only on frames `>=` the
  cell's first click, reverse output only on frames `<` it. Write cells in ascending id; count
  overlap pixels into `Shard.overlap_pixels`. Prune `cached_frame_outputs` older than
  `CACHE_LOOKBACK` as `track_window` does. Run under `torch.no_grad()`. A `RuntimeError`
  containing `"No points are provided"` during a pass marks the group's remaining cells lost
  from that frame; any other error propagates. More cells than `demo.max_num_objects` raises
  `ValueError(f"window {index}: {n} clicked cells exceed the object pool max_num_objects={pool}")`.
- [ ] **Step 3: Write `tests/test_tracking_window_points.py`** on movies of bright discs in a
  128x128 window (reuse `fk.disc`; build 3-channel frames like `ImageDemo` inputs):
  - `test_click_on_frame0_tracks_forward`: two moving discs clicked on frame 0 -> both local ids
    on all 30 frames; `local_to_obj == [cell ids]`; one forward pass, no reverse pass.
  - `test_points_are_x_then_y_relative`: assert the first `PointDemo.clicks` entry equals
    `[[wx / 128, wy / 128]]` for the click `(t, wy, wx, 1)`.
  - `test_cache_is_prefilled`: `PointDemo` records `len(state["cached_frame_outputs"])` at each
    `add_prompt`; assert it equals the state's frame count every time.
  - `test_click_on_frame20_tracks_backward_too`: masks on frames 0..29; one reverse pass whose
    state got the reversed images (`init_trail` has a `"reverse"` entry with `group_frame` 20).
  - `test_clicks_on_two_frames_are_one_group`: one cell clicked on frames 0 and 15 -> one
    forward pass; `PointDemo.clicks` has both frames in the same state.
  - `test_late_first_click_is_its_own_group`: cell A on frame 0, cell B first on frame 10 ->
    two forward passes (`group_frame` 0 and 10), B empty on frames < 10 from the forward sweep
    and filled by the reverse sweep.
  - `test_lost_cell_stays_empty_and_is_reported`: a disc that vanishes at frame 12 -> empty from
    12 on, `init_trail[...]["lost"] == {cell: 12}`.
  - `test_chunked_carries_seeds_across_segments`: `chunk_frames=8` on 30 frames -> same masks
    as unchunked (IoU 1.0 per frame for the fake), segments `[0, 8], [7, 15], ...`, carried
    seeds at each shared frame are `interior_point` of the previous mask.
  - `test_lost_on_segment_last_frame_is_not_carried`: a disc that vanishes at the last frame of
    segment 0 -> no seed for it in segment 1, no error.
  - `test_pool_limit_raises`: `demo.max_num_objects = 1`, two cells -> `ValueError` with
    `"exceed the object pool"`.
  - `test_overlap_written_in_cell_order`: two cells whose fake masks overlap -> the higher cell
    id owns the overlap pixels; `overlap_pixels > 0`.
- [ ] **Step 4: Run.** `bash .local-test.sh -q tests/test_tracking_window_points.py
  tests/test_tracking_window.py` -> all pass. Lint.
- [ ] **Step 5: Commit.** `feat(video): track one window from point prompts (forward and reverse
  sweeps, chunk seeds)`.

### Task 3: `assemble_labels` options for click mode

**Files:**
- Modify: `cellsam3/video/assemble.py` (`assemble_labels`)
- Test: `tests/test_tracking_stitch.py` (append; it already tests `assemble_labels`; check with
  `grep -n assemble_labels tests/*.py` and put the tests next to the existing ones)

**Interfaces:**
- Produces: `assemble_labels(canvases, shape, bridge_max_gap=0, bridge_max_move=0.0,
  verbose=True, *, fill_max_gap: int | None = None, trace_ids: bool = False)`.
  - `fill_max_gap=None`: today's behaviour (every gap inside an id is filled).
  - `fill_max_gap=k`: pass 2 fills a gap inside one (bridged) id only when it is at most `k`
    frames long; a longer gap stays empty and splits the id into two labels.
  - `trace_ids=True`: `stats["labels_of_id"] = {id: [labels in time order]}`, keyed by the id
    after bridging (with bridging off, the canvas id).

- [ ] **Step 1: Implement** both options; defaults change nothing.
- [ ] **Step 2: Tests.**
  - `test_fill_max_gap_splits_long_gap`: id 5 on frames 0-3 and 7-9 (gap 3), `fill_max_gap=2`,
    `bridge_max_gap=0` -> two labels, frames 4-6 empty.
  - `test_fill_max_gap_fills_short_gap`: gap 2, `fill_max_gap=2` -> one label, frames 4-5 hold
    the frame-3 mask.
  - `test_default_fill_unchanged`: same input, no option -> one label (today's behaviour).
  - `test_trace_ids_maps_ids_to_labels`: ids 5 and 9 -> `labels_of_id == {5: [1, 2], 9: [3]}`
    for the split case.
- [ ] **Step 3: Run.** `bash .local-test.sh -q tests/test_tracking_stitch.py
  tests/test_tracking_parity.py` -> all pass. Lint.
- [ ] **Step 4: Commit.** `feat(video): assemble_labels can limit gap fill and trace ids to
  labels`.

### Task 4: Click-only mode end to end (sequence, API, CLI, docs)

**Files:**
- Modify: `cellsam3/video/sequence.py`, `cellsam3/video/api.py`, `cellsam3/video/run.py`,
  `cellsam3/video/__init__.py` (docstring), `docs/DEPLOYMENT.md`, `README.md`
- Test: `tests/test_tracking_points.py` (container), `tests/test_cli_movie.py` (append)

**Interfaces:**
- Consumes: Task 1 `validate_points`, `route`, `Routing`, `read_points`; Task 2
  `track_window_points`; Task 3 `assemble_labels(..., fill_max_gap=, trace_ids=)`.
- Produces:
  - `run_sequence(demo, frames, cfg, prompt, verbose=True, points=None)`.
  - `_track_window_with_retry(..., *, chunk_frames=None, track_fn=track_window)`: `track_fn` is
    called as `track_fn(demo, frames, w, prompt_or_clicks, i, chunk_frames=chunk, **kw)`.
  - `track_video(demo, frames, *, points=None, ...)` (other parameters unchanged).
  - `TrackedVideo.prompt_labels: dict` (`field(default_factory=dict)`): `{cell: [labels]}`;
    `{}` when there are no points.
  - `run.track(..., points=None)`, `run.track_movie(..., points=None)`; CLI flag `--points
    FILE.csv` on both parsers (one helper `add_points_args(g)`).
  - `report["prompts"]`: `{"cells", "clicks", "windows": {window: [cells]},
    "routing_fallback": [...], "per_cell": {cell: {"first_click", "frames", "lost",
    "labels"}}, "passes": {window: init_trail}}`.

- [ ] **Step 1: `run_sequence` click path.** With `points`: `validate_points`, plan, `route`,
  the same GPU fit/budget/store checks as the text path, then track only the windows in
  `routing.per_window` through `_track_window_with_retry(..., track_fn=track_window_points)`
  with `kw = dict(offload_video=, offload_state=, verbose=)`; `labels_map[(s.index, k + 1)] =
  s.local_to_obj[k]`; `assemble(..., min_area=0, min_area_canvas=0, owner_hysteresis=cfg.
  owner_hysteresis)` (my call, recorded in the spec: a clicked cell is never dropped for its
  size); `assemble_labels(..., bridge_max_gap=0, bridge_max_move=0.0,
  fill_max_gap=cfg.bridge_max_gap, trace_ids=True)`. No stitch, no capped re-track. A cell with
  no frame in the output keeps `[]` in `per_cell[...]["labels"]` and is printed as a warning.
  The text path code is untouched apart from the `track_fn` default.
- [ ] **Step 2: `track_video` and `_track`.** `points` is validated right after `limit_frames`
  (before preprocessing and the diameter estimate). The text prompt is required only when the
  diameter is estimated; with points and a diameter, `prompt` may be None. Pass `points` through
  `_track` to `run_sequence`; fill `TrackedVideo.prompt_labels` from `report["prompts"]`.
- [ ] **Step 3: CLI.** `add_points_args(g)` adds `--points` (help: `CSV of clicks with the
  columns cell,frame,y,x[,label]; tracks only the clicked cells`). `main` and `main_movie`
  read it with `read_points` and pass it on. In `run.track`, `prompt_for(dataset)` is called
  only when it is needed (no points, or a diameter to estimate).
- [ ] **Step 4: Tests in `tests/test_tracking_points.py`** with `PointDemo` (Task 2) on a
  synthetic movie large enough for several windows (e.g. 300x300 at `cell_diameter=10` gives
  `side=126`):
  - `test_track_video_points_only_clicked_cells`: three discs, two clicked -> `result.labels`
    holds two tracks; `prompt_labels` has both cells; the third disc is absent.
  - `test_points_none_is_unchanged`: `ImageDemo` run with and without `points=None` -> equal
    labels and rows.
  - `test_cell_in_two_windows_keeps_one_id`: a disc in a window overlap -> one label on every
    frame.
  - `test_text_prompt_needed_only_to_estimate_diameter`: points + `cell_diameter` and no
    `text_prompt` runs; points without both raises the existing "text_prompt ... is required".
  - `test_click_past_limit_frames_raises_before_tracking`: `limit_frames=10`, a click on frame
    12 -> `ValueError` `"row 0: frame 12"` and `PointDemo.clicks == []`.
  - `test_prompt_labels_for_sparse_cell_ids`: cells 7 and 70000 -> `prompt_labels` keys
    `{7, 70000}`, labels within `1..2`, `write_ctc` succeeds.
  - `test_report_prompts_fields`: the keys listed in Interfaces exist, `per_cell[c]["frames"]`
    counts frames with the cell in `result.labels`.
  - In `tests/test_cli_movie.py`: `test_track_movie_cli_points` writes a CSV, runs
    `run.main_movie([... "--points", csv], demo=PointDemo())` -> exit 0, the report has
    `"prompts"`.
- [ ] **Step 5: Docs.** `docs/DEPLOYMENT.md`: section "Track the cells you click" (API, CSV
  format, CLI flag, report fields, and the limits listed in the spec's Docs section);
  `README.md`: a three-line example; `cellsam3/video/__init__.py` docstring: one line.
- [ ] **Step 6: Run the full suite.** `bash .local-test.sh -q
  --ignore=tests/test_halo_tiled_predictor.py` -> baseline count plus the new tests, no new
  failure. Lint the changed files.
- [ ] **Step 7: Commit** (code + tests + docs). `feat(video): track_video(points=...) tracks only
  the clicked cells; --points on track and track-movie`.

### Task 5: Real-model gate for PR 1

**Files:**
- Create: `scripts/verify_point_prompts.py`, `scripts/verify_point_prompts.slurm`
- Create: `docs/superpowers/specs/2026-10-29-point-prompt-runs/README.md`, result JSONs

**Interfaces:**
- Consumes: `track_video(points=...)`, `prompt_labels`; the spike's metric code
  (`docs/superpowers/specs/2026-10-29-point-prompt-runs/spike.py`: `score`, `interior_point`
  on TRA markers) applied to full frames.

- [ ] **Step 1: Write the driver** with runs 1-3 of the spec's "Real-model gate (PR 1)" plus
  one text-only reference run (`track_video(demo, frames, preset="Fluo-N2DL-HeLa")`), on
  `/resnick/groups/vanvalenlab/etsou/datasets/ctc/Fluo-N2DL-HeLa/01` (read frames with
  `frames.read_raw`: the TIFFs are LZW). Clicks: the interior point of each GT TRA marker
  (`01_GT/TRA/man_trackNNN.tif`). Text-mode match per cell: the text label that covers most of
  its TRA marker on the click frame, followed by label. Write one JSON per run plus a summary
  with the gate checks as booleans.
- [ ] **Step 2: Write the SLURM script** from `scripts/verify_real_model.slurm` (H200 on
  `gpu`, `--account=vanvalenlab`, the apptainer 1.0.1 fallback, weights paths from that file,
  logs under `/resnick/scratch/xwang3/claude-tmp/pp_gate/`). Submit; wait with a background
  `squeue` loop.
- [ ] **Step 3: Record.** README with the gate table (pass/fail per check, numbers, job id,
  commit). If a gate fails: stop and report; do not change the gate.
- [ ] **Step 4: Commit.** `docs: real-model gate for click-only tracking (HeLa/01)`.

**PR 1 finish (orchestrator):** suite green, push `track-point-prompts`, PR into
`deploy-latest-model`, squash-merge, delete the branch.

---

## PR 2 — text plus clicks (branch `track-points-detect`, from `deploy-latest-model` after PR 1)

Task 6 is pure numpy on its own file; it may start in parallel with Task 4 on a branch from
`track-point-prompts` and be rebased with `git rebase --onto origin/deploy-latest-model
<PR 1 head> track-points-detect` after the squash-merge.

### Task 6: Merge click canvases into text canvases

**Files:**
- Create: `cellsam3/video/merge.py`
- Test: `tests/test_tracking_merge.py` (pure numpy)

**Interfaces:**
- Produces: `merge_click_volume(auto: np.ndarray, clicks: np.ndarray, *, iou_thresh: float)
  -> tuple[Iterator[tuple[int, np.ndarray, int]], dict]`. `auto` and `clicks` are `(T, H, W)`
  int32 volumes (auto ids, cell ids). The iterator yields `(t, canvas, conflicts)` for
  `assemble_labels`; `conflicts` = auto pixels a clicked cell took. The dict (filled when the
  iterator is consumed) holds `{"auto_dropped": n frames x ids, "auto_split": n,
  "handed_over": {cell: auto id}, "cells_added": [cells that match no auto id on any frame],
  "offset": int}`.
  - Rules (spec Part 2, step 3): drop an auto id on frame `t` where its IoU with a clicked cell
    is `>= iou_thresh`; paste clicked pixels on top; an auto id that returns after a drop gets a
    new id; hand-over after a cell's last frame `e` to the auto id it matched on `e`, until that
    auto id ends or is dropped for another cell; auto ids are `id + offset`, `offset =
    max cell id`; new split ids continue above `offset + auto.max()`.

- [ ] **Step 1: Implement.**
- [ ] **Step 2: Tests:** `test_missed_cell_is_added`, `test_found_cell_replaced_no_duplicate`
  (no frame has the auto id and the cell on the same pixels), `test_auto_track_switching_to_a_
  neighbour_is_split` (auto id follows cell A on 0-9 then neighbour B on 10-19, A clicked ->
  B's frames get a new id), `test_hand_over_after_lost_click` (click track ends at 9, auto
  continues 10-19 under the cell id), `test_far_auto_tracks_unchanged` (ids offset only).
- [ ] **Step 3: Run** on the login node; lint. **Step 4: Commit.** `feat(video): merge clicked
  cells into the text-prompt result`.

### Task 7: `detect=True` end to end

**Files:**
- Modify: `cellsam3/video/sequence.py`, `cellsam3/video/assemble.py` (`assemble_labels` gets
  `no_bridge_ids: set | None = None`: ids that `bridge_gaps` must not join), `api.py`, `run.py`,
  `docs/DEPLOYMENT.md`
- Test: `tests/test_tracking_points.py` (append), `tests/test_tracking_stitch.py` (append)

**Interfaces:**
- Produces: `run_sequence(..., points=None, detect=False)`; `track_video(..., detect=False)`;
  CLI `--detect` (requires `--points`; `text_prompt`/`--prompt` required).

- [ ] **Step 1: Implement.** Text path as today to an auto volume (`assemble` output stored in
  a `(T, H, W)` int32 array), the click path of Task 4 to a click volume, `merge_click_volume`,
  then `assemble_labels(..., bridge_max_gap=cfg.bridge_max_gap, bridge_max_move=..., trace_ids=
  True, no_bridge_ids=<cell ids>)`. The store guard adds `2 * T * H * W * 4` bytes.
  `report["prompts"]["merge"]` holds the merge dict. `detect=True` without points raises
  `ValueError`.
- [ ] **Step 2: Tests:** `test_detect_adds_missed_and_keeps_others` (`ImageDemo` text +
  `PointDemo` clicks: one disc the fake detector misses, clicked -> present; unclicked discs
  keep their masks), `test_detect_requires_points`, `test_no_bridge_ids_never_joined`
  (assemble_labels unit test).
- [ ] **Step 3: Full suite; lint. Step 4: Commit.** `feat(video): track_video(points=...,
  detect=True) adds clicked cells to the text-prompt result`.

### Task 8: Real-model gate for PR 2

- [ ] Extend `scripts/verify_point_prompts.py` with the spec's "Real-model gate (PR 2)" run;
  record in the same README; commit `docs: real-model gate for text plus clicks (HeLa/01)`.

**PR 2 finish (orchestrator):** as PR 1.

### Task 9: Merge the clicks onto the finished text result (design change, 2026-10-29)

User decision after the PR 2 final review: the spec's "Part 2" now runs the text path to its
final labels first and merges the clicks onto them, with no bridging after the merge.

**Files:**
- Modify: `cellsam3/video/sequence.py` (detect path), `cellsam3/video/merge.py` (adoption
  condition wording and any state used only for the old no-bridge set),
  `cellsam3/video/assemble.py` (remove `no_bridge_ids`: dead after this change),
  `cellsam3/video/api.py` (docstrings), `docs/DEPLOYMENT.md`
- Test: `tests/test_tracking_points.py`, `tests/test_tracking_merge.py`,
  `tests/test_tracking_stitch.py`

**Interfaces:**
- Consumes: the text path's own code to final labels (the same calls `points=None` makes,
  without lineage); `merge_click_volume(auto, clicks, *, iou_thresh, n_cells)` with `auto` = the
  final text label volume; `assemble_labels(..., join_ids=, fill_max_gap=, fill_max_gap_ids=,
  trace_ids=True)`.
- Produces: detect-mode `run_sequence` result; `report["prompts"]["text_write"]` (the text
  path's `assemble_labels` stats) next to `report["write"]` (the final assembly); per-cell
  adopted frames.

- [ ] **Step 1:** Detect path = text labels (exactly text-only mode, before lineage) -> merge ->
  `assemble_labels(merged, shape, bridge_max_gap=0, bridge_max_move=0.0,
  fill_max_gap=cfg.bridge_max_gap, fill_max_gap_ids=<cells>, join_ids=<adoption>,
  trace_ids=True)` -> lineage. Store guard counts three host volumes.
- [ ] **Step 2:** Remove `no_bridge_ids` (assemble.py), `_Unbridged` (sequence.py) and the
  merge's dropped-id set if nothing else uses them; keep `join_ids` and `fill_max_gap_ids`.
- [ ] **Step 3:** Tests (end to end, fake models): the final review's E1 (text-found cell
  clicked mid-movie -> one label over the whole movie), E3 (one-frame text dropout clicked),
  E2 (a text track Y that starts near a clicked cell stays its own label), A2 (the text path
  bridges ids 1 and 2 of one cell; a neighbour 3 starts nearby; the cell is clicked on a frame
  of id 2 -> the cell's label covers 1 and 2, the neighbour keeps its own label), and
  "every text track that no click touches has the same masks as in the text-only run"
  (one-to-one, IoU 1.0). Remove or rewrite tests of the removed mechanism.
- [ ] **Step 4:** Docs: DEPLOYMENT.md "Text tracking plus clicks" describes the new order and
  states only what the code does (adoption condition "ends before the cell's first frame";
  no bridging after the merge; memory three volumes).
- [ ] **Step 5:** Full suite; lint; commit `refactor(video): detect mode merges clicks onto the
  finished text result`.
