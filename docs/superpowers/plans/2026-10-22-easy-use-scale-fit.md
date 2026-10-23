# Easy-use tracking: auto diameter, any-GPU fit, movie I/O — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to
> implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. No TDD:
> write the code, add the tests after, run the suite before every commit.

**Goal:** `track_video(demo, frames, text_prompt=...)` works with no diameter on any CUDA GPU,
and a movie file goes in and a CTC folder, label stack and overlay come out from one command.

**Architecture:** Three new modules beside the existing ones: `cellsam3/video/scale.py` (the
ported fixed-point diameter estimator), `cellsam3/video/fit.py` (per-window memory estimate
and lever selection) and `cellsam3/io.py` + `cellsam3/video/overlay.py` (movie in, pictures
out). `track_video`, `run_sequence` and the CLI call them; nothing in the tracking math moves.

**Tech Stack:** Python 3.10+, numpy, tifffile, Pillow, torch (runtime only), SAM 3 `9f22cb9`,
pytest with the existing `tests/test_tracking_fakes.py` stand-ins.

**Spec:** `docs/superpowers/specs/2026-10-22-easy-use-scale-fit-design.md`

## Global Constraints

- Branch `easy-use-scale-fit` of `vanvalenlab/cellsam3`, based on `deploy-latest-model` at
  bd733f25. PR into `deploy-latest-model`.
- No change to tracking math, weights, or the nine CTC presets' values.
- A missing diameter that cannot be estimated raises `ValueError` ending in
  `pass cell_diameter=<median cell diameter in pixels>`. No default, no prior.
- The fitter never changes a field the user set. Lever order: pool → offload → chunk.
- Estimator constants: `MIN_INSTANCES 6`, `MIN_AREA 12`, `LADDER_STEP 1.6`, `LADDER_RUNGS 5`,
  `MAX_GROWTH 6.0`, `MAX_ITERS 8`, `TOL 0.10`; no density polish.
- Style: ruff (`ruff check . && ruff format --check .` must pass), docstrings state the WHY,
  follow `cellsam3/video/api.py`.
- Local test command on this cluster (login nodes have no torch; the container has torch and
  SAM 3): `bash /home/xwang3/Projects/cellsam3-deploy/.local-test.sh [pytest args]`. It runs
  pytest inside `/resnick/groups/vanvalenlab/etsou/cellsam3_b300.sif` with the repo on
  `PYTHONPATH` and a pure-python pytest folder on the path. Baseline before this work (job 5314152):
  132 passed, 1 skipped. Pre-existing failures: `tests/test_halo_tiled_predictor.py` (missing data, always ignored) and `tests/test_tracking_config.py::test_every_module_imports_without_the_model_stack` (fails only inside the container, where SAM 3 is on the path and an earlier test imports it; passes in CI).
- Commit messages: what changed and why; end with the `Co-Authored-By: Claude Fable 5.1
  <noreply@anthropic.com>` line.

## Review Focus

1. A movie whose first frames are empty (cells arrive later): `pick_frames` spreads probes
   over the movie, and the "more frames" retry pools 8 frames. Test in Task 1.
2. A frame stack with a channel axis but `channel=None`: must raise naming the channel count,
   never silently take channel 0 (the old reader did). Test in Task 4.
3. `config=TrackingConfig(...)` passed whole with `auto_fit=True`: fields that differ from the
   defaults are treated as user-set and left alone. Test in Task 3.
4. A window that OOMs at the first retry too: the second halving runs, then the error re-raises
   with the lever names in its message. Test in Task 3.
5. `segment(..., cell_diameter="auto")` on an image smaller than `MODEL_INPUT`: the ladder must
   still run (whole image is one probe, the ladder spirals outward to `MAX_GROWTH`). Test in
   Task 2.

---

## Task 0: Local test harness (sequential, first, by the orchestrator)

**Files:**
- Create: `/home/xwang3/Projects/cellsam3-deploy/.local-test.sh` (NOT committed; listed in
  `.git/info/exclude`)

- [ ] **Step 1:** Write the script: `module load apptainer/1.3.3-gcc-13.2.0-i5n6b74`;
  `apptainer exec -B /resnick:/resnick -B "$REPO":"$REPO" --pwd "$REPO" --env
  PYTHONPATH="$REPO:$REPO/.venv/lib/python3.10/site-packages" $SIF python -m pytest "$@"`,
  where `REPO` is the directory the script lives in (so a worktree copy tests itself) and
  `SIF=/resnick/groups/vanvalenlab/etsou/cellsam3_b300.sif`. Append `.local-test.sh` and
  `.worktrees/` to `.git/info/exclude`.
- [ ] **Step 2:** Run `bash .local-test.sh -q -x --ignore=tests/test_halo_tiled_predictor.py`.
  Expected: all pass. Record the count in the plan's Task 0 line below.
- Baseline (2026-10-22, job 5314152): 132 passed, 1 skipped, 1 container-only failure (see Global Constraints).

## Task 1: Diameter estimator and `track_video` without a diameter (sequential, before 2–4)

**Files:**
- Create: `cellsam3/video/scale.py`
- Modify: `cellsam3/video/config.py` (`validate`: `diameter >= 0`; docstring of `diameter`:
  "0 = estimate from the frames")
- Modify: `cellsam3/video/api.py` (`track_video`, `_resolve_config`)
- Modify: `cellsam3/video/run.py` (`--diameter` optional, accepts `auto`; `track()` estimates
  when `config.diameter == 0`)
- Modify: `cellsam3/video/__init__.py` (export `estimate_diameter`, `ScaleEstimate`)
- Test: `tests/test_scale.py`

**Interfaces:**
- Produces:
  - `scale.estimate(prober, frames: list[np.ndarray], target=TARGET_DIAM,
    model_input=MODEL_INPUT, min_instances=MIN_INSTANCES, max_iters=MAX_ITERS, verbose=True,
    rel_floor=0.0) -> dict` — the ported function minus polish; keys as in the source
    (`ok, d_native, side, apparent, n_instances, converged, converged_at_iter, residual, trail,
    probe_calls, reason`).
  - `scale.Prober(demo, prompt: str)` with `__call__(frame_hw3_uint8, Window) -> bool masks
    (N, side, side)`; attribute `calls: int`. Any object with that call signature is a prober
    (Task 2 adds one for still images).
  - `scale.equivalent_diameters(masks, rel_floor=0.0) -> np.ndarray`,
    `scale.probe_offsets(h, w, side, n=3)`, `scale.search_ladder(start, frame_max, step,
    rungs)`, `scale.pick_frames(frames, n)`.
  - `@dataclass(frozen=True) class ScaleEstimate: d_native: float | None; ok: bool;
    n_instances: int; converged: bool; probe_calls: int; trail: list; reason: str | None;
    n_frames: int; def to_dict(self) -> dict`.
  - `scale.estimate_diameter(demo, frames, text_prompt: str, n_frames: int = 2,
    verbose: bool = True, *, prepared: bool = False) -> ScaleEstimate`. `frames` are raw
    `(T, H, W)` or a list; when `prepared=True` they are already `preprocess_grays` output.
    Runs `estimate` on `pick_frames(frames, n_frames)`; if `not ok`, once more on
    `pick_frames(frames, min(8, T))`; the second trail is appended to the first.
  - `scale.MISSING_DIAMETER_HINT = "pass cell_diameter=<median cell diameter in pixels>"`.
  - `api.track_video`: when the resolved `cfg.diameter == 0` and no preset, calls
    `estimate_diameter(demo, prepared, prompt, prepared=True)`; on `ok` prints
    `scale: d_native=99.2 px (2 frames, 47 cells, converged)`, sets `cfg =
    cfg.with_overrides(diameter=est.d_native)` and `report["scale"] = est.to_dict()`; else
    raises `ValueError(f"could not estimate the cell diameter: {est.reason}; {MISSING_DIAMETER_HINT}")`.

- [ ] **Step 1:** Port `cleanroom/scale.py` (training repo, `/home/xwang3/Projects/cellsam3-training/cleanroom/scale.py`, read-only) into `cellsam3/video/scale.py`: `equivalent_diameters`, `probe_offsets`, `Prober`, `search_ladder`, `estimate` (phases 1 and 2 only; delete phase 3 and the `polish` parameter), `pick_frames`. Import `Window, read, MIN_SIDE` from `cellsam3.video.window` and `MODEL_INPUT, TARGET_DIAM` from `cellsam3.video.config`. Keep the WHY docstrings, drop references to A26/OPEN_ISSUES numbers that mean nothing here, keep the `rel_floor` parameter (default 0.0). `Prober.__call__` converts the `(side, side, 3)` uint8 crop with `Image.fromarray(crop)` (already 3-channel; no `.convert("RGB")` on a gray array).
- [ ] **Step 2:** Add `ScaleEstimate`, `estimate_diameter`, `MISSING_DIAMETER_HINT` as specified. The raw-frames path preprocesses with `frames.to_gray01` + `frames.preprocess_grays` on the picked frames only (sequence normalisation over the picked frames is acceptable for a scale probe; say so in the docstring).
- [ ] **Step 3:** `config.py`: `validate` accepts `diameter == 0`; `diameter` docstring updated. `api._resolve_config` unchanged except it no longer fails on 0; `track_video` adds the estimation branch after `prepared` is built and before `_track`. `run.track`: when `config.diameter == 0`, estimate on `prepared` the same way and record `report["scale"]`. `run.build_parser`: `--diameter` `default=None`, `type=str`, parsed as `0.0` for `None`/`"auto"` else `float`.
- [ ] **Step 4:** Tests in `tests/test_scale.py`, using `tests/test_tracking_sequence.py::ImageDemo` (move `ImageDemo` into `tests/test_tracking_fakes.py` so both files import it) and `fk.blob_frames`:
  - `test_estimate_recovers_disc_diameter`: synthetic frames with discs of diameter 12 px (the fixture's discs; measure the true value with `equivalent_diameters` on the fixture's own masks) → `estimate` returns `ok` and `abs(d_native/true - 1) < 0.10` from a whole-frame start.
  - `test_estimate_fails_on_empty_field`: all-black frames → `ok is False`, `reason` mentions `6`.
  - `test_estimate_diameter_retries_with_more_frames`: discs only on frames 20–29 of 30; `n_frames=2` picks frames 0 and 29 → first attempt sees < 6 → retry with 8 frames succeeds; `trail` has both attempts.
  - `test_search_ladder_goes_both_ways`: `search_ladder(512, 512)[:3] == [512, 320, 819]`.
  - `test_track_video_estimates_when_no_diameter`: `track_video(ImageDemo(), frames, text_prompt="nuclear", chunk_when_capped=0, reseed_every=0)` returns a `TrackedVideo` with `report["scale"]["ok"]` and labels equal to the run with `cell_diameter=<estimated>`.
  - `test_track_video_raises_named_error_without_cells`: black frames → `ValueError` whose message ends with `MISSING_DIAMETER_HINT`.
  - `test_cli_diameter_auto_equals_omitted`: `run.config_from_args` on `--diameter auto` and on no flag both give `diameter == 0.0`.
- [ ] **Step 5:** `bash .local-test.sh -q --ignore=tests/test_halo_tiled_predictor.py` → all pass; `ruff check . && ruff format .`.
- [ ] **Step 6:** Commit: `feat(video): estimate the cell diameter from the frames when none is given`.

## Task 2: `segment(..., cell_diameter="auto")` (after Task 1; parallel with 3 and 4, own worktree)

**Files:**
- Modify: `cellsam3/model.py` (`segment`, new `ImageProber`, new `estimate_image_diameter`)
- Test: `tests/test_segment_auto.py`

**Interfaces:**
- Consumes: `cellsam3.video.scale.estimate`, `equivalent_diameters`, `MISSING_DIAMETER_HINT`;
  `cellsam3.video.window.Window, read`.
- Produces:
  - `class ImageProber: __init__(self, model, text_prompt, score_threshold, mask_threshold,
    device, amp=False)`; `__call__(frame_hw3_uint8, Window) -> bool masks (N, side, side)`;
    `calls`. Reads the crop with `window.read`, resizes to `(MODEL_INPUT, MODEL_INPUT)` with
    `_resize_image`, runs `make_predict_fn(...)(x, text_prompt)[0]` → `(masks, scores)`, and
    resizes each mask back to `side x side` with nearest-neighbour (`cv2.resize` on the uint8
    mask, `INTER_NEAREST`).
  - `estimate_image_diameter(model, image, text_prompt="wholecell", **predict_kw) -> dict`
    (the `estimate` dict). `image` is any `segment` input; it is preprocessed with
    `preprocess_like_training` first so the prober sees what `segment` sees.
  - `segment(..., cell_diameter="auto")`: calls `estimate_image_diameter`; on `ok` proceeds
    with that diameter and prints `scale: d=…`; else raises `ValueError(... MISSING_DIAMETER_HINT)`.
    `cell_diameter=None` unchanged (native scale).

- [ ] **Step 1:** Implement `ImageProber`, `estimate_image_diameter`, and the `"auto"` branch at the top of `segment` (before `resolve_zoom`). `resolve_zoom` must not receive the string: resolve `"auto"` to a float first.
- [ ] **Step 2:** Tests with a fake model: build a `predict_fn`-compatible stand-in by monkeypatching `cellsam3.model.make_predict_fn` to a function that thresholds the blue plane (`> 200`) of the window into connected components and returns `(masks, scores)`; use `fk.blob_frames(1)[0]` style images:
  - `test_auto_diameter_matches_known_discs` (within 10%).
  - `test_auto_on_small_image_runs_ladder_outward`: a 256x256 image with 12 px discs → `ok` and the trail's first search side is 256.
  - `test_auto_raises_named_error_on_blank_image`.
  - `test_none_keeps_native_scale`: `segment` with `cell_diameter=None` never calls `estimate_image_diameter` (monkeypatch it to raise).
- [ ] **Step 3:** Suite green in the container, ruff clean. Commit: `feat(segment): cell_diameter="auto" estimates the scale from the image`.

## Task 3: Fit the GPU: per-window estimate, lever order, OOM recovery (after Task 1; parallel with 2 and 4, own worktree)

**Files:**
- Create: `cellsam3/video/fit.py`
- Modify: `cellsam3/video/config.py` (new fields `auto_fit: bool = True`,
  `user_set: frozenset = frozenset()`; `with_overrides` records the keys it applied into
  `user_set`; `validate` unchanged otherwise)
- Modify: `cellsam3/video/sequence.py` (replace `_PEAK_K`, `estimate_gpu_gib`, the raise; add
  the fit step and the OOM retry around `track_window`)
- Test: `tests/test_fit.py`; adjust `tests/test_tracking_sequence.py::test_guards_refuse_before_tracking`
  and `test_gpu_estimate_and_budget` to the new behaviour.

**Interfaces:**
- Consumes: `TrackingConfig.with_overrides`, `window.SeqPlan` (`side`, `n_windows`),
  `windowtrack.track_window(..., chunk_frames=...)`.
- Produces:
  - `fit.PEAK_K_GIB: float` — per-window constant. PLACEHOLDER until Task 6:
    `68.4 / (1764 * 768 * 243**2)` (the training repo's per-window anchor: 68.4 GiB for 1764
    frames, pool 768, 243 px window), with the comment `# calibrated in Task 6; see
    docs/superpowers/specs/2026-10-22-gpu-calibration.md`. `BASE_GIB = 10.0` (model weights +
    detector; measured in Task 6).
  - `fit.estimate_window_gib(cfg, n_frames: int, side: int) -> float` =
    `BASE_GIB + PEAK_K_GIB * frames_per_pass * cfg.max_num_objects * side**2`,
    `frames_per_pass = min(n_frames, cfg.chunk_frames) if cfg.chunk_frames else n_frames`.
  - `fit.gpu_budget_gib(cfg) -> float` (moved from `sequence`, same semantics).
  - `fit.user_fields(cfg) -> frozenset[str]` = `cfg.user_set | {names whose value differs from
    TrackingConfig()'s default}` (so a whole `config=` counts as the user's).
  - `fit.fit_config(cfg, *, n_frames: int, side: int, budget_gib: float) -> tuple[TrackingConfig, dict]`
    applying the levers in the spec's order, each skipped when its field is in
    `user_fields(cfg)`: (1) `max_num_objects=384` and `capped_pool=min(cfg.capped_pool, 384)`;
    (2) `offload_video=True, offload_state=True`; (3) `chunk_frames` = largest multiple of 8,
    ≥ 16, with estimate ≤ budget, and `chunk_when_capped=0`; (4) nothing more, flag
    `over_budget=True`. Returns the config and
    `{"budget_gib", "device", "estimate_gib_before", "estimate_gib_after", "levers": [{"field",
    "old", "new", "estimate_gib"}], "over_budget", "oom_retries": []}`. `budget_gib <= 0`
    (no CUDA, no override) → returns the config untouched with `levers=[]`.
  - `sequence.run_sequence`: after `plan`, if `cfg.auto_fit`: `cfg, fit_info = fit_config(...)`,
    prints one line per lever (`fit: max_num_objects 768 -> 384 (est 111 -> 55 GiB, budget 46
    GiB)`), stores `report["fit"] = fit_info`; if not `auto_fit`, keeps today's refuse
    (`MemoryError`) using the new per-window estimate. The pool change takes effect through
    `demo.max_num_objects = cfg.max_num_objects` for the run (restore after, as `api._track`
    does; move that responsibility here so the folder runner gets it too).
  - OOM retry: `sequence._track_window_with_retry(demo, frames, w, prompt, i, cfg, kw,
    fit_info) -> Shard`: try `track_window`; on `torch.cuda.OutOfMemoryError` or a
    `RuntimeError` whose text contains `out of memory`, `torch.cuda.empty_cache()`, set
    `chunk = max(8, (chunk or len(frames)) // 2)`, append `{"window": i, "frames_per_pass":
    chunk}` to `fit_info["oom_retries"]`, print `win 3: CUDA OOM at 64 frames/pass -> retry at
    32`, retry; after two halvings re-raise `RuntimeError(f"window {i} ran out of GPU memory at
    {chunk} frames per pass; set max_num_objects, offload_video/offload_state or chunk_frames
    lower, or use a larger GPU") from e`. `prepare_model` installs `install_chunk_bound_fix`
    unconditionally.

- [ ] **Step 1:** `config.py` fields and `with_overrides` recording (`user_set = self.user_set | frozenset(applied_keys)`; `user_set` itself is never user-settable through `with_overrides`).
- [ ] **Step 2:** `fit.py` as specified. `sequence.py`: remove `_PEAK_K`, `estimate_gpu_gib`, `gpu_budget_gib` (re-export from `fit` for the existing tests' imports), add the fit step, the retry wrapper, and the pool set/restore.
- [ ] **Step 3:** Tests (`FakeDemo`, no GPU; budgets passed via `max_gpu_gib` so `gpu_budget_gib` returns them):
  - `test_fit_applies_levers_in_order`: 64 frames, side 1250, pool 768, budget 45 → levers are `max_num_objects`, then `offload_*`, then `chunk_frames`, and the final estimate ≤ 45.
  - `test_fit_skips_user_set_fields`: same with `max_num_objects=768` passed through `with_overrides` → pool untouched, chunk chosen.
  - `test_whole_config_counts_as_user_set`: `TrackingConfig(max_num_objects=768, diameter=99.2)` passed as `config=` → `user_fields` contains `max_num_objects`? No: 768 equals the default, so it is NOT protected; assert that `TrackingConfig(max_num_objects=512, diameter=99.2)` IS protected. Document the rule in `fit.user_fields`'s docstring.
  - `test_no_budget_means_no_fit`: `budget_gib=0` → config unchanged, `levers == []`.
  - `test_chunk_floor_and_over_budget_flag`: tiny budget → `chunk_frames == 16`, `over_budget is True`.
  - `test_oom_retry_halves_then_reraises`: a `FakeDemo` subclass whose `propagate_in_video` raises `RuntimeError("CUDA out of memory")` the first N times (parametrize N = 1 → succeeds with one retry recorded; N = 3 → `RuntimeError` mentioning `chunk_frames`).
  - `test_run_sequence_reports_fit`: `report["fit"]["levers"]` present when `max_gpu_gib=1`.
  - `test_auto_fit_false_refuses`: `auto_fit=False, max_gpu_gib=1` → `MemoryError`.
  - Update the two existing guard tests to the new names.
- [ ] **Step 4:** Suite green in the container, ruff clean. Commit: `feat(video): fit the run to the GPU (pool, offload, chunk) and recover from a window OOM`.

## Task 4: Movie I/O, overlay, and `cellsam3 track-movie` (after Task 1; parallel with 2 and 3, own worktree)

**Files:**
- Create: `cellsam3/io.py`, `cellsam3/video/overlay.py`
- Modify: `cellsam3/cli.py` (`track-movie` dispatch and docstring), `cellsam3/video/run.py`
  (split `build_parser` into `add_weight_args(group)`, `add_config_args(group)`,
  `add_run_args(group)`; new `track_movie(...)` and `main_movie(argv, prog)`),
  `cellsam3/__init__.py` (lazy `read_movie`), `cellsam3/video/__init__.py` (lazy
  `write_overlay`, `write_labels_tif`), `pyproject.toml` (`imageio[ffmpeg]` under a new
  `overlay` extra; the code falls back to GIF without it)
- Test: `tests/test_io.py`, `tests/test_overlay.py`, `tests/test_cli_movie.py`

**Interfaces:**
- Consumes: `track_video`, `write_ctc`, `TrackedVideo`.
- Produces:
  - `io.read_movie(path, channel: int | None = None, time_axis: str | None = None, verbose=True) -> np.ndarray (T, H, W)`.
    Rules: `.npy` → `np.load` (3D required; 4D with `channel` → that channel on the last axis if
    it is ≤ 4 long else axis 1). TIFF → `tifffile.TiffFile(path).series[0]`; `axes` string;
    time = first of `T`, `Q`, `I` present (or `time_axis` override); channel = `C` or `S`; `Z`
    → plane 0 with a printed note; other axes of length 1 squeezed; 3D with no `T/Q/I` label →
    axis 0 is time. Channel present and `channel is None` → `ValueError(f"the movie has {n}
    channels; pass channel=<index>")`. Reads with `asarray(out="memmap")`, zarr fallback via
    `aszarr()` when `zarr` is importable, else `asarray()`. Prints `movie: axes QYXS shape
    (64, 2867, 2867, 3) -> 64 frames of 2867x2867, channel 0`. Returns a contiguous array of
    the source dtype.
  - `overlay.write_overlay(frames, result: TrackedVideo, path, fps: int = 8, ids: bool = True) -> Path`:
    gray frame (`to_gray01` → uint8) with per-id coloured outlines (`labels != erosion`,
    colour from `id * 2654435761 % 2**32` mapped to a 20-colour tab palette) and the id drawn
    with Pillow's default font at the centroid. If `imageio` and its ffmpeg plugin import,
    write `.mp4`; else write `.gif` (Pillow `save_all`) and print which. Returns the path
    actually written (suffix may change).
  - `overlay.write_labels_tif(result, path) -> Path`: `(T, H, W)` int32, zlib.
  - `run.track_movie(movie_path, out_dir, weights, config, lineage=None, *, channel=None,
    overlay=False, demo=None, verbose=True) -> dict`: `read_movie` → `track_video(demo,
    frames, config=..., text_prompt=config.prompt)` (prompt required; default `wholecell` in
    the CLI) → `write_ctc(result, out_dir/"RES")`, `write_labels_tif(result,
    out_dir/"labels.tif")`, `json.dump(result.report, out_dir/"report.json")`, and with
    `overlay`, `write_overlay(frames, result, out_dir/"overlay.mp4")`.
  - CLI: `cellsam3 track-movie MOVIE OUT_DIR --weights W --backbone-ckpt B --tracker-ckpt T
    [--channel N] [--diameter auto|F] [--prompt wholecell|nuclear] [--lineage-ckpt L]
    [--overlay] [--fps 8] [--max-gpu-gib F] [--no-auto-fit] [--max-num-objects N]
    [--chunk-frames N] [--chunk-when-capped N] [--capped-pool N] [--limit-frames N] [--report P]`.
    `cli.main` dispatches `track-movie` like `track` (positional rewrite to `--input/--output`).

- [ ] **Step 1:** `io.py` and `overlay.py` as specified.
- [ ] **Step 2:** `run.py` parser split and `track_movie`/`main_movie`; `cli.py` dispatch and docstring; lazy exports; `pyproject.toml` extra.
- [ ] **Step 3:** Tests:
  - `test_read_movie_axes` parametrized over written TIFFs: `QYXS` (via `tifffile.imwrite(..., metadata={"axes": "QYXS"})` or by writing an RGB page stack), `TYX`, `TCYX`, `TZYX` (Z note), unlabeled 3D, `.npy` 3D; asserts shape `(T, H, W)` and the chosen channel's values.
  - `test_read_movie_requires_channel`: `TCYX` with `channel=None` → `ValueError` mentioning `channel=`.
  - `test_write_overlay_writes_a_file` (gif path forced by monkeypatching the imageio import to fail) and `test_write_labels_tif_roundtrip`.
  - `test_track_movie_cli_end_to_end`: write `fk.blob_frames(10)` as a `TYX` TIFF, run `run.main_movie([...], prog=...)` with `demo=ImageDemo()` injected (add a `demo` hook the way `track()` has), assert `RES/res_track.txt`, `labels.tif`, `report.json`, `overlay.gif` exist and `labels.tif` equals `result.labels`.
- [ ] **Step 4:** Suite green in the container, ruff clean. Commit: `feat(cli): track-movie reads a TIFF/npy movie and writes CTC, labels and an overlay`.

## Task 5: Merge 2–4, then docs (sequential, orchestrator merges; docs by one agent)

**Files:**
- Modify: `README.md`, `docs/DEPLOYMENT.md`
- Create: `docs/examples/macrophages.md`

- [ ] **Step 1 (orchestrator):** merge the three task branches into `easy-use-scale-fit` (`git merge --no-ff`), resolve `config.py`/`run.py`/`__init__.py` overlaps, run the suite in the container, ruff, commit the merge.
- [ ] **Step 2:** README quickstart → the spec's three lines plus `cellsam3 track-movie`, and the paragraph "no diameter needed; pass `cell_diameter=` for sparse fields".
- [ ] **Step 3:** `docs/DEPLOYMENT.md`: API section adds `read_movie`, `estimate_diameter`, `segment(..., cell_diameter="auto")`, `write_overlay`, `write_labels_tif`; CLI table adds `track-movie` and the new `track` flags (`--diameter auto`, `--no-auto-fit`); "Memory" paragraph replaced by "Which GPU do I need" with the lever order and a table placeholder `_(filled by Task 6)_`; verification status adds placeholders for Task 6.
- [ ] **Step 4:** `docs/examples/macrophages.md`: the seven MSK movies (axes `QYXS`, 64 frames, 2867² except `3t3_death_2/fov3` 1945², macrophage channel = sample 0, prompt `wholecell`), the measured diameters table (3t3_death_1/fov1 99.2, fov2 108.9; 3t3_death_2/fov1 93.0, fov2 98.7, fov3 98.3; no_death/fov1 97.2, fov2 117.2), the one-command run, the Python three lines, and "what a 48 GB run prints" placeholder for Task 6.
- [ ] **Step 5:** Commit: `docs: quickstart without a diameter, any-GPU section, macrophage example`.

## Task 6: Calibration and real-model verification on one H200 (sequential, after 5)

**Files:**
- Create: `scripts/calibrate_gpu.slurm` (committed; cluster-specific paths in variables at the top),
  `docs/superpowers/specs/2026-10-22-gpu-calibration.md`,
  `docs/superpowers/specs/2026-10-22-real-model-runs/*.json` (reports only)
- Modify: `cellsam3/video/fit.py` (`PEAK_K_GIB`, `BASE_GIB`, side exponent if the fit says so),
  `docs/DEPLOYMENT.md`, `docs/examples/macrophages.md` (fill the placeholders)

Paths: `MYOUT=/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill`,
`G=/resnick/groups/vanvalenlab/etsou`, container `$G/cellsam3_b300.sif`, weights
`--weights $MYOUT/ckpt_final_step03500.pt --backbone-ckpt $MYOUT/experiments/retrain_cont_final/soup_15_34.pt --tracker-ckpt $G/hf_cache/sam3.1_multiplex.pt`,
macrophage frames `$MYOUT/_adhoc/msk_20260911/ctc/MSK-3t3_death_1/fov1`, CTC
`$G/datasets/ctc/Fluo-N2DL-HeLa/02` (92 frames). SLURM header: `--partition=gpu
--gres=gpu:nvidia_h200:1 --cpus-per-task=16 --mem=192G --time=06:00:00`, env
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `PYTHONPATH=<repo>`.

- [ ] **Step 1:** Array job of 8 tasks: {macrophage fov1, HeLa/02} × {pool 768; pool 384; pool 768 `--chunk-frames 32`; pool 384 `--offload`} with `--no-auto-fit --max-gpu-gib 500 --diameter <99.2 | 23.3>`, `--report` to `$MYOUT/_deploy_calib/<tag>.json`, stdout to `logs/`. Parse every `peak=…GiB` line with the window's `side` and the run's pool and frames per pass.
- [ ] **Step 2:** Fit `log(peak - base) = log K + a*log(frames) + b*log(pool) + c*log(side)` by least squares; also the constrained fit `a=b=1`. Pick the constrained fit if its worst residual is within 1.5x; report both. `base` = the smallest peak observed minus its model term, or the `peak` of a 1-frame probe if one is cheap to add. Write the table and the fit to `docs/superpowers/specs/2026-10-22-gpu-calibration.md`; set `PEAK_K_GIB`, `BASE_GIB` and, if `c` is not 2 within 0.3, the side exponent in `fit.estimate_window_gib`.
- [ ] **Step 3:** Second job, 3 tasks: (a) `estimate_diameter` on all seven macrophage movies (a short Python driver using `read_movie(channel=0)` on the raw TIFFs under `/resnick/groups/vanvalenlab/eemerson/macrophages/MSK/20260911-AN_fibroblast-death/<cond>/fovs/full_scale/registered/<fov>.tiff`, read-only) → table of estimated vs recorded d; gate: all within 10%. (b) `cellsam3 track` on fov1 with `--diameter 99.2 --no-auto-fit --max-gpu-gib 500` → compare `RES` with `$MYOUT/_adhoc/msk_20260911/_res/msk0911_final/MSK-3t3_death_1/fov1` by per-frame Hungarian matching on IoU (scipy) → mean matched IoU ≥ 0.95 and track count within 5%. (c) the same movie with `--max-gpu-gib 45` and auto-fit → completes; `report["fit"]["levers"]` non-empty. Save the three reports under `docs/superpowers/specs/2026-10-22-real-model-runs/`.
- [ ] **Step 4:** Fill the placeholders in `docs/DEPLOYMENT.md` (GPU table, verification status with job ids and numbers) and `docs/examples/macrophages.md` (what the 45 GiB run printed). If a gate fails, stop and report; do not loosen the gate.
- [ ] **Step 5:** Suite green, ruff clean. Commit: `calib: per-window GPU peak from H200 measurements; real-model runs recorded`.

## Task 7: Finish (orchestrator)

- [ ] Whole-branch review by a fresh reviewer agent against the spec (correctness, the anti-goals, the review-focus list).
- [ ] Push `easy-use-scale-fit`, open the PR into `deploy-latest-model` with the spec summary, the verification numbers and the Claude attribution footer; squash-merge when CI (if any) and the container suite pass; delete the branch.
- [ ] Reply to the macrophage owner's question with the new install line and `track-movie` command.
