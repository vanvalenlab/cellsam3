# Pip-installable array API — plan

Spec: `docs/superpowers/specs/2026-10-20-array-api-package-design.md`. Branch `array-api-package`.
Test command: `python3 -m pytest tests/test_tracking_*.py tests/test_segment_loader.py -q`
(system python 3.10 has torch 2.10; `tests/test_halo_tiled_predictor.py` fails before this work
for missing data and is not a gate).

## Task 1 — package layout and packaging (sequential, first)

1. `git mv` per the spec's layout table: `inference/loader.py -> cellsam3/model.py`, the four
   tiling files -> `cellsam3/tiling/`, `fa3_patch.py -> cellsam3/_fa3.py`, `tracking/ ->
   cellsam3/video/`, `cellsam3_infer.py -> cellsam3/cli.py`, `deploy_manifest.json ->
   cellsam3/deploy_manifest.json`.
2. Rewrite imports to `cellsam3.*` (`tracking.` -> `cellsam3.video.`; `.halo_tiled_predictor` ->
   `cellsam3.tiling.halo_tiled_predictor`; `_apply_fa3` imports `cellsam3._fa3`, no sys.path hack;
   CLI `MANIFEST` via `importlib.resources`).
3. Re-export shims at `fa3_patch.py` and `inference/{halo_tiled_predictor,tiled_predictor,
   stitcher,tile_generator}.py` (`from cellsam3.tiling.x import *` plus explicit names that `*`
   misses, e.g. underscore names the training code uses — grep for them). Keep
   `inference/__init__.py` working.
4. `cellsam3/__init__.py`: `__version__ = "0.1.0"`, lazy `load_model`, `segment` (module
   `__getattr__`, so `import cellsam3` needs no torch). `cellsam3/tiling/__init__.py` exports.
5. `pyproject.toml` per spec. `[tool.setuptools.packages.find] include = ["cellsam3*"]`,
   package-data for `deploy_manifest.json`. `[project.scripts] cellsam3 = "cellsam3.cli:main"`.
6. Update test imports (`tests/test_tracking_*`, `test_segment_loader.py`,
   `make_golden_tracking.py` stays as is — it documents the old code and is not run).
   `tests/conftest.py` puts `tests/` on `sys.path` if needed; drop root sys.path hacks.
7. Suite passes (99 passed baseline). Commit.

## Task 2 — array internals, `track_video`, `write_ctc`, CLI (after Task 1)

1. `video/frames.py`: `to_gray01(a)` (today's `read_gray01` rule on an array; raise on ndim != 2);
   `read_gray01(path)` = PIL read + `to_gray01` (keep the channel-0 rule ONLY for files, as today,
   so the CLI output does not change). `load_frames` stays for the CLI.
2. `video/sequence.py`: `run_sequence(demo, frames, cfg, prompt, verbose)` over preprocessed
   frames, returns `(labels, rows, report)` using the in-memory assembler. Prompt resolution
   (`prompt_for(dataset)`) moves to the caller.
3. `video/assemble.py`: `assemble_labels(make_canvases, n_frames, H, W, bridge...) -> (labels
   int32 (T,H,W), rows (N,4) int64, stats)` doing the same three passes; pass 3 fills the array.
   `write_res` removed or reduced to a call of the writer.
4. `video/lineage/`: `load_stats(labels)`, `FrameRows(labels, raw_frames)` (raw frames: user's
   arrays, `_norm_img` as today), `emit(labels, lin) -> (labels, rows)`,
   `add_parent_links(labels, raw_frames, ckpt_path, cfg, verbose) -> (labels, rows, info)`.
5. `video/api.py`: `TrackedVideo` (labels, rows, report; properties `tracks`, `parents`,
   `n_tracks`, `n_frames`, `__repr__`), `load_video_model(detector, backbone, tracker,
   lineage=None, max_num_objects=768, use_fa3=False)` (stores lineage path on the demo or a small
   wrapper), `track_video(...)` per spec, `write_ctc(result, out_dir, digits=None)`.
   `video/__init__.py` exports these lazily plus the config names. `run.track(input_dir,
   output_dir, ...)` becomes: read folder -> `track_video` -> `write_ctc(digits from stems)`.
6. `cli.py`: `track` path uses the new `run.main`. Same flags.
7. Tests: move dir-based tests to arrays where the unit changed; keep folder tests for the CLI
   path. New `tests/test_tracking_parity.py`: for each golden case, `track_video` with the same
   config and `GoldenDemo` gives identical `labels` and rows; `write_ctc` output re-read equals
   the golden masks (uint16) and `res_track.txt` rows; old folder path via `run.track` also
   equals goldens. Tests for `to_gray01` dtype rules and the ndim error.
8. Suite passes. Commit.

## Task 3 — docs (parallel with Task 2; docs files only)

`docs/DEPLOYMENT.md`: install via `pip install` (torch first, then sam3 at `9f22cb9`, then
`pip install "cellsam3[local] @ git+https://github.com/vanvalenlab/cellsam3.git@deploy-latest-model"`
or `pip install -e ".[local]"`), the Python API first (spec's example), CLI second
(`cellsam3 segment|track|manifest`), manifest key mapping to both `load_video_model` kwargs and
CLI flags, memory note. Add a short `README.md` (none exists at root? check) pointing to it.
Update `CLAUDE.md` references to `cellsam3_infer.py`/`tracking/` if any. Commit.

## Task 4 — verify and ship (orchestrator)

Fresh `uv venv` in scratchpad: `uv pip install .` (no extras) -> `python -c "import cellsam3;
import cellsam3.video"`, `cellsam3 --help`, `cellsam3 manifest`. Full suite. Code review.
Push, PR into `deploy-latest-model`, merge when green.
