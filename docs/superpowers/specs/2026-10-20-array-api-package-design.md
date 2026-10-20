# Pip-installable `cellsam3` with an array API — design

Approved 2026-10-20. Branch `array-api-package`, stacked on `deploy-latest-model` (PR #7).

## Intent

`deploy-latest-model` runs only as scripts from a checkout (`python cellsam3_infer.py ...`), and
tracking reads a CTC folder of `t*.tif` and writes a CTC RES folder. The user wants what
`public-release` ("main") gives: `pip install` the repo, then pass numpy arrays and get numpy
arrays back.

## Target API

```python
import cellsam3
from cellsam3.video import load_video_model, track_video, write_ctc

model  = cellsam3.load_model("soup_15_34.pt")
labels = cellsam3.segment(model, image, cell_diameter=30)           # (H, W) int32

demo   = load_video_model(detector="ckpt_final_step03500.pt", backbone="soup_15_34.pt",
                          tracker="sam3.1_multiplex.pt", lineage="lineage.pt")  # lineage optional
result = track_video(demo, frames, cell_diameter=30, text_prompt="nuclear")     # or preset=NAME
result.labels    # (T, H, W) int32, ids persistent
result.tracks    # {id: (first, last)}
result.parents   # {id: parent_id}, 0 = none
result.report    # run report (today's dict)
write_ctc(result, "01_RES")   # mask<NNN>.tif + res_track.txt, identical to today's output
```

Names follow `public-release` (`load_model`, `segment`, `load_video_model`, `track_video`,
`TrackedVideo`). Checkpoint arguments differ, because this model needs up to four files.

`track_video(demo, frames, *, preset=None, cell_diameter=None, text_prompt=None, config=None,
lineage_config=None, verbose=True, **overrides)`: `config` is a full `TrackingConfig`; else
`preset(name)` or `TrackingConfig()` plus `cell_diameter`/`text_prompt`/`overrides`. Errors
when no diameter results. Lineage runs when `demo` was loaded with a lineage checkpoint.

## Inputs

`frames`: `(T, H, W)` array or sequence of `(H, W)` arrays, any dtype. Gray scaling is today's
`read_gray01` rule (integers / dtype max; floats left alone if max <= 1.5, else /255 or /65535).
A frame with more than two dimensions raises `ValueError` (today's reader silently takes
channel 0). The raw frames, not the preprocessed ones, feed the lineage node features, as today.

## Layout (moves, not copies)

| new | old |
|---|---|
| `cellsam3/__init__.py` | — (exports `load_model`, `segment`, `__version__`) |
| `cellsam3/model.py` | `inference/loader.py` |
| `cellsam3/tiling/` | `inference/{halo_tiled_predictor,tiled_predictor,stitcher,tile_generator}.py` |
| `cellsam3/_fa3.py` | `fa3_patch.py` |
| `cellsam3/video/` | `tracking/` |
| `cellsam3/cli.py` | `cellsam3_infer.py` |
| `cellsam3/deploy_manifest.json` | `deploy_manifest.json` |

Old paths used by training code (`fa3_patch.py`, `inference/{halo_tiled_predictor,
tiled_predictor,stitcher,tile_generator}.py`) become one-line re-export shims. `tracking/`,
`inference/loader.py` and `cellsam3_infer.py` are removed (only the deploy code used them).
Training stays outside the package.

## Internals

- `run_sequence(demo, frames, cfg, ...)` takes preprocessed frames, returns shards + plan + report
  without writing.
- `assemble.write_res` splits into `assemble_labels(...) -> (labels, track_rows, stats)` (same three
  passes, in memory) and a writer. Track rows are `(label, first, last, parent)`.
- Lineage: `load_stats(labels)`, `FrameRows(labels, raw_frames)`, `emit(labels, lin) -> (labels,
  rows)` work on arrays. `add_parent_links(labels, raw_frames, ckpt, cfg)` returns
  `(labels, rows, info)`.
- `write_ctc(result, out_dir)` writes `mask{t:0{digits}d}.tif` (uint16, zlib) and
  `res_track.txt`; `digits` defaults to `max(3, len(str(T-1)))`; the CLI passes the value
  derived from input file stems, as today.
- CLI: `cellsam3 segment|track|manifest`, same flags as today; `track` reads the folder,
  calls `track_video`, writes with `write_ctc`.

## Packaging

`pyproject.toml` (setuptools), modelled on `public-release`: base deps numpy, scipy, Pillow,
tifffile; extra `local` = torch>=2.8, opencv-python-headless<4.10, scikit-image>=0.20,
numpy<2; extra `dev` = pytest, ruff. `requires-python >= 3.10`. Console script `cellsam3`.
SAM 3 is installed separately (commit `9f22cb9`); `CELLSAM3_SAM3_PATH` still works.
No weight download / registry.

## Non-goals

napari, server, MPS/CPU support, weight hosting, training-code changes.

## Known cost

`result.labels` holds the whole volume (1000 x 1024² int32 ≈ 4 GB). Today's writer streams to
disk. Documented in the docstring.

## Verification

- Existing tests move to the new imports and pass (baseline: 99 passed, 1 skipped,
  `test_halo_tiled_predictor_bijection` fails before this work for missing data).
- Parity test: `tests/make_golden_tracking.py` ran the pre-refactor folder tracker (commit
  19541dd) on four stub-model cases (single window; with lineage; 16-window grid; grid with
  `chunk_frames=5`) and saved `tests/fixtures/golden_tracking.npz`. `track_video` on the same
  frames must give identical labels and track rows; `write_ctc` must give the same files.
- Fresh uv venv: `pip install .` then `import cellsam3`, `cellsam3 --help`.
- Real-model tracking stays unverified, as `docs/DEPLOYMENT.md` states.
