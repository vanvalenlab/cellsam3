# Plan: deploy the v6 system (segmentation, tracking, objects, P5 lineage)

Spec: `docs/superpowers/specs/2026-11-29-deploy-v6-system-design.md`. Branch `deploy-v6-system`
(PR base `deploy-latest-model`). Reference code: `/data/xwang3/Projects/cellsam3-training` at
`4b413174` (call it `TR`); env var `CELLSAM3_TRAINING_REPO` overrides the path in tests.

## Rules for every task

- **Port, do not redesign.** Copy the reference function bodies and keep every float op, dtype
  cast, sort order and dict insertion order. Change only I/O: in-memory arrays in, arrays out.
  Drop GT branches, tier guards, provenance json, caches on disk.
- Shared array types: a label volume is `(T, H, W)` integer, 0 = background. A track table
  `rows` is an `(N, 4)` int64 array `(label, first, last, parent)` (= `res_track.txt`). Raw frames
  are `(T, H, W)` float32 exactly as `TR/cleanroom/l81_mit.read_gray` returns them for the
  `t*.tif` files (raw values, no normalisation).
- **Equivalence test is required** per task: `tests/test_v6_<task>.py` imports the reference
  `cleanroom` module from `TR` (`pytest.importorskip`-style skip when `TR` is absent), writes the
  synthetic inputs as the files the reference reads (`mask%03d.tif` uint16 zlib, `res_track.txt`,
  `t%03d.tif`, shard `.npz`), runs the reference, and requires array-equal output (byte-identical
  masks, equal rows). Use synthetic sequences with moving, dividing, merging and appearing discs,
  noise, and at least one division in the last two frames. Also run the suite: `python3 -m pytest
  -q tests` (one known failure: `test_halo_tiled_predictor_bijection` needs `/data1`, ignore it).
- The research map of the reference (function list with line ranges, shard schema, bundle
  format, byte-identity gotchas) is in the plan appendix below. Read it first.
- No GT anywhere. Commit on your branch with a clear message; do not push.

## Tasks

**T1 — weights and loading** (files: `cellsam3/video/model.py`, `cellsam3/video/api.py`
`load_video_model` only, `cellsam3/model.py`, `cellsam3/deploy_manifest.json`, tests).
- `build_model`: backbone optional. Without it, grow the query bank to the row count of the
  detector-slot checkpoint's `detector.transformer.decoder.query_embed.weight`, then the strict load.
- `load_video_model(weights=None, tracker=..., lineage=None, *, backbone=None, detector=None, ...)`:
  `detector=` is an alias of `weights=` (old call sites keep working).
- `cellsam3.load_model(path)`: when the state dict is in tracker format (keys `detector.*`), map
  the keys back to image-model keys with the inverse of `cellsam3/video/model.py` `_ROUTES`, then the
  current load. Test on GPU with the local files in `/data/xwang3/cellsam3-ckpt-20261007/`:
  every image-model tensor loaded from `ckpt_final_step03500.pt` (tracker format, frozen stage-1
  detector) must equal the one loaded from `soup_15_34.pt`; report the tensors that differ or are
  missing (it may be that the tracker run did not freeze every detector tensor: then report it,
  do not hide it). CPU test with a tiny fake state dict for the key mapping.
- Manifest: entries `weights` (`ckpt_l140_graft_Ffinal.pt`, sha256 prefix `e280d8ab`, full value
  to be filled from the v6 `SW/checkpoints.txt`, keep `null` + note), `sam3_multiplex`, `lineage`
  (`lineage_p5_final_vis_milp.pt`, prefix `904140d4`, params_key `a33373fa51cb`), source commit
  `4b413174`. Keep `cellsam3 manifest` working.

**T2 — detection recording and detection maps** (files: `cellsam3/video/windowtrack.py`,
`cellsam3/video/sequence.py`, new `cellsam3/video/detections.py`, tests).
- Port `TR/cleanroom/detrecord.py` (`install`, `paint`, `set_window`, `drain`) and record
  detections into a new `Shard.dets` (uint16 `[T, side, side]` or None) when
  `TrackingConfig.save_detections` is True (new field, default True; the order of wrapper install
  matters, see the appendix). It must not change the tracks: the fake-model tests and
  `tests/test_tracking_parity.py` must still pass unchanged.
- `run_sequence` returns the shards' detections in its report-free side channel (e.g. a
  `detections` list of `(Window, dets)` in shard list order) without changing its current return
  values for existing callers (add a keyword or attach to the report under a private key; pick
  the least invasive).
- `detections.detection_maps(windows_dets, H, W, T) -> (T, H, W)` = port of `l141_challenge.det_maps`
  (`div_detvsres.load_det_windows`, `detassemble.assemble`, `window.interiority`,
  `l54_trackastra.relabel_consecutive`), with the output dtype rule of the reference.
- `detections.write_shard_npz(path, shards, plan, stems, meta)` writes the reference schema
  (`w<i>`, `d<i>`, `_meta` json bytes) so the reference can read our run (needed by T6).
- Equivalence: synthetic windows/dets -> our maps vs reference `det_maps` on our written npz.

**T3 — objects and output** (new `cellsam3/video/objects.py`, tests).
- `admit_terminal(trk, trk_rows, det, raw, d_native?) -> (term, term_rows, changed)` = port of
  `l141_challenge.admit_term` + `l135_cand_eval.fuse_terminal_2f` and helpers (check what the
  diameter input is in the reference and take the same).
- `plain_df(trk, det) -> (df, df_rows)` = `l141_challenge.plain_df` (`dffuse.fuse_frame`, `Stack`).
- `build_hybrid(trk, det, df, term, lineage) -> (labels, rows)` = `l138_val_data.build_trk_term_hybrid`
  with `precompute_df_provenance`, `l67_sites.record`, `l59_hybrid.*`, `l56_tonly.build_t`. The
  `lineage` input is whatever `p4_decode` produces (agree the type with T4b: use the reference's
  in-memory structure as is).
- `validate_ctc(labels, rows) -> list[str]` = `res_validate.validate_dir` logic in memory.
- Keep the `--df-no-det` behaviour as an option (`df_no_det=True`: plain DF and hybrid get
  all-zero DET; admission and lineage keep the real DET).
- Equivalence: synthetic trk/det/raw; compare term, df and hybrid with the reference functions;
  for the hybrid, feed both sides the same lineage object (build one by hand or from the reference
  decode on the synthetic term stack).

**T4a — P5 candidates and crops** (new `cellsam3/video/lineage/p5_cands.py` (+ helpers module if
large), tests). Port `linchallenge.p4_cands`, `div_frontier.load_stats` (in memory, no pickle),
`dag_cand.build_unit_hypergraph` (GT branch dropped) and helpers, `lincand.*`, `nodefeat.node_features`,
`l136_vis_data.extract_vis_arrays` and helpers, `l81_mit` helpers. Input: term stack, term rows,
raw frames, cand config (from `lineage_p5.json`, copied into the package as
`cellsam3/video/lineage/lineage_p5.json`). Output: the same candidate arrays/dict the reference
`cands.npz` holds. Keep `params_key`. Equivalence on synthetic dividing sequences: every array
of our cands equals the reference's (exact; if a float array differs, find out why, do not loosen).

**T4b — P5 model, bundle predict and decode** (new `cellsam3/video/lineage/p5_model.py`,
`p5_predict.py`, `p5_decode.py`, tests). Port the model classes (`EventScorer`, `EventDAGModel`,
`EventDAGModelV2`, `VisDAGModel`, `VisDAGModelV4` and parts, eval paths only, keep the module
names in `state_dict` keys identical), `predict_p4_bundle_cpu` and its helpers (chunking 256 / 512,
fold-then-seed float64 averaging, torch determinism and thread settings), `linchallenge.p4_decode`
with `dag_schema` (keep the **greedy** path that the v6 config takes: `"solver": "highs"` is not
`"milp"`, so `solve_dag_milp` runs `_greedy`; port the MILP branch too but keep the config value
and behaviour identical), `lindecode.apply_base_events` / `check_lineage`.
- `make_random_bundle(path, cand_cfg, seed)`: builds a bundle of random weights with the reference
  layout (15 members, `kind`, `params_key`, `norm`, `sources` incl. "CTC") — derive `norm` and
  `model_cfg` contents from the training code that writes them (`l139_ctc_p4_train`, `l137_p4_train`).
  Put it in `tests/` helpers (also used by T6).
- Equivalence: reference cands (run the reference `p4_cands` on a synthetic sequence) -> our
  predict vs reference `predict_p4_bundle_cpu` with the random bundle (logits equal at
  float32 exactness in the same process; report any difference), our decode vs reference decode
  (identical events and lineage).

**T5 — integration** (after T1–T4; `cellsam3/video/api.py`, `run.py`, `cli.py`, `__init__`,
remove `cellsam3/video/lineage/{candidates,decode,features,frontier,scorer,step}.py` v3 and its
tests, `LineageConfig` update, README, `docs/DEPLOYMENT.md`).
- `track_video(..., objects=True, lineage=<bundle or demo.lineage_ckpt>)`: track (with
  detections) -> detection maps -> admission -> plain DF -> P5 lineage on the term stack -> hybrid
  -> `validate_ctc` (raise on a FATAL problem). Without a lineage bundle: output = plain DF objects
  with parent 0 (document it). The click-point modes keep their current behaviour (no object step
  unless `detect=True`; document what happens).
- CLI flags: `--weights` (graft), `--tracker-ckpt`, `--lineage-ckpt`, `--no-objects`, `--df-no-det`.
  The CLI sets the thread/ISA env vars of the reference before numpy/torch load where it can.
- Docs: weights table, one-file loading, the four stages, the greedy-decode fact, verification
  status. README quickstart with the new names.

**T6 — equivalence on a real tracker run** (me, after T5). Run the deploy tracker here (old weights,
RTX 6000 Ada) on a CTC-like sequence, write RES + shard npz, run `TR` `cleanroom.l141_challenge`
with a random bundle, and the port: byte-identical hybrid RES. When the user copies the real
weights: end-to-end on `Fluo-N2DL-HeLa-01`, compare with the v6 package RES.

## Order

T1, T2, T3, T4a, T4b in parallel (worktrees, separate files). Then T5. Then T6, review, PR.

## Appendix: reference map

See `docs/superpowers/specs/2026-11-29-v6-reference-map.md`.
