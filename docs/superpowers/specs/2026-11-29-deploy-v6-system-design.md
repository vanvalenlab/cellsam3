# Deploy the v6 system (log 140 final model): design

Date: 2026-11-29. Approved by the user in one step (design + segmentation choice).

## Goal

The `deploy-latest-model` package runs the newest CellSAM3 system: the system that the training
repo's log 140 test read measured and that CTC package v6 (log 141) ships. This covers
segmentation, tracking and lineage. The source is `vanvalenlab/cellsam3-training` at `4b413174`,
mainly the GT-free path `cleanroom/l141_challenge.py`.

## What changes

| part | before (port of `ee6072d3`) | after (v6) |
|---|---|---|
| weights | `ckpt_final_step03500.pt` (detector slot) + `soup_15_34.pt` (backbone slot) + `sam3.1_multiplex.pt` | `ckpt_l140_graft_Ffinal.pt` (stage-2 detector `F_final` grafted into the final tracker) + `sam3.1_multiplex.pt` |
| segment | `soup_15_34.pt` | the `F_final` detector, read from the graft (user decision 2026-11-29). `soup_15_34.pt` still loads. |
| tracking | as now | as now, plus detection saving (`--save-detections` equivalent) |
| objects | none (tracker labels) | detection maps -> terminal-frame admission -> plain detection fusion (DF) |
| lineage | v3 transformer (`final_transformer/ckpt.pt`) | P5: hypergraph candidates -> `VisDAGModelV4` 15-member ensemble (`lineage_p5_final_vis_milp.pt`) -> HiGHS MILP decode, bias 0.0 / 0.0 |
| output | tracker labels + v3 parents | the log 138 hybrid (`build_trk_term_hybrid`): DF objects everywhere, admitted tracker objects + decoded lineage at division sites |

The v3 lineage code is removed: this branch holds the latest model only.

## Weight loading

- `build_model` already loads the detector-slot checkpoint with a strict full `load_state_dict`, so
  the backbone overlay is fully overwritten. The only effect of the backbone file is the query
  count (`grow_queries`). New rule: the backbone is optional; without it, the query count comes
  from the detector-slot checkpoint (`detector.transformer.decoder.query_embed.weight`).
- `load_video_model(weights=..., tracker=..., lineage=None, backbone=None)`. The old keyword names
  stay accepted where they map one to one (`detector=` = `weights=`).
- `cellsam3.load_model(path)` accepts a tracker-format checkpoint (the graft): it maps the
  `detector.*` keys back to the image-model keys with the inverse of `_ROUTES`. A test on the
  local `ckpt_final_step03500.pt` (frozen stage-1 detector) must give the same image-model tensors
  as `soup_15_34.pt` for every routed key.

## Pipeline after tracking (port of `l141_challenge` steps 1-5)

New modules (names are a target, the plan can refine them):

- `cellsam3/video/detections.py`: the detection recorder installed during tracking, and the
  assembly of one detection map per frame (dedupe across windows).
- `cellsam3/video/objects.py`: terminal-frame admission (`fuse_terminal_2f`), plain DF
  (`dffuse.fuse_frame` + `Stack`), the hybrid output (`build_trk_term_hybrid`), CTC forest checks.
- `cellsam3/video/lineage/`: P5 candidates (`p4_cands`), the model classes and the bundle loader
  (`predict_p4_bundle_cpu`), the MILP decode (`p4_decode`), `check_lineage`.

All in memory (arrays in, arrays out); files only at the API edges (`write_ctc`, the CLI).
`track_video` runs the four stages; `objects=False` / `lineage=None` turn off the extra stages.

## Equivalence (pass criterion)

The log 141 criterion: byte-identical output masks and `res_track.txt`, not bit-equal
intermediates (floats may differ by environment).

1. Inputs without the new weights: run the deploy tracker here (old weights, RTX 6000 Ada) on
   CTC-like sequences with detection saving on. Write the tracker RES and the shard in the
   format that `cleanroom` reads.
2. Run `cleanroom.l141_challenge` (reference, from the training repo) and the port on the same
   inputs, with a lineage bundle of random weights in the real format (same classes, same
   `params_key` check). Require byte-identical hybrid RES, term stack, DET maps and DF.
3. Unit tests on synthetic arrays for each stage (fast, CPU, in `tests/`).
4. When the user copies the real weights: an end-to-end run on one CTC training sequence
   compared with the v6 package's dry run (`Fluo-N2DL-HeLa-01` RES is byte-identical across H100
   and H200 in log 141, so it is the target).

## Weights (user action)

On the HPC: `/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill/_submission_v6/SW/checkpoints/`
(`ckpt_l140_graft_Ffinal.pt`, `lineage_p5_final_vis_milp.pt`, `sam3.1_multiplex.pt`; sha256 in
`SW/checkpoints.txt`). The manifest gets the full sha256 values from that file.

## Out of scope

The CTC per-dataset presets beyond what exists, the napari plugin, training code.
