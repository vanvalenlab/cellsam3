# Reference map: the v6 GT-free path (`cleanroom/l141_challenge.py`, training repo `4b413174`)

Static reading by a research agent, 2026-11-29; the solver finding was checked by hand
(`dag_schema.py:285-323`). About 151 functions / 4,290 lines are reached (lineage ~2,880).

## Main finding: the decode is greedy, not HiGHS

`lineage_p5.json` has `"solver": "highs"`. `dag_schema.solve_dag_milp` runs `scipy.optimize.milp`
only when `solver == "milp"` (`dag_schema.py:293`); every other value takes the else branch
(`info["solver"] = "greedy"`, `:320-321`), then `_greedy(evs, rows)`. So v6 decodes with the
greedy packer. Log 141 and the method text say "HiGHS MILP". A port must keep `_greedy` exactly.

## Functions reached, by step

**Step 0 driver:** `l141_challenge.main` 416-459, `run_sequence` 342-413, GT guard (`install_gt_guard`
91-95, `_gt_hook` 78-85, `is_gt_path` 68-71), `_fresh`, `_sha256`, `_dump`, `_read_rows`, `_masks`,
`_num` (`re.sub(r"\D","")`). Env set only under `__main__` (`:42-49`): `OMP/MKL/OPENBLAS_NUM_THREADS=1`,
`MKL_CBWR=AVX2,STRICT`, `DNNL_MAX_CPU_ISA=AVX2`, `P4_BUNDLE_THREADS` default 1.

**Step 1 DET maps:** `det_maps` 149-183 (tifffile zlib), `div_detvsres.load_det_windows` 229-241,
`_crop` 81-86, `detassemble.assemble` 45-124 (`ndimage.find_objects`, `np.unique(axis=1)`),
`window.interiority` 233-256, `l54_trackastra.relabel_consecutive` 62-72 / `same_partition` 75-84,
`l81_mit.img_frames` 110-111 / `_num` 105-107 (last digit group).

**Step 2 admission:** `admit_term` 188-202, `l135_cand_eval.fuse_terminal_2f` 291-463,
`_terminal_step_frame` 172-288, `_parent_proximity_mask` 133-156 (`ndi.maximum_filter`),
`_raw_log_abs_snr` 109-130, `_count_det_inside_trk` 159-169, `_link_or_copy`, `_atomic_json`;
`dffuse._areas/_pairs/_num/hungarian_iou` 133-153 (`linear_sum_assignment`) / `write_frame` 568-572
(uint16 zlib); `div_frontier.diam`; `l54_trackastra.lineage_violations` 127-146; `l81_mit.imread`
122-135 (Pillow fallback without imagecodecs), `read_gray` 138-145 (float32), `read_mask`.
Constants `MIN_TERM_AREA=20`, `MIN_TERM_LOG_SNR=0.50` (`l135_cand_eval.py:74-75`).

**Step 3 plain DF:** `plain_df` 207-255, `dffuse.fuse_frame` 156-200, `Stack.__init__` 526-532,
`Stack.step` 534-565. `MATCH_IOU=SPLIT_IN=SPLIT_COVER=KEEP_MIN=0.5`, `LINK_IOU=0.3` (`dffuse.py:98-102`).

**Step 4 lineage:** driver `l141_challenge.lineage` 260-324.
- stats: `div_frontier.load_stats` 96-142 (pickle cache), `_atomic_pickle_dump`, `A`, `C`,
  `Lineage.__init__/cut/by_birth/frame_map/comp_tracks`.
- cands: `linchallenge.p4_cands` 48-66, `_load` 152-156; `lincand.params_key` 103-104 (sha1 of
  `json.dumps(cand, sort_keys=True)`, 12 hex); `dag_cand.build_unit_hypergraph` 707-1224 (GT branch
  1162-1224 pruned; returns at 1147-1161 with `sc=None`), `compute_constellation_kinematics` 461-499,
  `FrameWindowCache.*` 259-454; `lincand._alive_index/_cut_opts/_mother_x/pair_feats/_norm_img`;
  `nodefeat.node_features` 59-116.
- crops: `l136_vis_data.extract_vis_arrays` 226-295, `extract_group_and_opt_patches` 136-185,
  `enclosing_group_window`, `frame_quad`, `frame_bboxes`, `_FrameWindowLRU.*`; `l81_mit.axis_weights`,
  `eq_diam`, `frame_geoms`, `quantize`, `res_masks`.
- predict: `l139_ctc_p4_train.predict_p4_bundle_cpu` 174-225, `_prepare_cand_for_bundle_infer`
  91-120, `_build_base_scorer_from_member` 123-141, `_predict_base_member_cpu` 145-170;
  `l137_p4_train.build_vis_dag_model_v4` 253-271, `_load_p4_ckpt_state` 468-472,
  `predict_unit_dag_p4` 487-535, `_slice_unit_groups_p4` 453-465, `_is_dfh_family`;
  `dag_train._slice_unit_groups` 936-981, `_slice_unit_merges`, `to_model_batch` 542-581;
  `l136_vis_train.to_model_batch_vis` 512-527; `l138_val_infer.average_fold_seed_logits` 149-164.
- model (torch): `VisDAGModelV4` (`l137_p4_train.py:88-250`) <- `VisDAGModel` (`l136_vis_train.py:175-251`,
  `GroupFPNStem`, `_ResGNBlock`, `_init_small_proj`) <- `EventDAGModelV2` (`l135_train.py:114-120`) <-
  `EventDAGModel` (`dag_model.py:142-202`, `MergeHead`, `SymmetricKymoEncoder`, `_norm_kymo`,
  `swap_kymo_uint8`, `_mlp`, `_positions`); `linmodel.EventScorer` 57-100.
- decode: `linchallenge.p4_decode` 69-105; `dag_schema.build_dag_events_schema` 591-709,
  `solve_dag_milp` 275-335, `build_constraint_sets` 126-248, `_cut_rows_split_and_clump`, `_greedy`
  251-267, `_sort_key`, `apply_dag_events` 338-513, `TrackEventDAG.*`, `check_dag` 516-543,
  `project_to_ctc_lineage` 568-588; `lindecode.apply_base_events` 199-249, `_base_index`,
  `check_lineage` 252-271. (`apply_dag_events` / `check_dag` only validate.)

**Step 5 output:** `l138_val_data.build_trk_term_hybrid` 239-337, `precompute_df_provenance` 192-236
(re-runs `fuse_frame` + `Stack`, asserts equal to the saved DF); `l67_sites.record` 181-192;
`l59_hybrid.protected_sets/hybrid_frame/build_h/v2_frame` (`W=2`, `OFF_P=70000`, `OFF_D=140000`);
`l56_tonly.build_t` 54-124, `_runs`, `relabel`, `_write_res_track`; `res_validate.validate_dir` 66-155.

**Pruned:** `FastScorer`, `verify_bc2_pairs`, `label_merges_and_clumps`, `gt_division_sites` (sc=None);
`_load_p4_ckpt` (dict path); `apply_d4_pair` and `self.training` branches; `scipy.optimize.milp`
(not reached); `empty_det` 329-339 runs only with `--df-no-det` (used for HSC / MuSC: keep it);
legacy v3/v4 `linchallenge` paths. Cand keys `ambig_window`, `oracle_slack` read only in the GT
branch; `cut` never read (`_cut_opts` always runs); all still enter `params_key`.

## Shard `.npz` schema (`track.py:save_shards` 2358-2394)

File `<DS>__<SEQ>.npz`, `np.savez_compressed`. `w<index>` tracker labels uint16 `[T,side,side]`
(not read by l141). `d<index>` detections uint16 `[T,side,side]`, only when `s.dets` is not None.
`_meta`: uint8 bytes of json: `plan` (`native_h`, `native_w`, `d_native`, `target`, `model_input`,
`side`, `overlap`, `windows`, `n_windows`, `scale`, `apparent_diam`, `tiled`; `window.py:84-117`),
`stems`, `meta` (prompt, target, digits, clahe, norm, knobs_tag, weights, assoc, diameter, admit_*,
chunk_*, capped_*, `save_detections: true` when on), `shards` list (`index`, `window{y,x,side}`,
`local_to_obj`, `n_objects_per_frame`, `overlap_pixels`, `linked`, `init_frame`, `restarts`,
`truncated_at`, `init_trail`, `split_events`). l141 uses `meta.save_detections` (refuses if
false), per shard `index` + `window`, `plan.native_h/native_w`; each `d` has `shape[0] == T`. The
window position `si` in `assemble` is the list order of `_meta.shards`; object id
`si * 2**20 + label` (`div_detvsres.py:47`). Window pixel (i,j) -> native (y+i, x+j); `_crop` clips.

Recorder (`detrecord.py`): `install(demo)` wraps `demo.run_backbone_and_detection` (`:149-215`),
installed AFTER `admit.install` (`track.py:4417-4430`); needs `--assoc sam3`. Frame index from
`kwargs["frame_idx"]` or `a[0]`. `paint`: `det_out["mask"][0]` low-res logits, entries with `pos[0]`
true, `> 0`, nearest upsample `(arange(side)*h)//side`, labels 1..K in detection order, later index
wins (`:96-121`). Last write per frame wins; `set_window` resets per window (`track.py:413-415`);
`drain()` -> uint16 `[T,side,side]`, zeros for unscored frames (`:132-142`); stored in `Shard.dets`
(`track.py:637`, `:1086`).

## Bundle format (`l139_ctc_p4_train.cmd_select_final_1c_and_bundle` 1107+, dict 1199-1208)

`{"kind": "p4_vis_dag_milp_bundle", "role", "params_key", "bias_split": 0.0, "bias_clump": 0.0,
"E_star_bo", "E_star_dag", "members": [15]}`; member `{"fold" 0..4, "seed" 0..2, "base": {state_dict,
norm, token, sources, model_cfg, ckpt_src}, "dag": {state_dict, norm, sources, ckpt_src}}`. l141 checks
`kind` and `params_key` (= `a33373fa51cb` for `lineage_p5.json`). Base: `linmodel.EventScorer(14, 20,
5, width/layers/heads/arch/dropout from model_cfg, max_tokens=96, n_sources=len(sources) if token
else 0)`, strict load, one pass over all groups; outputs become `base_null_logit` / `base_pair_logit`
inputs of the DAG. DAG: `build_vis_dag_model_v4(n_sources=len(dag.sources), source_dropout=0.0,
use_d4_aug=False)`, dims 14/8/20/5/14/10/14, width 128, 2 layers, 4 heads; `load_state_dict(strict=False)`
allows only a missing `src_pair_bias`; chunks of 256 groups, merges in chunks of 512. Ensemble
(`l138_val_infer.py:149-164`): exactly (k 0..4, s 0..2); mean of 5 folds per seed in float64 ->
float32, then mean of 3 seeds in float64 -> float32. Source: `"CTC"` (`cfg default_source`),
`s_idx = sources.index("CTC")` else -1; `group_is_dfh=0` for trk / trk_term.

## l141 CLI

`--res` tracker RES, `--shards` npz (or dir + `--dataset/--seq`), `--img` raw `t*.tif`, `--out`
(replaced), `--lineage-config`, `--lineage-ckpt`, `--work` (default `<out.parent>/_work/<out.name>`),
`--report`, `--df-no-det` (plain DF and hybrid get all-zero DET; admission and lineage keep real DET).

## Byte-identity gotchas

- Greedy order key `(-w, t, g, i)` (`dag_schema.py:256-259`); `w = float(pl - nl[g] - bias)` from
  float32 (`:631`). Chosen events sorted by `_sort_key`; `apply_base_events` sorts `(t, mother)`.
- Merge logits do not reach the output (`include_merges=False`, `linchallenge.py:88`), but merge
  candidates feed clump features.
- DAG chunked by 256 (padding width depends on chunk); base scorer unchunked. Torch:
  `use_deterministic_algorithms(True)`, `mkldnn.enabled=True`, `set_num_threads(P4_BUNDLE_THREADS)`
  (`l139:177-183`). Env vars apply only under `__main__`.
- Frame sort orders differ: `load_stats` uses lexicographic `sorted(glob)` with enumerate index as
  t (`div_frontier.py:109,113`); others sort by `_num` (three variants differ).
- Dict insertion order matters: `stats` by first frame then label; `fuse_frame` `ident` = DET
  labels ascending then TRK leftovers; `Stack.step` new ids over `unl` in ident order, track labels
  over `sorted(key)`; `build_t` labels `sorted(todo)` and sorts rows.
- float32 stats: `read_gray` float32, `.mean()/.std()` in `_load_frame` and `_norm_img` on float32;
  crops use float64 matmuls and `np.percentile` (linear).
- TIFF: `write_frame` uint16 zlib; `det_maps` keeps `relabel_consecutive` dtype (uint32 if >= 65536
  labels). Term stack frames 0..T-3 are hard links to TRK files; term `res_track.txt` parents all 0.
- `dfm.CACHE` is a reassigned global; the stats pickle is written then read back.
- Unverified: TIFF bytes depend on tifffile / zlib encoder versions; `nn.TransformerEncoder`
  fast path in eval may differ across torch versions; `linear_sum_assignment` ties across scipy.
