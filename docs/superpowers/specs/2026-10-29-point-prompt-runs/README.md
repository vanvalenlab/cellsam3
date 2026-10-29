# Point-prompt runs (2026-10-29)

Real-model evidence for `docs/superpowers/specs/2026-10-29-track-point-prompts-design.md`. One
NVIDIA H200 (143771 MiB), container `cellsam3_b300.sif`. Weights: detector
`ckpt_final_step03500.pt`, backbone `soup_15_34.pt`, tracker `sam3.1_multiplex.pt` (paths in
`scripts/verify_point_prompts.slurm`). Data: `Fluo-N2DL-HeLa/01` (92 frames, 700 x 1100, 265
GT tracks), `--diameter 23.3`. Clicks: one positive click at the interior point of each GT TRA
marker; cell id = GT TRA id. Outputs (labels, reports) on the cluster:
`/resnick/scratch/xwang3/claude-tmp/pp_gate/out_<job>/`.

## Step 0 spike (one window)

`spike.py`, `spike.slurm`; `spike_5677465_no_prefill.json` and `spike_5677569.json`. Results are
in the spec, "Step 0 results".

## PR 1 gate, job 5680657 (code `655ecfe`, the PR head)

`scripts/verify_point_prompts.py` on a frozen `git archive` of `655ecfe`; 18:55 min.
Files: `gate_5680657_summary.json`, `gate_5680657_<run>.json` (per-cell metrics).

| gate check (spec, "Real-model gate (PR 1)") | result |
|---|---|
| runs 1-3 complete | PASS |
| every clicked cell has a label | PASS (43/43, 43/43, 35/35) |
| run 1 median frame-0 IoU >= 0.7 | PASS (0.893) |
| run 3 median frame-0 IoU >= 0.7 (reached by the backward sweep) | PASS (0.904; only 3 clicked cells are alive on frame 0) |
| run 1 median per-cell fraction >= 0.5 | PASS (1.0) |
| run 2 median fraction within 0.05 of run 1 | PASS (1.0 and 1.0) |
| no two cells merged, on pixels | **FAIL**: run 3 has 5 (frame, label) pairs; runs 1 and 2 have 0 |

`all_pass` is false because of the last check. The ids do not merge: no label is in the
`prompt_labels` of two cells. On pixels, one label covers at least half of two clicked cells'
TRA markers on 5 frames of run 3, all sister pairs:

- cells 135/136, frame 45 (the click frame): the click mask of 135 took about half of 136
  (1138 px against about 660 px on frames 44 and 46). From frame 46 both are correct again.
- cells 139/140, frames 58-61 (and part of 62): the tracker lost 139 at frame 57, and the mask
  of 140 grew over it (1100-1300 px against about 500 px).

This is the model's mask, not the routing, the sweeps or the assembly: in the second case the
lost cell has no mask to compete with. Ruling 2026-10-29 (controller): the check stays as
written and is recorded as failed; `docs/DEPLOYMENT.md` "Limits" states the behaviour; PR 2
(text tracking plus clicks) re-anchors clicked cells with the detector.

### Quality (recorded, not gated)

Per clicked cell over its GT life: fraction of frames on which its labels cover at least half
of its TRA marker, and median IoU with its ST mask on those frames. "text" follows the text-run
label that covers the cell's TRA marker on the click frame.

| run | cells | frac median / mean | IoU median | text frac median / mean | text IoU median | per cell: clicks better / text better / tie | GPU peak | wall |
|---|---|---|---|---|---|---|---|---|
| 0 text only (`preset="Fluo-N2DL-HeLa"`) | 223 tracks | - | - | - | - | - | 33.8 GiB | 224 s |
| 1 clicks on frame 0 | 43 | 1.0 / 0.967 | 0.896 | 1.0 / 0.988 | 0.927 | 0 / 3 / 40 | 8.9 GiB | 303 s |
| 2 = run 1, `chunk_frames=32` | 43 | 1.0 / 0.967 | 0.896 | 1.0 / 0.988 | 0.927 | 0 / 3 / 40 | 7.6 GiB | 174 s |
| 3 clicks on frame 45 | 35 | 1.0 / 0.951 | 0.909 | 1.0 / 0.909 | 0.923 | 6 / 1 / 28 | 7.8 GiB | 389 s |

- Run 2 used the segments `[0, 32]`, `[31, 63]`, `[62, 92]` (report `passes`), and its label
  volume differs from run 1 on 15121 of 543336 foreground pixels. The per-cell numbers are
  equal because most clicked cells divide before the first seam (frame 31) and the metrics are
  coverage counts and medians.
- Run 3 clicks on frame 45 only; its cells' GT lives start before frame 35, so the per-cell
  fraction covers the backward sweep. One cell was found again after a gap inside a pass.
- No click needed the routing fallback.

## Earlier gate run, job 5679980 (code `e33061e`)

`gate_5679980_summary.json`, with the first version of the gate checks (all passed). That
version could not fail when tracking stops after the click frame (final review); the checks
were amended (spec commit `d4246ab`). The label volumes of runs 1-3 are pixel-identical to job
5680657's: the cell renumbering of `655ecfe` does not change tracking.
