"""Division lineage: candidates, the 15-member bundle and the greedy decode.

- `candidates.build_cands`: the GT-free Track-Event DAG candidates of a term stack, with crops
  (`stats`, `crops`).
- `predict.load_bundle` / `predict_bundle`: the bundle checks and its ensemble logits (CPU,
  `model`).
- `decode.decode`: logits -> chosen division events -> a CTC lineage (`stats.Lineage`).
- `lineage.json`: the candidate and decode config of the lineage bundle (`params_key`
  `a33373fa51cb`); `candidates.load_config` reads it.

`cellsam3.video.pipeline.objects_and_lineage` runs them between the admission and the hybrid
output. The modules import torch only in `model` / `predict`.
"""
