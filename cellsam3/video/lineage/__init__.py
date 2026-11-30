"""P5 lineage (the v6 system): candidates, the 15-member bundle and the greedy decode.

- `p5_cands.build_cands`: the GT-free Track-Event DAG candidates of a term stack, with crops
  (`p5_stats`, `p5_crops`).
- `p5_predict.load_bundle` / `predict_bundle`: the bundle checks and its ensemble logits (CPU,
  `p5_model`).
- `p5_decode.decode`: logits -> chosen division events -> a CTC lineage (`p5_stats.Lineage`).
- `lineage_p5.json`: the candidate and decode config of the v6 bundle (`params_key`
  `a33373fa51cb`); `p5_cands.load_config` reads it.

`cellsam3.video.pipeline.objects_and_lineage` runs them between the admission and the hybrid
output. The modules import torch only in `p5_model` / `p5_predict`.
"""
