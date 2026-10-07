# Plan
1. Segmentation: `load_model`, patches, `segment` CLI, tests. (agent A, dirs: inference/, tests/test_segment*)
2. Tracking: trace default path from `track.py` + lineage; copy to `tracking/`; prune; remove
   cluster paths; scrub comments; smoke test. (agent B, dir: tracking/, tests/test_tracking*)
3. Orchestrator: manifest, `cellsam3_infer.py`, DEPLOYMENT.md, final test run, commits, PR.
