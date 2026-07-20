"""Every runtime patch, in one place, split by WHO decides to apply it.

SAM3 is external — cloned to /opt/sam3 inside the container, never vendored, never forked.
So everything this repo needs to change about SAM3 (or about the trainer) is a monkeypatch
applied at startup. That is a deliberate design, not a workaround: `git diff` against upstream
stays empty, and every deviation is a named, env-gated, individually-testable module.

There are two kinds, and the distinction is the whole reason this package exists.

INFRASTRUCTURE — always applied, by scripts/train.py. Not an experiment knob.
    b300_patch      MANDATORY. Repoints Triton's ptxas at CUDA 12.9, dispatches SAM3's
                    inference-only fused ViT-MLP to the non-fused path during training, and
                    patches hf_hub_download. `configure_triton_ptxas()` MUST run before torch
                    is imported — it is the first statement in scripts/train.py for that
                    reason. Without it, B300 (sm_103) compiles nothing.
    fa3_patch       FlashAttention-3 on Hopper/Blackwell. Self-gates on hardware and on
                    flash_attn_interface being present, so it is a no-op elsewhere. Must run
                    BEFORE the trainer is imported (the trainer pulls in build_sam3_image_model
                    at module top).
    perf_bundle     The E0.8 bundle: grad_sync + compile_coverage + rope_real +
                    epoch_propagation. Measured 4.26 s/it vs 5.03 (-15%). Always on. It was
                    enabled in ONE slurm of twenty-one until 2026-07-12, so twenty runs paid
                    the wall-clock AND trained with frozen augmentation.

ARM PATCHES — applied only when a slurm names them in `--patches`. See registry.py.
    freeze_language_patch   Lives here rather than in an experiments/ folder because SEVEN
                            slurms across four arms use it (E1.4, E2.1, E2.2, E2.3 and the
                            standalone freezelang run). It has no single owning arm.
    ...everything else      Lives next to the arm that authored it, under experiments/<arm>/.
                            registry.py resolves those directories itself — no slurm has to
                            put them on PYTHONPATH, which is the footgun that made E2.1
                            unlaunchable and E5.2/E5.3 unstartable.

A NOTE ON GREP
--------------
`registry.py` imports arm patches DYNAMICALLY, by name (`__import__`). So grepping for
`import freeze_language_patch` finds NOTHING and the module looks dead. It is not: it is
named in registry.py's CANONICAL_ORDER and used by seven slurms. Trust the registry, not grep.

ORDER
-----
Load-bearing, and unintuitive — see the long note at the top of registry.py. Short version:
these patches WRAP trainer methods, so the LAST one applied is the OUTERMOST wrapper and its
effect runs LAST. "Apply mxfp8 last" therefore means "let its requires_grad snapshot see the
final freeze state".
"""
