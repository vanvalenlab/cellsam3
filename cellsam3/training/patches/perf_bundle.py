"""The E0.8 patch bundle — proven, measured, and previously enabled in ONE slurm of 21.

WHY THIS MODULE EXISTS
----------------------
E0.8 wrote four patches, smoke-tested them individually, measured the winning combination,
and wired them into `experiments/E0.8_augfix_anchor/train_e08.slurm`. **And nowhere else.**
The anchor did not set them. Nor did E1.x, E2.x, or the E5.x arms. So every run except E0.8
paid ~15% more wall-clock than it needed to AND trained with frozen augmentation.

This module is the bundle, in one place, applied in the order E0.8 proved. Every runner
imports it; no runner re-derives it.

WHAT IS IN IT (and what is deliberately NOT)
--------------------------------------------
    GRAD_SYNC_FIX           ON   -2.0%  (s1). The trainer computed grad-norm with a Python
                                 loop over EVERY parameter -- ~1,465 blocking GPU->CPU syncs
                                 per optimizer step -- and threw away the norm that
                                 clip_grad_norm_ already returns. rel. diff 1.4e-08.
    COMPILE_COVERAGE_FIX    ON   SAM3 compiles only the ViT + seg head; the transformer
                                 enc/dec ran EAGER, so their MXFP8 quantization casts were
                                 unfused standalone kernels. compile is what makes MXFP8 pay.
    ROPE_REAL_FIX           ON   SAM3 builds RoPE as a COMPLEX tensor; Inductor cannot codegen
                                 complex ops, so RoPE silently fell back to eager INSIDE the
                                 compiled ViT (it says so in every log, 8x per run).
    EPOCH_PROPAGATION_FIX   ON   *** NOT A PERF FIX — THIS CHANGES THE TRAINING DATA. ***
                                 set_epoch() never crossed the persistent_workers fork, so the
                                 random crop, the zoom jitter and the nuclear-channel dropout
                                 were IDENTICAL every epoch. See the caveat below.

    COMPILE_TEXT            OFF  MEASURED TO CRASH (smoke s3, job 64966267). VETextEncoder.forward
                                 takes RAW STRINGS and runs the tokenizer inside forward, so
                                 fullgraph=True tries to trace Python string manipulation and dies.
    MATCHER_THREAD_FIX      OFF  MEASURED +8.3% SLOWER on-node (s2). The login-node 1.73x was a
                                 mirage: 8 ranks x 8 threads oversubscribe ~48 physical cores.

MEASURED (E0.8 ablation, and the full run)
------------------------------------------
    s0  all off                                          5.06 s/it   == the E0.7 anchor (the
                                                                        check that proves the
                                                                        env-gating is honest)
    s6  grad_sync + compile(no text) + rope_real + epoch  4.70 s/it   -7.1%
    full E0.8 run                                        4.26 s/it   vs 5.03 -> -15%

The -7.1% is the clean single-variable attribution from the (short) smoke; the -15% is what a
full 100-ep run actually delivered, once compile warmup amortized. Budget with the latter.

!! CAVEAT — EPOCH_PROPAGATION_FIX CHANGES THE TRAINING DISTRIBUTION. !!
An arm running this bundle is NOT comparable to a baseline that did not. Combined with the
2026-07-12 border-mode and loss-clamp fixes, **the anchor must be re-run** before any Tier-5
result means anything. See experiments/README.md.

OVERRIDE
--------
Every switch is still an env var, so any of them can be flipped for an A/B without touching
code. Setting e.g. GRAD_SYNC_FIX=0 restores the old behavior for that one patch.
"""
import logging
import os
import sys

logger = logging.getLogger(__name__)

_applied = False

# The patches live in the E0.8 folder. Resolve it ourselves rather than making every slurm
# carry it on PYTHONPATH -- that is exactly the footgun that made E2.1 unlaunchable.
# NOTE the dirname(dirname(...)): this module lives in patches/, so the repo root is ONE LEVEL
# UP. Getting this wrong resolves to patches/experiments/... which does not exist -- and the
# apply() below raises rather than no-op'ing, precisely so that mistake cannot go unnoticed.
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_E08_DIR = os.path.join(_REPO, "experiments", "E0.8_augfix_anchor")

# name -> default. These are the E0.8-PROVEN values, not guesses.
_SWITCHES = {
    "GRAD_SYNC_FIX": "1",
    "COMPILE_COVERAGE_FIX": "1",
    "ROPE_REAL_FIX": "1",
    "EPOCH_PROPAGATION_FIX": "1",
    "COMPILE_TEXT": "0",        # crashes — do not turn on without the tokenizer surgery
    "MATCHER_THREAD_FIX": "0",  # measured SLOWER on-node
}


def _on(name: str) -> bool:
    return os.environ.get(name, _SWITCHES[name]).strip().lower() in ("1", "true", "yes", "on")


def apply() -> None:
    """Apply the E0.8 bundle. Idempotent. Must run AFTER b300_patch and BEFORE mxfp8_patch.

    Order is the one E0.8 proved: compile_coverage -> rope_real -> epoch_propagation ->
    grad_sync, then (in the caller) mxfp8_patch LAST, so it swaps Linear->MXLinear on top of
    an already-compiled graph.
    """
    global _applied
    if _applied:
        return

    if not os.path.isdir(_E08_DIR):
        raise RuntimeError(
            f"[perf_bundle] E0.8 patch dir not found: {_E08_DIR}. Refusing to no-op silently — "
            "that is the exact failure this module exists to prevent."
        )
    if _E08_DIR not in sys.path:
        sys.path.insert(0, _E08_DIR)

    # Defaults are applied to os.environ so the individual patches (which read env themselves)
    # see them. An explicitly-set env var always wins.
    for name, default in _SWITCHES.items():
        os.environ.setdefault(name, default)

    on = [k for k in _SWITCHES if _on(k)]
    off = [k for k in _SWITCHES if not _on(k)]
    logger.info(f"[perf_bundle] ON : {', '.join(on) or '(none)'}")
    logger.info(f"[perf_bundle] OFF: {', '.join(off) or '(none)'}")
    if _on("EPOCH_PROPAGATION_FIX"):
        logger.info(
            "[perf_bundle] NOTE: EPOCH_PROPAGATION_FIX is ON — this CHANGES THE TRAINING DATA "
            "(crop/zoom/dropout now vary per epoch). Not comparable to a pre-fix baseline."
        )
    if _on("COMPILE_TEXT"):
        logger.warning(
            "[perf_bundle] COMPILE_TEXT=1 — this CRASHED in E0.8 smoke s3 (the text encoder "
            "tokenizes raw strings inside forward()). You are on your own."
        )
    if _on("MATCHER_THREAD_FIX"):
        logger.warning(
            "[perf_bundle] MATCHER_THREAD_FIX=1 — E0.8 measured this +8.3% SLOWER on-node."
        )

    # Order matters. compile first (so later patches see the compiled modules), then rope,
    # then the dataloader fix, then grad-sync.
    import compile_coverage_patch
    import rope_real_patch
    import epoch_propagation_patch
    import grad_sync_patch
    import matcher_thread_patch

    compile_coverage_patch.apply()
    rope_real_patch.apply()
    epoch_propagation_patch.apply()
    grad_sync_patch.apply()
    matcher_thread_patch.apply()   # self-gates on MATCHER_THREAD_FIX (default 0)

    _applied = True
    logger.info("[perf_bundle] APPLIED (E0.8 recipe — measured 4.26 s/it vs 5.03 baseline)")
