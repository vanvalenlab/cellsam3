"""Runtime patch: swap eligible nn.Linear layers to torchao MXFP8 (experiment E0.0).

Mirrors the freeze_language_patch / fa3_patch / b300_patch monkeypatch
style so NO existing training file is edited. It wraps
``AccelerateTrainer._configure_freezing`` and, AFTER the stock freezing has run,
converts eligible linear layers of ``self.model`` to Blackwell **MXFP8** (block-scaled
FP8, 1x32 microscaling) via torchao's mx_formats.

WHY THIS SEAM.  accelerate_trainer.AccelerateTrainer.setup() runs, in order:
    _setup_model -> _force_norm_layers_fp32 -> _configure_freezing -> _setup_loss
    -> _setup_optimizer -> _setup_data -> _prepare_for_accelerate -> _setup_scheduler
The swap must land AFTER the model exists and BEFORE _setup_optimizer (which buckets
model.named_parameters() into LR groups by name) and BEFORE _prepare_for_accelerate
(device move + DDP wrap). The tail of _configure_freezing is exactly that window — the
same seam freeze_language_patch uses. torchao's MXLinear subclasses nn.Linear and keeps
``.weight`` at the same qualified name, so the optimizer's name-based bucketing is
unchanged and no optimizer edit is needed.

WHAT STAYS bf16 (per experiments.md section 7.7): the presence head, the final scoring head,
and the mask head — the NaN-prone / low-headroom parts the logit clamp protects, plus the one
head the campaign's objective (macro mask F1) is actually computed from. Norms are already
forced to fp32 by the trainer. Linears whose in/out dim is not divisible by 32 are also
skipped (MXFP8 GEMM requires the contraction dim % 32 == 0).

Until 2026-07-13 that paragraph was a LIE the code told on every run: the exclusion substrings
were matched against module names that do not exist in SAM3, so only the presence head was
ever protected and the mask + scoring heads trained in MXFP8 all campaign. The swap now hard-
fails if any declared exclusion matches zero Linears — see `_assert_exclusions_matched`.

Precision is fixed once for the whole campaign, so this is deliberately env-gated and
NEVER a per-arm config key (TrainingConfig.from_yaml does cls(**cfg_dict) with no key
filter, so an unknown YAML key would crash the launch anyway).

Enable via ``apply(enabled=True)`` or env ``MXFP8_ENABLE=1``. Apply AFTER the trainer
module is importable (after fa3_patch/b300_patch, where run_accelerate_training imports
the trainer) and BEFORE ``trainer.setup()``.
"""
import os
import logging

logger = logging.getLogger(__name__)
_applied = False

# Substrings (matched case-insensitively against the module's qualified name) that keep a
# Linear in bf16: the presence head, the final scoring head, and the mask head -- the
# NaN-prone / low-headroom parts the logit clamp protects, plus the one head the campaign's
# objective is computed from.
#
# THESE NAMES WERE WRONG UNTIL 2026-07-13, and the run log said so on every single run.
# The old list was ("presence", "logit", "mask_head", "norm"). Against the real model:
#   "presence"  -> matched transformer.decoder.presence_token_head.layers.{0,1,2}.  OK.
#   "logit"     -> matched NOTHING. SAM3's score head is `dot_prod_scoring`
#                  (use_dot_prod_scoring defaults True); no module has "logit" in its path.
#   "mask_head" -> matched NOTHING. SAM3's mask head is `segmentation_head`, whose
#                  `mask_embed` is a 3-layer MLP (maskformer_segmentation.py:28).
#   "norm"      -> matches no nn.Linear by construction; norms are not Linear.
# So THREE of the four groups protected nothing, and the mask head + scoring head trained in
# MXFP8 for the entire campaign while the docstring, experiments.md 7.7 and the log line all
# asserted they were bf16. `_assert_exclusions_matched` below now makes that impossible to
# repeat silently: a name that matches nothing is a HARD FAILURE, not a quiet no-op.
_EXCLUDE_SUBSTRINGS = (
    "presence",           # transformer.decoder.presence_token_head.*  (focal-NaN pathway)
    "segmentation_head",  # incl. segmentation_head.mask_embed.*       (THE mask logits)
    "dot_prod_scoring",   # dot_prod_scoring.{prompt_proj,hs_proj}     (THE class logits)
    "class_embed",        # the scorer SAM3 uses iff use_dot_prod_scoring=False
    "norm",               # no-op for Linear; kept for parity/robustness
)

# Every group here MUST match at least one Linear, or the model has been renamed under us and
# the exclusion is silently protecting nothing. The scorer is "one of" because SAM3 builds
# `dot_prod_scoring` XOR `class_embed` depending on use_dot_prod_scoring.
_REQUIRED_GROUPS = ("presence", "segmentation_head")
_REQUIRED_ONE_OF = ("dot_prod_scoring", "class_embed")


def _assert_exclusions_matched(by_name):
    """Refuse to run if a declared bf16 exclusion matched nothing.

    This is the guard whose absence let the mask head train in MXFP8 for the whole campaign
    under a comment saying it did not. A stays_bf16 filter that silently matches zero modules
    is worse than no filter: it produces a run that is confidently mislabelled.
    """
    low = [n.lower() for n in by_name]
    missing = [g for g in _REQUIRED_GROUPS if not any(g in n for n in low)]
    if not any(any(g in n for n in low) for g in _REQUIRED_ONE_OF):
        missing.append(" or ".join(_REQUIRED_ONE_OF))
    if missing:
        raise RuntimeError(
            "[mxfp8_patch] the bf16 exclusion matched NO Linear for: "
            f"{missing}. SAM3's module names have drifted, so these heads would train in "
            "MXFP8 while every log line and doc claims they are bf16 -- which is exactly the "
            "bug found on 2026-07-13. Refusing to launch. Fix _EXCLUDE_SUBSTRINGS against "
            "`[n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]`."
        )


def _enabled_from_env() -> bool:
    return os.environ.get("MXFP8_ENABLE", "0").strip().lower() in ("1", "true", "yes", "on")


def _block_size_from_env() -> int:
    try:
        return int(os.environ.get("MXFP8_BLOCK_SIZE", "32"))
    except ValueError:
        return 32


def _build_mx_config(block_size: int):
    """Return a torchao MXLinearConfig for Blackwell 1x32 MXFP8, tolerant of torchao API
    differences across versions. Raises (ImportError/TypeError) if torchao is unusable —
    the caller turns that into a loud RuntimeError rather than silently training bf16."""
    import torch
    from torchao.prototype.mx_formats import MXLinearConfig  # raises if torchao missing

    # The cuBLAS mxfp8 gemm-kernel enum has moved across torchao versions; probe both.
    kernel_choice = None
    for modpath in ("torchao.prototype.mx_formats", "torchao.prototype.mx_formats.config"):
        try:
            mod = __import__(modpath, fromlist=["MXGemmKernelChoice"])
            kernel_choice = getattr(mod, "MXGemmKernelChoice").CUBLAS
            break
        except Exception:
            continue

    kwargs = dict(elem_dtype=torch.float8_e4m3fn, block_size=block_size)
    if kernel_choice is not None:
        kwargs["gemm_kernel_choice"] = kernel_choice
    # Fused Triton kernel for the dim-1 quantization cast in BACKWARD. torchao defaults this
    # to False, which leaves MX backward on a slow generic transpose+quantize path -- the
    # single biggest MXFP8 speed lever. Env MXFP8_DIM1_TRITON=1 turns it on.
    if os.environ.get("MXFP8_DIM1_TRITON", "0").strip().lower() in ("1", "true", "yes", "on"):
        kwargs["use_fp8_dim1_cast_triton_kernel"] = True
    try:
        return MXLinearConfig(**kwargs)
    except TypeError:
        # Signature drift: build a default and set whatever attributes exist.
        cfg = MXLinearConfig()
        for k, v in kwargs.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg


def _classify_linears(model, block_size):
    """Split every nn.Linear in the model into (eligible, excluded_by_name,
    excluded_by_shape) lists of qualified names. Computed BEFORE the swap."""
    import torch
    eligible, by_name, by_shape = [], [], []
    for name, m in model.named_modules():
        if not isinstance(m, torch.nn.Linear):
            continue
        low = name.lower()
        if any(s in low for s in _EXCLUDE_SUBSTRINGS):
            by_name.append(name)
        elif (m.in_features % block_size != 0) or (m.out_features % block_size != 0):
            by_shape.append(name)
        else:
            eligible.append(name)
    return eligible, by_name, by_shape


def apply(enabled=None) -> None:
    """Monkeypatch AccelerateTrainer to MXFP8-quantize eligible linears. Idempotent."""
    global _applied
    if _applied:
        return
    if enabled is None:
        enabled = _enabled_from_env()
    if not enabled:
        logger.info("[mxfp8_patch] disabled (set MXFP8_ENABLE=1 to enable)")
        _applied = True
        return

    import cellsam3.training.accelerate_trainer as at

    if not hasattr(at, "AccelerateTrainer") or not hasattr(
        at.AccelerateTrainer, "_configure_freezing"
    ):
        raise RuntimeError(
            "[mxfp8_patch] AccelerateTrainer._configure_freezing not found — trainer API "
            "changed; refusing to apply silently."
        )

    block_size = _block_size_from_env()
    orig_configure_freezing = at.AccelerateTrainer._configure_freezing

    def _configure_freezing_with_mxfp8(self):
        # 1) Run the stock vision-side freezing first (settles requires_grad).
        orig_configure_freezing(self)

        import torch
        from torchao.quantization import quantize_

        is_main = getattr(self, "accelerator", None) is None or self.accelerator.is_main_process
        model = self.model

        # 2) Build config (loud failure if torchao is absent/unusable -> E0.0 blocked).
        try:
            mx_cfg = _build_mx_config(block_size)
        except Exception as e:  # ImportError, TypeError, ...
            raise RuntimeError(
                f"[mxfp8_patch] torchao MXFP8 unavailable ({type(e).__name__}: {e}). "
                "Vendor torchao into .devdeps and re-run, or run the bf16 arm. Refusing "
                "to launch a 'mxfp8' job that would silently be pure bf16."
            ) from e

        eligible, by_name, by_shape = _classify_linears(model, block_size)
        if not eligible:
            raise RuntimeError(
                "[mxfp8_patch] no eligible Linear layers found — refusing to run an "
                "'mxfp8' job that is silently pure bf16 (naming drift?)."
            )
        # ...and the converse: refuse to run if a declared bf16 exclusion protects nothing.
        _assert_exclusions_matched(by_name)
        eligible_set = set(eligible)

        # 3) Preserve requires_grad across the swap. MXLinear reuses the same weight
        #    Parameter under the same fqn, so this is belt-and-suspenders, but explicit.
        rg_snapshot = {n: p.requires_grad for n, p in model.named_parameters()}

        quantize_(model, mx_cfg, filter_fn=lambda m, fqn: fqn in eligible_set)

        restored = 0
        for n, p in model.named_parameters():
            if n in rg_snapshot and p.requires_grad != rg_snapshot[n]:
                p.requires_grad = rg_snapshot[n]
                restored += 1

        if is_main:
            logger.info(
                "[mxfp8_patch] MXFP8 (block=%d) swap: %d linears -> MXFP8, "
                "%d excluded by name (presence/scoring/mask heads), %d excluded by "
                "shape (dim %% %d != 0); requires_grad restored on %d params.",
                block_size, len(eligible), len(by_name), len(by_shape), block_size, restored,
            )
            # Log the exclusions in full. This list is the ONLY evidence that stays_bf16 is
            # real -- reading it is how the 3-of-4-groups-match-nothing bug was found.
            logger.info("[mxfp8_patch] excluded-by-name linears (bf16): %s",
                        by_name if len(by_name) <= 40 else by_name[:40] + ["...(+%d)" % (len(by_name) - 40)])
            logger.info("[mxfp8_patch] sample eligible linears: %s", eligible[:12])
            logger.info("[mxfp8_patch] Trainable-parameter status after MXFP8 swap:")
            self._log_trainable_parameters()

    at.AccelerateTrainer._configure_freezing = _configure_freezing_with_mxfp8
    _applied = True
    logger.info("[mxfp8_patch] applied — eligible linears -> MXFP8 at trainer.setup()")
