"""
FlashAttention 3 patch for the SAM 3.1 image model.

Why this exists:
    Upstream SAM 3.1 (commit 9f22cb9) plumbed `use_fa3` through the attention
    helpers in `sam3.model_builder` (_create_vit_backbone,
    _create_transformer_encoder/decoder, _create_segmentation_head,
    _create_sam3_transformer) — but did NOT forward it from
    `build_sam3_image_model` into those helpers. As a result, the image-only
    model path runs with use_fa3=False even though the attention modules fully
    support FA3.

    The new SAM 3.1 top-level entry point `build_sam3_predictor(version="sam3.1")`
    *does* default use_fa3=True, but it only constructs video predictors —
    there is no image-model route through it.

    This patch wraps `build_sam3_image_model` to temporarily monkey-patch the
    five helpers it calls, defaulting use_fa3=True for the duration of the
    image-builder invocation only. Other callers of these helpers (e.g.,
    legacy SAM3 video paths) are unaffected.

Numerics note:
    FA3 uses a different attention kernel than the default PyTorch SDPA / Triton
    path. Outputs are numerically close but not bit-identical. Treat the FA3
    switch as a numerics-affecting change and benchmark loss curves on a short
    run before relying on it for production training.

Version requirement:
    Requires SAM3 >= 9f22cb9 (the "SAM 3.1 Release"). On older pins (e.g. the
    current 2d1cbae), the helpers do not accept `use_fa3` — apply() detects
    this and skips with a warning rather than breaking imports.

Hardware requirement:
    SAM3's FA3 wrapper (sam3.perflib.fa3) casts q/k/v to torch.float8_e4m3fn
    before calling flash_attn_func. FP8 is NVIDIA Hopper (sm_90) or newer.
    On sm < 90 (Ada / Ampere / Turing), enabling FA3 would crash the first
    forward pass with a dtype error. apply() detects compute capability and
    skips with a clear warning rather than producing a broken model.

    The `flash_attn_interface` package (FA3) is also probed; if it's not
    importable, apply() skips even if the GPU is Hopper+ (e.g., when the
    container image hasn't installed it yet).

    Pass force=True to override both gates — useful only for very
    deliberate testing.

Usage (explicit; does not auto-apply on import):

    from cellsam3.training.patches import fa3_patch
    fa3_patch.apply()

    # Then build the model normally — FA3 is enabled inside the image builder.
    from sam3.model_builder import build_sam3_image_model
    model = build_sam3_image_model(...)
"""

import functools
import inspect
import logging

logger = logging.getLogger(__name__)

# Helpers in sam3.model_builder that accept `use_fa3` and are called (directly
# or transitively) by build_sam3_image_model without the kwarg being passed.
_HELPERS_TO_PATCH = (
    "_create_vit_backbone",
    "_create_transformer_encoder",
    "_create_transformer_decoder",
    "_create_segmentation_head",
    "_create_sam3_transformer",
)

_applied = False


def _supports_fa3(model_builder_module) -> bool:
    """Return True iff the vendored SAM3 exposes `use_fa3` on the helpers."""
    for name in _HELPERS_TO_PATCH:
        fn = getattr(model_builder_module, name, None)
        if fn is None:
            return False
        try:
            if "use_fa3" not in inspect.signature(fn).parameters:
                return False
        except (TypeError, ValueError):
            return False
    return True


def _hardware_supports_fa3() -> tuple[bool, str]:
    """Check whether the local CUDA hardware can actually run FA3.

    Returns (ok, reason). FA3 in SAM3 uses FP8 which requires sm_90+
    (Hopper or newer). On sm < 90 the forward pass would crash, so apply()
    skips rather than ship a broken model.
    """
    try:
        import torch
    except ImportError:
        return False, "torch not importable"
    if not torch.cuda.is_available():
        return False, "no CUDA device visible"
    props = torch.cuda.get_device_properties(0)
    cc_major = props.major
    if cc_major < 9:
        return False, (
            f"GPU 0 is {props.name} (sm_{cc_major}{props.minor}); "
            "SAM3's FA3 wrapper uses FP8 which requires sm_90 (Hopper) or newer"
        )
    return True, f"{props.name} (sm_{cc_major}{props.minor})"


def _fa3_library_available() -> tuple[bool, str]:
    """Check whether the flash_attn_interface (FA3) package is importable."""
    try:
        import flash_attn_interface  # noqa: F401
        return True, "flash_attn_interface importable"
    except ImportError as e:
        return False, f"flash_attn_interface not installed ({e})"


def _make_use_fa3_default_wrapper(original):
    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        kwargs.setdefault("use_fa3", True)
        return original(*args, **kwargs)

    return wrapper


def apply(force: bool = False):
    """Enable FA3 for `build_sam3_image_model`. Idempotent.

    Skips with a warning when:
      - The vendored SAM3 doesn't expose `use_fa3` (pre-9f22cb9).
      - The local GPU lacks sm_90 (FP8 support).
      - `flash_attn_interface` (FA3) isn't installed.

    Pass force=True to bypass the hardware and library gates.
    """
    global _applied
    if _applied:
        return

    try:
        import sam3.model_builder as mb
    except ImportError as e:
        logger.warning(f"[fa3_patch] sam3.model_builder not importable; skipping ({e})")
        return

    if not _supports_fa3(mb):
        logger.warning(
            "[fa3_patch] Vendored SAM3 does not expose `use_fa3` on the image "
            "helpers — needs SAM 3.1 (commit 9f22cb9+). Skipping."
        )
        return

    if not force:
        hw_ok, hw_reason = _hardware_supports_fa3()
        if not hw_ok:
            logger.warning(f"[fa3_patch] Skipping FA3: {hw_reason}. "
                           "Pass force=True to override.")
            return

        lib_ok, lib_reason = _fa3_library_available()
        if not lib_ok:
            logger.warning(f"[fa3_patch] Skipping FA3: {lib_reason}. "
                           "Install flash_attn_interface to enable, or pass force=True.")
            return

    original_build = mb.build_sam3_image_model

    @functools.wraps(original_build)
    def build_sam3_image_model_with_fa3(*args, **kwargs):
        originals = {name: getattr(mb, name) for name in _HELPERS_TO_PATCH}
        for name, fn in originals.items():
            setattr(mb, name, _make_use_fa3_default_wrapper(fn))
        try:
            return original_build(*args, **kwargs)
        finally:
            for name, fn in originals.items():
                setattr(mb, name, fn)

    mb.build_sam3_image_model = build_sam3_image_model_with_fa3
    _applied = True
    logger.info(
        "[fa3_patch] Wrapped sam3.model_builder.build_sam3_image_model to "
        "default use_fa3=True on its attention helpers."
    )
