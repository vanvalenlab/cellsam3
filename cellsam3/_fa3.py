"""
FlashAttention 3 patch for the SAM 3.1 image model.

Why this exists:
    Upstream SAM 3.1 (commit 9f22cb9) plumbed `use_fa3` through the attention
    helpers in `sam3.model_builder` (_create_vit_backbone,
    _create_transformer_encoder/decoder, _create_segmentation_head,
    _create_sam3_transformer, _create_multiplex_tri_backbone) — but did NOT
    forward it from `build_sam3_image_model` into those helpers. As a result,
    the image-only model path runs with use_fa3=False even though the attention
    modules fully support FA3.

    This module wraps `build_sam3_image_model` and provides
    `helper_patch_context()` for custom Tri-neck image builders so the helpers
    default `use_fa3=True` for the duration of the image-builder invocation only.

Hardware requirement:
    SAM3's FA3 wrapper (sam3.perflib.fa3) casts q/k/v to torch.float8_e4m3fn
    before calling flash_attn_func. FP8 requires NVIDIA Hopper (sm_90) or newer,
    and `flash_attn_interface` must be importable. On unsupported hardware or
    without `flash_attn_interface`, `apply()` skips cleanly with a warning.
"""

import contextlib
import functools
import inspect
import logging

logger = logging.getLogger(__name__)

_HELPERS_TO_PATCH = (
    "_create_vit_backbone",
    "_create_transformer_encoder",
    "_create_transformer_decoder",
    "_create_segmentation_head",
    "_create_sam3_transformer",
)
_OPTIONAL_HELPERS_TO_PATCH = ("_create_multiplex_tri_backbone",)

_applied = False


def _supports_fa3(model_builder_module) -> bool:
    """Return True iff the installed SAM3 exposes `use_fa3` on the attention helpers."""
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
    """Check whether CUDA device 0 supports FP8 FlashAttention 3 (sm_90+)."""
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


@contextlib.contextmanager
def helper_patch_context():
    """Temporarily default `use_fa3=True` on SAM 3 builder helpers when FA3 is active."""
    if not _applied:
        yield
        return
    import sam3.model_builder as mb

    names = [
        n
        for n in (*_HELPERS_TO_PATCH, *_OPTIONAL_HELPERS_TO_PATCH)
        if hasattr(mb, n)
    ]
    originals = {name: getattr(mb, name) for name in names}
    for name, fn in originals.items():
        setattr(mb, name, _make_use_fa3_default_wrapper(fn))
    try:
        yield
    finally:
        for name, fn in originals.items():
            setattr(mb, name, fn)


def apply(force: bool = False):
    """Enable FA3 for `build_sam3_image_model` and `helper_patch_context()`. Idempotent."""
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
            "[fa3_patch] Installed SAM3 does not expose `use_fa3` on the image "
            "helpers — needs SAM 3.1 (commit 9f22cb9+). Skipping."
        )
        return

    if not force:
        hw_ok, hw_reason = _hardware_supports_fa3()
        if not hw_ok:
            logger.warning(
                f"[fa3_patch] Skipping FA3: {hw_reason}. Pass force=True to override."
            )
            return

        lib_ok, lib_reason = _fa3_library_available()
        if not lib_ok:
            logger.warning(
                f"[fa3_patch] Skipping FA3: {lib_reason}. "
                "Install flash_attn_interface to enable, or pass force=True."
            )
            return

    _applied = True
    original_build = mb.build_sam3_image_model

    @functools.wraps(original_build)
    def build_sam3_image_model_with_fa3(*args, **kwargs):
        with helper_patch_context():
            return original_build(*args, **kwargs)

    mb.build_sam3_image_model = build_sam3_image_model_with_fa3
    logger.info(
        "[fa3_patch] Enabled FA3 defaults on sam3.model_builder image helpers."
    )
