"""Runtime patch: freeze the SAM3 language/text backbone during training.

Mirrors the fa3_patch / b300_patch monkeypatch style so NO existing file is
edited. It wraps ``AccelerateTrainer._configure_freezing`` to additionally set
``requires_grad = False`` on ``model.backbone.language_backbone`` (the CLIP text
encoder, ~354M params).

Why a wrap of _configure_freezing is sufficient (no optimizer change needed):
``AccelerateTrainer.setup()`` builds the optimizer AFTER _configure_freezing, and
``_setup_optimizer`` (a) skips any param with ``requires_grad=False`` and (b) only
appends the 'language' param group ``if language_backbone_params`` — so once the
text encoder is frozen, its (now empty) group is simply omitted.

Enable via ``apply(enabled=True)`` or env ``FREEZE_LANGUAGE_BACKBONE=1``.
Apply it AFTER the trainer module is importable (i.e. after fa3_patch/b300_patch,
exactly where run_accelerate_training imports the trainer) and BEFORE
``trainer.setup()``.
"""
import os
import logging

logger = logging.getLogger(__name__)
_applied = False


def _enabled_from_env() -> bool:
    return os.environ.get("FREEZE_LANGUAGE_BACKBONE", "0").strip().lower() in (
        "1", "true", "yes", "on",
    )


def apply(enabled=None) -> None:
    """Monkeypatch AccelerateTrainer to freeze the language backbone. Idempotent."""
    global _applied
    if _applied:
        return
    if enabled is None:
        enabled = _enabled_from_env()
    if not enabled:
        logger.info("[freeze_language_patch] disabled (set FREEZE_LANGUAGE_BACKBONE=1 to enable)")
        _applied = True
        return

    import cellsam3.training.accelerate_trainer as at

    if not hasattr(at, "AccelerateTrainer") or not hasattr(
        at.AccelerateTrainer, "_configure_freezing"
    ):
        raise RuntimeError(
            "[freeze_language_patch] AccelerateTrainer._configure_freezing not found — "
            "trainer API changed; refusing to apply silently."
        )

    orig_configure_freezing = at.AccelerateTrainer._configure_freezing

    def _configure_freezing_with_language(self):
        # 1) Run the stock vision-side freezing (and its component logging).
        orig_configure_freezing(self)

        # 2) Additionally freeze the language/text backbone.
        backbone = getattr(self.model, "backbone", None)
        language_backbone = getattr(backbone, "language_backbone", None)
        is_main = getattr(self, "accelerator", None) is None or self.accelerator.is_main_process
        if language_backbone is None:
            if is_main:
                logger.warning(
                    "[freeze_language_patch] backbone.language_backbone not found — nothing frozen"
                )
            return

        frozen = 0
        for p in language_backbone.parameters():
            if p.requires_grad:
                p.requires_grad = False
                frozen += p.numel()

        if is_main:
            logger.info(
                f"[freeze_language_patch] Froze language backbone: {frozen / 1e6:.1f}M params "
                f"(text encoder now FROZEN)"
            )
            # Re-log component status so the counts below reflect the freeze.
            logger.info("[freeze_language_patch] Final parameter status after language freeze:")
            self._log_trainable_parameters()

    at.AccelerateTrainer._configure_freezing = _configure_freezing_with_language
    _applied = True
    logger.info(
        "[freeze_language_patch] applied — language backbone will be frozen at trainer.setup()"
    )
