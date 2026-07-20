"""Runtime patch: shrink the mask-loss chunk size so the full-res dice/focal loss stays
on GPU instead of falling back to CPU on dense batches. RECIPE-NEUTRAL — the loss value
is unchanged (dice/focal are per-object reductions normalized by the *global* num_boxes,
so chunking is an exact, associative memory detail; confirmed loss.py:243-244).

WHY: ``CellSAM3Masks`` (loss.py) hardcodes ``mask_chunk_max_elements = 1_000_000_000`` in
its __init__ — ~1000 objects/chunk at 1008^2. At batch_size=32 the densest batches OOM the
per-chunk dice loss, and SAM3's ``dice_loss`` catches the OOM and recomputes on CPU
(loss_fns.py: "GPU OOM, computing dice loss on CPU") — slow, recurring every epoch. A
smaller chunk keeps every chunk on GPU. (The cap also guards the fused Triton focal kernel's
int32 grid limit ~2.1e9; the new value stays well under that.)

WHY __init__, NOT module traversal: CellSAM3Masks is NOT a registered child of the trainer's
``loss_fn`` (SAM3 keeps per-loss objects outside the nn.Module tree), so ``loss_fn.modules()``
never reaches it. Wrapping the CLASS __init__ sets the value on every instance regardless of
how/where it is stored.

Enable via env ``MASK_CHUNK_MAX_ELEMENTS`` (int; unset/empty => disabled). Apply BEFORE
``trainer.setup()`` builds the loss (i.e. where the other patches are applied). Idempotent.
"""
import os
import logging

logger = logging.getLogger(__name__)
_applied = False


def apply(enabled=None) -> None:
    global _applied
    if _applied:
        return
    raw = os.environ.get("MASK_CHUNK_MAX_ELEMENTS", "").strip()
    if enabled is False or not raw:
        logger.info("[mask_chunk_patch] disabled (set MASK_CHUNK_MAX_ELEMENTS=<int> to enable)")
        _applied = True
        return
    try:
        n = int(raw)
    except ValueError:
        raise RuntimeError(f"[mask_chunk_patch] MASK_CHUNK_MAX_ELEMENTS not an int: {raw!r}")

    import loss as loss_mod

    # Target CellSAM3Masks by name; fall back to any loss class whose __init__ references
    # mask_chunk_max_elements, so a rename doesn't silently no-op.
    classes = []
    named = getattr(loss_mod, "CellSAM3Masks", None)
    if isinstance(named, type):
        classes.append(named)
    for obj in vars(loss_mod).values():
        if isinstance(obj, type) and obj not in classes:
            code = getattr(getattr(obj, "__init__", None), "__code__", None)
            if code is not None and "mask_chunk_max_elements" in (code.co_names + code.co_varnames):
                classes.append(obj)
    if not classes:
        raise RuntimeError(
            "[mask_chunk_patch] no loss class with mask_chunk_max_elements found in loss.py — "
            "refusing to silently no-op (the CPU dice fallback would keep firing)."
        )

    for cls in classes:
        orig_init = cls.__init__

        def _make(orig):
            def _init(self, *args, **kwargs):
                orig(self, *args, **kwargs)
                self.mask_chunk_max_elements = n
            return _init

        cls.__init__ = _make(orig_init)

    _applied = True
    logger.info(
        "[mask_chunk_patch] applied — %s.__init__ wrapped; mask_chunk_max_elements -> %s",
        ",".join(c.__name__ for c in classes), f"{n:,}",
    )
