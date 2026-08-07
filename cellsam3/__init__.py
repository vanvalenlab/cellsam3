"""
CellSAM3 — Meta's SAM3 fine-tuned for cell segmentation in microscopy.

Quickstart::

    from cellsam3 import get_model, segment

    model = get_model()                                  # downloads + caches weights
    labels = segment(model, image, text_prompt="wholecell")

``get_model`` is the batteries-included entry point: it resolves weights (local file /
HuggingFace / URL — see ``cellsam3._weights``), picks a device, and loads the model.
``load_model`` is the lower-level form that takes a path you already have.

For images larger than one 1008x1008 tile use ``segment_large``, which tiles and stitches
into a single seamless instance map. For "this cell, here" rather than "every cell", use
``InteractiveSession`` to prompt with clicks and boxes.

For a TIME SERIES rather than a still image, ``cellsam3.video`` segments and tracks it::

    from cellsam3.video import load_video_model, track_video

    demo, _ = load_video_model(weights=None, base_weights="sam3.1_multiplex.pt")
    result = track_video(demo, frames, text_prompt="nuclear")
    result.labels    # (T, H, W) int32, ids persistent across frames

Identity there comes from SAM 3.1's own memory tracker; the video subpackage adds the read
geometry it needs and reconciles identity across tile seams. It needs Meta's SAM 3.1 multiplex
checkpoint in addition to CellSAM3's, and is imported only when used.

Runs on NVIDIA (``cuda``), Apple Silicon (``mps``) and ``cpu`` — see ``cellsam3._device``.
The training code ships under ``cellsam3.training`` and installs with the ``[train]``
extra; it is not needed, or imported, to run the model.
"""

__version__ = "0.1.0"

# Tiling is numpy/scipy only and always importable -- no torch, no SAM3, no GPU. Keep it
# above the model import so `from cellsam3.tiling import ...` still works on a machine
# where the heavy dependencies are missing.
from cellsam3.tiling import (
    TiledPredictor,
    HaloTiledPredictor,
    stitch_tile_masks,
)

from cellsam3._weights import resolve_weights, list_models


def get_model(weights=None, device=None, num_queries=None, interactive=True):
    """Load CellSAM3, fetching the weights if they are not already local.

    Parameters
    ----------
    weights : str, optional
        Local path, ``hf://owner/repo/file.pt``, ``https://...``, or a registry name.
        Defaults to ``$CELLSAM3_WEIGHTS``, then to the default release model.
        A path to a raw training checkpoint works too — ``load_model`` reads
        ``model_state_dict`` and strips any ``module.`` prefix, so mid-training
        checkpoints need no conversion step.
    device : str, optional
        ``"cuda"``, ``"mps"`` (Apple Silicon) or ``"cpu"``. Defaults to the best
        available, in that order.
    num_queries : int, optional
        Decoder query count. Inferred from the checkpoint when omitted, which is
        what you want — the flagship uses 384 where stock SAM3 ships 200, and
        guessing wrong here is a silent accuracy loss rather than a clean error.
    interactive : bool, default True
        Also build SAM 3's click/box branch, which ``InteractiveSession`` needs.

    Returns
    -------
    The loaded model, ready to pass to ``segment`` / ``segment_large``.
    """
    from cellsam3.model import load_model

    return load_model(str(resolve_weights(weights)), device=device, num_queries=num_queries,
                      interactive=interactive)


# The model API needs torch + SAM3 at call time. Imported at module level (not lazily) so a
# broken install surfaces at `import cellsam3` rather than three frames into a napari callback.
from cellsam3.model import (  # noqa: E402
    InteractiveSession,
    load_model,
    segment,
    segment_from_prompts,
    segment_large,
)

__all__ = [
    "__version__",
    "get_model",
    "load_model",
    "segment",
    "segment_large",
    "segment_from_prompts",
    "InteractiveSession",
    "resolve_weights",
    "list_models",
    "TiledPredictor",
    "HaloTiledPredictor",
    "stitch_tile_masks",
]
