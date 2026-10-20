"""Load a CellSAM3 checkpoint and segment single images.

Public API:

    load_model(checkpoint, device="cuda", patches=("fa3", "fused_mlp_dtype"))
    segment(model, image, cell_diameter=None, ...) -> (H, W) int32 instance map

``segment`` accepts a single image of any size. An image that fits in one 1008 px
window is resized to that window and run once. A larger image is cut into
halo tiles (see ``HaloTiledPredictor``) and every cell is claimed by exactly one tile.

SAM 3 is imported lazily. Point to a source checkout with the ``sam3_path`` argument or
the ``CELLSAM3_SAM3_PATH`` environment variable. The tokenizer vocabulary is taken from
``bpe_path``, ``CELLSAM3_BPE_PATH`` or the assets of the installed ``sam3`` package.

Input convention. The model reads a 3 plane image: plane 0 is unused, plane 1 holds a
nuclear stain and plane 2 holds the main image. A single channel image goes to plane 2
whatever it shows. The task is chosen by the text prompt, ``"wholecell"`` or ``"nuclear"``.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import os
import sys
from pathlib import Path
from typing import Iterable, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

MODEL_INPUT = 1008
TARGET_DIAMETER = 80.0
DEFAULT_SCORE_THRESHOLD = 0.5
MASK_THRESHOLD = 0.5
LOGIT_CLAMP = 10.0
DEFAULT_HALO = 128
DEFAULT_TILE_BATCH = 4
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (64, 64)
ZOOM_RANGE = (0.1, 8.0)
DEFAULT_PATCHES = ("fa3", "fused_mlp_dtype")


# ---------------------------------------------------------------------------
# Paths and SAM 3 import
# ---------------------------------------------------------------------------
def _add_sam3_path(sam3_path: Optional[Union[str, os.PathLike]] = None) -> None:
    path = sam3_path or os.environ.get("CELLSAM3_SAM3_PATH")
    if path and str(path) not in sys.path:
        sys.path.insert(0, str(path))


def _default_bpe_path(
    bpe_path: Optional[Union[str, os.PathLike]] = None,
) -> Optional[str]:
    """Return the tokenizer vocabulary path, or None to let SAM 3 use its own default."""
    path = bpe_path or os.environ.get("CELLSAM3_BPE_PATH")
    if path:
        return str(path)
    try:
        sam3 = importlib.import_module("sam3")
    except ImportError:
        return None
    candidate = (
        Path(sam3.__file__).resolve().parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
    )
    return str(candidate) if candidate.exists() else None


# ---------------------------------------------------------------------------
# Runtime patches
# ---------------------------------------------------------------------------
def _apply_fa3() -> None:
    """Enable FlashAttention 3 in the image builder. Skipped on unsupported hardware."""
    from cellsam3 import _fa3

    _fa3.apply()


def _apply_fused_mlp_dtype() -> None:
    """Make the fused ViT MLP return the dtype of its input.

    SAM 3 computes ``fc1 + activation`` with a fused kernel that returns bfloat16. The
    following ``fc2`` holds float32 weights, so a model run without autocast fails on the
    first ViT block. This patch casts the fused result back to the input dtype.
    """
    fused = importlib.import_module("sam3.perflib.fused")
    vitdet = importlib.import_module("sam3.model.vitdet")
    if getattr(fused, "_cellsam3_dtype_patched", False):
        return
    original = fused.addmm_act

    def addmm_act_dtype_safe(activation, linear, mat1):
        out = original(activation, linear, mat1)
        return out.to(mat1.dtype) if out.dtype != mat1.dtype else out

    fused.addmm_act = addmm_act_dtype_safe
    # vitdet imported the name directly, so rebinding the module attribute is not enough.
    vitdet.addmm_act = addmm_act_dtype_safe
    fused._cellsam3_dtype_patched = True


_PATCHES = {"fa3": _apply_fa3, "fused_mlp_dtype": _apply_fused_mlp_dtype}


def apply_patches(patches: Iterable) -> None:
    """Apply named patches (``"fa3"``, ``"fused_mlp_dtype"``) or zero argument callables."""
    for patch in patches or ():
        if callable(patch):
            patch()
        elif patch in _PATCHES:
            _PATCHES[patch]()
        else:
            raise ValueError(f"unknown patch {patch!r}; choose from {sorted(_PATCHES)}")


# ---------------------------------------------------------------------------
# Checkpoint handling
# ---------------------------------------------------------------------------
def _extract_state_dict(checkpoint: dict) -> dict:
    """Return the model weights from a training checkpoint or a bare state dict."""
    sd = (
        checkpoint.get("model_state_dict", checkpoint)
        if isinstance(checkpoint, dict)
        else None
    )
    if not isinstance(sd, dict):
        raise ValueError("checkpoint does not contain a state dict")
    if any(k.startswith("module.") for k in sd):
        sd = {k.removeprefix("module."): v for k, v in sd.items()}
    return sd


def _query_count(state_dict: dict, default: int = 200) -> int:
    w = state_dict.get("transformer.decoder.query_embed.weight")
    return int(w.shape[0]) if w is not None else default


def _resize_queries(model, num_queries: int) -> None:
    """Resize the decoder query tables. The checkpoint then overwrites their values."""
    import torch.nn as nn

    decoder = model.transformer.decoder
    if decoder.query_embed.weight.shape[0] == num_queries:
        return
    d_model = decoder.query_embed.weight.shape[1]
    device = decoder.query_embed.weight.device
    decoder.query_embed = nn.Embedding(num_queries, d_model).to(device)
    decoder.reference_points = nn.Embedding(num_queries, 4).to(device)
    decoder.num_queries = num_queries
    if getattr(decoder, "dac", False):
        decoder.num_o2m_queries = num_queries


def load_model(
    checkpoint: Union[str, os.PathLike],
    device: str = "cuda",
    patches: Iterable = DEFAULT_PATCHES,
    num_queries: Optional[int] = None,
    sam3_path: Optional[Union[str, os.PathLike]] = None,
    bpe_path: Optional[Union[str, os.PathLike]] = None,
):
    """Build the SAM 3 image model and load CellSAM3 weights into it.

    Args:
        checkpoint: Path to a ``.pt`` file with a ``model_state_dict`` entry or a bare
            state dict.
        device: Torch device for the model.
        patches: Runtime patches, applied before the model is built. ``"fa3"`` enables
            FlashAttention 3 and skips itself on GPUs older than sm_90.
            ``"fused_mlp_dtype"`` keeps the fused MLP in the input dtype.
        num_queries: Decoder query count. Read from the checkpoint when None.
        sam3_path: Directory of a SAM 3 source checkout to add to ``sys.path``.
        bpe_path: Tokenizer vocabulary file.

    Returns:
        The model in eval mode on ``device``.
    """
    import torch

    _add_sam3_path(sam3_path)
    apply_patches(patches)
    from sam3.model_builder import build_sam3_image_model

    ckpt = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    state_dict = _extract_state_dict(ckpt)
    nq = num_queries or _query_count(state_dict)

    model = build_sam3_image_model(
        bpe_path=_default_bpe_path(bpe_path),
        device="cpu",
        eval_mode=True,
        load_from_HF=False,
        enable_segmentation=True,
    )
    _resize_queries(model, nq)

    result = model.load_state_dict(state_dict, strict=False)
    n_loaded = len(state_dict) - len(result.unexpected_keys)
    if n_loaded == 0:
        raise RuntimeError(f"no checkpoint tensor matched the model: {checkpoint}")
    if result.missing_keys:
        logger.warning(
            "%d model tensors are absent from the checkpoint", len(result.missing_keys)
        )
    if result.unexpected_keys:
        logger.info(
            "%d checkpoint tensors are not used by this model",
            len(result.unexpected_keys),
        )

    return model.to(device).eval()


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------
def _scale_to_unit(a: np.ndarray) -> np.ndarray:
    """Scale to [0, 1] by dtype range for integers, by value range for floats."""
    if np.issubdtype(a.dtype, np.integer):
        return a.astype(np.float32) / float(np.iinfo(a.dtype).max)
    a = a.astype(np.float32)
    top = float(a.max()) if a.size else 0.0
    if top > 1.5:
        a = a / (65535.0 if top > 255 else 255.0)
    return a


def to_three_channel(image: np.ndarray) -> np.ndarray:
    """Return an (H, W, 3) float32 image in [0, 1] in the model's plane layout.

    Accepts (H, W), (H, W, C) or (C, H, W) with C in 1..3.
    A single channel goes to plane 2. Two channels are taken as (nuclear, main) and go to
    planes 1 and 2. Three channels are kept as given.
    """
    a = np.asarray(image)
    if a.ndim == 2:
        a = a[..., None]
    if a.ndim != 3:
        raise ValueError(f"expected a 2D or 3D image, got shape {a.shape}")
    if a.shape[0] in (1, 2, 3) and a.shape[0] < a.shape[-1]:
        a = np.transpose(a, (1, 2, 0))
    c = a.shape[-1]
    if c not in (1, 2, 3):
        raise ValueError(f"expected 1 to 3 channels, got {c}")
    a = _scale_to_unit(a)
    out = np.zeros(a.shape[:2] + (3,), np.float32)
    if c == 1:
        out[..., 2] = a[..., 0]
    elif c == 2:
        out[..., 1:] = a
    else:
        out[...] = a
    return out


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Convert a [0, 1] float image to uint8."""
    return (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)


def preprocess_like_training(img: np.ndarray, apply_clahe: bool = True) -> np.ndarray:
    """Per-channel min-max stretch, then CLAHE, at native resolution.

    Matches the normalisation applied to the training images. Channels that are
    all zero stay zero and skip CLAHE.

    Args:
        img: (H, W, 3) float32 in [0, 1].
        apply_clahe: Apply CLAHE (clip limit 2.0, 64 x 64 tile grid).

    Returns:
        (H, W, 3) uint8.
    """
    import cv2

    out = np.zeros(img.shape, np.float32)
    clahe = (
        cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
        if apply_clahe
        else None
    )
    for c in range(img.shape[-1]):
        ch = img[..., c]
        lo, hi = float(ch.min()), float(ch.max())
        if hi <= 0.0:
            continue
        ch = (ch - lo) / (hi - lo) if hi > lo else ch
        if clahe is not None:
            ch = clahe.apply(to_uint8(ch)).astype(np.float32) / 255.0
        out[..., c] = ch
    return to_uint8(out)


def resolve_zoom(cell_diameter: Optional[float]) -> float:
    """Zoom that brings cells of ``cell_diameter`` pixels to the trained 80 px."""
    if not cell_diameter or cell_diameter <= 0:
        return 1.0
    return float(np.clip(TARGET_DIAMETER / float(cell_diameter), *ZOOM_RANGE))


def _resize_image(img: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
    import cv2

    h, w = size_hw
    if img.shape[:2] == (h, w):
        return img
    interp = cv2.INTER_AREA if h * w < img.shape[0] * img.shape[1] else cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interp)


def _resize_labels(lab: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
    import cv2

    h, w = size_hw
    if lab.shape[:2] == (h, w):
        return lab.astype(np.int32)
    return cv2.resize(lab.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)


# ---------------------------------------------------------------------------
# Model forward
# ---------------------------------------------------------------------------
def _move_to_device(obj, device):
    """Recursively move tensors inside dataclasses, dicts, lists and tuples."""
    import dataclasses

    import torch

    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            setattr(obj, f.name, _move_to_device(getattr(obj, f.name), device))
        return obj
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_to_device(v, device) for v in obj)
    return obj


def _run_model(model, x, text_prompt: str, device: str):
    """Run the SAM 3 image model on a normalised batch.

    Args:
        x: (B, 3, S, S) float tensor, normalised with mean 0.5 and std 0.5.

    Returns:
        ``(class_logits, mask_logits)`` with shapes (B, Q, K) and (B, Q, h, w).
    """
    from sam3.train.data.collator import collate_fn_api
    from sam3.train.data.sam3_image_dataset import (
        Datapoint,
        FindQueryLoaded,
        Image,
        InferenceMetadata,
    )

    size = tuple(x.shape[-2:])
    datapoints = []
    for i in range(x.shape[0]):
        image = Image(data=x[i].cpu(), objects=[], size=size)
        query = FindQueryLoaded(
            query_text=text_prompt,
            image_id=0,
            object_ids_output=[],
            is_exhaustive=True,
            inference_metadata=InferenceMetadata(
                coco_image_id=i,
                original_image_id=i,
                original_category_id=1,
                original_size=size,
                object_id=-1,
                frame_index=0,
            ),
        )
        datapoints.append(Datapoint(find_queries=[query], images=[image]))

    batch = collate_fn_api(
        batch=datapoints, dict_key="all", with_seg_masks=True, repeats=0
    )["all"]
    batch = _move_to_device(batch, device)
    outputs = model(batch)
    last = outputs[-1] if isinstance(outputs, (list, tuple)) else outputs
    return last["pred_logits"], last.get("pred_masks")


def make_predict_fn(
    model,
    device: str = "cuda",
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    mask_threshold: float = MASK_THRESHOLD,
    amp: bool = False,
):
    """Build the batch predictor used by ``HaloTiledPredictor``.

    The returned callable takes a (B, 3, S, S) tensor in [0, 1] and a text prompt. It returns
    one ``(masks, scores)`` pair per image, where ``masks`` is a boolean (N, S, S) array and
    ``scores`` is (N,), sorted by descending score.

    Logits are clamped to +-10 before the sigmoid. Non-finite class logits are scored as
    absent and non-finite mask logits are set to zero.

    Each image gets its own forward pass. SAM 3's forward is not independent across a batch:
    on four different 1008 px tiles of one real image (soup_15_34.pt), one batched pass moved
    single query scores by up to 0.62 against four single passes, and the tiled label map
    agreed with the public-release ``segment_large`` (which runs one tile at a time) only to
    F1 0.980. With one image per pass it is identical.
    """
    import torch
    import torch.nn.functional as F

    def predict_fn(images, text_prompt):
        size = tuple(images.shape[-2:])
        x = (images.to(device).float() - 0.5) / 0.5
        with torch.no_grad():
            ctx = (
                torch.autocast(
                    device_type=torch.device(device).type, dtype=torch.bfloat16
                )
                if amp
                else contextlib.nullcontext()
            )
            results = []
            for i in range(x.shape[0]):
                with ctx:
                    class_logits, mask_logits = _run_model(
                        model, x[i : i + 1], text_prompt, device
                    )
                if mask_logits is None:
                    results.append(
                        (np.zeros((0,) + size, bool), np.zeros(0, np.float32))
                    )
                    continue
                cl = torch.nan_to_num(
                    class_logits[0].float(),
                    nan=-LOGIT_CLAMP,
                    posinf=LOGIT_CLAMP,
                    neginf=-LOGIT_CLAMP,
                )
                scores = cl.clamp(-LOGIT_CLAMP, LOGIT_CLAMP).sigmoid().max(dim=-1)[0]
                keep = torch.nonzero(scores >= score_threshold).flatten()
                if keep.numel() == 0:
                    results.append(
                        (np.zeros((0,) + size, bool), np.zeros(0, np.float32))
                    )
                    continue
                keep = keep[torch.argsort(scores[keep], descending=True)]
                ml = torch.nan_to_num(mask_logits[0][keep].float(), nan=0.0)
                ml = ml.clamp(-LOGIT_CLAMP, LOGIT_CLAMP)
                if ml.shape[-2:] != size:
                    ml = F.interpolate(
                        ml[None], size=size, mode="bilinear", align_corners=False
                    )[0]
                masks = (ml.sigmoid() > mask_threshold).cpu().numpy()
                results.append((masks, scores[keep].cpu().numpy()))
        return results

    return predict_fn


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
def _paint_single(masks: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
    """Paint masks into a label map in order, writing only into background."""
    h, w = size_hw
    lab = np.zeros((h, w), np.int32)
    next_label = 1
    for m in masks:
        m = _resize_labels(m.astype(np.uint8), (h, w)).astype(bool)
        free = m & (lab == 0)
        if not free.any():
            continue
        lab[free] = next_label
        next_label += 1
    return lab


def segment(
    model,
    image: np.ndarray,
    cell_diameter: Optional[float] = None,
    text_prompt: str = "wholecell",
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    mask_threshold: float = MASK_THRESHOLD,
    halo: int = DEFAULT_HALO,
    tile_batch_size: int = DEFAULT_TILE_BATCH,
    discard_border_touching: bool = True,
    preprocess: bool = True,
    apply_clahe: bool = True,
    device: Optional[str] = None,
    amp: bool = False,
    show_progress: bool = False,
) -> np.ndarray:
    """Segment one image into an instance label map.

    Args:
        model: Model from ``load_model``.
        image: (H, W), (H, W, C) or (C, H, W) array with C in 1..3. Integer images are
            scaled by dtype range. See the module docstring for the channel layout.
        cell_diameter: Median cell diameter in pixels. The image is rescaled so cells
            measure about 80 px, which is the size the model was trained at. None keeps
            the native scale.
        text_prompt: ``"wholecell"`` or ``"nuclear"``.
        score_threshold: Minimum query score.
        mask_threshold: Threshold on the mask probability.
        halo: Halo in pixels around each tile. Use at least the largest cell radius.
        tile_batch_size: Tiles per call of the predictor for images larger than 1008 px.
            The model still runs one tile per forward pass (see ``make_predict_fn``).
        discard_border_touching: Drop detections clipped by an interior tile edge.
        preprocess: Apply the per-channel min-max stretch and CLAHE.
        apply_clahe: Apply CLAHE inside the preprocessing.
        device: Device for the input tensors. Defaults to the model's device.
        amp: Run the model under bfloat16 autocast.
        show_progress: Show a tile progress bar.

    Returns:
        (H, W) int32 array. 0 is background, 1..N are cell ids.
    """
    import torch

    from cellsam3.tiling.halo_tiled_predictor import HaloTiledPredictor

    img = to_three_channel(image)
    orig_hw = img.shape[:2]
    img_u8 = preprocess_like_training(img, apply_clahe) if preprocess else to_uint8(img)

    zoom = resolve_zoom(cell_diameter)
    if zoom != 1.0:
        new_hw = (max(1, round(orig_hw[0] * zoom)), max(1, round(orig_hw[1] * zoom)))
        img_u8 = _resize_image(img_u8, new_hw)

    if device is None:
        try:
            device = str(next(model.parameters()).device)
        except (AttributeError, StopIteration):
            device = "cpu"
    predict_fn = make_predict_fn(model, device, score_threshold, mask_threshold, amp)

    if max(img_u8.shape[:2]) <= MODEL_INPUT:
        # The whole frame is stretched to one model window.
        window = _resize_image(img_u8, (MODEL_INPUT, MODEL_INPUT))
        x = torch.from_numpy(window.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        masks, _ = predict_fn(x, text_prompt)[0]
        return _paint_single(masks, orig_hw)

    predictor = HaloTiledPredictor(
        predict_fn,
        model_input=MODEL_INPUT,
        halo=halo,
        batch_size=tile_batch_size,
        device=device,
        score_threshold=score_threshold,
        discard_border_touching=discard_border_touching,
    )
    lab = predictor.predict(
        img_u8.astype(np.float32) / 255.0, text_prompt, show_progress=show_progress
    )
    return _resize_labels(lab, orig_hw)
