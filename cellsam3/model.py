"""Load a CellSAM3 checkpoint and segment single images.

Public API:

    load_model(checkpoint, device="cuda", patches=("fa3", "fused_mlp_dtype"))
    segment(model, image, cell_diameter=None, ...) -> (H, W) int32 instance map
    estimate_image_diameter(model, image, text_prompt="wholecell", ...) -> dict

``segment`` accepts a single image of any size. An image that fits in one 1008 px
window is resized to that window and run once. A larger image is cut into
halo tiles (see ``HaloTiledPredictor``) and every cell is claimed by exactly one tile.
``cell_diameter="auto"`` measures the cell size from the image first, with the same
estimator that the video path uses (``cellsam3.video.scale.estimate``).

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
from typing import TYPE_CHECKING, Iterable, Optional, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    from cellsam3.video.window import Window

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


def tracker_to_image_state_dict(state_dict: dict) -> dict:
    """Map a tracker-format state dict to image-model keys; return others unchanged.

    A tracker-format checkpoint (the detector slot of the video model, e.g.
    ``ckpt_l140_graft_Ffinal.pt``) holds the detector under ``detector.*`` and the tracker
    under ``tracker.*``. This is the inverse of ``cellsam3.video.model._ROUTES``: each
    ``detector.<root>...`` key whose root is routed there becomes ``<root>...``. All other
    keys (the tracker) are dropped. A state dict without ``detector.*`` keys is returned as is.
    """
    from cellsam3.video.model import _ROUTES

    if not any(k.startswith("detector.") for k in state_dict):
        return state_dict
    routes = [(dst + src, src) for src, _group, dst in _ROUTES]
    out = {}
    for k, v in state_dict.items():
        for tracker_prefix, image_prefix in routes:
            if k.startswith(tracker_prefix):
                out[image_prefix + k[len(tracker_prefix) :]] = v
                break
    logger.info(
        "tracker-format checkpoint: %d detector tensors mapped, %d other tensors dropped",
        len(out),
        len(state_dict) - len(out),
    )
    return out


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


def _is_sam31_state_dict(state_dict: dict) -> bool:
    """True when ``state_dict`` carries SAM 3.1's Tri-neck weights rather than SAM 3's Dual neck."""
    return any(
        "propagation_convs" in k or "interactive_convs" in k for k in state_dict
    )


def _remap_interactive(backbone) -> None:
    """Route ``sam2_backbone_out`` to the ``interactive`` feature stream on a Tri-neck backbone."""
    orig = backbone.forward_image

    def forward_image(*args, **kwargs):
        out = orig(*args, **kwargs)
        if isinstance(out, dict):
            inter = out.get("interactive")
            if inter is not None:
                out["sam2_backbone_out"] = {
                    "vision_features": inter["vision_features"],
                    "vision_mask": inter["vision_mask"],
                    "vision_pos_enc": inter["vision_pos_enc"],
                    "backbone_fpn": inter["backbone_fpn"],
                }
        return out

    backbone.forward_image = forward_image


def _build_tri_image_model(
    bpe_path: Optional[str] = None,
    interactive: bool = False,
):
    """Build a single-image detector on SAM 3.1's Tri neck (``SAM3VLBackboneTri``)."""
    import sam3.model_builder as mb
    from sam3.model.vl_combiner import SAM3VLBackboneTri

    from cellsam3 import _fa3

    if bpe_path is None:
        import pkg_resources

        bpe_path = pkg_resources.resource_filename(
            "sam3", "assets/bpe_simple_vocab_16e6.txt.gz"
        )

    with _fa3.helper_patch_context():
        tri_neck = mb._create_multiplex_tri_backbone(compile_mode=None)
        text_encoder = mb._create_text_encoder(bpe_path)
        backbone = SAM3VLBackboneTri(scalp=0, visual=tri_neck, text=text_encoder)
        if interactive:
            from sam3.model.sam1_task_predictor import SAM3InteractiveImagePredictor

            inst_predictor = SAM3InteractiveImagePredictor(
                mb.build_tracker(apply_temporal_disambiguation=False)
            )
            _remap_interactive(backbone)
        else:
            inst_predictor = None
        model = mb._create_sam3_model(
            backbone,
            mb._create_sam3_transformer(),
            mb._create_geometry_encoder(),
            mb._create_segmentation_head(compile_mode=None),
            mb._create_dot_product_scoring(),
            inst_predictor,
            True,
        )
    return model


def load_model(
    checkpoint: Optional[Union[str, os.PathLike]] = "image",
    device: str = "cuda",
    patches: Iterable = DEFAULT_PATCHES,
    num_queries: Optional[int] = None,
    sam3_path: Optional[Union[str, os.PathLike]] = None,
    bpe_path: Optional[Union[str, os.PathLike]] = None,
    interactive: bool = False,
):
    """Build the SAM 3 / SAM 3.1 image model and load CellSAM3 weights into it.

    Args:
        checkpoint: Local ``.pt`` path, ``hf://`` URI, URL, or manifest alias
            (``"image"`` = ``cellsam3.pt``, ``"video"`` = ``cellsam3_video.pt``), in
            image-model format or assembled tracker format (``detector.*`` keys; see
            ``tracker_to_image_state_dict``).
        device: Torch device for the model.
        patches: Runtime patches, applied before the model is built. ``"fa3"`` enables
            FlashAttention 3 and skips itself on GPUs older than sm_90.
            ``"fused_mlp_dtype"`` keeps the fused MLP in the input dtype.
        num_queries: Decoder query count. Read from the checkpoint when None.
        sam3_path: Directory of a SAM 3 source checkout to add to ``sys.path``.
        bpe_path: Tokenizer vocabulary file.
        interactive: Attach the click/box interactive predictor head.

    Returns:
        The model in eval mode on ``device``.
    """
    import torch

    from cellsam3._weights import resolve_weights

    _add_sam3_path(sam3_path)
    apply_patches(patches)

    ckpt_path = resolve_weights(checkpoint, kind="image")
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = tracker_to_image_state_dict(_extract_state_dict(ckpt))
    nq = num_queries or _query_count(state_dict)

    resolved_bpe = _default_bpe_path(bpe_path)
    if _is_sam31_state_dict(state_dict):
        model = _build_tri_image_model(bpe_path=resolved_bpe, interactive=interactive)
    else:
        from sam3.model_builder import build_sam3_image_model

        model = build_sam3_image_model(
            bpe_path=resolved_bpe,
            device="cpu",
            eval_mode=True,
            load_from_HF=False,
            enable_segmentation=True,
            enable_inst_interactivity=interactive,
        )
    _resize_queries(model, nq)

    result = model.load_state_dict(state_dict, strict=False)
    n_loaded = len(state_dict) - len(result.unexpected_keys)
    if n_loaded == 0:
        raise RuntimeError(f"no checkpoint tensor matched the model: {ckpt_path}")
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


def _window_tensor(window: np.ndarray):
    """(S, S, 3) uint8 model window -> the (1, 3, S, S) float tensor in [0, 1] that the
    predictor takes. ``segment`` and ``ImageProber`` both use it, so the scale probes
    give the model the same input that the segmentation gives it."""
    import torch

    return torch.from_numpy(window.astype(np.float32) / 255.0).permute(2, 0, 1)[None]


# ---------------------------------------------------------------------------
# Model forward
# ---------------------------------------------------------------------------
def _model_device(model) -> str:
    """Device of the model weights, or ``"cpu"`` for a model without parameters (a stub)."""
    try:
        return str(next(model.parameters()).device)
    except (AttributeError, StopIteration):
        return "cpu"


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
# Cell diameter from the image
# ---------------------------------------------------------------------------
class ImageProber:
    """Runs the image model on ONE square crop and returns its instance areas in crop pixels.

    This is the still-image counterpart of ``cellsam3.video.scale.Prober``. Any object
    with this call signature and a ``calls`` counter is a prober to ``scale.estimate``.
    Thus a still image gets the same fixed-point estimator as a movie, and the weights
    that segment the image also measure its cells. If a different model measured the
    scale, the result would be the cell size for that model, not for this one.

    ``frame`` is the ``(H, W, 3)`` uint8 image that ``segment`` will see. The crop is read
    with ``window.read`` (zero padding outside the image) and resized to the full model
    input, as the single-window path of ``segment`` does. The call returns the ``(N,)``
    float64 area of each instance in NATIVE pixels^2 (one window pixel is one native
    pixel), because the estimator measures ``d_native``; an area at model resolution would
    give the apparent diameter instead. The masks come back at ``MODEL_INPUT`` x
    ``MODEL_INPUT``, so each pixel count is scaled by ``(side / MODEL_INPUT) ** 2``. No mask
    is resized back to ``side x side``: the first probe is the whole image, and N full-size
    masks of a 10k px image would need ~40 GB of host memory. The scaled count is also the
    exact area, while a nearest-neighbour resize (an earlier version) was biased: cv2 samples
    each block at its top-left corner, and on the synthetic discs of the tests that counted
    4-9 % less area (2-5 % less diameter).
    """

    def __init__(
        self,
        model,
        text_prompt: str,
        score_threshold: float,
        mask_threshold: float,
        device: str,
        amp: bool = False,
    ):
        self.text_prompt = text_prompt
        self.predict_fn = make_predict_fn(
            model, device, score_threshold, mask_threshold, amp
        )
        self.calls = 0

    def __call__(self, frame: np.ndarray, w: Window) -> np.ndarray:
        from cellsam3.video.scale import mask_areas
        from cellsam3.video.window import read

        window = _resize_image(read(frame, w), (MODEL_INPUT, MODEL_INPUT))
        masks, _ = self.predict_fn(_window_tensor(window), self.text_prompt)[0]
        self.calls += 1
        # pixel counts at model resolution (the predictor's input size) -> native pixels^2
        return mask_areas(masks) * (w.side / MODEL_INPUT) ** 2


def estimate_image_diameter(
    model,
    image: np.ndarray,
    text_prompt: str = "wholecell",
    *,
    preprocess: bool = True,
    apply_clahe: bool = True,
    verbose: bool = True,
    **predict_kw,
) -> dict:
    """Median cell diameter of one image in native pixels, measured by the segmenting model.

    Returns the dict of ``cellsam3.video.scale.estimate``. On success: ``ok=True``,
    ``d_native``, ``side``, ``apparent``, ``n_instances``, ``converged``,
    ``converged_at_iter``, ``residual``, ``trail``, ``probe_calls`` and ``reason=None``. On
    failure only ``ok=False``, ``d_native=None``, ``trail``, ``probe_calls`` and
    ``reason``. The trail is the evidence: it shows the probed window sides and what each
    one saw.

    ``image`` is any ``segment`` input. It is converted and preprocessed as ``segment``
    does it (``preprocess``, ``apply_clahe``), so the probes see the pixels that the
    segmentation will see. ``predict_kw`` are the predictor settings of ``segment``
    (``score_threshold``, ``mask_threshold``, ``device``, ``amp``). They must agree with
    the segmentation too: a different score threshold keeps different instances, and that
    moves the median. ``verbose`` prints one line per probed window side.

    There is only one image, so there is no retry on more frames as in
    ``scale.estimate_diameter``. An image with fewer than ``scale.MIN_INSTANCES`` cells in
    every probed window fails with ``ok=False``. There is no default diameter: the caller
    must then give the diameter.
    """
    img = to_three_channel(image)
    img_u8 = preprocess_like_training(img, apply_clahe) if preprocess else to_uint8(img)
    return _estimate_prepared(
        model, img_u8, text_prompt=text_prompt, verbose=verbose, **predict_kw
    )


def _estimate_prepared(
    model,
    img_u8: np.ndarray,
    *,
    text_prompt: str,
    verbose: bool,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    mask_threshold: float = MASK_THRESHOLD,
    device: str | None = None,
    amp: bool = False,
) -> dict:
    """``estimate_image_diameter`` on an image that is already converted and preprocessed
    (the ``(H, W, 3)`` uint8 that ``segment`` segments).

    ``segment(cell_diameter="auto")`` calls this with its own preprocessed pixels, so the
    image is converted and CLAHE'd once, and the probes cannot see different pixels from
    the segmentation.
    """
    from cellsam3.video.scale import estimate

    prober = ImageProber(
        model,
        text_prompt,
        score_threshold,
        mask_threshold,
        device or _model_device(model),
        amp,
    )
    return estimate(
        prober,
        [img_u8],
        target=TARGET_DIAMETER,
        model_input=MODEL_INPUT,
        verbose=verbose,
    )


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
    cell_diameter: float | str | None = None,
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
            the native scale. ``"auto"`` measures the diameter from the image with
            ``estimate_image_diameter``, prints it, and then continues as if that number
            was given. If the estimate fails, ``ValueError`` tells what was searched and
            asks for the diameter. There is no default diameter, because a guessed scale
            gives masks, and masks look like a result.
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
        show_progress: Show a tile progress bar. With ``cell_diameter="auto"``, also print
            one line per probed window side.

    Returns:
        (H, W) int32 array. 0 is background, 1..N are cell ids.
    """
    from cellsam3.tiling.halo_tiled_predictor import HaloTiledPredictor

    auto = isinstance(cell_diameter, str)
    if auto and cell_diameter.lower() != "auto":
        raise ValueError(
            f"cell_diameter must be a number, None or 'auto', got {cell_diameter!r}"
        )

    img = to_three_channel(image)
    orig_hw = img.shape[:2]
    img_u8 = preprocess_like_training(img, apply_clahe) if preprocess else to_uint8(img)
    if device is None:
        device = _model_device(model)

    if auto:
        # resolve "auto" to a number first (resolve_zoom takes numbers only), measured on
        # the pixels and with the predictor settings that segment below
        from cellsam3.video.scale import MISSING_DIAMETER_HINT

        est = _estimate_prepared(
            model,
            img_u8,
            text_prompt=text_prompt,
            verbose=show_progress,
            score_threshold=score_threshold,
            mask_threshold=mask_threshold,
            device=device,
            amp=amp,
        )
        if not est["ok"]:
            raise ValueError(
                f"could not estimate the cell diameter: {est['reason']}; "
                f"{MISSING_DIAMETER_HINT}"
            )
        cell_diameter = est["d_native"]
        print(
            f"scale: d={cell_diameter:.1f} px ({est['n_instances']} cells, "
            f"{'converged' if est['converged'] else 'not converged'})",
            flush=True,
        )

    zoom = resolve_zoom(cell_diameter)
    if zoom != 1.0:
        new_hw = (max(1, round(orig_hw[0] * zoom)), max(1, round(orig_hw[1] * zoom)))
        img_u8 = _resize_image(img_u8, new_hw)

    predict_fn = make_predict_fn(model, device, score_threshold, mask_threshold, amp)

    if max(img_u8.shape[:2]) <= MODEL_INPUT:
        # The whole frame is stretched to one model window.
        window = _resize_image(img_u8, (MODEL_INPUT, MODEL_INPUT))
        masks, _ = predict_fn(_window_tensor(window), text_prompt)[0]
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
