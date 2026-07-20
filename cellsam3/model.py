"""
Model loading and the high-level segmentation API.

    model = load_model("cellsam3_flagship.pt", device="cuda")
    masks = segment(model, image, text_prompt="wholecell")           # single image
    masks = segment_large(model, big_image, text_prompt="wholecell") # tiled + stitched

``image`` is an ``(H, W)`` or ``(H, W, C)`` microscopy image. Channels follow the
training layout ``[0]=empty, [1]=nuclear, [2]=whole-cell``; a 1- or 2-channel
image is placed into that layout automatically. The return value is an
``(H, W)`` int32 array of instance labels (0 = background, 1..N = cells).

--------------------------------------------------------------------------------
IMPLEMENTATION STATUS — validate in the container before release.
This module was written from the inference-path audit of the internal training
repo (compute_validation_metrics.py, data/scaleinv.py, scripts/nms_sweep.py).
Every SAM3 call is pinned to a source location in a comment. It cannot run here
(SAM3 is not vendored and there is no GPU on the login node), so run it once
inside the Apptainer container against the flagship checkpoint and confirm the
macro f1@0.5 matches 0.902 before publishing. The load/forward/postprocess logic
mirrors run_inference() exactly; the only new code is the preprocessing entry
(arbitrary user image -> model input) and the per-tile adapter for stitching.
--------------------------------------------------------------------------------
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

# --- Ship defaults, from the flagship eval protocol ---------------------------
DEFAULT_SCORE_THRESHOLD = 0.6   # thr 0.6 + mask-NMS -> 0.902 macro f1@0.5
DEFAULT_NMS_IOU = 0.8           # greedy mask-IoU NMS (nms_iou=1.01 disables it)
MODEL_INPUT = 1008              # fixed SAM3 input resolution
NATIVE_MASK_SIZE = 288          # SAM3 native mask output resolution
NUM_QUERIES = 384               # flagship trained with 384 (SAM3 ships 200)
LOGIT_CLAMP = 10.0
TARGET_DIAMETER = 80.0          # v3_target_diam: cells normalized to ~80px
DEFAULT_HALO = 128

# SAM3 tokenizer asset ships inside the sam3 repo.
_DEFAULT_BPE = "/opt/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"


def _import_sam3():
    """Import SAM3 symbols with a clear message if the package is missing."""
    try:
        from sam3.model_builder import build_sam3_image_model
        from sam3.train.data.collator import collate_fn_api
        from sam3.train.data.sam3_image_dataset import (
            Datapoint,
            FindQueryLoaded,
            Image,
            InferenceMetadata,
        )
    except ImportError as e:  # pragma: no cover - depends on the container
        raise ImportError(
            "CellSAM3 inference requires Meta's SAM3 package on PYTHONPATH. "
            "Install it with:  pip install -e 'git+https://github.com/facebookresearch/sam3.git' "
            "(see the installation section of the README)."
        ) from e
    return (
        build_sam3_image_model,
        collate_fn_api,
        Datapoint,
        FindQueryLoaded,
        Image,
        InferenceMetadata,
    )


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_model(
    weights_path: str,
    device: str = "cuda",
    bpe_path: str = _DEFAULT_BPE,
    num_queries: int = NUM_QUERIES,
):
    """Build CellSAM3 and load the fine-tuned weights.

    Mirrors compute_validation_metrics.py:306-335. The query-count expansion
    (200 -> 384) MUST run before ``load_state_dict`` or the decoder shapes won't
    match the flagship checkpoint.
    """
    import torch

    build_sam3_image_model, *_ = _import_sam3()

    model = build_sam3_image_model(
        bpe_path=bpe_path,
        device=device,
        eval_mode=True,          # eval path: outputs = list of per-stage dicts
        load_from_HF=False,      # our fine-tuned weights fully overwrite the base
        enable_segmentation=True,  # turn on the mask head (pred_masks)
    )
    _expand_query_embeddings(model, num_queries, device)  # before load_state_dict

    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    if any(k.startswith("module.") for k in state_dict):   # strip DDP prefix
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def _expand_query_embeddings(model, num_queries: int, device: str):
    """Grow decoder query_embed / reference_points from 200 -> num_queries.

    Port of expand_query_embeddings() (compute_validation_metrics.py:184-214).
    No-op when the model already has >= num_queries.
    """
    import torch

    decoder = model.transformer.decoder
    current = decoder.query_embed.weight.shape[0]
    if current >= num_queries:
        return
    torch.manual_seed(42)
    for name in ("query_embed", "reference_points"):
        emb = getattr(decoder, name)
        old = emb.weight.data
        extra = torch.empty(num_queries - current, old.shape[1], device=old.device, dtype=old.dtype)
        torch.nn.init.normal_(extra, std=0.02)
        new = torch.nn.Embedding(num_queries, old.shape[1]).to(device)
        new.weight.data[:current] = old
        new.weight.data[current:] = extra
        setattr(decoder, name, new)
    decoder.num_queries = num_queries


# ----------------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------------
def _to_three_channel(image: np.ndarray) -> np.ndarray:
    """Coerce an (H,W) or (H,W,C) image to (H,W,3) in [empty, nuclear, wholecell]."""
    if image.ndim == 2:
        out = np.zeros(image.shape + (3,), dtype=image.dtype)
        out[..., 2] = image                   # single channel -> whole-cell slot
        return out
    if image.shape[-1] == 3:
        return image
    out = np.zeros(image.shape[:2] + (3,), dtype=image.dtype)
    out[..., 1:1 + image.shape[-1]] = image[..., : min(2, image.shape[-1])]
    return out


def _to_uint8(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    im = image.astype(np.float32)
    lo, hi = float(im.min()), float(im.max())
    if hi > lo:
        im = (im - lo) / (hi - lo) * 255.0
    return im.astype(np.uint8)


def _resize(image_hwc_u8: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:
    """Resize with cv2 (INTER_AREA down / INTER_LINEAR up), matching data/crop.py."""
    import cv2

    h, w = image_hwc_u8.shape[:2]
    oh, ow = out_hw
    interp = cv2.INTER_AREA if (oh < h or ow < w) else cv2.INTER_LINEAR
    return cv2.resize(image_hwc_u8, (ow, oh), interpolation=interp)


def _normalize_chw(image_hwc_u8: np.ndarray):
    """(H,W,3) uint8 -> (3,H,W) float tensor in [-1, 1] (SAM3 convention)."""
    import torch

    arr = image_hwc_u8.astype(np.float32) / 255.0        # data/scaleinv.py:450
    chw = np.transpose(arr, (2, 0, 1))
    t = torch.from_numpy(np.ascontiguousarray(chw))
    return (t - 0.5) / 0.5                                # mean=std=0.5 -> [-1,1]


def _scale_for_diameter(image_hwc_u8: np.ndarray, cell_diameter: Optional[float]) -> np.ndarray:
    """Zoom so cells appear ~TARGET_DIAMETER px, like the scale-invariant loader.

    If ``cell_diameter`` is None the image is used at its native scale (no zoom).
    """
    if not cell_diameter or cell_diameter <= 0:
        return image_hwc_u8
    zoom = TARGET_DIAMETER / float(cell_diameter)
    if abs(zoom - 1.0) < 1e-3:
        return image_hwc_u8
    h, w = image_hwc_u8.shape[:2]
    return _resize(image_hwc_u8, (max(1, round(h * zoom)), max(1, round(w * zoom))))


# ----------------------------------------------------------------------------
# Forward + post-processing (mirrors run_inference)
# ----------------------------------------------------------------------------
def _forward(model, image_chw_norm, text_prompt: str, device: str, out_size: int):
    """Run one normalized (3,H,W) image through SAM3; return mask LOGITS + scores.

    Returns (mask_logits[N, out_size, out_size] float tensor, scores[N] tensor).
    Mirrors compute_validation_metrics.py:226-267, upsampling masks 288->out_size
    on the logits (accelerate_trainer.py upsample=True path).
    """
    import torch
    import torch.nn.functional as F

    (_, collate_fn_api, Datapoint, FindQueryLoaded, Image, InferenceMetadata) = _import_sam3()

    Himg, Wimg = int(image_chw_norm.shape[1]), int(image_chw_norm.shape[2])
    image = Image(data=image_chw_norm, objects=[], size=(Himg, Wimg))
    find_query = FindQueryLoaded(
        query_text=text_prompt,
        image_id=0,
        object_ids_output=[],          # pure inference: no GT objects
        is_exhaustive=True,
        inference_metadata=InferenceMetadata(
            coco_image_id=0, original_image_id=0, original_category_id=1,
            original_size=(Himg, Wimg), object_id=-1, frame_index=0,
        ),
    )
    datapoint = Datapoint(find_queries=[find_query], images=[image])

    with torch.no_grad():
        batch = collate_fn_api(batch=[datapoint], dict_key="all", with_seg_masks=False, repeats=0)["all"]
        batch = _move_to_device(batch, device)
        outputs = model(batch)
        last = outputs[-1] if isinstance(outputs, list) else outputs

        logits = last["pred_logits"][0].clamp(-LOGIT_CLAMP, LOGIT_CLAMP)
        scores = logits.sigmoid().max(dim=-1)[0]
        masks = last.get("pred_masks", None)
        if masks is None:
            empty = torch.zeros((0, out_size, out_size))
            return empty, torch.zeros((0,))
        masks = masks[0].clamp(-LOGIT_CLAMP, LOGIT_CLAMP)          # [Q, 288, 288]
        if masks.shape[-1] != out_size:
            masks = F.interpolate(masks[None], size=(out_size, out_size),
                                  mode="bilinear", align_corners=False)[0]
    return masks, scores


def _move_to_device(batch, device):
    """Recursively move a collated batch to device (compute_validation_metrics.py:165)."""
    import dataclasses
    import torch

    if torch.is_tensor(batch):
        return batch.to(device)
    if dataclasses.is_dataclass(batch) and not isinstance(batch, type):
        for f in dataclasses.fields(batch):
            setattr(batch, f.name, _move_to_device(getattr(batch, f.name), device))
        return batch
    if isinstance(batch, dict):
        return {k: _move_to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        seq = [_move_to_device(v, device) for v in batch]
        return type(batch)(seq)
    return batch


def _mask_nms(masks: np.ndarray, scores: np.ndarray, nms_iou: float) -> np.ndarray:
    """Greedy mask-IoU NMS; returns indices to keep. Port of nms_sweep.py:63-83."""
    if len(masks) == 0 or nms_iou >= 1.0:
        return np.argsort(-scores)
    order = np.argsort(-scores)
    flat = masks.reshape(len(masks), -1).astype(bool)
    areas = flat.sum(1)
    keep = []
    for i in order:
        drop = False
        for j in keep:
            inter = np.logical_and(flat[i], flat[j]).sum()
            union = areas[i] + areas[j] - inter
            if union > 0 and inter / union >= nms_iou:
                drop = True
                break
        if not drop:
            keep.append(i)
    return np.array(keep, dtype=int)


def _assemble(masks_bool: np.ndarray, scores: np.ndarray, nms_iou: float) -> np.ndarray:
    """Kept binary masks -> (H,W) instance-label map (higher score painted first)."""
    if len(masks_bool) == 0:
        h = w = 0 if masks_bool.ndim < 3 else masks_bool.shape[1]
        return np.zeros((h, w), dtype=np.int32)
    keep = _mask_nms(masks_bool, scores, nms_iou)
    h, w = masks_bool.shape[1:]
    label_map = np.zeros((h, w), dtype=np.int32)
    for label, idx in enumerate(keep, start=1):
        m = masks_bool[idx]
        free = label_map == 0
        label_map[np.logical_and(m, free)] = label
    return label_map


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------
def segment(
    model,
    image: np.ndarray,
    text_prompt: str = "wholecell",
    cell_diameter: Optional[float] = None,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    nms_iou: float = DEFAULT_NMS_IOU,
) -> np.ndarray:
    """Segment a single image (resized to fit one 1008x1008 tile).

    ``cell_diameter`` (px, optional): approximate mean cell diameter, used to
    scale-normalize like training (cells -> ~80px). Leave None for native scale.
    Returns an (H, W) int32 instance-label map at the ORIGINAL image resolution.
    """
    orig_h, orig_w = image.shape[:2]
    u8 = _scale_for_diameter(_to_uint8(_to_three_channel(image)), cell_diameter)
    u8 = _resize(u8, (MODEL_INPUT, MODEL_INPUT))
    chw = _normalize_chw(u8)

    logits, scores = _forward(model, chw, text_prompt, _device_of(model), MODEL_INPUT)
    keep = (scores >= score_threshold).cpu().numpy()
    masks = (logits[keep].sigmoid() > 0.5).cpu().numpy()
    labels = _assemble(masks, scores[keep].cpu().numpy(), nms_iou)

    # Back to original resolution (nearest keeps integer labels intact).
    import cv2
    return cv2.resize(labels.astype(np.int32), (orig_w, orig_h),
                      interpolation=cv2.INTER_NEAREST).astype(np.int32)


def _make_predict_fn(model, device: str, score_threshold: float):
    """Adapter for the tiling stitchers: (batch[B,C,H,W], prompt) -> [(masks,scores)].

    The halo predictor hands us raw uint8-valued tiles as a float (B,C,H,W)
    tensor (data/scaleinv.py:192 note: no /255, no mean/std), so we normalize
    here before the forward pass. Masks come back at tile resolution.
    """
    import torch

    def predict_fn(batch_tensor, prompt):
        out = []
        b, c, h, w = batch_tensor.shape
        for i in range(b):
            chw_u8 = batch_tensor[i].detach().cpu().numpy()           # (C,H,W), 0..255
            chw = (torch.from_numpy(chw_u8).float() / 255.0 - 0.5) / 0.5
            logits, scores = _forward(model, chw, prompt, device, h)
            keep = scores >= score_threshold
            masks = (logits[keep].sigmoid() > 0.5).cpu().numpy()
            out.append((masks, scores[keep].cpu().numpy()))
        return out

    return predict_fn


def segment_large(
    model,
    image: np.ndarray,
    text_prompt: str = "wholecell",
    cell_diameter: Optional[float] = None,
    halo: int = DEFAULT_HALO,
    batch_size: int = 4,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> np.ndarray:
    """Segment an image larger than one tile via halo tiling + stitching.

    Wires the fine-tuned model into ``HaloTiledPredictor`` so callers never build
    a predict_fn by hand. Returns an (H, W) int32 instance-label map.
    """
    from cellsam3.tiling import HaloTiledPredictor

    device = _device_of(model)
    u8 = _scale_for_diameter(_to_uint8(_to_three_channel(image)), cell_diameter)
    predict_fn = _make_predict_fn(model, device, score_threshold)
    predictor = HaloTiledPredictor(
        predict_fn, model_input=MODEL_INPUT, halo=halo,
        batch_size=batch_size, score_threshold=score_threshold, device=device,
    )
    return predictor.predict(u8, text_prompt=text_prompt)


def _device_of(model) -> str:
    try:
        return str(next(model.parameters()).device)
    except StopIteration:  # pragma: no cover
        return "cuda"
