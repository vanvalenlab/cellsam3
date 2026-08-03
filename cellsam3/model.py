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

from pathlib import Path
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

# SAM3 tokenizer asset ships inside the sam3 repo. RESOLVE IT FROM THE INSTALLED PACKAGE --
# hardcoding a path only works if sam3 happens to live there, which it does inside our container
# and essentially nowhere else. A `pip install sam3` puts the asset under site-packages, so the
# old constant made the very first call fail on any ordinary machine.
def _default_bpe() -> str:
    try:
        import sam3
        p = Path(sam3.__file__).parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        if p.exists():
            return str(p)
    except Exception:
        pass
    return "/opt/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz"   # container fallback


_DEFAULT_BPE = None      # resolved lazily in load_model; sam3 may not be importable at import


def _patch_fused_mlp_dtype():
    """Make SAM3's fused ViT-MLP dtype-preserving. WITHOUT THIS, INFERENCE CANNOT RUN AT ALL.

    THE BUG. `sam3/model/vitdet.py` computes the ViT MLP as

        x = addmm_act(type(self.act), self.fc1, x)   # fused fc1 + activation
        x = self.fc2(x)                              # plain nn.Linear

    and `sam3.perflib.fused.addmm_act` unconditionally casts to bfloat16 and returns bfloat16.
    `fc2` is an ordinary Linear holding the checkpoint's fp32 weights (the flagship checkpoint
    is fp32 throughout). So fc2 receives a BFloat16 activation against a Float weight and raises
    `mat1 and mat2 must have the same dtype` on the very first ViT block.

    WHY IT WAS NOT CAUGHT EARLIER. Training and validation run inside
    `torch.amp.autocast(bfloat16)`, which downcasts fc2's weights on the fly and hides the
    inconsistency entirely. This module has no autocast, so the shipped path fails on frame one
    while every internal number looked fine.

    WHY NOT JUST WRAP IN autocast. It fixes the matmul but makes `pred_logits` bfloat16, and
    `segment()` calls `.cpu().numpy()` on the derived scores -- numpy has no bfloat16 dtype, so
    it trades this error for a different one further down.

    THE FIX. Keep the fused kernel (it is the fast path, and fc1+activation evaluated in bf16 is
    exactly what validation computed under autocast) and cast its result back to the caller's
    dtype. The model stays fp32 end to end, fc2 matches, and nothing downstream meets a
    bfloat16 tensor. Throughput is unaffected.
    """
    import sam3.perflib.fused as fused
    from sam3.model import vitdet

    if getattr(fused, "_cellsam3_dtype_patched", False):
        return
    original = fused.addmm_act

    def addmm_act_dtype_safe(activation, linear, mat1):
        out = original(activation, linear, mat1)
        return out.to(mat1.dtype) if out.dtype != mat1.dtype else out

    fused.addmm_act = addmm_act_dtype_safe
    # vitdet did `from sam3.perflib.fused import addmm_act`, so the name is already bound in
    # that module's globals -- rebinding only `fused.addmm_act` would be a silent no-op.
    vitdet.addmm_act = addmm_act_dtype_safe
    fused._cellsam3_dtype_patched = True


def _query_count_from_checkpoint(weights_path: str, default: int = NUM_QUERIES) -> int:
    """Read the decoder query bank size out of the checkpoint.

    Different CellSAM3 releases were trained with different query counts (384 and 512). Loading
    one into a model built for the other fails with a `query_embed` shape error that says
    nothing about what to do next -- so detect it rather than making the user pass a flag they
    have no way of guessing.
    """
    import torch

    try:
        ck = torch.load(weights_path, map_location="meta", weights_only=False, mmap=True)
    except Exception:
        return default
    sd = ck.get("model_state_dict", ck)
    w = sd.get("transformer.decoder.query_embed.weight")
    return int(w.shape[0]) if w is not None else default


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
def _is_sam31_checkpoint(weights_path: str) -> bool:
    """Was this checkpoint trained on SAM 3.1's Tri neck rather than SAM 3's Dual one?

    Read from the weights, not from a flag. `interactive_convs` / `propagation_convs` exist
    only in `Sam3TriViTDetNeck`; `sam2_convs` only in `Sam3DualViTDetNeck`. Mid-training
    checkpoints, exported ones and the base weights all carry the distinction.
    """
    import torch

    try:
        ck = torch.load(weights_path, map_location="meta", weights_only=False, mmap=True)
    except Exception:
        return False
    sd = ck.get("model_state_dict", ck)
    if not isinstance(sd, dict):
        return False
    return any("propagation_convs" in k or "interactive_convs" in k for k in sd)


def _build_tri_image_model(bpe_path: str, device: str):
    """Image model on SAM 3.1's Tri neck (`SAM3VLBackboneTri`, scalp=0).

    Upstream ships no image builder for the Tri neck -- `build_sam3_image_model` hardcodes the
    Dual one, and the Tri neck is reachable only through the multiplex VIDEO builder. This
    assembles the same components that builder uses, minus the tracker, so a SAM 3.1-trained
    detector can be loaded and served. Mirrors experiments/E9.1_sam31/sam31_patch.py in the
    training repo; keep the two in step.
    """
    import sam3.model_builder as mb
    from sam3.model.vl_combiner import SAM3VLBackboneTri

    tri_neck = mb._create_multiplex_tri_backbone(compile_mode=None)
    text_encoder = mb._create_text_encoder(bpe_path)
    backbone = SAM3VLBackboneTri(scalp=0, visual=tri_neck, text=text_encoder)
    model = mb._create_sam3_model(
        backbone,
        mb._create_sam3_transformer(),
        mb._create_geometry_encoder(),
        mb._create_segmentation_head(compile_mode=None),
        mb._create_dot_product_scoring(),
        None,                     # no interactive predictor on the serving path
        True,                     # eval_mode
    )
    return mb._setup_device_and_mode(model, device, True)


def load_model(
    weights_path: str,
    device: str = "cuda",
    bpe_path: Optional[str] = None,
    num_queries: Optional[int] = None,
):
    """Build CellSAM3 and load the fine-tuned weights.

    Mirrors compute_validation_metrics.py:306-335. The query-count expansion
    (200 -> 384) MUST run before ``load_state_dict`` or the decoder shapes won't
    match the flagship checkpoint.
    """
    import torch

    build_sam3_image_model, *_ = _import_sam3()
    # MUST precede the first forward -- see _patch_fused_mlp_dtype. Applied here rather than
    # left to the caller because without it every call to segment() raises.
    _patch_fused_mlp_dtype()

    if bpe_path is None:
        bpe_path = _default_bpe()
    if num_queries is None:
        num_queries = _query_count_from_checkpoint(weights_path)

    # AUTO-DETECT THE NECK from the checkpoint, the same way num_queries is detected above:
    # a knob the caller has no way to guess right is a knob that gets set wrong.
    #
    #   SAM 3    Sam3DualViTDetNeck   convs + sam2_convs            scale_factors [4,2,1,0.5]
    #   SAM 3.1  Sam3TriViTDetNeck    convs + interactive_convs
    #                                       + propagation_convs     scale_factors [4,2,1]
    #
    # These are different SHAPES, not just different names, so a 3.1 checkpoint loaded into the
    # Dual model raises on the neck's size mismatches (load_state_dict validates sizes even
    # under strict=False). Without this, no SAM 3.1 checkpoint can be scored or served at all.
    if _is_sam31_checkpoint(weights_path):
        model = _build_tri_image_model(bpe_path, device)
    else:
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
    """LEGACY global min-max. Kept only for `preprocess=False`; see _preprocess_like_training.

    Three ways this differs from what the model was trained on, all of which matter:
      * min/max are taken over ALL CHANNELS AT ONCE, so a dim nuclear channel beside a bright
        whole-cell channel stays crushed near zero -- training stretched each channel to full
        range independently.
      * it is a NO-OP on uint8 input, so a uint8 TIFF is fed with whatever range it happened
        to have.
      * no CLAHE.
    """
    if image.dtype == np.uint8:
        return image
    im = image.astype(np.float32)
    lo, hi = float(im.min()), float(im.max())
    if hi > lo:
        im = (im - lo) / (hi - lo) * 255.0
    return im.astype(np.uint8)


# --- Training-matched preprocessing ------------------------------------------------------
# The corpus this model was fine-tuned on is not raw microscopy: cellsam-data-utils applied
# per-channel min-max + CLAHE and stored uint8 (`_normalize_and_process_image`, data_utils.py:355,
# called at NATIVE resolution by build_dataset_v3_scaleinv.py:192). CLAHE was on for 49 of 52
# dataset entries -- off only for tissuenet_{nuclear,wholecell}, which were already CLAHE'd
# upstream, and akoya_microglia.
#
# Inference did none of it, so every served image was off-distribution in a way no amount of
# score-threshold tuning can fix. These two functions reproduce the training operator exactly;
# the constants are copied from data_utils.py and MUST NOT be "tuned" independently of it.
_CLAHE_CLIP_LIMIT = 2.0
_CLAHE_TILE_GRID = (64, 64)


def _clahe_channels_hwc(img_hwc_f32: np.ndarray) -> np.ndarray:
    """CLAHE each NON-EMPTY channel of an (H,W,3) float32 [0,1] image.

    Mirrors data_utils._apply_clahe_to_channels + apply_clahe. The empty-channel guard is
    load-bearing: channel 0 of this layout is all zeros, and equalising a constant channel
    amplifies nothing but is wasted work -- more importantly, matching the training branch
    exactly is the entire point of this function.

    NOTE `tileGridSize` is a GRID COUNT, not a tile size, so the tile is image_dim/64 px and
    therefore depends on the input's resolution. That is a quirk of the training pipeline, not
    a choice made here; it is reproduced deliberately because the model learned on it.
    """
    import cv2

    out = img_hwc_f32.copy()
    clahe = cv2.createCLAHE(clipLimit=_CLAHE_CLIP_LIMIT, tileGridSize=_CLAHE_TILE_GRID)
    for c in range(out.shape[-1]):
        ch = out[..., c]
        if np.any(ch > 0):                                    # data_utils: skip empty channels
            u8 = (ch * 255).astype(np.uint8)                  # apply_clahe: float [0,1] -> uint8
            out[..., c] = clahe.apply(u8).astype(np.float32) / 255.0
    return out


def _preprocess_like_training(image_hwc: np.ndarray, apply_clahe: bool = True) -> np.ndarray:
    """(H,W,3) any dtype -> (H,W,3) uint8, matching data_utils._normalize_and_process_image.

    Per-channel min-max to [0,1] -> optional CLAHE -> *255 -> uint8. Run at NATIVE resolution,
    before any diameter zoom, because that is the order the corpus was built in.

    Set ``apply_clahe=False`` for input that is already locally equalised (the TissueNet case).
    """
    img = image_hwc.astype(np.float32)
    out = np.zeros_like(img, dtype=np.float32)
    # PER-CHANNEL, independently -- the difference from _to_uint8 that most affects two-channel
    # data. data_utils leaves an all-zero channel untouched rather than dividing by zero.
    for c in range(img.shape[-1]):
        ch = img[..., c]
        hi = float(ch.max())
        if hi > 0:
            lo = float(ch.min())
            out[..., c] = (ch - lo) / (hi - lo) if hi > lo else ch
        else:
            out[..., c] = ch
    if apply_clahe:
        out = _clahe_channels_hwc(out)
    return (out * 255).astype(np.uint8)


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


def _mask_bboxes(masks_bool: np.ndarray) -> np.ndarray:
    """Per-mask (r0, r1, c0, c1) tight bounding box; empty masks get an inverted box."""
    rows, cols = masks_bool.any(2), masks_bool.any(1)
    out = np.zeros((len(masks_bool), 4), np.int32)
    for i in range(len(masks_bool)):
        r, c = np.flatnonzero(rows[i]), np.flatnonzero(cols[i])
        out[i] = (r[0], r[-1], c[0], c[-1]) if r.size else (0, -1, 0, -1)
    return out


def _mask_nms(masks: np.ndarray, scores: np.ndarray, nms_iou: float) -> np.ndarray:
    """Greedy mask-IoU NMS; returns indices to keep. Port of nms_sweep.py:63-83.

    OUTPUT IS UNCHANGED from the original transcription -- same greedy order, same threshold,
    same kept set. Only the amount of work differs, and it differs a lot: this is O(K^2) in
    FULL-RESOLUTION mask intersections and it always runs (DEFAULT_NMS_IOU = 0.8), so on a dense
    tile it dominated inference. Measured on masks with production size statistics on a
    1008x1008 canvas (benchmarks/neurips/diagnostics/profile_assemble.py):

        K = 94   5.368 s -> 0.408 s   (13.2x)
        K = 300 42.815 s -> 0.961 s   (44.5x)     both bit-identical to the original

    Two exact changes:
      * BOUNDING-BOX PRE-FILTER. Two masks whose boxes are disjoint have IoU 0, which can never
        reach the threshold, so the pixel intersection is skipped entirely. On a dense tile most
        pairs are disjoint, which is where the 44x comes from.
      * `np.count_nonzero(a & b)` instead of `np.logical_and(a, b).sum()`, which avoids
        materialising an int64 temporary the size of the frame just to add it up.

    A downsampled-NMS variant was also measured and is NOT used: it changes the answer (IoU at
    288 is not IoU at 1008) AND it was SLOWER than this at K=300 (1.155 s), because the bbox
    filter already removes the quadratic pixel cost. There is no accuracy/speed trade to make.
    """
    if len(masks) == 0 or nms_iou >= 1.0:
        return np.argsort(-scores)
    order = np.argsort(-scores)
    flat = masks.reshape(len(masks), -1).astype(bool)
    areas = flat.sum(1)
    bb = _mask_bboxes(masks.astype(bool))
    keep = []
    for i in order:
        drop = False
        r0, r1, c0, c1 = bb[i]
        for j in keep:
            s0, s1, d0, d1 = bb[j]
            if r1 < s0 or s1 < r0 or c1 < d0 or d1 < c0:
                continue                      # disjoint boxes -> IoU 0, cannot trigger
            inter = np.count_nonzero(flat[i] & flat[j])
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
    # `free` is carried and cleared in place. The original recomputed `label_map == 0` over the
    # WHOLE frame once per kept mask -- O(K x H x W) of scanning to answer a question that only
    # changes on the pixels just painted. Output identical.
    free = np.ones((h, w), dtype=bool)
    for label, idx in enumerate(keep, start=1):
        sel = masks_bool[idx] & free
        label_map[sel] = label
        free &= ~sel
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
    preprocess: bool = True,
    apply_clahe: bool = True,
) -> np.ndarray:
    """Segment a single image (resized to fit one 1008x1008 tile).

    ``cell_diameter`` (px, optional): approximate mean cell diameter, used to
    scale-normalize like training (cells -> ~80px). Leave None for native scale.

    ``preprocess`` (default True): reproduce the training corpus's per-channel min-max +
    CLAHE. The model was fine-tuned exclusively on images that had been through it
    (cellsam-data-utils), so leaving it off feeds off-distribution input. Set False only if
    the caller has already applied an equivalent normalisation.
    ``apply_clahe``: set False for input that is already locally equalised (TissueNet).

    Returns an (H, W) int32 instance-label map at the ORIGINAL image resolution.
    """
    orig_h, orig_w = image.shape[:2]
    hwc = _to_three_channel(image)
    # Preprocess at NATIVE resolution, BEFORE the diameter zoom -- the corpus was built in
    # that order (native-res CLAHE, then the loader resamples), so any other order presents
    # the model with CLAHE artefacts at a scale it never saw.
    hwc = _preprocess_like_training(hwc, apply_clahe) if preprocess else _to_uint8(hwc)
    u8 = _scale_for_diameter(hwc, cell_diameter)

    # `cell_diameter` USED TO BE A NO-OP HERE. The line below was an unconditional
    # `_resize(u8, (MODEL_INPUT, MODEL_INPUT))`, which maps (H,W) -> (H*z, W*z) -> (1008,1008)
    # for ANY zoom z -- so the apparent cell size in the model input depended only on the
    # original H,W and the zoom cancelled exactly. Measured on 8 benchmark frames, passing the
    # TRUE diameter moved mSA by +0.005, i.e. resampling noise; a correct rescale is worth
    # ~+0.13. Scale is the single largest accuracy factor in this model, and the only control
    # the public API exposes for it silently did nothing.
    # Once zoomed past one tile the image must be TILED, not squashed back down -- squashing is
    # what threw the zoom away. This mirrors the benchmark's _segment_at_zoom, which picks the
    # path AFTER zooming for exactly this reason.
    if max(u8.shape[:2]) > MODEL_INPUT:
        from cellsam3.tiling import HaloTiledPredictor

        device = _device_of(model)
        predictor = HaloTiledPredictor(
            _make_predict_fn(model, device, score_threshold),
            model_input=MODEL_INPUT, halo=DEFAULT_HALO,
            batch_size=4, score_threshold=score_threshold, device=device,
        )
        labels = predictor.predict(u8, text_prompt=text_prompt)
        import cv2
        return cv2.resize(np.asarray(labels).astype(np.int32), (orig_w, orig_h),
                          interpolation=cv2.INTER_NEAREST).astype(np.int32)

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
    preprocess: bool = True,
    apply_clahe: bool = True,
    discard_border_touching: bool = True,
    nms_iou: float = 1.01,
) -> np.ndarray:
    """Segment an image larger than one tile via halo tiling + stitching.

    Wires the fine-tuned model into ``HaloTiledPredictor`` so callers never build
    a predict_fn by hand. Returns an (H, W) int32 instance-label map.

    ``preprocess`` / ``apply_clahe``: see ``segment``. Applied ONCE to the whole image here,
    deliberately NOT per tile -- CellSAM v1's per-tile renormalisation is what makes a
    background-only tile stretch sensor noise to full dynamic range and manufacture false
    positives (see the harness note on `cellsam_pipeline`). Whole-image preprocessing also
    matches the corpus, which was normalised per FRAME before tiling.
    """
    from cellsam3.tiling import HaloTiledPredictor

    device = _device_of(model)
    hwc = _to_three_channel(image)
    hwc = _preprocess_like_training(hwc, apply_clahe) if preprocess else _to_uint8(hwc)
    u8 = _scale_for_diameter(hwc, cell_diameter)
    predict_fn = _make_predict_fn(model, device, score_threshold)
    # `discard_border_touching` is EXPOSED, not hard-coded, because it is a second and
    # independent way a cell can be lost. It drops any detection whose mask touches a
    # read-window edge that is not the image edge, on the argument that a neighbouring tile
    # owns the cell whole. That argument holds only while `halo >= max cell radius`; outside
    # that regime a cell can be dropped by its owner and claimed by nobody. Measured
    # 2026-07-28: 97% of the cells we lose to Cellpose-SAM are on frames large enough to be
    # tiled, and recall on single-tile frames is BETTER than Cellpose's (0.960 vs 0.917), so
    # the tiling path -- not the model -- is where they go. Make it measurable.
    predictor = HaloTiledPredictor(
        predict_fn, model_input=MODEL_INPUT, halo=halo,
        batch_size=batch_size, score_threshold=score_threshold, device=device,
        discard_border_touching=discard_border_touching,
        # Until 2026-07-28 this path ran with NO within-tile mask NMS while `segment` always
        # had it -- centroid ownership only dedups ACROSS tiles. Default stays OFF (1.01) so
        # every previously recorded tiled number is reproducible; callers opt in.
        nms_iou=nms_iou,
    )
    labels = np.asarray(predictor.predict(u8, text_prompt=text_prompt))
    # The predictor works at the SCALED resolution, so with `cell_diameter` set this used to
    # return a map whose shape did not match the image the caller passed in -- while the
    # docstring promised (H, W). Silent, and it corrupts any downstream indexing by the mask.
    orig_h, orig_w = image.shape[:2]
    if labels.shape[:2] != (orig_h, orig_w):
        import cv2
        labels = cv2.resize(labels.astype(np.int32), (orig_w, orig_h),
                            interpolation=cv2.INTER_NEAREST)
    return labels.astype(np.int32)


def _device_of(model) -> str:
    try:
        return str(next(model.parameters()).device)
    except StopIteration:  # pragma: no cover
        return "cuda"
