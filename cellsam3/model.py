"""
Model loading and the high-level segmentation API.

    model = load_model("cellsam3_flagship.pt", device="cuda")
    masks = segment(model, image, text_prompt="wholecell")           # single image
    masks = segment_large(model, big_image, text_prompt="wholecell") # tiled + stitched

``image`` is an ``(H, W)`` or ``(H, W, C)`` microscopy image. Channels follow the
training layout ``[0]=empty, [1]=nuclear, [2]=whole-cell``; a 1- or 2-channel
image is placed into that layout automatically. The return value is an
``(H, W)`` int32 array of instance labels (0 = background, 1..N = cells).

Text answers "find every cell". For "this one, here", see :class:`InteractiveSession`,
which prompts SAM 3's click/box branch against a single cached image embedding.

``device`` may be ``"cuda"``, ``"mps"`` (Apple Silicon) or ``"cpu"``; leave it None to
take the best one available. The non-CUDA backends need three upstream workarounds,
all of them in ``cellsam3._device`` and all applied by ``load_model``.

--------------------------------------------------------------------------------
IMPLEMENTATION STATUS. This module was written from an inference-path audit of the
training repo (compute_validation_metrics.py, data/scaleinv.py, scripts/nms_sweep.py),
with every SAM3 call pinned to a source location in a comment. The shipped path has
since been run and fixed against real checkpoints (preprocessing, cell_diameter, the
tiled NMS knob, the SAM 3.1 neck), but it has NOT been re-scored end to end through
this package -- confirm macro f1@0.5 matches 0.902 before trusting a number that
comes out of it. The MPS backend is validated by construction and by a CPU-only build
on a driverless machine; it has not been run on Apple hardware.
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

# Mask binarisation threshold. 0.5 is the historical hardcoded value and remains the DEFAULT, so
# every existing call is byte-identical -- override via the `mask_threshold` kwarg.
#
# WHY IT IS A KNOB NOW (2026-08-04). Measured on _bench_e132/e132D_ep29, object-weighted over 150
# frames, using `matched_logratio_sum` (log of predicted/GT matched area):
#
#     GT diameter   mean matched IoU   area ratio pred/GT
#       0-15 px          0.7199              1.272
#      15-25 px          0.7575              1.228
#      25-40 px          0.8365              0.988
#      40-80 px          0.8715              0.979
#       80+  px          0.8651              0.986
#
# Cells at or above 25 px are essentially unbiased. Below 25 px our masks are 23-27% TOO LARGE by
# area, and that is exactly where IoU collapses. 59% of all matched objects (12,104 of 20,367) sit
# in the biased bands.
#
# This is a systematic DILATION, not boundary imprecision -- which is why doubling mask point
# supervision (E13.2 rung D, 12544 -> 25088) moved mSA by +0.0005, i.e. nothing. More sample
# points refine WHERE a boundary sits; they cannot shrink a uniformly over-large mask.
# Raising this threshold shrinks predicted masks and is free at inference: no retraining.
MASK_THRESHOLD = 0.5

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
    # Must precede the import below: on a platform with no triton, `import sam3` dies in
    # sam3/model/edt.py before anything here runs. No-op where triton exists.
    from cellsam3._device import shim_cuda_only_kernels

    shim_cuda_only_kernels()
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

    A read failure RAISES rather than answering False. "I could not read this file" and "this
    is a Dual checkpoint" are different facts, and conflating them is silent: the Tri
    checkpoint would be loaded into a Dual model, `load_state_dict(strict=False)` would drop
    the entire neck, and the model would serve confident nonsense with no error. This is not
    hypothetical for the workflow that scores checkpoints WHILE training writes them -- a
    partially-written `.pt` caught mid-`os.replace` fails exactly this read.
    """
    import torch

    try:
        ck = torch.load(weights_path, map_location="meta", weights_only=False, mmap=True)
    except Exception as e:
        raise RuntimeError(
            f"cannot read {weights_path} to determine its neck type "
            f"({type(e).__name__}: {e}). Refusing to guess: a SAM 3.1 checkpoint loaded into a "
            f"SAM 3 model drops its neck silently and serves nonsense."
        ) from e
    sd = ck.get("model_state_dict", ck)
    if not isinstance(sd, dict):
        raise RuntimeError(
            f"{weights_path} has no dict state -- got {type(sd).__name__}. Refusing to guess "
            f"the neck type; see above.")
    return any("propagation_convs" in k or "interactive_convs" in k for k in sd)


def _remap_interactive(backbone):
    """Point `sam2_backbone_out` at the INTERACTIVE stream on a Tri backbone.

    Mirrors experiments/E13.1_sam31_interactive/sam31_interactive_patch.py in the training repo.
    Without this the prompt head is served `propagation_convs` features while it was trained on
    `interactive_convs` ones -- see `_build_tri_image_model`.

    Wraps the INSTANCE, not the class, so building a text-only model (or any other model in the
    same process) is unaffected. If `interactive` is absent the call is left alone: that means
    `need_interactive_out=False`, and propagation is then the only source of the key -- removing
    it would turn a working call into a KeyError.
    """
    orig = backbone.forward_image

    def forward_image(*a, **k):
        out = orig(*a, **k)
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


def _build_tri_image_model(bpe_path: str, device: str, interactive: bool):
    """Image model on SAM 3.1's Tri neck (`SAM3VLBackboneTri`, scalp=0).

    Upstream ships no image builder for the Tri neck -- `build_sam3_image_model` hardcodes the
    Dual one, and the Tri neck is reachable only through the multiplex VIDEO builder. This
    assembles the same components that builder uses, minus the tracker, so a SAM 3.1-trained
    detector can be loaded and served. Mirrors experiments/E9.1_sam31/sam31_patch.py in the
    training repo; keep the two in step.

    INTERACTIVITY ON THE TRI NECK works, and does not go through `sam2_convs`. On SAM 3 the
    click/box branch reads `backbone_out["sam2_backbone_out"]`, which the Dual neck produces
    only when built with `add_sam2_neck=True`. `SAM3VLBackboneTri` publishes the same key from
    its PROPAGATION head (vl_combiner.py:263, `need_propagation_out` defaults True) -- so the
    predictor receives features of the right SHAPE, but from the wrong STREAM.

    ⚠️ AND THAT WAS A TRAIN/INFERENCE MISMATCH. The training repo routes the prompt head to
    `interactive_convs` (experiments/E13.1_sam31_interactive), because that is what upstream does
    whenever the necks are separate: `video_tracking_multiplex.py:1045` aliases
    `interactive <- sam2_backbone_out` ONLY under `if self.share_necks:`, and
    `sam3_multiplex_detector.py:826` consumes `backbone_data["interactive"]`. Serving from
    propagation therefore fed the prompt head a stream it was never trained on. Measured on
    `_e132_base31/epoch_19.pt`: `sam2_backbone_out` and `interactive` differ in VALUE, not merely
    in identity. It is invisible to the text/detection benchmark, which never reads the key.

    `_remap_interactive` below re-points it, mirroring the training patch. Keep the two in step.
    """
    import sam3.model_builder as mb
    from sam3.model.sam1_task_predictor import SAM3InteractiveImagePredictor
    from sam3.model.vl_combiner import SAM3VLBackboneTri

    tri_neck = mb._create_multiplex_tri_backbone(compile_mode=None)
    text_encoder = mb._create_text_encoder(bpe_path)
    backbone = SAM3VLBackboneTri(scalp=0, visual=tri_neck, text=text_encoder)
    inst_predictor = (
        SAM3InteractiveImagePredictor(mb.build_tracker(apply_temporal_disambiguation=False))
        if interactive else None
    )
    if interactive:
        _remap_interactive(backbone)
    model = mb._create_sam3_model(
        backbone,
        mb._create_sam3_transformer(),
        mb._create_geometry_encoder(),
        mb._create_segmentation_head(compile_mode=None),
        mb._create_dot_product_scoring(),
        inst_predictor,
        True,                     # eval_mode
    )
    return model


def load_model(
    weights_path: str,
    device: Optional[str] = None,
    bpe_path: Optional[str] = None,
    num_queries: Optional[int] = None,
    interactive: bool = True,
):
    """Build CellSAM3 and load the fine-tuned weights.

    Mirrors compute_validation_metrics.py:306-335. The query-count expansion
    (200 -> 384) MUST run before ``load_state_dict`` or the decoder shapes won't
    match the flagship checkpoint.

    ``device``: ``"cuda"``, ``"mps"``, ``"cpu"``, or None to pick the best available.
    Non-CUDA devices need workarounds for four places where SAM 3 assumes CUDA -- see
    ``cellsam3._device``; they are applied here, and are no-ops on CUDA.

    ``interactive`` (default True) also builds SAM 3's click/box branch --
    ``inst_interactive_predictor`` plus the neck features it reads from -- which is what
    ``segment_from_prompts`` and :class:`InteractiveSession` need. The CellSAM3 checkpoint
    carries those weights already, so the only cost is the branch's parameters; the
    text-prompted path is unaffected. Pass False to build the text-only model.
    """
    import torch

    from cellsam3 import _device as dev

    build_sam3_image_model, *_ = _import_sam3()
    device = dev.resolve_device(device)
    # BOTH MUST PRECEDE THE FIRST FORWARD -- see _device.patch_fused_mlp / patch_pin_memory.
    # Applied here rather than left to the caller because without them every call to segment()
    # raises, one on CUDA and CPU and one on any machine with no NVIDIA driver.
    dev.patch_fused_mlp(device)
    dev.patch_pin_memory(device)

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
    #
    # The build runs under the CUDA-constructor redirect because SAM 3 hardcodes device="cuda"
    # in two caches it fills here; without it this line is where a Mac raises "Found no NVIDIA
    # driver on your system".
    with dev.cuda_constructors_redirected(device):
        if _is_sam31_checkpoint(weights_path):
            model = _build_tri_image_model(bpe_path, device, interactive)
        else:
            model = build_sam3_image_model(
                bpe_path=bpe_path,
                device=device,
                eval_mode=True,          # eval path: outputs = list of per-stage dicts
                load_from_HF=False,      # our fine-tuned weights fully overwrite the base
                enable_segmentation=True,  # turn on the mask head (pred_masks)
                enable_inst_interactivity=interactive,
            )
        # SAM 3 only honours the exact string "cuda" when placing the model, so "mps", "cpu"
        # and "cuda:1" all come back on the CPU. Place it ourselves; .to() is idempotent.
        model = dev.move_model(model, device)
        _expand_query_embeddings(model, num_queries, device)  # before load_state_dict

    # Deserialise to the CPU on non-CUDA devices and let load_state_dict do the transfer: the
    # checkpoint is ~3.4 GB, and on unified memory holding a second copy on the accelerator
    # while the first is still live is the difference between loading and swapping.
    map_location = device if dev.is_cuda(device) else "cpu"
    ckpt = torch.load(weights_path, map_location=map_location, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    if any(k.startswith("module.") for k in state_dict):   # strip DDP prefix
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    missing, _ = model.load_state_dict(state_dict, strict=False)
    _warn_on_uninitialised(missing, interactive)
    model.eval()
    return model


def _warn_on_uninitialised(missing_keys, interactive: bool) -> None:
    """Say so when `strict=False` left part of the model at its random initialisation.

    `strict=False` is required -- the checkpoint legitimately omits training-only buffers --
    but it also means a checkpoint that never trained the click/box branch loads silently and
    then returns noise for every click. That reads as "the model is bad at interactive
    segmentation" rather than "these weights do not contain it", which is the wrong thing to
    spend a day on.
    """
    import warnings

    if not interactive:
        return
    inst_missing = [k for k in missing_keys if k.startswith("inst_interactive_predictor.")]
    if inst_missing:
        warnings.warn(
            f"This checkpoint has no weights for the interactive (click/box) branch: "
            f"{len(inst_missing)} keys are at their random initialisation, so clicks and "
            f"boxes will return meaningless masks. The text-prompted path is unaffected. "
            f"Load with interactive=False to build the text-only model.",
            RuntimeWarning,
            stacklevel=3,
        )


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
    """Coerce an (H,W) or (H,W,C) image to (H,W,3) in [empty, nuclear, wholecell].

    A TRAILING SINGLETON IS SQUEEZED FIRST. Without it `(H,W,1)` fell into the multi-channel
    branch and landed in ch1, while the identical data as `(H,W)` landed in ch2 -- so
    `segment(img)` and `segment(img[..., None])` returned different answers, the second with
    the primary channel empty. Callers get a trailing axis from plenty of readers, and
    nothing downstream could detect it. The corpus never contains a lone ch1 (measured: 16
    single-image nuclear datasets, all ch2, none ch1), so the ch1 form was off-distribution
    as well as surprising.
    """
    if image.ndim == 3 and image.shape[-1] == 1:
        image = image[..., 0]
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

        # .float() AT THE TORCH BOUNDARY, NOT FOR TIDINESS. With the interactive branch built
        # (enable_inst_interactivity=True) the SAM2 neck puts a bfloat16 path in front of the
        # head, so pred_logits comes back bfloat16 -- and segment() ends in .cpu().numpy(),
        # which raises `Got unsupported ScalarType BFloat16` because numpy has no such dtype.
        # This is the same trap patch_fused_mlp's docstring describes for autocast.
        # Casting here costs nothing and makes the head's dtype irrelevant to callers.
        logits = last["pred_logits"][0].float().clamp(-LOGIT_CLAMP, LOGIT_CLAMP)
        scores = logits.sigmoid().max(dim=-1)[0]
        masks = last.get("pred_masks", None)
        if masks is None:
            empty = torch.zeros((0, out_size, out_size))
            return empty, torch.zeros((0,))
        masks = masks[0].float().clamp(-LOGIT_CLAMP, LOGIT_CLAMP)  # [Q, 288, 288]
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
    mask_threshold: float = MASK_THRESHOLD,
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
            _make_predict_fn(model, device, score_threshold, mask_threshold),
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
    masks = (logits[keep].sigmoid() > mask_threshold).cpu().numpy()
    labels = _assemble(masks, scores[keep].cpu().numpy(), nms_iou)

    # Back to original resolution (nearest keeps integer labels intact).
    import cv2
    return cv2.resize(labels.astype(np.int32), (orig_w, orig_h),
                      interpolation=cv2.INTER_NEAREST).astype(np.int32)


def _make_predict_fn(model, device: str, score_threshold: float,
                     mask_threshold: float = MASK_THRESHOLD):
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
            masks = (logits[keep].sigmoid() > mask_threshold).cpu().numpy()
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
    mask_threshold: float = MASK_THRESHOLD,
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
    predict_fn = _make_predict_fn(model, device, score_threshold, mask_threshold)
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


# ----------------------------------------------------------------------------
# Interactive prompting -- clicks and boxes
# ----------------------------------------------------------------------------
# WHY THIS IS A SESSION AND NOT A FUNCTION. Embedding the image is the whole cost: ~1s on an
# A6000. Answering a prompt against an existing embedding is ~16ms. Collapsing both into one
# call would make every click pay for the embedding again and turn a 16ms interaction into a
# 1s one, which is the difference between clicking cells and waiting for them.
class InteractiveSession:
    """Embed one image, then answer many click/box prompts against it cheaply.

        s = InteractiveSession(model, image)
        labels = s.predict(points=[(x, y), ...])        # one instance per point
        labels = s.predict(boxes=[(x0, y0, x1, y1)])    # one instance per box

    Coordinates are in the ORIGINAL image's pixel space, x first -- SAM rescales them
    internally against the size recorded at embed time, so napari's coordinates can be handed
    over after a single (row, col) -> (x, y) swap.

    ``model`` must have been built with ``interactive=True`` (the default).

    RESOLUTION. SAM 3 embeds the whole image at 1008x1008 regardless of its size, so on a very
    large image the returned mask is limited by that, not by the original pixel grid. There is
    no tiled interactive path: a prompt refers to a location in the whole image, and tiling
    would have to guess which tile owns it.
    """

    def __init__(self, model, image: np.ndarray, preprocess: bool = True,
                 apply_clahe: bool = True):
        from PIL import Image as PILImage
        from sam3.model.sam3_image_processor import Sam3Processor

        if getattr(model, "inst_interactive_predictor", None) is None:
            raise RuntimeError(
                "This model was built without the interactive branch. Load it with "
                "load_model(..., interactive=True) / get_model(..., interactive=True)."
            )

        hwc = _to_three_channel(image)
        hwc = _preprocess_like_training(hwc, apply_clahe) if preprocess else _to_uint8(hwc)
        self.shape = hwc.shape[:2]
        device = _device_of(model)
        self.model = model
        # PIL rather than the ndarray: Sam3Processor.set_image reads height/width from
        # `image.shape[-2:]`, which is (W, C) for an (H, W, C) array -- a silently transposed
        # original size, and therefore silently wrong prompt coordinates.
        self._state = Sam3Processor(model, resolution=MODEL_INPUT, device=device).set_image(
            PILImage.fromarray(np.ascontiguousarray(hwc))
        )

    def predict_masks(self, points=None, point_labels=None, point_groups=None, boxes=None):
        """Return ``(masks[N,H,W] bool, scores[N])``, one entry per prompt."""
        masks, scores = [], []
        for coords, labels in _iter_point_groups(points, point_labels, point_groups):
            m, s = self._best(point_coords=coords, point_labels=labels)
            masks.append(m)
            scores.append(s)
        for box in np.asarray(boxes, dtype=np.float32).reshape(-1, 4) if boxes is not None \
                else []:
            m, s = self._best(box=box)
            masks.append(m)
            scores.append(s)
        if not masks:
            h, w = self.shape
            return np.zeros((0, h, w), dtype=bool), np.zeros((0,), dtype=np.float32)
        return np.stack(masks), np.asarray(scores, dtype=np.float32)

    def _best(self, **kwargs):
        """One prompt -> the highest-scoring of SAM's three candidate masks.

        multimask_output=True even for boxes: the single-mask output tends to fill the box
        rather than the object inside it (measured IoU 0.35 vs 0.77 for the best-of-three on
        the same prompt), because with one output there is no ambiguity head to pick from.
        """
        masks, scores, _ = self.model.predict_inst(
            self._state, multimask_output=True, **kwargs
        )
        masks = np.asarray(masks)
        scores = np.ravel(np.asarray(scores))
        best = int(np.argmax(scores))
        return masks[best].astype(bool), float(scores[best])

    def predict(self, points=None, point_labels=None, point_groups=None, boxes=None,
                min_area: int = 0) -> np.ndarray:
        """Prompts -> an (H, W) int32 instance-label map, highest-scoring painted first."""
        masks, scores = self.predict_masks(points, point_labels, point_groups, boxes)
        if min_area:
            keep = masks.reshape(len(masks), -1).sum(1) >= min_area
            masks, scores = masks[keep], scores[keep]
        h, w = self.shape
        out = np.zeros((h, w), dtype=np.int32)
        for label, idx in enumerate(np.argsort(-scores), start=1):
            out[np.logical_and(masks[idx], out == 0)] = label
        return out


def _iter_point_groups(points, point_labels, point_groups):
    """Yield ``(coords[k,2], labels[k])`` per object.

    DEFAULT IS ONE OBJECT PER POINT, which is not SAM's own convention -- there, a set of
    points describes a single mask that positives and negatives refine. But the thing a user
    does in napari is click twenty cells expecting twenty cells, so that is the default.
    Pass ``point_groups`` to get SAM's behaviour: points sharing a group id refine one mask,
    which is how a negative click (label 0) excludes a neighbour from its group's mask.
    """
    if points is None:
        return
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(pts) == 0:
        return
    labels = (np.ones(len(pts), dtype=np.int32) if point_labels is None
              else np.asarray(point_labels, dtype=np.int32).reshape(-1))
    groups = (np.arange(len(pts)) if point_groups is None
              else np.asarray(point_groups).reshape(-1))
    for g in dict.fromkeys(groups.tolist()):          # order-preserving unique
        sel = groups == g
        if not labels[sel].any():
            continue        # a group of only negative clicks describes nothing
        yield pts[sel], labels[sel]


def segment_from_prompts(model, image: np.ndarray, points=None, point_labels=None,
                         point_groups=None, boxes=None, preprocess: bool = True,
                         apply_clahe: bool = True, min_area: int = 0) -> np.ndarray:
    """One-shot click/box segmentation. Embeds, prompts, discards.

    For anything interactive build an :class:`InteractiveSession` instead and keep it -- this
    pays the ~1s embedding cost on every call.
    """
    session = InteractiveSession(model, image, preprocess=preprocess, apply_clahe=apply_clahe)
    return session.predict(points, point_labels, point_groups, boxes, min_area=min_area)


def _device_of(model) -> str:
    """The device the model's parameters actually live on -- never the one that was asked for.

    Loading is where a device request can quietly not happen (SAM 3 ignores anything but the
    exact string "cuda"; see cellsam3._device), so every forward reads the placement back off
    the model rather than trusting a stored string.
    """
    try:
        return str(next(model.parameters()).device)
    except StopIteration:  # pragma: no cover
        from cellsam3._device import resolve_device

        return resolve_device()
