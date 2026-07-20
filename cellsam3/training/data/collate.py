"""Batching: SAM3 Datapoints -> a collated batch, and the mask decode on the far side.

Also lived in `dataset_zarr.py`. The trainer imports `decode_rle_targets` from here on every
training AND validation step, so this code is on the hot path of every run regardless of which
loader the config selects.

`segment_format` picks the path:
    instance_map -> collate_fn_api_onehot   (GPU one-hot; fastest, the default)
    rle          -> collate_fn_api_rle      (CPU decode)
"""

from dataclasses import fields
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pycocotools.mask as mask_utils
import torch

from sam3.train.data.collator import collate_fn_api
from sam3.model.data_misc import BatchedDatapoint


# --------------------------------------------------------------------------------------
# Make `pin_memory=True` actually do something.  (Added 2026-07-12.)
#
# The DataLoader is built with pin_memory=True and the trainer copies with
# non_blocking=True -- but BOTH were INERT, because the collate returns
# {"all": BatchedDatapoint} and BatchedDatapoint is a plain @dataclass.
#
# Torch's pin_memory recursion only descends into Tensor / Mapping / Sequence /
# namedtuple / objects that define a `.pin_memory()` method. A dataclass matches NONE of
# those, so it was handed back untouched -- verified: `Tensor.pin_memory` was never called
# on anything, and `img_batch.is_pinned()` came back False after the DataLoader's pinning
# stage.
#
# The consequence: img_batch (32 x 3 x 1008 x 1008 float32 = 390 MB per micro-batch) stayed
# in PAGEABLE memory, so `.to(device, non_blocking=True)` silently degraded to a BLOCKING
# cudaMemcpy -- no copy/compute overlap -- while the pin_memory thread burned a core
# copying nothing. Two flags naming a behaviour neither of them delivered.
#
# Defining `.pin_memory()` on the dataclass is all torch needs: the dict IS a Mapping, so
# the recursion reaches BatchedDatapoint, finds this method, and calls it.
def _batched_datapoint_pin_memory(self):
    """Pin the top-level tensors so the H2D copy can actually overlap compute."""
    for f in fields(self):
        v = getattr(self, f.name)
        if torch.is_tensor(v):
            setattr(self, f.name, v.pin_memory())
    return self


if not hasattr(BatchedDatapoint, "pin_memory"):
    BatchedDatapoint.pin_memory = _batched_datapoint_pin_memory

from sam3.train.data.sam3_image_dataset import (
    Datapoint,
    FindQueryLoaded,
    Image,
    Object,
    InferenceMetadata,
)



def collate_fn_api_rle(
    batch: List[Datapoint],
    dict_key: str = "all",
    input_points_embedding_dim: int = 257,
    repeats: int = 1,
    load_image_in_fp16: bool = False,
) -> Dict[str, Any]:
    """
    Drop-in for SAM3's ``collate_fn_api(..., with_seg_masks=True)`` that keeps
    per-object segments as **COCO RLE dicts** instead of densifying them.

    Why this exists
    ---------------
    SAM3's ``collate_fn_api`` with ``with_seg_masks=True`` appends every object's
    ``.segment`` and then ``convert_my_tensors`` **stacks them into one dense bool
    tensor** of shape (N_obj, H, W). That stacked tensor is the payload pickled
    worker -> main (the IPC/fd bottleneck this pipeline is fighting). It also
    crashes outright on RLE dicts, since ``torch.as_tensor([{...}, ...])`` is not
    a tensor.

    This wrapper instead:
      1. Runs the stock collator with ``with_seg_masks=False`` -- which produces
         everything (image batch, boxes, num_boxes, metadata, ...) correctly and
         leaves ``segments``/``is_valid_segment`` as ``None`` (so
         ``convert_my_tensors`` skips them, no stacking, no crash).
      2. Re-derives the per-stage segment lists by walking the batch in the
         **exact same order** the collator appends boxes/object_ids
         (``data -> find_queries -> object_ids_output``), so the segment at packed
         index ``i`` lines up with ``boxes[i]`` / ``object_ids_packed[i]``.
      3. Attaches them as plain Python lists of RLE dicts (KB) plus a bool
         ``is_valid_segment`` tensor.

    The matching dense reconstruction happens later, past the IPC boundary, via
    :func:`decode_rle_targets` (trainer-side, on/for GPU) -- see Part 4.

    Returns the same ``{dict_key: BatchedDatapoint}`` shape as ``collate_fn_api``,
    except each ``find_targets[stage].segments`` is a ``List[dict | None]`` rather
    than a dense tensor.
    """
    collated = collate_fn_api(
        batch,
        dict_key,
        with_seg_masks=False,
        input_points_embedding_dim=input_points_embedding_dim,
        repeats=repeats,
        load_image_in_fp16=load_image_in_fp16,
    )
    bd = collated[dict_key]

    num_stages = len(bd.find_targets)
    seg_lists: List[List[Any]] = [[] for _ in range(num_stages)]
    valid_lists: List[List[int]] = [[] for _ in range(num_stages)]

    # Replicate the collator's append order exactly (collator.py:266-295).
    for data in batch:
        for q in data.find_queries:
            stage_id = q.query_processing_order
            img = data.images[q.image_id]
            for object_id in q.object_ids_output:
                seg = img.objects[object_id].segment
                if seg is not None:
                    seg_lists[stage_id].append(seg)
                    valid_lists[stage_id].append(1)
                else:
                    # Mirror the collator's dummy-mask-with-invalid-flag behavior,
                    # but defer materializing the zero mask to decode time.
                    seg_lists[stage_id].append(None)
                    valid_lists[stage_id].append(0)

    for s in range(num_stages):
        bd.find_targets[s].segments = seg_lists[s]  # List[RLE dict | None]
        bd.find_targets[s].is_valid_segment = torch.as_tensor(
            valid_lists[s], dtype=torch.bool
        )

    return collated


def collate_fn_api_onehot(
    batch: List[Datapoint],
    dict_key: str = "all",
    input_points_embedding_dim: int = 257,
    repeats: int = 1,
    load_image_in_fp16: bool = False,
) -> Dict[str, Any]:
    """
    Compact collate for ``segment_format="instance_map"`` -- the **fastest** mask
    path (the GPU one-hot from the plan, ~14x cheaper than trainer-side RLE
    decode).

    Instead of stacking per-object dense masks (heavy IPC) or shipping per-object
    RLE dicts (cheap IPC, but ~150-260 ms/sample CPU decode), this ships:
      * the per-image **instance map** (uint->int32, ~4 MB/image), stacked once
        across the batch, and
      * per packed object a ``(image_idx, pixel_id)`` pair,
    bundled into a small **dict of tensors** placed on
    ``find_targets[stage].segments`` (the field ``back_convert`` maps to
    ``"masks"``). ``copy_data_to_device`` recurses into that dict and moves the
    tensors to GPU; :func:`onehot_masks_from_instance_map` then rebuilds the dense
    ``(N_obj, H, W)`` one-hot **on GPU** via ``instance_map == pixel_id``.

    Object order matches the collator's box/object packing exactly (same
    ``data -> find_queries -> object_ids_output`` walk), so the i-th rebuilt mask
    lines up with ``boxes[i]`` / ``object_ids_packed[i]``.
    """
    collated = collate_fn_api(
        batch,
        dict_key,
        with_seg_masks=False,
        input_points_embedding_dim=input_points_embedding_dim,
        repeats=repeats,
        load_image_in_fp16=load_image_in_fp16,
    )
    bd = collated[dict_key]
    num_stages = len(bd.find_targets)

    # Stack instance maps in the collator's global image-id order: images are
    # numbered by offset_img_id, incremented per datapoint (collator.py:304).
    instance_maps: List[torch.Tensor] = []
    base_offset: List[int] = []  # global index of each datapoint's first image
    for data in batch:
        base_offset.append(len(instance_maps))
        for img in data.images:
            imap = getattr(img, "_instance_map", None)
            if imap is None:
                raise ValueError(
                    "collate_fn_api_onehot requires segment_format='instance_map' "
                    "(Image._instance_map missing)."
                )
            instance_maps.append(imap)
    instance_maps_t = torch.stack(instance_maps)  # (B_img, H, W) int

    img_idx_lists: List[List[int]] = [[] for _ in range(num_stages)]
    pixel_id_lists: List[List[int]] = [[] for _ in range(num_stages)]
    valid_lists: List[List[int]] = [[] for _ in range(num_stages)]

    for d_i, data in enumerate(batch):
        for q in data.find_queries:
            stage_id = q.query_processing_order
            global_img = base_offset[d_i] + q.image_id
            img = data.images[q.image_id]
            for object_id in q.object_ids_output:
                img_idx_lists[stage_id].append(global_img)
                pixel_id_lists[stage_id].append(
                    int(getattr(img.objects[object_id], "_pixel_id", 0))
                )
                valid_lists[stage_id].append(1)

    for s in range(num_stages):
        bd.find_targets[s].segments = {
            "instance_maps": instance_maps_t,
            "image_idx": torch.as_tensor(img_idx_lists[s], dtype=torch.long),
            "pixel_ids": torch.as_tensor(pixel_id_lists[s], dtype=torch.long),
        }
        bd.find_targets[s].is_valid_segment = torch.as_tensor(
            valid_lists[s], dtype=torch.bool
        )

    return collated


# =============================================================================
# Trainer-side mask materialization (Part 4): runs past the worker boundary, so
# the dense (N_obj, H, W) materialization never travels through IPC. Dispatches
# on the carried representation: RLE list -> CPU decode; instance-map recipe ->
# GPU one-hot; dense tensor / None -> pass-through.
# =============================================================================

def onehot_masks_from_instance_map(
    recipe: Dict[str, torch.Tensor],
    dtype: torch.dtype = torch.bool,
) -> torch.Tensor:
    """
    Rebuild dense ``(N_obj, H, W)`` masks from an instance-map recipe on-device.

    ``recipe`` = ``{"instance_maps": (B,H,W) int, "image_idx": (N,) long,
    "pixel_ids": (N,) long}``. Each object's mask is ``instance_maps[image_idx]
    == pixel_id``. Built per source image to avoid an intermediate
    ``(N, H, W)`` *integer* gather (we only allocate the ``(N, H, W)`` bool
    output). Runs wherever the recipe tensors live -- GPU after
    ``copy_data_to_device``.
    """
    maps = recipe["instance_maps"]
    image_idx = recipe["image_idx"]
    pixel_ids = recipe["pixel_ids"]
    N = int(pixel_ids.shape[0])
    H, W = maps.shape[-2:]
    out = torch.zeros((N, H, W), dtype=dtype, device=maps.device)
    if N == 0:
        return out
    for b in range(maps.shape[0]):
        sel = image_idx == b
        if bool(sel.any()):
            ids_b = pixel_ids[sel]  # (n_b,)
            out[sel] = (maps[b].unsqueeze(0) == ids_b[:, None, None]).to(dtype)
    return out


def decode_rle_masks(
    masks: Any,
    image_size: Tuple[int, int],
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.bool,
) -> Any:
    """
    Materialize dense ``(N_obj, H, W)`` masks from any carried representation.

    Dispatches on the type of ``masks``:
      * ``dict``  -> instance-map recipe -> GPU one-hot
        (:func:`onehot_masks_from_instance_map`); the fastest path.
      * ``list``  -> list of COCO RLE dicts -> single pycocotools C decode.
      * tensor / ``None`` -> pass-through (legacy dense collate / no targets).

    Safe to call unconditionally on any ``back_convert``-ed target dict.

    Args:
        masks: instance-map recipe ``dict``, ``List[RLE dict | None]``, a dense
            tensor, or ``None``.
        image_size: ``(H, W)`` used to materialize zero masks for invalid (None)
            RLE entries so the whole list can be batch-decoded in one C call.
        device: Target device for the dense tensor (e.g. the training device).
        dtype: Output dtype (``torch.bool`` mirrors the stock dense collate).

    Returns:
        Dense tensor of shape ``(N_obj, H, W)`` on ``device``, or ``masks``
        unchanged for the pass-through cases.
    """
    if masks is None or torch.is_tensor(masks):
        return masks

    # Instance-map recipe -> GPU one-hot (tensors already on-device after
    # copy_data_to_device; the optional .to(device) below is a cheap no-op).
    if isinstance(masks, dict):
        out = onehot_masks_from_instance_map(masks, dtype=dtype)
        if device is not None:
            out = out.to(device=device)
        return out

    H, W = int(image_size[0]), int(image_size[1])
    if len(masks) == 0:
        return torch.zeros((0, H, W), dtype=dtype, device=device)

    # Substitute a zero RLE for any None (invalid) entry so the entire list can be
    # decoded in a single pycocotools C call -> (H, W, N).
    zero_rle = None
    rles = []
    for m in masks:
        if m is None:
            if zero_rle is None:
                zero_rle = mask_utils.encode(
                    np.zeros((H, W), dtype=np.uint8, order="F")
                )
            rles.append(zero_rle)
        else:
            rles.append(m)

    dense = mask_utils.decode(rles)  # (H, W, N) uint8, Fortran order
    dense = np.ascontiguousarray(dense.transpose(2, 0, 1))  # (N, H, W)
    out = torch.from_numpy(dense).to(dtype=dtype)
    if device is not None:
        out = out.to(device=device)
    return out


def decode_rle_targets(
    find_targets: List[Dict[str, Any]],
    image_size: Tuple[int, int],
    device: Optional[torch.device] = None,
) -> List[Dict[str, Any]]:
    """
    In-place materialize every stage's ``"masks"`` to a dense tensor.

    Call this right after ``model.back_convert(...)`` and before the loss, where
    ``find_targets`` is the list of per-stage target dicts. Handles the
    instance-map recipe (GPU one-hot), RLE lists (CPU decode), and is a no-op for
    stages whose masks are already dense or ``None``. See :func:`decode_rle_masks`.
    """
    for t in find_targets:
        if t.get("masks", None) is not None:
            t["masks"] = decode_rle_masks(t["masks"], image_size, device=device)
    return find_targets


# =============================================================================
# DataLoader factory
# =============================================================================

