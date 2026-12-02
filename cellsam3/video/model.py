"""Build the SAM 3.1 multiplex predictor and load the cell-adapted weights.

Loading order:
1. Build the SAM 3.1 multiplex predictor architecture (loading `weights.tracker` only when
   explicitly given; an assembled `weights.detector` already carries all `tracker.*` and
   `detector.*` weights, so no separate stock SAM 3.1 checkpoint is needed).
2. Grow the detector query bank to the size the cell checkpoint was trained with and, when
   `weights.backbone` is given, copy the cell backbone and detector head over it.
3. Load the assembled state dict strictly over the built model (or overlay a bare image-format
   detector when `weights.tracker` was provided alongside one).
"""

from __future__ import annotations

from collections import OrderedDict

import torch

from cellsam3.video.config import Weights

#: cell-checkpoint key prefix -> (group, prefix in the deployed model)
_ROUTES = [
    ("backbone.", "backbone", "detector."),
    ("transformer.", "detector_head", "detector."),
    ("geometry_encoder.", "detector_head", "detector."),
    ("segmentation_head.", "detector_head", "detector."),
    ("dot_prod_scoring.", "detector_head", "detector."),
]
#: heads of the training model that have no counterpart in the deployed graph
_DROP = ("promptable_", "diam_head")
GROUPS = ("backbone", "detector_head")


def is_assembled_state_dict(state_dict: dict) -> bool:
    """True when `state_dict` contains both `detector.*` and `tracker.*` weights."""
    return any(k.startswith("detector.") for k in state_dict) and any(
        k.startswith("tracker.") for k in state_dict
    )


def read_state_dict(path: str) -> "OrderedDict[str, torch.Tensor]":
    """Load a checkpoint and unwrap it to a flat tensor dict."""
    from cellsam3._weights import resolve_weights

    resolved = resolve_weights(path, kind="image")
    obj = torch.load(str(resolved), map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for wrapper in ("model_state_dict", "model", "state_dict", "module"):
            inner = obj.get(wrapper)
            if isinstance(inner, dict) and any(
                hasattr(v, "shape") for v in inner.values()
            ):
                obj = inner
                break
    flat = OrderedDict((k, v) for k, v in obj.items() if hasattr(v, "shape"))
    if not flat:
        raise ValueError(f"{path}: no tensors found after unwrapping")
    return flat


def apply_runtime_patches() -> list[str]:
    """Make SAM 3's fused ViT-MLP fall back to the plain path whenever autograd is enabled.

    The fused kernel is inference-only and raises under grad; the plain path is used only when
    grad is on, so tracking under `torch.no_grad()` still takes the fused kernel.
    """
    from sam3.model import vitdet

    if getattr(vitdet, "_tracking_unfused", False):
        return []
    fused = vitdet.addmm_act

    def _plain(activation, linear, mat1):
        y = torch.nn.functional.linear(mat1, linear.weight, linear.bias)
        if activation in (torch.nn.functional.relu, torch.nn.ReLU):
            return torch.nn.functional.relu(y)
        if activation in (torch.nn.functional.gelu, torch.nn.GELU):
            return torch.nn.functional.gelu(y)
        raise ValueError(f"Unexpected activation {activation}")

    def addmm_act_maybe_fused(activation, linear, mat1):
        if torch.is_grad_enabled():
            return _plain(activation, linear, mat1)
        return fused(activation, linear, mat1)

    vitdet.addmm_act = addmm_act_maybe_fused
    vitdet._tracking_unfused = True
    return ["unfuse_vit_mlp"]


def build_predictor(
    tracker_ckpt: str | None = None,
    max_num_objects: int = 768,
    multiplex_count: int = 16,
    use_fa3: bool = False,
):
    """Build the deployed SAM 3.1 multiplex video predictor.

    When `tracker_ckpt` is None, builds the architecture without downloading or reading the
    gated upstream `sam3.1_multiplex.pt` file; the caller then loads an assembled checkpoint
    strictly over every parameter and buffer.
    """
    import sam3.model_builder as mb

    from cellsam3._weights import resolve_weights

    ckpt_path = (
        str(resolve_weights(tracker_ckpt, kind="video"))
        if tracker_ckpt is not None
        else None
    )
    orig_dl = getattr(mb, "download_ckpt_from_hf", None)
    if ckpt_path is None and orig_dl is not None:
        mb.download_ckpt_from_hf = lambda *a, **k: None
    try:
        return mb.build_sam3_multiplex_video_predictor(
            checkpoint_path=ckpt_path,
            max_num_objects=max_num_objects,
            multiplex_count=multiplex_count,
            use_fa3=use_fa3,
            use_rope_real=False,
        )
    finally:
        if ckpt_path is None and orig_dl is not None:
            mb.download_ckpt_from_hf = orig_dl


def grow_queries(demo, n_queries: int) -> dict:
    """Expand the detector decoder's query bank to `n_queries`, keeping the shipped rows."""
    dec = demo.detector.transformer.decoder
    before = int(dec.query_embed.weight.shape[0])
    if before == n_queries:
        return {
            "num_queries_before": before,
            "num_queries_after": before,
            "grown": False,
        }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        for name in ("query_embed", "reference_points"):
            old = getattr(dec, name).weight.data
            new = torch.nn.Embedding(n_queries, old.shape[1]).to(old.device)
            torch.nn.init.normal_(new.weight.data, std=0.02)
            keep = min(old.shape[0], n_queries)
            new.weight.data[:keep] = old[:keep]
            new.weight.data = new.weight.data.to(old.dtype)
            setattr(dec, name, new)
    dec.num_queries = n_queries
    if getattr(dec, "dac", False):
        dec.num_o2m_queries = n_queries
    return {"num_queries_before": before, "num_queries_after": n_queries, "grown": True}


def _route(key: str):
    """Cell-checkpoint key -> (group, deployed key), or None to drop."""
    if key.startswith(_DROP):
        return None
    for src, group, dst in _ROUTES:
        if key.startswith(src):
            return group, dst + key
    return None


def overlay_cell_weights(demo, ckpt: str, groups=GROUPS) -> dict:
    """Load the cell checkpoint's backbone and detector head into the deployed detector.

    Each group is namespace-scoped, and the call fails if a requested group routes no tensor,
    so a wrong checkpoint cannot silently leave the model stock.
    """
    cell = read_state_dict(ckpt)
    rep = {"checkpoint_tensors": len(cell)}
    w = cell.get("transformer.decoder.query_embed.weight")
    if w is not None:
        rep["queries"] = grow_queries(demo, int(w.shape[0]))

    model_sd = demo.state_dict()
    mapped, shape_bad, absent = {}, [], []
    per_group = {g: {"offered": 0, "mapped": 0} for g in groups}
    for k, v in cell.items():
        r = _route(k)
        if r is None:
            continue
        group, tgt = r
        if group not in groups:
            continue
        per_group[group]["offered"] += 1
        ref = model_sd.get(tgt)
        if ref is None:
            absent.append(tgt)
            continue
        if tuple(ref.shape) != tuple(v.shape):
            shape_bad.append((tgt, tuple(v.shape), tuple(ref.shape)))
            continue
        mapped[tgt] = v.to(ref.dtype)
        per_group[group]["mapped"] += 1

    if not mapped:
        raise RuntimeError(
            f"overlay routed nothing: {len(cell)} tensors in {ckpt}, {len(absent)} absent and "
            f"{len(shape_bad)} shape-mismatched against the deployed model"
        )
    for g in groups:
        if per_group[g]["mapped"] == 0:
            raise RuntimeError(
                f"overlay group {g!r} was requested but routed 0 tensors"
            )

    demo.load_state_dict({**model_sd, **mapped}, strict=True)
    rep.update(
        per_group=per_group,
        total_overlaid=len(mapped),
        n_shape_mismatch=len(shape_bad),
        n_absent=len(absent),
    )
    return rep


def _unwrap_assembled_dict(obj):
    if not isinstance(obj, dict):
        return None
    sd = (
        obj["model_state_dict"]
        if isinstance(obj.get("model_state_dict"), dict)
        else obj
    )
    if sd is obj and any(not hasattr(v, "shape") for v in sd.values()):
        sd = OrderedDict((k, v) for k, v in sd.items() if hasattr(v, "shape"))
    if any(k.startswith("module.") for k in sd):
        sd = OrderedDict((k.removeprefix("module."), v) for k, v in sd.items())
    return sd


def load_detector_weights(demo, ckpt: str | dict) -> None:
    """Load the full assembled state dict over the built model (strict)."""
    if isinstance(ckpt, dict):
        raw = ckpt
    else:
        from cellsam3._weights import resolve_weights

        raw = torch.load(
            str(resolve_weights(ckpt, kind="video")),
            map_location="cpu",
            weights_only=False,
        )
    sd = _unwrap_assembled_dict(raw)
    if not isinstance(sd, dict):
        raise ValueError("checkpoint does not contain a state dict")
    demo.load_state_dict(sd, strict=True)


#: key of the detector query bank in a tracker-format (detector-slot) checkpoint
QUERY_KEY = "detector.transformer.decoder.query_embed.weight"


def detector_query_count(ckpt: str) -> int:
    """Row count of the query bank in a detector-slot checkpoint (memory-mapped read)."""
    import inspect

    from cellsam3._weights import resolve_weights

    resolved = resolve_weights(ckpt, kind="video")
    load_kw = {"map_location": "cpu", "weights_only": False}
    if "mmap" in inspect.signature(torch.load).parameters:
        load_kw["mmap"] = True
    obj = torch.load(str(resolved), **load_kw)
    sd = _unwrap_assembled_dict(obj)
    w = sd.get(QUERY_KEY) if isinstance(sd, dict) else None
    if w is None:
        raise ValueError(f"{ckpt}: no {QUERY_KEY} (not a tracker-format checkpoint?)")
    return int(w.shape[0])


def build_model(weights: Weights, max_num_objects: int = 768, use_fa3: bool = False):
    """Build the full tracking model and return the predictor's `model` (the "demo").

    `weights.detector` is required. When it is an assembled checkpoint containing both
    `detector.*` and `tracker.*` (`cellsam3_video.pt` / `ckpt_l140_graft_Ffinal.pt`),
    `weights.tracker` is optional. When `weights.detector` is a bare image-format checkpoint,
    `weights.tracker` (`sam3.1_multiplex.pt`) is required. If `weights.detector` also carries an
    embedded `"lineage_bundle"` dict, it is attached as `demo.lineage_ckpt`.
    """
    from cellsam3._weights import resolve_weights

    if not weights.detector:
        raise ValueError("weights.detector is required")

    det_path = str(resolve_weights(weights.detector, kind="video"))
    raw = torch.load(det_path, map_location="cpu", weights_only=False)
    sd = _unwrap_assembled_dict(raw)
    if not isinstance(sd, dict) or not sd:
        raise ValueError(f"{det_path}: checkpoint does not contain a state dict")

    assembled = is_assembled_state_dict(sd)
    if not assembled and not weights.tracker:
        raise ValueError(
            "weights.tracker is required when weights.detector is not an assembled "
            "detector+tracker checkpoint"
        )

    apply_runtime_patches()
    predictor = build_predictor(
        weights.tracker, max_num_objects=max_num_objects, use_fa3=use_fa3
    )
    demo = predictor.model
    if weights.backbone:
        rep = overlay_cell_weights(demo, weights.backbone)
        print(
            f"  cell weights: {rep['total_overlaid']} tensors overlaid "
            f"({rep['per_group']}), queries {rep.get('queries')}",
            flush=True,
        )
    if assembled:
        if not weights.backbone:
            w = sd.get(QUERY_KEY)
            if w is None:
                raise ValueError(f"{det_path}: no {QUERY_KEY}")
            q = grow_queries(demo, int(w.shape[0]))
            print(f"  queries {q}", flush=True)
        demo.load_state_dict(sd, strict=True)
        print(f"  detector+tracker weights <- {det_path}", flush=True)
    else:
        rep = overlay_cell_weights(demo, det_path)
        print(
            f"  detector weights <- {det_path} ({rep['total_overlaid']} tensors overlaid)",
            flush=True,
        )

    if isinstance(raw, dict) and isinstance(raw.get("lineage_bundle"), dict):
        demo.lineage_ckpt = raw["lineage_bundle"]
    return demo
