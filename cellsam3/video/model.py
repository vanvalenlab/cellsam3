"""Build the SAM 3.1 multiplex predictor and load the cell-adapted weights.

Loading order: (1) build the stock SAM 3.1 predictor from the tracker checkpoint, (2) grow the
detector query bank to the size the cell checkpoint was trained with and, when a backbone
checkpoint is given, copy the cell backbone and detector head over it, (3) load the full
detector state dict (strict) over the result.

Step (3) overwrites every tensor of step (2), so the only effect of the backbone checkpoint is
the query count. Without it, the query count comes from the detector-slot checkpoint
(`detector.transformer.decoder.query_embed.weight`).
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


def read_state_dict(path: str) -> "OrderedDict[str, torch.Tensor]":
    """Load a checkpoint and unwrap it to a flat tensor dict."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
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
    tracker_ckpt: str,
    max_num_objects: int = 768,
    multiplex_count: int = 16,
    use_fa3: bool = False,
):
    """The deployed SAM 3.1 multiplex video predictor with the stock tracker weights."""
    from sam3.model_builder import build_sam3_multiplex_video_predictor

    return build_sam3_multiplex_video_predictor(
        checkpoint_path=str(tracker_ckpt),
        max_num_objects=max_num_objects,
        multiplex_count=multiplex_count,
        use_fa3=use_fa3,
        use_rope_real=False,
    )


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


def load_detector_weights(demo, ckpt: str) -> None:
    """Load the full detector state dict over the overlaid model (strict)."""
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    demo.load_state_dict(sd, strict=True)


#: key of the detector query bank in a tracker-format (detector-slot) checkpoint
QUERY_KEY = "detector.transformer.decoder.query_embed.weight"


def detector_query_count(ckpt: str) -> int:
    """Row count of the query bank in a detector-slot checkpoint (memory-mapped read)."""
    obj = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    sd = obj.get("model_state_dict", obj) if isinstance(obj, dict) else None
    w = sd.get(QUERY_KEY) if isinstance(sd, dict) else None
    if w is None:
        raise ValueError(f"{ckpt}: no {QUERY_KEY} (not a tracker-format checkpoint?)")
    return int(w.shape[0])


def build_model(weights: Weights, max_num_objects: int = 768, use_fa3: bool = False):
    """Build the full tracking model and return the predictor's `model` (the "demo").

    `weights.detector` (the detector-slot checkpoint) and `weights.tracker` are required;
    `weights.backbone` is optional (see the module docstring).
    """
    for name in ("detector", "tracker"):
        path = getattr(weights, name)
        if not path:
            raise ValueError(f"weights.{name} is required")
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
    else:
        q = grow_queries(demo, detector_query_count(weights.detector))
        print(f"  queries {q}", flush=True)
    load_detector_weights(demo, weights.detector)
    print(f"  detector weights <- {weights.detector}", flush=True)
    return demo
