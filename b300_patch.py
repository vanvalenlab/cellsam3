"""
B300 / cellsam3_b300.sif compatibility patches for real training launches.

This image (torch 2.8.0+cu129, B300 = sm_103a) has three issues, none related to
model or data logic, that block a normal training launch. ``apply()`` fixes all
three; call it once before ``build_sam3_image_model`` (i.e. before
``trainer.setup()``). ``configure_triton_ptxas()`` should additionally be called
as early as possible (before ``torch`` is imported) so the env var is set before
Triton initializes.

1. **Triton ptxas / sm_103a.** Triton 3.4 bundles a CUDA 12.8 ptxas that does not
   know ``sm_103a``; its JIT compiles (e.g. SAM3's fused ``sigmoid_focal_loss``)
   die with ``PTXASError: Value 'sm_103a' is not defined``. The container also
   ships a CUDA 12.9 ptxas that *does* support it -> point Triton at that one,
   keeping the fast fused kernels (no PyTorch fallback, no perf loss).

2. **Fused ViT-MLP op is inference-only.** ``sam3.perflib.fused.addmm_act``
   (used unconditionally in ``vitdet.py``) ``.detach()``-es the weights and
   asserts grad is disabled -> it cannot run inside a training forward/backward.
   We dispatch: use the fast fused op only when no gradient is needed (pure
   inference, or a frozen layer fed non-grad activations), and a differentiable
   ``F.linear`` + activation otherwise (so an unfrozen ViT actually trains).

3. **huggingface_hub download is broken.** ``hf_hub_download`` raises httpx
   ``"Cannot send a request, as the client has been closed."`` (network itself is
   fine). We replace SAM3's ``download_ckpt_from_hf`` to: honor a local
   ``SAM3_CKPT``; else try the normal HF path; else fall back to a plain
   ``urllib`` download into ``HF_HOME``.
"""

import logging
import os

logger = logging.getLogger(__name__)

_applied = False

# ptxas builds that support sm_103a (CUDA >= 12.9). Ordered by preference.
_PTXAS_CANDIDATES = (
    "/usr/local/cuda/bin/ptxas",
    "/usr/local/cuda-12.9/bin/ptxas",
)

_HF_CKPT = {
    "sam3": ("facebook/sam3", "sam3.pt"),
    "sam3.1": ("facebook/sam3.1", "sam3.1_multiplex.pt"),
}


def configure_triton_ptxas() -> None:
    """Point Triton at a ptxas that supports the current GPU arch (idempotent).

    Safe on non-B300 hardware: a newer ptxas still compiles older arches.
    """
    if os.environ.get("TRITON_PTXAS_PATH"):
        return
    for cand in _PTXAS_CANDIDATES:
        if os.path.exists(cand):
            os.environ["TRITON_PTXAS_PATH"] = cand
            logger.info("Set TRITON_PTXAS_PATH=%s (sm_103a-capable)", cand)
            return


def patch_addmm_act() -> None:
    """Make SAM3's fused ViT-MLP op safe for training (dispatch on grad need)."""
    import torch
    import torch.nn.functional as F
    import sam3.perflib.fused as fused

    fused_impl = fused.addmm_act  # original fast (inference-only) fused kernel

    def addmm_act_dispatch(activation, linear, mat1):
        weight_needs_grad = linear.weight.requires_grad or (
            linear.bias is not None and linear.bias.requires_grad
        )
        input_needs_grad = torch.is_tensor(mat1) and mat1.requires_grad
        # Fast path: nothing downstream needs a gradient through this op.
        if not torch.is_grad_enabled() or (
            not weight_needs_grad and not input_needs_grad
        ):
            with torch.no_grad():
                return fused_impl(activation, linear, mat1)
        # Differentiable path (unfrozen weights, or grad must flow to the input).
        y = F.linear(mat1, linear.weight, linear.bias)
        if activation in (torch.nn.GELU, F.gelu):
            return F.gelu(y)
        if activation in (torch.nn.ReLU, F.relu):
            return F.relu(y)
        raise ValueError(f"Unexpected activation {activation}")

    fused.addmm_act = addmm_act_dispatch
    # vitdet did `from sam3.perflib.fused import addmm_act`, binding the name in
    # its own namespace -- patch there too so its forward picks up the dispatch.
    import sam3.model.vitdet as vitdet
    vitdet.addmm_act = addmm_act_dispatch
    logger.info("Patched addmm_act: differentiable when grad is needed, fused otherwise.")


def _urllib_download_ckpt(version: str) -> str:
    import urllib.request

    repo, fname = _HF_CKPT[version]
    cache = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    os.makedirs(cache, exist_ok=True)
    dst = os.path.join(cache, fname)
    if os.path.exists(dst) and os.path.getsize(dst) > 1e8:
        logger.info("Using cached SAM3 checkpoint: %s", dst)
        return dst

    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    headers = {"Authorization": f"Bearer {tok}"} if tok else {}
    url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
    logger.info("Downloading %s via urllib -> %s", url, dst)
    req = urllib.request.Request(url, headers=headers)
    tmp = dst + ".tmp"
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dst)
    return dst


def patch_hf_checkpoint_download() -> None:
    """Route SAM3 checkpoint resolution around the broken hf_hub_download."""
    import sam3.model_builder as mb

    orig_download = mb.download_ckpt_from_hf

    def download_ckpt(version: str = "sam3") -> str:
        local = os.environ.get("SAM3_CKPT")
        if local and os.path.exists(local):
            logger.info("Using SAM3_CKPT=%s", local)
            return local
        try:
            return orig_download(version)  # normal HF path where it works
        except Exception as e:  # noqa: BLE001 - httpx "client closed", offline, etc.
            logger.warning("hf_hub_download failed (%s); falling back to urllib.", e)
            return _urllib_download_ckpt(version)

    mb.download_ckpt_from_hf = download_ckpt
    logger.info("Patched download_ckpt_from_hf (SAM3_CKPT / urllib fallback).")


def apply() -> None:
    """Apply all B300 compatibility patches (idempotent)."""
    global _applied
    if _applied:
        return
    configure_triton_ptxas()
    patch_addmm_act()
    patch_hf_checkpoint_download()
    _applied = True
