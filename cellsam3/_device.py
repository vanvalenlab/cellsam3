"""Device selection, and the SAM 3 workarounds that make anything other than CUDA work.

    from cellsam3._device import resolve_device
    device = resolve_device()        # "cuda" -> "mps" -> "cpu", first one available

CellSAM3 runs on three backends:

    cuda    NVIDIA. The reference path -- every benchmark number was produced on it.
    mps     Apple Silicon (M-series), through PyTorch's Metal backend. No MLX, no
            conversion step, no second copy of the model code: the same fp32 checkpoint
            and the same `cellsam3` package, on a different torch device.
    cpu     Anything. Correct but slow -- minutes per 1008x1008 tile.

WHY THIS MODULE EXISTS. Upstream SAM 3 is written for CUDA and only CUDA, in five
specific ways that each break a Mac at a different moment. None of them is a bug in
CellSAM3, and none can be fixed by passing a different argument -- so they are fixed
here, once. Four are applied by ``load_model``; the fifth has to happen earlier still,
before ``import sam3`` runs at all:

 0. A HARD DEPENDENCY ON TRITON, AT IMPORT TIME. `sam3/model/edt.py` opens with a
    top-level `import triton`, and `sam3/model/sam3_tracker_utils.py` imports from it, so
    `import sam3` executes it on every platform. Triton is an NVIDIA/AMD kernel compiler
    with no macOS wheels and no Apple Silicon support -- `pip install triton` cannot
    succeed here -- so `import sam3` raises `ModuleNotFoundError: No module named
    'triton'` and `cellsam3 info` reports the far more misleading "sam3 NOT INSTALLED".
    This fires before any of the fixes below can run.

    Fixed by `shim_cuda_only_kernels`, which registers a stand-in for
    `sam3.model.edt` in `sys.modules` so the real module -- and its import of triton --
    is never executed. Safe because the only symbol anything imports from it,
    `edt_triton`, opens with `assert data.is_cuda`: it is unreachable on MPS and CPU, and
    the stub raises if it is ever somehow called.

    NOT by stubbing `triton` itself. A fake top-level `triton` is worse than none:
    `torch._dynamo` and `torch._inductor` probe for it at import and walk into
    `triton.language.dtype` and `triton.backends.compiler`, so the stub has to grow to
    satisfy torch rather than SAM 3. Stubbing the one leaf module touches torch not at all.

 1. CONSTRUCTORS THAT HARDCODE ``device="cuda"``. `PositionEmbeddingSine.__init__`
    precomputes its position-encoding cache with `torch.zeros(..., device="cuda")`
    (position_encoding.py:55), and `TransformerDecoder.__init__` does the same for its
    box-RPB coordinate cache (decoder.py:283). Both run unconditionally while BUILDING the
    image model, so on a machine with no NVIDIA driver the model cannot be constructed at
    all -- `build_sam3_image_model(device="mps")` raises `Found no NVIDIA driver on your
    system` before a single weight is loaded. Verified against SAM 3 as shipped.
    Fixed by `cuda_constructors_redirected`.

 2. A MODEL THAT NEVER LEAVES THE CPU. `model_builder._setup_device_and_mode` is

        if device == "cuda":
            model = model.cuda()

    -- an exact string comparison. Pass "mps", or "cpu", or even "cuda:1", and the model
    is silently left on the CPU. Nothing raises; inference just runs at CPU speed on the
    device you did not choose. Fixed by `move_model`.

 3. A CUDA-ONLY FUSED KERNEL IN THE HOT LOOP. Every ViT MLP goes through
    `sam3.perflib.fused.addmm_act`, which calls `torch.ops.aten._addmm_activation` in
    bfloat16. That operator has CPU and CUDA kernels but no Metal one, so on MPS it either
    raises or -- with PYTORCH_ENABLE_MPS_FALLBACK=1 -- silently copies every activation to
    the CPU and back, once per block, 24 blocks per forward. Fixed by `patch_fused_mlp`.

 4. PINNED HOST MEMORY, MID-FORWARD. `geometry_encoders._encode_boxes` does
    `scale.pin_memory().to(device, non_blocking=True)`. Page-locked memory is a CUDA host
    allocator concept; with no driver present `pin_memory()` raises `Found no NVIDIA driver
    on your system` -- from inside the forward pass, so it survives loading and dies on the
    first image. Fixed by `patch_pin_memory`. Found by running the path, not by reading it.

Everything here is a no-op on CUDA. The cluster path is untouched.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import sys
import threading

logger = logging.getLogger(__name__)

# Factory functions whose `device=` argument the redirect rewrites. This is the set SAM 3's
# hardcoded constructors actually use (torch.zeros in position_encoding, torch.arange in the
# decoder's _get_coords), plus the near neighbours -- a constructor that grows a `torch.empty`
# in a later SAM 3 release should not reintroduce the crash.
_REDIRECTED_FACTORIES = (
    "arange", "empty", "eye", "full", "linspace", "ones", "rand", "randn", "tensor", "zeros",
)

# The redirect and the model build it wraps are process-global. Serialise them so two threads
# loading models at once (the napari widget loads on a worker thread) cannot interleave.
_build_lock = threading.RLock()

# SAM 3 modules that exist only to hold CUDA kernels, and whose top-level imports pull in
# packages that do not build on non-NVIDIA platforms. Each maps to the symbols other SAM 3
# modules import from it. See workaround 0 in the module docstring.
_CUDA_ONLY_MODULES = {
    "sam3.model.edt": ("edt_triton",),
}


def _unavailable_kernel(name: str, module: str):
    """A stand-in for a CUDA-only kernel: importable, and loud if actually called."""

    def _raise(*args, **kwargs):
        raise RuntimeError(
            f"{module}.{name} is a CUDA-only kernel and is not available on this "
            f"platform. Reaching it means a CUDA-only code path ran on {sys.platform}; "
            f"that is a bug in the caller, not something to work around here."
        )

    _raise.__name__ = name
    _raise.__qualname__ = f"{module}.{name}"
    return _raise


def shim_cuda_only_kernels() -> tuple[str, ...]:
    """Make ``import sam3`` survive on a machine with no triton. Returns what was shimmed.

    Must run before SAM 3 is imported -- see workaround 0. Idempotent, and a no-op when
    triton is importable, so CUDA boxes get the real modules and this changes nothing.
    """
    try:
        import triton  # noqa: F401

        return ()  # real triton present: leave SAM 3 entirely alone
    except ImportError:
        pass

    import types

    shimmed = []
    for module_name, symbols in _CUDA_ONLY_MODULES.items():
        if module_name in sys.modules:
            continue  # already imported (or already shimmed) -- do not swap under it
        stub = types.ModuleType(module_name)
        stub.__doc__ = (
            f"CellSAM3 stand-in for {module_name}: the real module imports triton, which "
            f"has no build for this platform. See cellsam3._device workaround 0."
        )
        stub._cellsam3_shim = True
        for symbol in symbols:
            setattr(stub, symbol, _unavailable_kernel(symbol, module_name))
        sys.modules[module_name] = stub
        shimmed.append(module_name)

    if shimmed:
        logger.debug("triton unavailable; shimmed CUDA-only SAM 3 modules: %s",
                     ", ".join(shimmed))
    return tuple(shimmed)


# --- Selection ----------------------------------------------------------------------------
def resolve_device(requested: str | None = None) -> str:
    """Return the torch device string to use. ``requested`` wins if given.

    Order is cuda -> mps -> cpu: on a machine with both, the discrete GPU is faster, and on
    a Mac `torch.cuda.is_available()` is False so the MPS branch is reached.

    Written to survive torch being absent entirely -- ``cellsam3 info`` has to run on a
    half-built environment, and a client that only talks to a remote server never installs
    torch at all.
    """
    if requested:
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if is_mps_available():
        return "mps"
    return "cpu"


def is_mps_available() -> bool:
    """True when this torch can talk to Apple's Metal backend."""
    try:
        import torch
    except ImportError:
        return False
    mps = getattr(torch.backends, "mps", None)
    try:
        return bool(mps is not None and mps.is_available())
    except Exception:  # pragma: no cover - defensive; is_available() can raise on odd builds
        return False


def is_cuda(device) -> bool:
    """True for "cuda" and "cuda:N"; False for "mps", "cpu" and None."""
    return str(device).split(":", 1)[0] == "cuda"


def describe(device: str) -> str:
    """One line naming the device, for logs and `cellsam3 info`."""
    try:
        import torch
    except ImportError:  # pragma: no cover
        return device
    if is_cuda(device) and torch.cuda.is_available():
        index = int(str(device).split(":")[1]) if ":" in str(device) else 0
        props = torch.cuda.get_device_properties(index)
        return f"{device} ({props.name}, {props.total_memory / 1e9:.0f} GB)"
    if str(device) == "mps":
        return "mps (Apple Silicon, unified memory)"
    return str(device)


def enable_mps_fallback() -> bool:
    """Ask torch to run MPS-unimplemented operators on the CPU instead of raising.

    Returns True if the variable is set for this process. It has to be set BEFORE torch is
    imported -- the fallback is registered when the MPS backend loads -- so this reports
    False rather than pretending when torch is already in ``sys.modules``.

    CellSAM3's own path does not need the fallback (see `patch_fused_mlp`, which removes the
    one operator that would have needed it). It is here because SAM 3 is a large surface and
    a future release may reach an operator Metal lacks; a slow answer beats a crash.
    """
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"):
        return True
    if "torch" in sys.modules:
        logger.debug("torch already imported; PYTORCH_ENABLE_MPS_FALLBACK cannot be set now")
        return False
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    return True


# --- Memory -------------------------------------------------------------------------------
def empty_cache(device: str | None = None) -> None:
    """Release cached allocator blocks on whichever accelerator is in play."""
    try:
        import torch
    except ImportError:  # pragma: no cover
        return
    try:
        if (device is None or is_cuda(device)) and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if (device is None or str(device) == "mps") and is_mps_available():
            mps = getattr(torch, "mps", None)
            if mps is not None and hasattr(mps, "empty_cache"):
                mps.empty_cache()
    except Exception:  # pragma: no cover - freeing memory must never be the thing that fails
        pass


def memory_info(device: str | None = None) -> dict:
    """Accelerator memory for `/health`, or ``{}`` when there is nothing to report.

    ONE VOCABULARY FOR BOTH BACKENDS -- `gpu_name` / `gpu_mem_free_gb` / `gpu_mem_total_gb` --
    because the napari widget and the documented `//health` payload read those keys, and a
    client should not have to know which kind of accelerator answered. On a Mac the MPS device
    IS the GPU, so the names stay honest.

    The numbers behind them differ, though, and cannot not:

        cuda   free / total, straight from the driver (`torch.cuda.mem_get_info`).
        mps    memory is shared with the rest of the machine, so there is no "total" to
               report. Metal's *recommended max* stands in for it, and the headroom below
               that is what actually predicts an out-of-memory -- which is the question
               `/health` is asked.
    """
    try:
        import torch
    except ImportError:  # pragma: no cover
        return {}
    try:
        if (device is None or is_cuda(device)) and torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return {
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_mem_free_gb": round(free / 1e9, 2),
                "gpu_mem_total_gb": round(total / 1e9, 2),
            }
        if (device is None or str(device) == "mps") and is_mps_available():
            mps = getattr(torch, "mps", None)
            if mps is None:  # pragma: no cover - torch.backends.mps without torch.mps
                return {}
            info = {"gpu_name": "Apple Silicon (MPS, unified memory)"}
            allocated = (mps.current_allocated_memory()
                         if hasattr(mps, "current_allocated_memory") else None)
            ceiling = (mps.recommended_max_memory()
                       if hasattr(mps, "recommended_max_memory") else None)
            if ceiling:
                info["gpu_mem_total_gb"] = round(ceiling / 1e9, 2)
                if allocated is not None:
                    info["gpu_mem_free_gb"] = round(max(0, ceiling - allocated) / 1e9, 2)
            if allocated is not None:
                info["gpu_mem_allocated_gb"] = round(allocated / 1e9, 2)
            return info
    except Exception:  # pragma: no cover - diagnostics must never break /health
        return {}
    return {}


def is_out_of_memory(exc: BaseException) -> bool:
    """Recognise an accelerator OOM across backends.

    CUDA raises "CUDA out of memory"; MPS raises "MPS backend out of memory" and, on some
    torch versions, "Invalid buffer size" for an allocation Metal cannot service at all.
    Matching only the CUDA wording turns a Mac OOM into an opaque 500.
    """
    text = str(exc).lower()
    return "out of memory" in text or "invalid buffer size" in text


# --- SAM 3 workarounds --------------------------------------------------------------------
@contextlib.contextmanager
def cuda_constructors_redirected(device: str):
    """Rewrite ``device="cuda"`` to ``device`` in torch factory calls, for this block only.

    SAM 3 builds two caches at construction time with the device hardcoded (see this
    module's docstring, item 1). They are ordinary `torch.zeros` / `torch.arange` calls, so
    rewriting the argument both stops the crash AND puts the caches on the device the model
    will actually run on -- which matters, because `PositionEmbeddingSine.forward` returns
    a cache hit directly, and a CUDA-resident cache handed to an MPS forward is a device
    mismatch rather than a slow path.

    NO-OP ON CUDA. The patch is installed only when the target is not a CUDA device, so on
    the cluster this context manager does nothing at all.

    SCOPE. The patch is global for its duration (torch has no per-thread factory hook), so
    it is held under a lock and wraps only the model build -- tens of seconds, once. It
    rewrites nothing but an explicit ``device=`` keyword naming CUDA.
    """
    import torch

    if is_cuda(device):
        yield
        return

    with _build_lock:
        originals = {name: getattr(torch, name) for name in _REDIRECTED_FACTORIES
                     if hasattr(torch, name)}

        def redirect(fn):
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                if is_cuda(kwargs.get("device")):
                    kwargs = dict(kwargs, device=device)
                return fn(*args, **kwargs)

            return wrapper

        for name, fn in originals.items():
            setattr(torch, name, redirect(fn))
        try:
            yield
        finally:
            for name, fn in originals.items():
                setattr(torch, name, fn)


# Rotary-embedding tables that SAM 3 keeps as PLAIN ATTRIBUTES rather than registered
# buffers (sam/transformer.py:286, decoder.py:1049). `.to()` walks parameters and buffers, so
# it does not move these -- and they are built with `torch.device("cuda") if
# torch.cuda.is_available() else None`, i.e. on the CPU on a Mac and on cuda:0 for a
# "cuda:1" model. Either way, mismatched against the tensors they multiply.
_UNREGISTERED_TENSOR_ATTRS = ("freqs_cis", "freqs_cis_real", "freqs_cis_imag")


def move_model(model, device: str):
    """Put the model on ``device``, working around `_setup_device_and_mode`.

    SAM 3's own device handling moves the model only for the exact string "cuda" (see this
    module's docstring, item 2), so for "mps", "cpu" or "cuda:1" it is still on the CPU when
    it comes back. `.to()` is idempotent, so calling it again after a real "cuda" build
    costs nothing.
    """
    import torch

    model = model.to(device)
    for module in model.modules():
        for name in _UNREGISTERED_TENSOR_ATTRS:
            value = getattr(module, name, None)
            if torch.is_tensor(value):
                setattr(module, name, value.to(device))   # no-op when already there
    return model


def patch_pin_memory(device: str) -> None:
    """Make `Tensor.pin_memory()` a no-op when there is no CUDA host allocator to pin into.

    `sam3/model/geometry_encoders.py:648` prepares its box-scaling constant with

        scale = scale.pin_memory().to(device=boxes_xyxy.device, non_blocking=True)

    Page-locked ("pinned") host memory exists to make an asynchronous host->device copy
    possible, and it is allocated by the CUDA host allocator. With no NVIDIA driver present
    `pin_memory()` raises `Found no NVIDIA driver on your system` -- and this is on the
    FORWARD path, so a Mac gets all the way through loading a 5 GB checkpoint before failing
    on the first image.

    Pinning is purely an optimisation: the copy it accelerates is correct without it, and on
    a device that shares memory with the host (MPS, CPU) there is nothing to accelerate. So
    on a machine with no CUDA, hand back the tensor unchanged.

    NO-OP ON CUDA, in both senses: not installed when the target is a CUDA device, and even
    when installed it defers to the real implementation if a driver turns up.
    """
    import torch

    if is_cuda(device) or getattr(torch.Tensor, "_cellsam3_pin_memory_patched", False):
        return
    original = torch.Tensor.pin_memory

    def pin_memory(self, *args, **kwargs):
        if torch.cuda.is_available():
            return original(self, *args, **kwargs)
        return self

    torch.Tensor.pin_memory = pin_memory
    torch.Tensor._cellsam3_pin_memory_patched = True


def patch_fused_mlp(device: str) -> None:
    """Make SAM 3's fused ViT-MLP correct on this device. WITHOUT THIS, INFERENCE CANNOT RUN.

    `sam3/model/vitdet.py` computes every ViT MLP as

        x = addmm_act(type(self.act), self.fc1, x)   # fused fc1 + activation
        x = self.fc2(x)                              # plain nn.Linear

    and `sam3.perflib.fused.addmm_act` unconditionally casts to bfloat16, calls
    `torch.ops.aten._addmm_activation`, and returns bfloat16. Two different things go wrong
    depending on where you run it:

    ON CUDA AND CPU the kernel exists, but `fc2` is an ordinary Linear holding the
    checkpoint's fp32 weights, so it receives a bfloat16 activation against a Float weight
    and raises `mat1 and mat2 must have the same dtype` on the very first block. Training
    and validation never hit this because they run inside `torch.amp.autocast(bfloat16)`,
    which downcasts fc2's weights on the fly; this module has no autocast, so the shipped
    path failed on frame one while every internal number looked fine. Wrapping in autocast
    is not the fix -- it makes `pred_logits` bfloat16, and `segment()` ends in
    `.cpu().numpy()`, which has no bfloat16 dtype. So: keep the fused kernel (fc1 +
    activation in bf16 is exactly what validation computed) and cast its result back to the
    caller's dtype.

    ON MPS `aten::_addmm_activation` has no Metal kernel at all. Without
    PYTORCH_ENABLE_MPS_FALLBACK the forward raises; with it, every MLP activation is copied
    to the CPU and back, 24 times per forward, which is slower than running the whole model
    on the CPU. So there the fused call is replaced outright with the two-line torch
    equivalent it stands in for, evaluated in the tensor's own dtype. That is fp32 rather
    than bf16, so MPS results are not bit-identical to CUDA's -- they are marginally more
    precise, and the difference is far below the score threshold.
    """
    import torch
    import torch.nn.functional as F

    import sam3.perflib.fused as fused
    from sam3.model import vitdet

    original = getattr(fused, "_cellsam3_original_addmm_act", None) or fused.addmm_act
    want = "native" if not is_cuda(device) and str(device) != "cpu" else "dtype_safe"
    if getattr(fused, "_cellsam3_patch", None) == want:
        return

    def addmm_act_dtype_safe(activation, linear, mat1):
        out = original(activation, linear, mat1)
        return out.to(mat1.dtype) if out.dtype != mat1.dtype else out

    def addmm_act_native(activation, linear, mat1):
        out = F.linear(mat1, linear.weight, linear.bias)
        if activation in (F.relu, torch.nn.ReLU):
            return F.relu(out)
        if activation in (F.gelu, torch.nn.GELU):
            # Exact (erf) GELU, matching the non-approximate gelu `_addmm_activation` applies.
            return F.gelu(out)
        raise ValueError(f"Unexpected activation {activation}")

    replacement = addmm_act_native if want == "native" else addmm_act_dtype_safe
    fused.addmm_act = replacement
    # vitdet did `from sam3.perflib.fused import addmm_act`, so the name is already bound in
    # that module's globals -- rebinding only `fused.addmm_act` would be a silent no-op.
    vitdet.addmm_act = replacement
    fused._cellsam3_original_addmm_act = original
    fused._cellsam3_patch = want
