"""Device selection and the SAM 3 CUDA workarounds.

Everything here is GPU-free: the interesting failures are on machines that have NO CUDA at
all (a Mac, a CI runner), which is exactly the machine these tests run on. The workarounds
they cover are load-bearing -- without them `load_model(device="mps")` raises `Found no
NVIDIA driver on your system` while BUILDING the model, before any weight is read.
"""

import sys
import types

import pytest

from cellsam3 import _device

try:
    import torch
except ImportError:                                   # a client install carries no torch
    torch = None

# Split deliberately: device SELECTION has to keep working with torch absent (that is the
# remote-client install), while the WORKAROUNDS patch torch itself and cannot be tested
# without it. A module-level importorskip would have hidden the first group too.
requires_torch = pytest.mark.skipif(torch is None, reason="the workarounds patch torch itself")


# --- selection -----------------------------------------------------------------------
def test_explicit_request_wins():
    """An explicit device is never second-guessed, including a nonexistent one.

    Silently substituting a working device for the one that was asked for is how a run ends
    up on the CPU for six hours without anyone noticing.
    """
    assert _device.resolve_device("cpu") == "cpu"
    assert _device.resolve_device("cuda:1") == "cuda:1"
    assert _device.resolve_device("mps") == "mps"


def test_default_is_a_real_device():
    assert _device.resolve_device() in ("cuda", "mps", "cpu")


def test_falls_back_to_cpu_without_torch(monkeypatch):
    """`cellsam3 info` and the remote client must work with torch absent entirely."""
    monkeypatch.setitem(sys.modules, "torch", None)   # `import torch` -> ImportError
    assert _device.resolve_device() == "cpu"
    assert _device.is_mps_available() is False
    assert _device.memory_info() == {}
    _device.empty_cache()          # must not raise


@pytest.mark.parametrize("device,expected", [
    ("cuda", True), ("cuda:0", True), ("cuda:7", True),
    ("mps", False), ("cpu", False), (None, False),
])
def test_is_cuda(device, expected):
    """`_setup_device_and_mode` compares `device == "cuda"` exactly, so "cuda:1" is a
    non-CUDA string to SAM 3 but a CUDA device to us. Get this backwards and the redirect
    either does not fire when it must, or fires on the cluster when it must not."""
    assert _device.is_cuda(device) is expected


@pytest.mark.parametrize("message", [
    "CUDA out of memory. Tried to allocate 2.00 GiB",
    "MPS backend out of memory (MPS allocated: 9.06 GB)",
    "Invalid buffer size: 24.00 GB",
])
def test_out_of_memory_is_recognised_on_every_backend(message):
    """The server answers 507 on OOM and 500 on everything else. Matching only CUDA's
    wording turns a Mac running out of memory into an opaque 500."""
    assert _device.is_out_of_memory(RuntimeError(message))


def test_ordinary_errors_are_not_out_of_memory():
    assert not _device.is_out_of_memory(RuntimeError("no model loaded"))


# --- the CUDA-constructor redirect ---------------------------------------------------
@requires_torch
def test_redirect_rewrites_hardcoded_cuda():
    """The actual upstream call: `torch.zeros((1, 1) + size, device="cuda")` in
    `PositionEmbeddingSine.__init__`. Without the redirect this raises on any machine with
    no NVIDIA driver, which is every Mac."""
    with _device.cuda_constructors_redirected("cpu"):
        assert torch.zeros((1, 1, 4, 4), device="cuda").device.type == "cpu"
        assert torch.arange(0, 8, device="cuda", dtype=torch.float32).device.type == "cpu"


@requires_torch
def test_redirect_leaves_everything_else_alone():
    with _device.cuda_constructors_redirected("cpu"):
        t = torch.zeros(3, dtype=torch.int32)              # no device= at all
        assert t.dtype == torch.int32 and t.device.type == "cpu"
        assert torch.ones(2, device="cpu").device.type == "cpu"
        assert torch.full((2,), 7.0).tolist() == [7.0, 7.0]


@requires_torch
def test_redirect_restores_torch_afterwards():
    """A leaked patch would silently move every later `device="cuda"` allocation in the
    process -- including another thread's."""
    before = {name: getattr(torch, name) for name in _device._REDIRECTED_FACTORIES}
    with _device.cuda_constructors_redirected("cpu"):
        assert torch.zeros is not before["zeros"]
    for name, fn in before.items():
        assert getattr(torch, name) is fn


@requires_torch
def test_redirect_restores_after_an_exception():
    before = torch.zeros
    with pytest.raises(ValueError):
        with _device.cuda_constructors_redirected("cpu"):
            raise ValueError("build failed")
    assert torch.zeros is before


@requires_torch
def test_redirect_is_a_noop_on_cuda():
    """The cluster path must be untouched: on a CUDA target nothing is patched at all."""
    before = torch.zeros
    with _device.cuda_constructors_redirected("cuda"):
        assert torch.zeros is before
    with _device.cuda_constructors_redirected("cuda:1"):
        assert torch.zeros is before


# --- model placement ------------------------------------------------------------------
@requires_torch
def test_move_model_moves_unregistered_rope_tables():
    """SAM 3 keeps `freqs_cis` as a plain attribute, not a buffer, so `.to()` does not move
    it. On a Mac it is built on the CPU and then multiplied against MPS tensors."""

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)
            self.freqs_cis = torch.zeros(4)
            self.not_a_table = "leave me alone"

    model = _device.move_model(Block(), "cpu")
    assert model.freqs_cis.device.type == "cpu"
    assert model.not_a_table == "leave me alone"


# --- pinned host memory ----------------------------------------------------------------
@requires_torch
def test_pin_memory_is_neutralised_without_cuda(monkeypatch):
    """`geometry_encoders._encode_boxes` calls `scale.pin_memory()` mid-forward. Pinned host
    memory is a CUDA host-allocator concept, so with no driver it raises -- after a 5 GB
    checkpoint has already loaded, on the first image."""
    monkeypatch.setattr(torch.Tensor, "_cellsam3_pin_memory_patched", False, raising=False)
    original = torch.Tensor.pin_memory

    def exploding_pin_memory(self, *args, **kwargs):
        raise RuntimeError("Found no NVIDIA driver on your system.")

    monkeypatch.setattr(torch.Tensor, "pin_memory", exploding_pin_memory)
    try:
        _device.patch_pin_memory("mps")
        t = torch.zeros(3)
        assert t.pin_memory() is t          # handed back unchanged, not raised
    finally:
        torch.Tensor.pin_memory = original
        torch.Tensor._cellsam3_pin_memory_patched = False


@requires_torch
def test_pin_memory_is_untouched_on_cuda(monkeypatch):
    """The cluster path keeps real pinned memory."""
    monkeypatch.setattr(torch.Tensor, "_cellsam3_pin_memory_patched", False, raising=False)
    before = torch.Tensor.pin_memory
    _device.patch_pin_memory("cuda")
    assert torch.Tensor.pin_memory is before


# --- the fused-MLP replacement --------------------------------------------------------
@pytest.fixture
def fake_sam3(monkeypatch):
    """Stand in for `sam3.perflib.fused` + `sam3.model.vitdet`.

    Stubbed rather than imported so the test states what the patch is FOR: `addmm_act`
    returns bfloat16 whatever it is given, and `vitdet` holds its own binding of the name.
    Both facts are copied from SAM 3 as shipped (perflib/fused.py:16-24, vitdet.py:31,71).
    """
    def addmm_act(activation, linear, mat1):
        out = torch.nn.functional.linear(mat1.to(torch.bfloat16),
                                         linear.weight.to(torch.bfloat16),
                                         linear.bias.to(torch.bfloat16))
        return torch.nn.functional.gelu(out)

    fused = types.ModuleType("sam3.perflib.fused")
    fused.addmm_act = addmm_act
    vitdet = types.ModuleType("sam3.model.vitdet")
    vitdet.addmm_act = addmm_act

    sam3 = types.ModuleType("sam3")
    perflib = types.ModuleType("sam3.perflib")
    model = types.ModuleType("sam3.model")
    sam3.perflib, sam3.model = perflib, model
    perflib.fused, model.vitdet = fused, vitdet
    for name, module in [("sam3", sam3), ("sam3.perflib", perflib),
                         ("sam3.perflib.fused", fused), ("sam3.model", model),
                         ("sam3.model.vitdet", vitdet)]:
        monkeypatch.setitem(sys.modules, name, module)
    return fused, vitdet


@requires_torch
def test_fused_patch_preserves_dtype_on_cpu(fake_sam3):
    """On CPU/CUDA the fused kernel is kept and its bfloat16 result cast back -- otherwise
    the next layer (`fc2`, an fp32 Linear) raises `mat1 and mat2 must have the same dtype`
    on the very first ViT block."""
    fused, vitdet = fake_sam3
    linear = torch.nn.Linear(4, 4)
    x = torch.randn(2, 4)

    assert fused.addmm_act(torch.nn.GELU, linear, x).dtype == torch.bfloat16   # the bug
    _device.patch_fused_mlp("cpu")
    assert fused.addmm_act(torch.nn.GELU, linear, x).dtype == torch.float32    # the fix
    assert vitdet.addmm_act is fused.addmm_act        # vitdet's own binding is rebound too


@requires_torch
def test_fused_patch_avoids_the_missing_metal_kernel_on_mps(fake_sam3):
    """On MPS the fused op has no Metal kernel, so it is replaced outright rather than
    wrapped. The replacement must agree with what it stands in for."""
    fused, _ = fake_sam3
    original = fused.addmm_act
    linear = torch.nn.Linear(4, 4)
    x = torch.randn(2, 4)

    _device.patch_fused_mlp("mps")
    assert fused.addmm_act is not original        # not merely wrapped: replaced
    out = fused.addmm_act(torch.nn.GELU, linear, x)
    assert out.dtype == torch.float32
    expected = torch.nn.functional.gelu(torch.nn.functional.linear(x, linear.weight,
                                                                   linear.bias))
    assert torch.allclose(out, expected)
    # ...and to within bfloat16's precision, with the kernel it replaces.
    assert torch.allclose(out, original(torch.nn.GELU, linear, x).float(), atol=3e-2)


@requires_torch
def test_fused_patch_switches_when_the_device_changes(fake_sam3):
    """Loading a CPU model and then an MPS one in the same process must not leave the first
    device's patch in place -- the guard is keyed on WHICH patch is wanted, not on whether
    one was applied. And re-patching must never wrap an already-wrapped function, or a second
    load would compose the dtype cast with itself.
    """
    fused, _ = fake_sam3
    original = fused.addmm_act

    _device.patch_fused_mlp("cpu")
    assert fused._cellsam3_patch == "dtype_safe"
    _device.patch_fused_mlp("mps")
    assert fused._cellsam3_patch == "native"
    _device.patch_fused_mlp("cuda")
    assert fused._cellsam3_patch == "dtype_safe"
    assert fused._cellsam3_original_addmm_act is original   # never re-wraps its own wrapper

    out = fused.addmm_act(torch.nn.GELU, torch.nn.Linear(4, 4), torch.randn(2, 4))
    assert out.dtype == torch.float32


# --- Workaround 0: the triton shim -------------------------------------------------------
#
# This one runs before `import sam3`, so a regression shows up as a bare
# `ModuleNotFoundError: No module named 'triton'` that `cellsam3 info` reports as the far
# more misleading "sam3 NOT INSTALLED" -- which is how it went unnoticed to begin with.


@pytest.fixture
def no_triton(monkeypatch):
    """Simulate a machine with no triton, which is every Mac: there are no macOS wheels."""
    import builtins

    monkeypatch.delitem(sys.modules, "triton", raising=False)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "triton" or name.startswith("triton."):
            raise ImportError("No module named 'triton'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


@pytest.fixture(autouse=True)
def _clean_shims():
    """Never leak a stub into another test, or into a real SAM 3 import."""
    yield
    for name in list(_device._CUDA_ONLY_MODULES):
        mod = sys.modules.get(name)
        if mod is not None and getattr(mod, "_cellsam3_shim", False):
            del sys.modules[name]


def test_shim_installs_when_triton_is_missing(no_triton):
    assert "sam3.model.edt" in _device.shim_cuda_only_kernels()
    assert sys.modules["sam3.model.edt"]._cellsam3_shim is True


def test_shimmed_module_provides_the_symbol_sam3_imports(no_triton):
    """sam3_tracker_utils does `from sam3.model.edt import edt_triton` at import time."""
    _device.shim_cuda_only_kernels()
    from sam3.model.edt import edt_triton

    assert callable(edt_triton)


def test_shimmed_kernel_raises_if_actually_called(no_triton):
    """It must not quietly return something wrong -- edt_triton asserts data.is_cuda."""
    _device.shim_cuda_only_kernels()
    from sam3.model.edt import edt_triton

    with pytest.raises(RuntimeError, match="CUDA-only"):
        edt_triton(object())


def test_shim_is_a_noop_when_triton_is_available(monkeypatch):
    """A CUDA box must get the real modules, untouched."""
    monkeypatch.setitem(sys.modules, "triton", types.ModuleType("triton"))
    assert _device.shim_cuda_only_kernels() == ()
    mod = sys.modules.get("sam3.model.edt")
    assert mod is None or not getattr(mod, "_cellsam3_shim", False)


def test_shim_does_not_replace_an_already_imported_module(no_triton, monkeypatch):
    """If the real module somehow loaded, do not swap a stub in underneath it."""
    real = types.ModuleType("sam3.model.edt")
    real.edt_triton = lambda d: "real"
    monkeypatch.setitem(sys.modules, "sam3.model.edt", real)

    assert _device.shim_cuda_only_kernels() == ()
    assert sys.modules["sam3.model.edt"] is real


def test_shim_is_idempotent(no_triton):
    assert _device.shim_cuda_only_kernels() == ("sam3.model.edt",)
    assert _device.shim_cuda_only_kernels() == ()
