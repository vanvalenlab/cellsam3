"""Verify triton_patch still applies on whatever sam3 commit is checked out.

triton_patch.apply() monkey-patches sam3.train.loss.loss_fns.sigmoid_focal_loss
to force triton=False. We assert:
  1. The target module + function exist.
  2. The function accepts a 'triton' kwarg.
  3. apply() returns without raising and sets the module's _patched flag.
  4. Calling the patched fn forwards to the original with triton=False.
"""
import inspect
import logging
import sys

sys.path.insert(0, "/workspace")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

import sam3.train.loss.loss_fns as loss_fns

assert hasattr(loss_fns, "sigmoid_focal_loss"), "sigmoid_focal_loss missing in 3.1"
sig = inspect.signature(loss_fns.sigmoid_focal_loss)
print(f"sigmoid_focal_loss signature: {sig}")
assert "triton" in sig.parameters, "triton kwarg missing — patch would no-op"

original = loss_fns.sigmoid_focal_loss

# Reset the auto-applied state if triton_patch was already imported.
import triton_patch

triton_patch._patched = False
loss_fns.sigmoid_focal_loss = original  # ensure we patch a known reference

triton_patch.apply()

assert triton_patch._patched is True, "_patched flag not set"
assert loss_fns.sigmoid_focal_loss is not original, "function not replaced"
print(f"_patched = True  ✓")
print(f"sigmoid_focal_loss replaced with wrapper  ✓")

# Spy on the inner call to confirm triton=False is forced.
spied_triton = []


def spy(inputs, targets, num_boxes, alpha=0.25, gamma=2,
        loss_on_multimask=False, reduce=True, triton=True):
    spied_triton.append(triton)
    return "stub"


loss_fns.sigmoid_focal_loss = spy
# Re-apply so the wrapper now closes over our spy.
triton_patch._patched = False
triton_patch.apply()

# Call the wrapper with NO triton kwarg — it should force False on the inner.
_ = loss_fns.sigmoid_focal_loss(
    inputs=None, targets=None, num_boxes=None
)
print(f"\nInner call observed triton = {spied_triton[-1]} (expected False)")
assert spied_triton[-1] is False, "patch did not force triton=False"

# Even if caller explicitly passes triton=True, the patch should still force False.
_ = loss_fns.sigmoid_focal_loss(
    inputs=None, targets=None, num_boxes=None, triton=True
)
print(f"Inner call observed triton = {spied_triton[-1]} when caller passed True (expected False)")
assert spied_triton[-1] is False, "patch did not override explicit triton=True"

print("\nALL CHECKS PASSED — triton_patch survives the 3.1 bump.")
