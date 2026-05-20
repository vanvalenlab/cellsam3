"""Version-aware verification of fa3_patch against the actual vendored SAM3.

Detects whether the vendored helpers accept `use_fa3`, then asserts that
fa3_patch.apply() does the right thing for that version:
  - helpers without use_fa3 (2d1cbae): apply() must skip with _applied=False
  - helpers with use_fa3 (9f22cb9+):    apply() must wrap build_sam3_image_model
                                        and helpers must be invoked with
                                        use_fa3=True inside builder calls.
"""
import inspect
import logging
import sys

sys.path.insert(0, "/workspace")

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

import sam3.model_builder as mb

HELPERS = (
    "_create_vit_backbone",
    "_create_transformer_encoder",
    "_create_transformer_decoder",
    "_create_segmentation_head",
    "_create_sam3_transformer",
)


def sig_has_use_fa3(fn) -> bool:
    try:
        return "use_fa3" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


print("--- Helper signatures in vendored sam3 ---")
support = {}
for name in HELPERS:
    fn = getattr(mb, name, None)
    has = fn is not None and sig_has_use_fa3(fn)
    support[name] = has
    sig = inspect.signature(fn) if fn is not None else "MISSING"
    print(f"  {name}: use_fa3 = {has}  sig={sig}")

all_have_fa3 = all(support.values())
none_have_fa3 = not any(support.values())
print(f"\nDetected version: {'9f22cb9+' if all_have_fa3 else '2d1cbae' if none_have_fa3 else 'MIXED — unexpected'}")
assert all_have_fa3 or none_have_fa3, "mixed support — refusing to proceed"

# Hardware capability: FA3 needs sm_90 (Hopper) for FP8.
import torch as _torch

if _torch.cuda.is_available():
    _props = _torch.cuda.get_device_properties(0)
    cc_major = _props.major
    print(f"GPU 0: {_props.name} sm_{cc_major}{_props.minor}")
else:
    cc_major = 0
    print("No CUDA device visible")
hw_supports_fa3 = cc_major >= 9

# FA3 python package: skip path is taken if not installed.
try:
    import flash_attn_interface  # noqa: F401
    fa3_pkg_present = True
    print("flash_attn_interface: installed")
except ImportError:
    fa3_pkg_present = False
    print("flash_attn_interface: NOT installed")

original_builder = mb.build_sam3_image_model

print("\n--- Applying fa3_patch ---")
import fa3_patch

fa3_patch.apply()

# Three branches:
#  (1) sam3 helpers lack use_fa3 (pre-9f22cb9): skip with version reason
#  (2) sam3 helpers OK, but hw < sm_90 or FA3 lib missing: skip with hw/lib reason
#  (3) sam3 helpers OK, hw >= sm_90, lib installed: wrap path
expect_wrap = all_have_fa3 and hw_supports_fa3 and fa3_pkg_present

if not expect_wrap:
    skip_reason = (
        "pre-9f22cb9 sam3 (helpers lack use_fa3)" if none_have_fa3
        else f"sm_{cc_major} < 90 (FP8 unsupported)" if not hw_supports_fa3
        else "flash_attn_interface not installed"
    )
    print(f"\n--- Expected: skip path ({skip_reason}) ---")
    assert fa3_patch._applied is False, f"_applied should be False, got {fa3_patch._applied}"
    assert mb.build_sam3_image_model is original_builder, "builder should NOT be wrapped"
    print("  _applied = False  ✓")
    print("  build_sam3_image_model unchanged  ✓")
    print("\nSKIP-PATH CHECK PASSED.")
    raise SystemExit(0)
else:
    print("\n--- Expected: wrap path ---")
    assert fa3_patch._applied is True, f"_applied should be True, got {fa3_patch._applied}"
    assert mb.build_sam3_image_model is not original_builder, "builder should be wrapped"
    print(f"  _applied = True  ✓")
    print(f"  build_sam3_image_model wrapped (different from original)  ✓")

    # Spy on the helpers inside a builder call: record what use_fa3 they were
    # called with. We instrument *after* fa3_patch.apply() so we see the
    # wrapped value at call time.
    calls = []
    real_helpers = {}
    for name in HELPERS:
        real_fn = getattr(mb, name)
        real_helpers[name] = real_fn

        def make_spy(n, f):
            def spy(*a, **kw):
                calls.append((n, kw.get("use_fa3", "UNSET")))
                # Don't actually construct the heavy module — return a stub.
                return ("stub", n, kw.get("use_fa3"))
            return spy

        setattr(mb, name, make_spy(name, real_fn))

    try:
        # The wrapped builder pulls helpers from mb.__dict__, sees our spies,
        # then calls them. But the wrapper's setdefault happens before our
        # spy sees the call — we observe the post-wrap kwargs.
        try:
            _ = mb.build_sam3_image_model()
        except Exception as e:
            # We expect downstream construction to break because the spies
            # return stubs. We only care that helpers were called and with
            # what use_fa3 value.
            print(f"  (builder failed as expected with spies: {type(e).__name__})")

        print("\n  Helper invocations observed inside wrapped builder:")
        for name, val in calls:
            print(f"    {name}(use_fa3={val})")

        # At minimum, _create_vit_backbone or _create_sam3_transformer should
        # have been hit (the build path enters those before failing).
        called_names = [n for n, _ in calls]
        fa3_values = [v for _, v in calls if v != "UNSET"]
        assert len(calls) > 0, "no helpers were invoked — builder body unreachable?"
        assert all(v is True for v in fa3_values), (
            f"helpers were not all called with use_fa3=True: {calls}"
        )
        print(f"  All {len(fa3_values)} helper call(s) used use_fa3=True  ✓")
    finally:
        for name, fn in real_helpers.items():
            setattr(mb, name, fn)

# Idempotency
print("\n--- Idempotency ---")
ref_before = mb.build_sam3_image_model
fa3_patch.apply()
assert mb.build_sam3_image_model is ref_before
print(f"  second apply() did not rewrap  ✓")

print("\nALL CHECKS PASSED.")
