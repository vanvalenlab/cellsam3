#!/usr/bin/env python
"""
Check that CellSAM3 can build and run on a device, before you trust a result from it.

    python scripts/check_device_path.py                 # best device available
    python scripts/check_device_path.py --device mps    # Apple Silicon
    python scripts/check_device_path.py --device cpu

Builds the model with RANDOM WEIGHTS (no checkpoint, no download) and runs the full shipped
path on a small synthetic image: preprocess -> forward -> NMS -> assemble, then one
interactive click. The instance count it prints is meaningless. What is being checked is
that none of it RAISES.

WHY THIS EXISTS. Upstream SAM 3 assumes CUDA in several places, and they fail at different
moments -- two while building the model, one on the first forward, one inside the interactive
branch. `cellsam3._device` works around the ones we know about; this script is how the next
one gets found. Three of the four were discovered by reading SAM 3's source. The fourth
(`Tensor.pin_memory` in `geometry_encoders._encode_boxes`) was not: it only appeared by
running the path end to end on a machine with no NVIDIA driver.

So: on a new backend, a new SAM 3 release, or a new machine, run this first. It takes a
minute or two on a GPU and a few minutes on a CPU, and it needs no weights.

Exit status is 0 if every stage ran, 1 otherwise.
"""

import argparse
import sys
import time
import traceback


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-d", "--device", default=None, help="cuda | mps | cpu (default: best)")
    ap.add_argument("--size", type=int, default=256, help="synthetic image size. Default 256.")
    ap.add_argument("--skip-interactive", action="store_true",
                    help="Skip the click/box stage (it builds a second branch).")
    args = ap.parse_args()

    import numpy as np
    import torch

    from cellsam3 import _device
    from cellsam3.model import _default_bpe, _device_of, segment

    device = _device.resolve_device(args.device)
    print(f"torch {torch.__version__}   cuda={torch.cuda.is_available()}   "
          f"mps={_device.is_mps_available()}")
    print(f"device under test: {_device.describe(device)}\n")

    # Workaround 0: must precede the SAM 3 import, or this dies on `import triton`
    # before any of the device patches below can be applied.
    _device.shim_cuda_only_kernels()

    from sam3.model_builder import build_sam3_image_model

    # --- build ------------------------------------------------------------------------
    interactive = not args.skip_interactive
    t0 = time.time()
    _device.patch_fused_mlp(device)
    _device.patch_pin_memory(device)
    with _device.cuda_constructors_redirected(device):
        model = build_sam3_image_model(
            bpe_path=_default_bpe(), device=device, eval_mode=True, load_from_HF=False,
            enable_segmentation=True, enable_inst_interactivity=interactive,
        )
        model = _device.move_model(model, device)
    model.eval()
    print(f"[ok] build                {time.time() - t0:5.0f}s   {type(model).__name__}")

    # --- placement --------------------------------------------------------------------
    placed = _device_of(model)
    if not placed.startswith(str(device).split(":")[0]):
        print(f"[FAIL] placement          model is on {placed}, not {device}")
        return 1
    print(f"[ok] placement                    parameters on {placed}")

    # --- the text-prompted path -------------------------------------------------------
    rng = np.random.default_rng(0)
    image = rng.integers(0, 4096, size=(args.size, args.size), dtype=np.uint16)
    t0 = time.time()
    labels = segment(model, image, text_prompt="wholecell")
    print(f"[ok] segment()            {time.time() - t0:5.0f}s   -> {labels.shape} "
          f"{labels.dtype}, {labels.max()} instances (random weights: meaningless)")

    # --- the interactive path ---------------------------------------------------------
    if interactive:
        from cellsam3 import InteractiveSession

        t0 = time.time()
        session = InteractiveSession(model, image)
        embed_s = time.time() - t0
        t0 = time.time()
        prompt_labels = session.predict(points=[(args.size // 2, args.size // 2)])
        print(f"[ok] InteractiveSession   {embed_s:5.0f}s embed, {time.time() - t0:.2f}s "
              f"prompt -> {prompt_labels.shape}")

    print(f"\nALL STAGES RAN on {device}.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        print("\nA stage FAILED. If the traceback ends inside sam3 and mentions CUDA, a "
              "driver, or an unimplemented operator, it is a new instance of what "
              "cellsam3/_device.py exists to fix -- add it there.", file=sys.stderr)
        sys.exit(1)
