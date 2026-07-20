#!/usr/bin/env python
"""
Strip a training checkpoint to a weights-only file for public release.

The trainer writes ``best.pt`` (~9.4 GB) with the optimizer state, scheduler,
RNG state, and full config alongside the weights. Public users only need the
weights. This drops everything except ``model_state_dict`` (and strips any
``module.`` DDP prefix), roughly halving the file.

    python scripts/export_weights.py \
        /path/to/experiments/<run>/checkpoints/best.pt \
        cellsam3_flagship.pt
"""

import argparse
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", help="training checkpoint (best.pt)")
    ap.add_argument("dst", help="output weights-only file")
    args = ap.parse_args()

    import torch

    ckpt = torch.load(args.src, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    if any(k.startswith("module.") for k in state_dict):
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

    # Carry a little provenance so a downloaded file is self-describing.
    meta = {}
    if isinstance(ckpt, dict):
        for k in ("epoch", "global_step", "best_metric", "best_metric_name"):
            if k in ckpt:
                meta[k] = ckpt[k]

    torch.save({"model_state_dict": state_dict, "meta": meta}, args.dst)
    print(f"wrote {args.dst}  ({len(state_dict)} tensors)  meta={meta}", file=sys.stderr)


if __name__ == "__main__":
    main()
