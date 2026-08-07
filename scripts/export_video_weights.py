#!/usr/bin/env python
"""
Extract the video pathway from Meta's SAM 3.1 multiplex composite, for redistribution.

``cellsam3.video`` needs two checkpoints: CellSAM3's (the detector -- what a cell IS) and SAM
3.1's multiplex composite (the tracker -- what carries identity between frames). Asking users
to find the second one themselves is a scavenger hunt, and it is avoidable: the SAM License
§1.a grants the right to "use, reproduce, **distribute**, copy, create derivative works of, and
make modifications to the SAM Materials", subject to §1.b.i --

    If you distribute or make the SAM Materials, or any derivative works thereof, available to
    a third party, you may only do so under the terms of this Agreement and you shall provide
    a copy of this Agreement with any such SAM Materials.

So: redistribution is permitted, under the same Agreement, **with a copy of the Agreement
shipped alongside**. This script writes that copy next to the weights so the obligation cannot
be met by accident or missed by accident.

WHY TRACKER-ONLY IS THE DEFAULT, AND NOT A FULLY COMPOSED FILE
    A composed detector+tracker file would work and takes one flag (`--compose`), but it
    duplicates the detector that is already in the CellSAM3 checkpoint. Anyone who uses both
    the image and the video path would then hold two copies of the same ViT trunk -- the
    largest single component -- and every new CellSAM3 checkpoint would need the composite
    re-exported to match. A tracker-only file is smaller, is independent of which CellSAM3
    checkpoint you pair it with, and does not go stale.

    Use `--compose` when you want one self-contained artifact and do not care about the
    duplication, e.g. for a frozen archival release tied to one specific model version.

    python scripts/export_video_weights.py sam3.1_multiplex.pt cellsam3_video_base.pt
    python scripts/export_video_weights.py sam3.1_multiplex.pt full.pt \\
        --compose --detector cellsam3_flagship.pt
"""

import argparse
import shutil
import sys
from pathlib import Path

#: The composite is keyed `detector.*` / `tracker.*`. The video pathway is the second half.
TRACKER_PREFIX = "tracker."
DETECTOR_PREFIX = "detector."


def _load(path):
    import torch

    ck = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    sd = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
    if not isinstance(sd, dict):
        raise SystemExit(f"{path}: no dict state, got {type(sd).__name__}")
    return {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}


def _copy_license(dst: Path) -> Path | None:
    """Put a copy of the SAM License beside the weights. §1.b.i is not optional."""
    here = Path(__file__).resolve().parent.parent
    for cand in (here / "licenses" / "SAM_LICENSE.txt", here / "SAM_LICENSE.txt"):
        if cand.exists():
            out = dst.parent / "SAM_LICENSE.txt"
            shutil.copy(cand, out)
            return out
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="Meta's SAM 3.1 multiplex composite checkpoint")
    ap.add_argument("dst", help="output file")
    ap.add_argument("--compose", action="store_true",
                    help="also fold in a CellSAM3 detector, producing one self-contained file")
    ap.add_argument("--detector", help="CellSAM3 checkpoint, required with --compose")
    args = ap.parse_args()

    import torch

    src = _load(args.src)
    n_tracker = sum(1 for k in src if k.startswith(TRACKER_PREFIX))
    n_detector = sum(1 for k in src if k.startswith(DETECTOR_PREFIX))
    if not n_tracker:
        raise SystemExit(
            f"{args.src} has no `{TRACKER_PREFIX}*` keys, so it is not the multiplex composite "
            f"this script expects. Namespaces present: "
            f"{sorted({k.split('.')[0] for k in src})[:8]}")
    print(f"  source: {len(src)} tensors ({n_detector} detector, {n_tracker} tracker)")

    out = {k: v for k, v in src.items() if k.startswith(TRACKER_PREFIX)}
    meta = {"source": str(args.src), "contents": "sam3.1-multiplex-tracker",
            "license": "SAM License (Meta Platforms) -- see SAM_LICENSE.txt beside this file"}

    if args.compose:
        if not args.detector:
            raise SystemExit("--compose needs --detector <cellsam3 checkpoint>")
        cell = _load(args.detector)
        # The video model's detector namespace mirrors the CellSAM3 checkpoint's top level:
        # backbone / transformer / geometry_encoder / segmentation_head / dot_prod_scoring.
        # CellSAM3-only heads have no counterpart in the video graph and are left out.
        drop = ("promptable_", "diam_head", "inst_interactive_predictor.")
        added = 0
        for k, v in cell.items():
            if k.startswith(drop):
                continue
            out[DETECTOR_PREFIX + k] = v
            added += 1
        meta.update(contents="sam3.1-multiplex-tracker + cellsam3-detector",
                    detector_source=str(args.detector))
        print(f"  composed in {added} detector tensors from {args.detector}")
        # A composed file must still be checked against the model at load time -- `overlay
        # coverage` is what catches a detector that is only partly present, and no amount of
        # key counting here substitutes for it.
        print("  NOTE: coverage is still verified at load time by "
              "cellsam3.video.predictor.overlay_detector -- this script does not build the "
              "model and cannot check that these keys line up with it.")

    dst = Path(args.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": out, "meta": meta}, dst)
    size_gb = dst.stat().st_size / 2 ** 30
    print(f"  wrote {len(out)} tensors -> {dst} ({size_gb:.2f} GiB)")

    lic = _copy_license(dst)
    if lic:
        print(f"  SAM License copied -> {lic}")
    else:
        print("  !! NO SAM LICENSE COPY FOUND to place beside the weights.\n"
              "     SAM License §1.b.i requires one to be provided with any redistributed SAM\n"
              "     Materials. Add licenses/SAM_LICENSE.txt to this repository, or copy Meta's\n"
              "     LICENSE next to the output by hand, BEFORE distributing this file.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
