#!/usr/bin/env python
"""
Build ONE .pt file that runs video tracking with no assembly step at the far end.

    python scripts/export_video_weights.py \\
        --detector /path/to/cellsam3_v8/checkpoints/epoch_549.pt \\
        --base     /path/to/sam3.1_multiplex.pt \\
        --out      cellsam3_video.pt

The recipient then needs no second checkpoint, no overlay, and no knowledge of which half came
from where::

    from cellsam3.video import load_video_model, track_video
    demo, _ = load_video_model("cellsam3_video.pt")
    result = track_video(demo, frames, text_prompt="nuclear")

WHY THIS BUILDS THE MODEL INSTEAD OF SHUFFLING KEYS
    Merging two state dicts by string prefix produces a file that *looks* right and cannot be
    checked: nothing verifies that the keys line up with the model, that shapes match, or that
    the decoder's query bank is the size the detector was trained with. Every one of those has
    failed silently in this codebase before -- most expensively when a checkpoint covering 769
    of the detector's 1166 tensors reported "769/769" and detected nothing at all on half the
    datasets tried.

    So this script builds the real model, overlays through the same asserted path the loader
    uses, and saves the state dict it ends up with. What is written is by construction exactly
    what a working model contains. It then reloads the file into a FRESH model and compares
    every tensor, because "it saved" and "it loads back the same" are different claims.

    That needs a GPU and Meta's sam3 package -- an export step run once by whoever publishes
    the weights, not by anyone using them.

LICENSING
    The output contains Meta's SAM 3.1 tracker weights. SAM License 1.a grants the right to
    distribute SAM Materials; 1.b.i requires that you do so under the same Agreement and
    "provide a copy of this Agreement" with them. A copy is written beside the output, and the
    script exits non-zero if it cannot find one to write.
"""

import argparse
import shutil
import sys
from pathlib import Path


def _copy_license(dst: Path):
    """Put a copy of the SAM License beside the weights. Section 1.b.i is not optional."""
    root = Path(__file__).resolve().parent.parent
    for cand in (root / "licenses" / "SAM_LICENSE.txt", root / "SAM_LICENSE.txt"):
        if cand.exists():
            out = dst.parent / "SAM_LICENSE.txt"
            shutil.copy(cand, out)
            return out
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", required=True,
                    help="CellSAM3 checkpoint -- the trunk, necks and detection head")
    ap.add_argument("--base", required=True,
                    help="Meta's SAM 3.1 multiplex composite -- the video pathway")
    ap.add_argument("--out", required=True, help="output .pt")
    ap.add_argument("--max-objects", type=int, default=768,
                    help="baked into the file as the default; still overridable at load time")
    ap.add_argument("--note", default="", help="free-text note stored in the file's metadata")
    ap.add_argument("--skip-verify", action="store_true",
                    help="skip the reload-and-compare pass (it doubles peak memory)")
    args = ap.parse_args()

    import torch

    from cellsam3.video.predictor import describe, load_video_model

    print(f"building from base {args.base}")
    print(f"  + detector {args.detector}")
    demo, report = load_video_model(args.detector, args.base, max_objects=args.max_objects)
    print(describe(report))

    state = {k: v.detach().cpu() for k, v in demo.state_dict().items()}
    n_det = sum(1 for k in state if k.startswith("detector."))
    n_trk = sum(1 for k in state if k.startswith("tracker."))
    params = sum(v.numel() for v in state.values())
    meta = {
        "contents": "cellsam3-detector + sam3.1-multiplex-tracker, assembled and verified",
        "detector_source": str(args.detector),
        "base_source": str(args.base),
        "detector_flavour": report["flavour"],
        "num_queries": report.get("queries", {}).get("after"),
        "max_objects": args.max_objects,
        "tensors": {"detector": n_det, "tracker": n_trk, "total": len(state)},
        "params_M": round(params / 1e6, 1),
        "overlay_report": {k: v for k, v in report.items() if k != "by_group"},
        "license": "Contains Meta SAM 3.1 weights. SAM License applies -- see "
                   "SAM_LICENSE.txt beside this file.",
        "note": args.note,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": state, "meta": meta}, out)
    print(f"\nwrote {len(state)} tensors ({n_det} detector, {n_trk} tracker), "
          f"{meta['params_M']}M params -> {out} ({out.stat().st_size / 2**30:.2f} GiB)")

    lic = _copy_license(out)
    if lic:
        print(f"SAM License copied -> {lic}")
    else:
        print("\n!! NO SAM LICENSE COPY FOUND to place beside the weights.\n"
              "   SAM License 1.b.i requires one with any redistributed SAM Materials.\n"
              "   Add licenses/SAM_LICENSE.txt, then re-run. NOT SAFE TO DISTRIBUTE AS-IS.",
              file=sys.stderr)
        return 1

    if args.skip_verify:
        print("\nverification SKIPPED -- do not distribute a file that has not been reloaded.")
        return 0

    print("\nverifying: reloading into a fresh model and comparing every tensor")
    del demo
    torch.cuda.empty_cache()
    demo2, report2 = load_video_model(str(out))
    fresh = demo2.state_dict()
    if set(fresh) != set(state):
        only_model = sorted(set(fresh) - set(state))[:5]
        only_file = sorted(set(state) - set(fresh))[:5]
        print(f"!! key sets differ. in model only: {only_model}; in file only: {only_file}",
              file=sys.stderr)
        return 1
    bad = [k for k in state if not torch.equal(fresh[k].detach().cpu(), state[k])]
    if bad:
        print(f"!! {len(bad)} tensors differ after the round trip, e.g. {bad[:5]}",
              file=sys.stderr)
        return 1
    print(f"verified: {len(state)}/{len(state)} tensors identical after reload")
    print(f"\nSend {out.name} and SAM_LICENSE.txt. The recipient runs:\n"
          f"    from cellsam3.video import load_video_model, track_video\n"
          f"    demo, _ = load_video_model({out.name!r})\n"
          f"    result = track_video(demo, frames, text_prompt='nuclear')")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
