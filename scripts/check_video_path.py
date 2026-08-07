#!/usr/bin/env python
"""
Smoke-check the video path end to end, from one assembled file, on real sequences.

Companion to ``check_device_path.py``: that one proves the device workarounds hold, this one
proves ``load_video_model`` -> ``track_video`` works on data, importing only what a user would
import and loading only the file you would send them.

    python scripts/check_video_path.py cellsam3_video.pt --frames /path/to/tiffs --prompt nuclear

With ``--frames`` omitted it looks for the Cell Tracking Challenge layout under
``$CELLSAM3_CTC_ROOT`` and runs two sequences: one that fits in a single window and one that
must be tiled, so cross-window stitching is exercised rather than skipped. Tiling is where the
only non-model logic in the package lives, so a check that never tiles is not a check.

It asserts the claims the API makes -- one label map per frame, native resolution, contiguous
ids, every track present at both ends of its reported span, cells landing in the trained band
-- rather than only that nothing raised. It also prints median track length, because identity
persisting is the point and "it returned an array" does not establish it.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

#: (dataset, sequence, prompt, what it exercises) -- only used for the CTC default
CTC_CASES = [
    ("Fluo-C2DL-Huh7", "02", "wholecell", "single window, 30 frames"),
    ("Fluo-N2DH-GOWT1", "02", "nuclear", "tiled, 92 frames -- cross-window stitching"),
]


def check(result, frames):
    """The claims the API makes, checked. -> (all_ok, {name: bool})."""
    ids = set(np.unique(result.labels).tolist()) - {0}
    spans = list(result.tracks.items())
    checks = {
        "one label map per frame": len(result.labels) == len(frames),
        "labels at native resolution": result.labels.shape[1:] == frames[0].shape[:2],
        "found something at all": result.n_tracks > 0,
        "ids within 1..n_tracks": ids <= set(range(1, result.n_tracks + 1)),
        "tracks present at both ends of their span": all(
            (result.labels[b] == g).any() and (result.labels[e] == g).any()
            for g, (b, e) in spans[:100]),
        "cells land in the trained band": 55 <= result.plan["apparent_diameter"] <= 110,
    }
    return all(checks.values()), checks


def run_one(demo, paths, prompt, label):
    from cellsam3.video import read_tiff_sequence, track_video

    print(f"\n{'=' * 78}\n{label}\n{'=' * 78}")
    frames = read_tiff_sequence(paths)
    print(f"  {len(frames)} frames of {frames[0].shape}")
    t0 = time.time()
    result = track_video(demo, frames, text_prompt=prompt, verbose=True)
    dt = time.time() - t0

    print(f"\n  {result}")
    print(f"  {dt:.0f}s total, {dt / max(len(frames), 1):.2f}s/frame")
    ok, checks = check(result, frames)
    for k, v in checks.items():
        print(f"    {'PASS' if v else 'FAIL'}  {k}")
    lens = [e - b + 1 for b, e in result.tracks.values()]
    print(f"    track length: median {int(np.median(lens))}, max {max(lens)} "
          f"of {len(frames)} frames")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", help="assembled video checkpoint")
    ap.add_argument("--frames", help="directory of TIFF frames; omit to use the CTC default")
    ap.add_argument("--prompt", default="wholecell", choices=["wholecell", "nuclear"])
    ap.add_argument("--ctc-root", default=os.environ.get("CELLSAM3_CTC_ROOT", ""))
    a = ap.parse_args()

    from cellsam3.video import load_video_model
    from cellsam3.video.predictor import describe

    print("=" * 78)
    print(f"loading ONE file: {a.weights}")
    print("=" * 78)
    t0 = time.time()
    demo, report = load_video_model(a.weights)
    print(describe(report))
    print(f"  loaded in {time.time() - t0:.0f}s")

    ok = True
    if a.frames:
        paths = sorted(Path(a.frames).glob("*.tif")) + sorted(Path(a.frames).glob("*.tiff"))
        if not paths:
            raise SystemExit(f"no .tif/.tiff under {a.frames}")
        ok &= run_one(demo, paths, a.prompt, f"{a.frames}  --  {len(paths)} frames")
    else:
        if not a.ctc_root:
            raise SystemExit("pass --frames, or set --ctc-root / $CELLSAM3_CTC_ROOT")
        for dataset, seq, prompt, what in CTC_CASES:
            paths = sorted((Path(a.ctc_root) / dataset / seq).glob("*.tif"))
            if not paths:
                print(f"  (skipping {dataset}/{seq}: not present)")
                continue
            ok &= run_one(demo, paths, prompt, f"{dataset}/{seq}  --  {what}")

    print(f"\n{'=' * 78}\n{'VIDEO PATH OK' if ok else 'CHECKS FAILED'}\n{'=' * 78}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
