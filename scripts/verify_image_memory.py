"""Measure release-weight image inference on CUDA, optionally with an allocator cap.

Use --score-threshold 0 on one tile to exercise every mask query. To compare
labels, run two times on the same input, threshold, and GPU (for example with
and without --cap-gib) and compare labels_sha256 in the two reports.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from cellsam3.cli import _read_image, _segment_diameter_arg
from cellsam3.model import load_model, segment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cap-gib", type=float)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--diameter", type=_segment_diameter_arg)
    parser.add_argument("--labels-out", type=Path)
    args = parser.parse_args()
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    if args.cap_gib is not None:
        if not 0 < args.cap_gib < total:
            parser.error(f"--cap-gib must be positive and below {total:.2f}")
        torch.cuda.set_per_process_memory_fraction(args.cap_gib / total, 0)
        try:
            torch.empty(int(args.cap_gib * 2**30) + 1, dtype=torch.uint8, device="cuda")
        except torch.cuda.OutOfMemoryError:
            pass
        else:
            raise RuntimeError("CUDA allocator did not enforce the requested cap")
        torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    image = _read_image(args.image)
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "total_gib": total,
        "torch_version": str(torch.__version__),
        "checkpoint": args.checkpoint,
        "cap_gib": args.cap_gib,
        "image": args.image,
        "image_shape": list(image.shape),
        "score_threshold": args.score_threshold,
        "diameter": args.diameter,
        "stage": "loading",
    }
    try:
        model = load_model(args.checkpoint)
        torch.cuda.synchronize()
        report["load_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        report["stage"] = "segmentation"
        labels = segment(
            model,
            image,
            cell_diameter=args.diameter,
            score_threshold=args.score_threshold,
            tile_batch_size=1,
        )
        torch.cuda.synchronize()
        report.update(
            labels_sha256=hashlib.sha256(np.ascontiguousarray(labels)).hexdigest(),
            instances=int(labels.max()),
            status="ok",
        )
        if args.labels_out:
            np.save(args.labels_out, labels)
    except torch.cuda.OutOfMemoryError as exc:
        report.update(status="oom", error=str(exc))
    finally:
        report.update(
            elapsed_s=time.monotonic() - start,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    return int(report["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(main())
