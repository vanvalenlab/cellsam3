#!/usr/bin/env python
"""Measure allocator peaks, RSS and time across one video inference process.

CAP_GIB optionally imposes a verified CUDA caching allocator cap. Set PEAK_REPORT
to write JSON on success or failure. The first window resets PyTorch's peaks,
so collect its preceding interval (model loading and diameter estimation) too.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path
from unittest.mock import patch


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    start = time.monotonic()
    report = {"exit_code": 1}
    try:
        report["exit_code"] = _run(argv, report)
        return report["exit_code"]
    except SystemExit as exc:
        report["exit_code"] = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
        raise
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["max_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        report["elapsed_s"] = time.monotonic() - start
        print("run_capped:", json.dumps(report), flush=True)
        if path := os.environ.get("PEAK_REPORT"):
            Path(path).write_text(json.dumps(report, indent=2) + "\n")


def _run(argv, report):
    import torch

    report["torch_version"] = str(torch.__version__)
    cap = float(os.environ["CAP_GIB"]) if os.environ.get("CAP_GIB") else None
    report["cap_gib"] = cap
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    report.update(gpu=torch.cuda.get_device_name(0), total_gib=total)
    if cap is not None:
        if not 0 < cap < total:
            raise ValueError(f"CAP_GIB={cap} must be in (0, {total:.2f})")
        torch.cuda.set_per_process_memory_fraction(cap / total, 0)
        try:
            probe = torch.empty(
                int((cap + 0.5) * 2**30), dtype=torch.uint8, device="cuda"
            )
        except torch.cuda.OutOfMemoryError:
            print(f"run_capped: {cap:g} GiB cap enforced", flush=True)
        else:
            del probe
            raise RuntimeError("CUDA allocator did not enforce the requested cap")
        torch.cuda.empty_cache()

    from cellsam3.cli import main as cli_main

    reset = torch.cuda.reset_peak_memory_stats
    reset()
    peaks = []

    def record():
        peaks.append(
            (
                torch.cuda.max_memory_allocated() / 2**30,
                torch.cuda.max_memory_reserved() / 2**30,
            )
        )

    def record_then_reset(*args, **kwargs):
        record()
        return reset(*args, **kwargs)

    try:
        with patch.object(torch.cuda, "reset_peak_memory_stats", record_then_reset):
            args = sys.argv[1:] if argv is None else argv
            return cli_main(["track", *args])
    finally:
        record()
        report.update(
            pre_window_allocated_gib=peaks[0][0],
            pre_window_reserved_gib=peaks[0][1],
            peak_allocated_gib=max(p[0] for p in peaks),
            peak_reserved_gib=max(p[1] for p in peaks),
        )


if __name__ == "__main__":
    raise SystemExit(main())
