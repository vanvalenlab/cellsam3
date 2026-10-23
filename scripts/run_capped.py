#!/usr/bin/env python
"""`python -m cellsam3.video.run` on a GPU capped at `CAP_GIB`, to simulate a smaller card.

    CAP_GIB=45 python scripts/run_capped.py --input SEQ --output RES --weights ... \
        --max-gpu-gib 45 [any flag of cellsam3.video.run]

`torch.cuda.set_per_process_memory_fraction(CAP_GIB / total, 0)` is set before the run starts,
so the CUDA caching allocator raises an out-of-memory error at the cap, as it would on a card
with that much memory. The cap is checked first: an allocation of `CAP_GIB + 0.5` GiB must
fail. If it does not, the script exits 3 and nothing is tracked (a run that completes under a
cap that is not enforced proves nothing). The exit code is otherwise that of `run.main()`.

`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set (unless given) before torch is
imported, as `run.weights_from_args` does, because the allocator reads it once at its first
allocation and the cap check below is that first allocation.
"""

from __future__ import annotations

import os
import sys


def main(argv: list[str] | None = None) -> int:
    cap = float(os.environ["CAP_GIB"])
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    if not 0 < cap < total:
        print(f"run_capped: CAP_GIB={cap} must be in (0, {total:.1f})", file=sys.stderr)
        return 2
    torch.cuda.set_per_process_memory_fraction(cap / total, 0)
    try:
        probe = torch.empty(int((cap + 0.5) * 2**30), dtype=torch.uint8, device="cuda")
    except torch.cuda.OutOfMemoryError:
        enforced = True
    else:
        enforced = False
        del probe
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print(
        f"run_capped: CAP_GIB={cap} of {total:.1f} GiB ({torch.cuda.get_device_name(0)}), "
        f"fraction {cap / total:.4f}; an allocation of {cap + 0.5:.1f} GiB "
        f"{'fails: cap enforced' if enforced else 'SUCCEEDED: cap NOT enforced'}; "
        f"PYTORCH_CUDA_ALLOC_CONF={os.environ['PYTORCH_CUDA_ALLOC_CONF']}",
        flush=True,
    )
    if not enforced:
        return 3
    from cellsam3.video.run import main as run_main

    return run_main(argv if argv is not None else sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
