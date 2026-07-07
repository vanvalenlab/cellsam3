"""
Benchmark the CellSAM3 zarr input pipeline and answer one question:

    "Is data IO/decode the bottleneck, or are the GPUs the bottleneck?"

It measures three layers, from the metal up:

  Layer 1 -- Raw zarr throughput
      Random-index reads straight from the zarr arrays in a single process.
      This is the decompress-bound ceiling per core. Run twice (cold vs warm
      page cache) to separate disk IO from blosc-zstd CPU cost.

  Layer 2 -- Full DataLoader sweep
      samples/sec through the real CellSAM3ZarrDataset (objects extraction +
      optional augmentation) across a sweep of num_workers. Shows where
      throughput plateaus (≈ when CPU decode saturates) and the speedup curve.

  Layer 3 -- GPU-starvation simulation
      Iterate the loader while sleeping `--gpu-step-ms` per batch to emulate a
      training step. Reports the fraction of wall-clock spent *blocked* waiting
      on the loader vs spent "computing". If starvation ≈ 0%, the input
      pipeline keeps the GPUs fed and IO is NOT the bottleneck for that step
      time. This is the decisive metric.

Run inside the container, e.g.:

    apptainer exec --nv \
      --bind /resnick/scratch/vanvalen/data/cellsam:/data1/cellsam \
      --bind $PWD:$PWD --env PYTHONPATH=$PWD/.devdeps:$PWD \
      cellsam3_b300.sif python benchmark_dataloader.py \
        --workers 0,4,8,16,32 --gpu-step-ms 150

Note: cold-cache numbers are only meaningful on the first run after the data
is evicted from page cache; without root we cannot drop caches, so the script
reports whether the run was likely warm and you should interpret accordingly.
"""

import argparse
import time
from typing import List

import numpy as np
import torch

from dataset_zarr import (
    CellSAM3ZarrDataset,
    make_zarr_loader,
    collate_fn,
    collate_fn_api_rle,
    collate_fn_api_onehot,
    decode_rle_masks,
)


# Use a fixed RNG so worker counts are compared on the same index stream.
_RNG_SEED = 1234


def _pick_collate(collate_mode: str, segment_format: str):
    """Return (collate_fn, sample_counter) for the chosen collate / format."""
    if collate_mode == "api":
        # Real training collate: stacked image batch + compact mask targets.
        cfn = (
            collate_fn_api_onehot if segment_format == "instance_map"
            else collate_fn_api_rle
        )
        return (
            lambda b: cfn(b, dict_key="all", repeats=1),
            lambda batch: batch["all"].img_batch.shape[0],
        )
    # Lightweight pass-through (ships the raw Datapoint list).
    return collate_fn, lambda batch: batch["batch_size"]


def _fmt(n: float) -> str:
    return f"{n:,.1f}"


# =============================================================================
# Layer 1 -- raw zarr reads
# =============================================================================

def bench_raw_zarr(data_dir: str, split: str, n_reads: int, passes: int) -> None:
    import zarr

    print("=" * 70)
    print("LAYER 1 -- Raw zarr random reads (single process, decode-bound)")
    print("=" * 70)
    g = zarr.open_group(f"{data_dir}/{split}.zarr"
                        if split.endswith((".zarr",)) else
                        f"{data_dir}/combined_{split}.zarr", mode="r")
    images = g["images"]
    masks = g["masks"]
    N = images.shape[0]
    rng = np.random.default_rng(_RNG_SEED)
    idxs = rng.integers(0, N, size=n_reads)

    # Bytes-per-sample (decompressed) for throughput in MB/s.
    img_bytes = int(np.prod(images.shape[1:])) * images.dtype.itemsize
    msk_bytes = int(np.prod(masks.shape[1:])) * masks.dtype.itemsize
    per_sample_mb = (img_bytes + msk_bytes) / 1e6

    for p in range(passes):
        t0 = time.perf_counter()
        for i in idxs:
            _ = np.asarray(images[i])
            _ = np.asarray(masks[i])
        dt = time.perf_counter() - t0
        sps = n_reads / dt
        tag = "cold-ish" if p == 0 else "warm"
        print(f"  pass {p} ({tag:>8}): {_fmt(sps)} samples/s | "
              f"{_fmt(sps * per_sample_mb)} MB/s decompressed | "
              f"{dt*1e3/n_reads:.2f} ms/sample")
    print(f"  (decompressed size: {per_sample_mb:.1f} MB/sample)\n")


# =============================================================================
# Layer 2 -- DataLoader worker sweep
# =============================================================================

def bench_loader_sweep(
    data_dir: str,
    split: str,
    worker_counts: List[int],
    batch_size: int,
    batches: int,
    augment: bool,
    image_size: int,
    segment_format: str,
    collate_mode: str,
) -> None:
    print("=" * 70)
    print("LAYER 2 -- Full DataLoader throughput vs num_workers")
    print("=" * 70)
    ds = CellSAM3ZarrDataset(
        data_dir=data_dir, split=split,
        image_size=(image_size, image_size),
        apply_augmentation=augment,
        augmentation_type="advanced" if augment else "simple",
        use_label_types=True,
        segment_format=segment_format,
    )
    cfn, count = _pick_collate(collate_mode, segment_format)
    print(f"  dataset: {len(ds)} samples | image_size={image_size} | "
          f"augment={augment} | batch_size={batch_size} | "
          f"segment_format={segment_format} | collate={collate_mode}\n")

    baseline = None
    for nw in worker_counts:
        loader = make_zarr_loader(
            ds, batch_size=batch_size, num_workers=nw, shuffle=True,
            pin_memory=False,  # measuring pipeline, not H2D
            collate_fn=cfn,
        )
        it = iter(loader)
        # Warm up one batch (spawns workers, primes prefetch) -- not timed.
        next(it)
        t0 = time.perf_counter()
        seen = 0
        for _ in range(batches):
            batch = next(it)
            seen += count(batch)
        dt = time.perf_counter() - t0
        sps = seen / dt
        if baseline is None:
            baseline = sps
        speedup = sps / baseline
        print(f"  workers={nw:>3}: {_fmt(sps):>10} samples/s | "
              f"{_fmt(sps / batch_size):>8} batches/s | speedup x{speedup:4.1f}")
        del it, loader
    print()


# =============================================================================
# Layer 3 -- GPU-starvation simulation
# =============================================================================

def bench_starvation(
    data_dir: str,
    split: str,
    num_workers: int,
    batch_size: int,
    batches: int,
    gpu_step_ms: float,
    augment: bool,
    image_size: int,
    segment_format: str,
    collate_mode: str,
) -> None:
    print("=" * 70)
    print(f"LAYER 3 -- GPU-starvation sim (simulated step = {gpu_step_ms} ms)")
    print("=" * 70)
    ds = CellSAM3ZarrDataset(
        data_dir=data_dir, split=split,
        image_size=(image_size, image_size),
        apply_augmentation=augment,
        augmentation_type="advanced" if augment else "simple",
        use_label_types=True,
        segment_format=segment_format,
    )
    cfn, count = _pick_collate(collate_mode, segment_format)
    loader = make_zarr_loader(
        ds, batch_size=batch_size, num_workers=num_workers, shuffle=True,
        pin_memory=torch.cuda.is_available(),
        collate_fn=cfn,
    )
    it = iter(loader)
    next(it)  # warm up

    # Trainer-side mask rebuild happens in the main process before the GPU step,
    # so fold it into the per-step "compute" budget. Faithfully mirror the
    # trainer: copy_data_to_device moves the batch (incl. the instance-map recipe
    # tensors) to GPU *first*, so the one-hot rebuilds on GPU; RLE decode is
    # inherently CPU (pycocotools) regardless.
    decode_masks = collate_mode == "api" and segment_format in ("rle", "instance_map")
    device = torch.device("cuda") if torch.cuda.is_available() else None

    def _to_dev(seg):
        if isinstance(seg, dict) and device is not None:
            return {k: v.to(device, non_blocking=True) for k, v in seg.items()}
        return seg

    wait_total = 0.0
    compute_total = 0.0
    decode_total = 0.0
    step_s = gpu_step_ms / 1e3
    for _ in range(batches):
        t0 = time.perf_counter()
        batch = next(it)        # blocked here iff workers can't keep up
        wait = time.perf_counter() - t0
        c0 = time.perf_counter()
        # Real main-process work: rebuild dense masks (+ H2D) before the step.
        if decode_masks:
            for ft in batch["all"].find_targets:
                decode_rle_masks(_to_dev(ft.segments), (image_size, image_size),
                                 device=device)
            if device is not None:
                torch.cuda.synchronize()
            decode_total += time.perf_counter() - c0
        # Emulate the GPU step. Busy-wait is closer to real compute than sleep
        # (sleep yields the CPU and flatters the loader).
        while time.perf_counter() - c0 < step_s:
            pass
        wait_total += wait
        compute_total += time.perf_counter() - c0

    wall = wait_total + compute_total
    starv = 100.0 * wait_total / wall if wall > 0 else 0.0
    eff_sps = (batches * batch_size) / wall
    print(f"  workers={num_workers} batch_size={batch_size} batches={batches} "
          f"segment_format={segment_format} collate={collate_mode}")
    if decode_masks:
        print(f"  trainer-side mask rebuild: {decode_total*1e3/batches:6.1f} ms/batch "
              f"(folded into compute)")
    print(f"  time waiting on loader : {wait_total:7.2f} s")
    print(f"  time 'computing'       : {compute_total:7.2f} s")
    print(f"  GPU starvation         : {starv:6.1f} %   "
          f"(<5% = pipeline keeps up; data is NOT the bottleneck)")
    print(f"  effective throughput   : {_fmt(eff_sps)} samples/s\n")
    verdict = ("PIPELINE KEEPS UP -- IO/decode is not the bottleneck at this "
               "step time." if starv < 5 else
               "DATA-BOUND -- workers can't feed this step time; add workers, "
               "cache decompressed, or move decode to GPU.")
    print(f"  VERDICT: {verdict}\n")


# =============================================================================

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="/data1/cellsam/compiled_zarr")
    p.add_argument("--split", default="train")
    p.add_argument("--image-size", type=int, default=1008,
                   help="Square target size; 1008 = source (no resize)")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--workers", default="0,4,8,16,32",
                   help="Comma-separated worker counts for the Layer 2 sweep")
    p.add_argument("--batches", type=int, default=50,
                   help="Timed batches per measurement")
    p.add_argument("--raw-reads", type=int, default=200,
                   help="Random reads for Layer 1")
    p.add_argument("--raw-passes", type=int, default=2)
    p.add_argument("--gpu-step-ms", type=float, default=150.0,
                   help="Simulated per-batch GPU step for Layer 3")
    p.add_argument("--starv-workers", type=int, default=16,
                   help="Worker count for the Layer 3 starvation sim")
    p.add_argument("--augment", action="store_true")
    p.add_argument("--segment-format", default="instance_map",
                   choices=["instance_map", "rle", "dense"],
                   help="Object segment representation emitted per sample")
    p.add_argument("--collate", default="api", choices=["api", "simple"],
                   help="'api' = real training collate (collate_fn_api_rle); "
                        "'simple' = lightweight pass-through")
    p.add_argument("--skip", default="",
                   help="Comma list of layers to skip: raw,sweep,starv")
    args = p.parse_args()

    skip = set(s.strip() for s in args.skip.split(",") if s.strip())
    worker_counts = [int(x) for x in args.workers.split(",")]

    print(f"\nCUDA available: {torch.cuda.is_available()} | "
          f"torch {torch.__version__}\n")

    if "raw" not in skip:
        bench_raw_zarr(args.data_dir, args.split, args.raw_reads, args.raw_passes)
    if "sweep" not in skip:
        bench_loader_sweep(args.data_dir, args.split, worker_counts,
                           args.batch_size, args.batches, args.augment,
                           args.image_size, args.segment_format, args.collate)
    if "starv" not in skip:
        bench_starvation(args.data_dir, args.split, args.starv_workers,
                         args.batch_size, args.batches, args.gpu_step_ms,
                         args.augment, args.image_size,
                         args.segment_format, args.collate)


if __name__ == "__main__":
    main()
