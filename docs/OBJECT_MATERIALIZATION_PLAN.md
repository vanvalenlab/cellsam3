# Plan: Fix Per-Object Mask Materialization Bottleneck

**Status:** proposed (2026-06-27 PST)
**Owner:** dataset pipeline
**Decisions locked:** RLE (pycocotools) representation; keep whole instance mask
(drop the "largest connected component only" behavior).

## Problem (measured)

`benchmark_dataloader.py` showed the zarr input pipeline is **not IO-bound** — it
is bound by per-sample object materialization:

| Layer | Result |
|---|---|
| Raw zarr read | 152 samples/s/core warm, 771 MB/s — fast |
| Full pipeline (1 proc) | **1.1 samples/s** (130x cliff) |
| Worker sweep | 6.8 (8w) → 15.5 (32w) → 17.9 (64w) **plateau**; **crash at 128w** |
| Starvation sim (150 ms step, 32w) | **22.6% GPU starvation → DATA-BOUND** |

**Root cause:** each `__getitem__` builds up to 256 dense `bool` masks of
1008x1008 = **260 MB/sample worst case**. One representation choice drives three
symptoms:

1. **CPU** — `extract_objects` is O(n_obj x H x W): a full-frame `(mask==id)`
   scan + `ndimage.label` + per-component full-frame `.sum()` per instance.
2. **IPC ceiling** — those 260 MB payloads are pickled worker→main, capping
   throughput ~18 samples/s regardless of worker count.
3. **fd/mmap exhaustion** — torch shares each mask tensor as a file descriptor;
   256 objects x 128 workers blows past the fd limit → the 128-worker crash
   (`/dev/shm` is 1 TB and was idle, so it is fd exhaustion, not bytes).

## What SAM3 actually consumes (verified in /opt/sam3)

- `Object.segment` is typed `Union[torch.Tensor, dict]` — **dense tensor OR RLE
  dict**.
- Our trainer uses `collate_fn_api(..., with_seg_masks=True)`
  (`accelerate_trainer.py:764`). That collator
  (`sam3/train/data/collator.py:280`) **appends `.segment` and stacks it as a
  dense tensor — it does NOT decode RLE.**
- SAM3's RLE path is a *separate* pre-collation transform,
  `InstanceToSemantic(use_rle=True)`, which `mask_utils.merge`s RLEs into one
  **semantic** target — not per-instance masks.
- Mask loss (`loss/loss_fns.py:679`) supports **point-sampled** targets
  (`num_sample_points`) as well as dense-at-target-size.

### Key consequence

The IPC cost is the **collated batch** shipped worker→main. If we emit RLE but
the collator (or a transform) re-densifies to 260 MB *before* that boundary, we
get the CPU win but **not** the IPC/fd win. Therefore dense materialization must
happen **after** the worker→main boundary (in the training step / on GPU).

## The approach (RLE + deferred densification)

Three coordinated changes:

1. **Dataset emits RLE** (`dataset_zarr.py`)
   - Replace dense `Object.segment` with a COCO RLE dict
     (`pycocotools.mask.encode`).
   - `bbox` ← `mask_utils.toBbox`, `area` ← `mask_utils.area` (both free, C).
   - **Keep whole mask** per instance id (no connected-component split) — also
     removes today's lossy "largest-blob-only" discard (~4.66% of instances,
     heavily SHSY5Y).
   - **Encode efficiently** to avoid re-introducing O(n_obj x H x W): use
     `ndimage.find_objects` for all bbox slices in one pass, encode each object
     from its bbox crop placed into a full-frame RLE. (See "Encode hot spot".)

2. **Compact collate** (new `collate_fn` or thin patch of `collate_fn_api`)
   - Keep `segments` as a **list of RLE dicts** (KB) through collation instead of
     stacking dense — preserves the IPC/fd win.
   - Carry image size so masks can be reconstructed later.

3. **Trainer-side decode** (`accelerate_trainer.py`)
   - Decode RLE → dense **on GPU, right before the loss** (`mask_utils.decode`
     is C; or decode on-device). Densify only the objects matched by the
     decoder, at the loss's target resolution — pair with point-sampled /
     low-res targets to densify even less.

### Simpler equivalent kept in reserve

Shipping the **uint16 instance map (2 MB)** + per-object boxes/areas, then
`mask == id` one-hot **on GPU**, is a strictly simpler way to honor the same
"defer densification past IPC" principle. Fall back to this if the RLE collate
surgery proves fiddly; it is the same idea with a flatter payload.

## Where native code (Rust/Numba) does and does not help

- **Does NOT help the ceiling.** The binding constraint is payload/IPC, a
  *representation* problem. RLE (C, via pycocotools) already solves it. Rust adds
  a maturin/PyO3 toolchain to the container and cross-platform wheels for no IPC
  gain.
- **The one legit compute hot spot:** producing per-object RLE from a label image
  in a single O(H x W) pass (vs O(n_obj x H x W)). If, after step 1, profiling
  shows encode is still hot, escalate **Numba `@njit(parallel=True)`** first
  (JIT, no toolchain, releases GIL) — a label-map→run-length kernel. Reach for
  Rust only if Numba cannot express it. Do not start here; vectorized
  `find_objects` + cropped encode likely suffices.

## Step-by-step

1. [x] `dataset_zarr.py`: added `segment_format="rle"` path
       (`extract_objects_rle`) — single-pass `bincount` (areas) + `find_objects`
       (bboxes) + reused-buffer `mask_utils.encode`; whole-mask, no CC split.
2. [x] Round-trip gate (`test_rle_segments.py`): 1539 objects, **0 pixel
       mismatches**; **16.4x** less CPU (46 vs 758 ms/sample); segment payload
       **~5300x** smaller (25 KB vs 130 MB/sample).
3. [x] Compact collate (`collate_fn_api_rle` in `dataset_zarr.py`): wraps the
       stock `collate_fn_api` with `with_seg_masks=False` (so `convert_my_tensors`
       never stacks/crashes on the RLE dicts), then re-attaches per-stage
       `segments` as a **list of RLE dicts** + a bool `is_valid_segment`, in the
       exact packing order the collator uses for boxes/object_ids. Gate
       (`test_rle_collate.py`): 571 objects/3 samples, order preserved, segment
       payload **0.048 MB vs 580 MB dense → ~12,100x** smaller. NOTE: with masks
       compact, the **float32 image tensor (12.2 MB/sample) is now the IPC
       floor** — consider shipping uint8 images + normalize on GPU for a further
       ~4x if the loader is still bound.
4. [x] Trainer-side decode (`decode_rle_masks` / `decode_rle_targets` in
       `dataset_zarr.py`, called in `accelerate_trainer.py` right after
       `back_convert`, both train + val sites). Decodes the RLE list →
       dense `(N_obj, H, W)` bool tensor on-device, past the DataLoader IPC
       boundary; **no-op (pass-through) for the legacy dense collate or `None`
       masks**. CONFIRMED the active loss (`CellSAM3Masks` → SAM3 `Masks`,
       `loss_clamped.yaml`) uses `num_sample_points=None` → **dense** branch, so
       all matched GT masks are densified per batch at target resolution.
       Round-trip is pixel-exact (0 mismatches in the gate). Decode is a single
       pycocotools C call per batch. NOTE: still TODO before the part-5
       benchmark — switch the trainer's `_setup_data` loader to the zarr dataset
       (`segment_format="rle"`) + `collate_fn_api_rle` so this path actually
       fires; today the decode call is a safe no-op on the `.npy` dense loader.
       Optionally set `num_sample_points` to shrink densification further.
5. [x] **Re-benchmarked** (`benchmark_dataloader.py`, now with
       `--segment-format rle --collate api` driving the real training pipeline +
       trainer-side decode folded into the Layer-3 step). Wired into the trainer
       via `use_zarr` / `segment_format` config (`accelerate_trainer._setup_data`).
       Results vs the old dense pipeline:
       - **Loader bottleneck SOLVED.** Single-process 1.1 → **~12 samples/s**;
         8 workers ~73/s (clean run) — far past the old ~18/s plateau.
       - **128 workers no longer crash** (no per-object tensors → no fd
         exhaustion). Gate met.
       - **Layer-3 starvation 0.2%** at a 150 ms step (was 22.6% DATA-BOUND).
       - **NEW bottleneck surfaced — trainer-side CPU decode.** RLE→dense via
         `mask_utils.decode` is **~150-260 ms/sample** (143 decode + 76
         transpose/contig + 29 `.to(bool)` + 12 H2D @ ~83 obj/sample), now the
         dominant *serial main-process* cost. The IPC win is real, but the
         densification cost just moved (off the workers, onto the main loop).
6. [x] **GPU one-hot from the instance map** (`segment_format="instance_map"`).
       Dataset ships the int32 instance map (~4 MB/sample) + per-object pixel ids
       via `extract_objects_meta` (no per-object encode at all — even lighter than
       the RLE worker cost); `collate_fn_api_onehot` bundles
       `{instance_maps, image_idx, pixel_ids}` (a dict of tensors) onto
       `find_targets.segments`. `copy_data_to_device` recurses into that dict and
       moves it to GPU, then `onehot_masks_from_instance_map`
       (`instance_map == pixel_id`, per source image) rebuilds dense
       `(N,H,W)` on-device. Wired into the trainer (default
       `segment_format="instance_map"`). Gate (`test_onehot_collate.py`): 571
       objs, **0 mismatches** vs both the RLE-decode reference and the RLE collate.
       Re-benchmark (Layer-3, batch 2, 8 workers, 150 ms step): rebuild
       **104 ms/batch (~52 ms/sample) vs RLE 916 ms/batch — ~9x**; effective
       throughput **8.1 vs 2.2 samples/s**; starvation 0.6%. (Per-sample varies
       with object density; the ~18 ms/sample micro-profile was 83 obj/sample.)
       `decode_rle_masks` keeps the RLE branch as the correctness reference /
       fallback. Remaining serial cost (~52 ms/sample) is the irreducible GT
       densification for the dense loss branch — shrink further with
       `num_sample_points` (point loss) if needed.
7. [ ] If extraction is ever the hot spot again: Numba single-pass kernel (only
       then). At `extract_objects_meta` cost (bincount + find_objects, no encode),
       almost certainly unnecessary.

## Validation gates

- Correctness: decoded RLE == original masks; object counts/areas/boxes match
  within tolerance; training loss curve sane vs the dense baseline on a small run.
- Performance: Layer 3 starvation <5%; no fd crash at high worker counts;
  per-sample pipeline time within ~2x of raw-zarr decode.

## Open items

- Confirm whether the active training config sets `num_sample_points` (point
  loss) — if so, target densification is tiny and the trainer-side decode is
  cheap.
- `dataset.py` (the .npy loader) has the same cost hidden behind batch size;
  decide whether to backport the RLE path or leave it as the legacy loader.
