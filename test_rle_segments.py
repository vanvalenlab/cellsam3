"""
Step-1 gate: verify the RLE segment path in dataset_zarr.py.

Checks, on real masks read straight from the zarr (no resize / no aug):
  1. CORRECTNESS  -- each RLE decodes pixel-exact to the original instance id's
     mask (whole mask, blobs included); area and bbox are consistent.
  2. CPU          -- extract_objects_rle vs extract_objects wall time.
  3. PAYLOAD      -- pickled size of RLE objects vs dense objects (the IPC cost).

Run in container:
  apptainer exec --bind /resnick/scratch/vanvalen/data/cellsam:/data1/cellsam \
    --bind $PWD:$PWD --env PYTHONPATH=$PWD/.devdeps:$PWD \
    cellsam3_b300.sif python test_rle_segments.py
"""
import pickle
import time

import numpy as np
import zarr
import pycocotools.mask as mask_utils

from dataset_zarr import extract_objects, extract_objects_rle

DATA = "/data1/cellsam/compiled_zarr/combined_train.zarr"
MIN_AREA = 100
MAX_OBJ = 256
N_SAMPLES = 12


def main() -> None:
    g = zarr.open_group(DATA, mode="r")
    masks = g["masks"]
    rng = np.random.default_rng(0)
    idxs = sorted(set(rng.integers(0, masks.shape[0], N_SAMPLES).tolist()))

    all_ok = True
    rle_time = dense_time = 0.0
    rle_bytes = dense_bytes = 0
    total_objs = 0
    total_mismatch = 0

    for i in idxs:
        m = np.asarray(masks[i]).astype(np.int32)

        t0 = time.perf_counter()
        rle_objs = extract_objects_rle(m, MIN_AREA, MAX_OBJ)
        rle_time += time.perf_counter() - t0

        t0 = time.perf_counter()
        dense_objs = extract_objects(m, MIN_AREA, MAX_OBJ)
        dense_time += time.perf_counter() - t0

        # --- correctness: decode each RLE, compare to whole-id mask ---
        mism = 0
        for bbox, rle, area, oid in rle_objs:
            dec = mask_utils.decode(rle).astype(bool)
            orig = (m == oid)
            if not np.array_equal(dec, orig):
                mism += 1
            # area consistency (RLE area == #pixels of that id)
            assert abs(float(mask_utils.area(rle)) - int(orig.sum())) < 1.0, \
                f"area mismatch id {oid}"
            # bbox sanity: normalized, ordered, within [0,1]
            x1, y1, x2, y2 = bbox
            assert 0.0 <= x1 <= x2 <= 1.0 and 0.0 <= y1 <= y2 <= 1.0, \
                f"bad bbox {bbox} id {oid}"
        total_mismatch += mism
        total_objs += len(rle_objs)
        all_ok = all_ok and mism == 0

        # --- payload: pickled segment bytes (what crosses the worker boundary) ---
        rle_bytes += sum(len(pickle.dumps(rle, protocol=pickle.HIGHEST_PROTOCOL))
                         for _, rle, _, _ in rle_objs)
        # dense equivalent = whole-id bool masks for the same ids
        ids = [oid for _, _, _, oid in rle_objs]
        dense_bytes += sum((m == oid).astype(bool).nbytes for oid in ids)

        print(f"sample {i:>5}: rle_objs={len(rle_objs):>3} dense_objs={len(dense_objs):>3} "
              f"mismatch={mism}")

    print("\n" + "=" * 64)
    print(f"CORRECTNESS : {total_objs} objects, {total_mismatch} pixel mismatches -> "
          f"{'PASS' if all_ok else 'FAIL'}")
    print(f"CPU TIME    : rle={rle_time*1e3/len(idxs):.1f} ms/sample  "
          f"dense={dense_time*1e3/len(idxs):.1f} ms/sample  "
          f"speedup x{dense_time/max(rle_time,1e-9):.1f}")
    print(f"PAYLOAD     : rle={rle_bytes/1e6:.2f} MB  dense={dense_bytes/1e6:.2f} MB  "
          f"reduction x{dense_bytes/max(rle_bytes,1):.0f}")
    print("=" * 64)
    if not all_ok:
        raise SystemExit("RLE round-trip FAILED")
    print("Step-1 gate passed.")


if __name__ == "__main__":
    main()
