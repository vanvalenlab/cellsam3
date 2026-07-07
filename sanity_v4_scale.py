"""V4_LOADER_CHANGES.md §7 sanity: apparent cell diameter after the new
scale-normalize-then-jitter crop. Train should center ~48px (spread ~24-96);
val should sit tight at ~48px. Also checks the <=256 cap. Pure-crop path via
_cropped_sample (no model)."""
import numpy as np
from dataset_v3 import CellSAM3V3Dataset

DATA = "/data1/cellsam/compiled_v4_scaleinv"

def med_diam_and_count(mask):
    ids, counts = np.unique(mask[mask > 0], return_counts=True)
    if len(ids) == 0:
        return None, 0
    diam = 2.0 * np.sqrt(counts / np.pi)          # area-equiv diameter (px)
    return float(np.median(diam)), int(len(ids))

TARGET = 80

def run(split, **kw):
    ds = CellSAM3V3Dataset(DATA, split=split, apply_augmentation=False,
                           z_min=0.5, z_max=2.0, target_diam=TARGET,
                           cap=256, seed=123, **kw)
    n = len(ds)
    idxs = np.linspace(0, n - 1, min(300, n)).astype(int)
    diams, counts, over = [], [], 0
    for i in idxs:
        _, mask = ds._cropped_sample(int(i))
        d, c = med_diam_and_count(mask)
        if d is not None:
            diams.append(d); counts.append(c)
        if c > 256:
            over += 1
    diams = np.array(diams); counts = np.array(counts)
    p = np.percentile(diams, [5, 25, 50, 75, 95])
    print(f"\n[{split}] n={len(diams)} samples")
    print(f"  median apparent diam (px): p5={p[0]:.0f} p25={p[1]:.0f} "
          f"p50={p[2]:.0f} p75={p[3]:.0f} p95={p[4]:.0f}")
    print(f"  cells/crop: median={int(np.median(counts))} max={int(counts.max())} "
          f"| samples over cap: {over}")
    frac_ok = np.mean((diams >= 18) & (diams <= 120))
    print(f"  fraction with diam in [18,120]px: {frac_ok*100:.0f}%")
    return p[2], counts.max(), over

if __name__ == "__main__":
    tr_med, tr_max, tr_over = run("train", nuclear_dropout_p=0.4)
    va_med, va_max, va_over = run("val")
    print("\n=== VERDICT ===")
    ok = (0.75*TARGET <= tr_med <= 1.6*TARGET) and (0.85*TARGET <= va_med <= 1.15*TARGET) \
         and tr_max <= 256 and va_max <= 256
    print(f"target={TARGET}px | train median ({tr_med:.0f}), val tight (~{va_med:.0f}), "
          f"cap respected (train max {tr_max}, val max {va_max}): "
          f"{'PASS ✅' if ok else 'CHECK ⚠️'}")
