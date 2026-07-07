# CellSAM3 Loader Changes for the v4 Dataset

Target repo: `~/libraries/cellsam3`. This is the loader-side companion to
`V3_BUILD_PLAN.md`. It specifies the changes needed to train on the **v4** dataset with a
**scale-normalize-then-jitter** strategy that keeps every cell in a SAM-friendly apparent-size
range.

Status: spec finalized 2026-07-03. Not yet implemented in cellsam3.

---

## 0. Why (the problem this fixes)

The v3/v4 corpus is stored at **native resolution** and native cell size spans ~11×
(equiv-diameter 13–143 px). The original loader plan drew a zoom (0.25–4×) *around native*.
Because native size varies so widely, the zoom-out tail produced tiny cells:

- **62% of v4 train samples have native median diameter < 24 px.**
- A 0.5× draw on those → sub-12 px cells.

SAM-family encoders tile the image into ~16 px patches, so sub-~24 px objects span barely one
patch and segment poorly. Pure scale-*invariance* from native therefore feeds the model a large
fraction of un-segmentable frames.

**Fix:** normalize each sample to a common baseline apparent size, *then* jitter around it. The
model still learns scale invariance (via the jitter) but never sees a cell below the SAM floor.

---

## 1. Scale strategy (the core change)

Per sample, in the crop transform:

```
baseline_scale = TARGET_DIAM / sample_diam        # from manifest column `scale48`
jitter         ~ LogUniform(0.5, 2.0)             # per __getitem__, fresh each draw
zoom           = baseline_scale * jitter
```

Constants (locked):

| name | value | meaning |
|---|---|---|
| `TARGET_DIAM` | **48 px** | median cell equiv-diameter after normalization |
| jitter range | **0.5–2.0×** | log-uniform, drawn per sample per epoch |
| apparent diam range | **24–96 px** | 0.5·48 … 2·48 — the actual range the model sees |
| thickness floor | **8 px** | hard per-dataset zoom-out clamp (see §2 step 3) |

`sample_diam` and the precomputed `scale48 = 48 / sample_diam` are **columns in the v4
manifest** (see §4) — no need to recompute from the mask at train time.

Per-sample (not per-dataset) normalization is used: it adapts to within-dataset size variation
(important for heterogeneous sets like `cellpose`) and reduces to per-dataset for uniform sets
like TissueNet.

Per-dataset median diameters for intuition (full range; `scale48` ≈ 48/diam):

```
smallest: 2b_fluorescence 13.3px (×3.6)  tissuenet_wc 21.8 (×2.2)  microglia_wc 20.9 (×2.3)
mid:      cellpose 30.8 (×1.6)  YeaZ 48.4 (×0.99)
largest:  MSK_macrophage 87 (×0.55)  murphy 101 (×0.47)  mCellSeg 129 (×0.37)
```

Note: heavy upscale of the smallest sets (e.g. ×3.6) is interpolation, not new detail — an
inherent source-resolution limit, acceptable and bounded (worst ~×3.6 at jitter=1).

---

## 2. Count-aware random-resized-crop (replaces affine scale/translate in CellAugmentation)

Per `__getitem__`:

1. **Draw zoom** `= scale48 * LogUniform(0.5, 2.0)`.
2. **Crop window** of side `crop_side = round(1008 / zoom)` at a random location in the native
   image. `zoom>1` → window < 1008 (zoom in); `zoom<1` → window > 1008 (zoom out; pad).
3. **Thickness-floor clamp**: cap the zoom-*out* so `sample_thick * zoom >= 8` px, i.e.
   `zoom >= 8 / sample_thick` (manifest `thick`). Protects thin/elongated morphologies
   (bacteria, ramified microglia, neurites) from vanishing on zoom-out.
4. **Count cap**: count cell centroids inside the window in O(1) via a summed-area table built
   once per sample from the precomputed `centroids` (in the npz). If `> 256`, shrink the window
   (increase zoom) and retry. This is the detection-cap guard (384 queries → 256 safe).
5. **Resize** crop → **1008×1008**: bilinear for the image, **nearest** for the mask; relabel
   contiguous 1..N.
6. **Edge cells**: keep a cell iff its **centroid** is inside the window; drop partials; then
   `min_mask_area` filter (existing `min_mask_area=100`, applied post-resize).
7. Sparse frames that cannot reach 256 are fine — zoom-out uses downscale-and-pad (center-pad,
   not corner-offset).

This single transform simultaneously provides: baseline scale normalization, scale-jitter
augmentation, the ≤256 cap, and translation augmentation. It **replaces** the current
`CellAugmentation` affine `scale=±20% / translate=±10%` (dataset.py ~L67–226).

---

## 3. Asymmetric nuclear-channel dropout

Keep the rest of `CellAugmentation` (rotation ±180°, flips, per-channel brightness/contrast/
gamma/blur/noise) but change channel dropout to be **asymmetric**:

- Randomly (p ≈ 0.3–0.5) zero **only the nuclear/auxiliary channel** (slot 0), never the channel
  the label depends on (the whole-cell marker in slot 2, or the nuclear channel for a nuclear
  task's primary).
- Rationale: dropping the label's *primary* channel creates impossible examples. Dropping the
  auxiliary channel teaches single-channel robustness. See `V3_BUILD_PLAN.md`.
- **No channel shuffle** — the pipeline fixes semantic slots `[0 other/nuclear, 1 -, 2 wholecell]`;
  shuffling discards a useful prior.

Channel layout reminder (v4 corpus standard): nuclear → slot 0/1, whole-cell marker → slot 2.
Single-marker sets (e.g. `microglia_wholecell`, `mCellSeg`) are `[0, 0, marker]`.

---

## 4. Dataset reader: `CellSAM3DatasetV3` (new class)

The current `CellSAM3Dataset` (dataset.py ~L232–493) reads **stacked `.npy`** from
`compiled_v6`. v4 is **ragged per-sample npz + manifest CSV**, so add a new reader:

**v4 location (HPC):** `/resnick/scratch/vanvalen/data/cellsam/compiled_v4_scaleinv/`

```
<split>/<idx:06d>.npz     keys:
    img        uint8   (3, H, W)     native, CLAHE baked, channels in standard slots
    mask       uint16  (H, W)        instance IDs 1..N, 0=bg
    centroids  float32 (N, 2)        [row, col] — for the O(1) count-aware crop
manifest_<split>.csv      cols:
    idx, dataset, label_type, cell_count, thick, native_h, native_w, diam, scale48
stats.csv                 per-(split,dataset) summary
```

`__getitem__`:
1. read one npz (`img`, `mask`, `centroids`) + manifest row (`diam`/`scale48`, `thick`,
   `label_type`, `dataset`).
2. apply the count-aware crop (§2) → 1008×1008, ≤256 cells.
3. apply augmentation (§3).
4. normalize image to `[-1, 1]` (as current loader).
5. emit the SAM3 `Datapoint` (same structure the current `__getitem__` returns, L408–492).

Counts: train 9,926 / val 1,290 / test 1,388 across 48 datasets.

---

## 5. Class-balancing sampler

Add a `WeightedRandomSampler` on `manifest.dataset` (currently none). TissueNet is ~5,150 of
9,926 train samples (52%); without weighting it dominates. Weight so the rarer morphologies
(microglia_wholecell 500, bbbc030, MSK_macrophage, mCellSeg) are not drowned — e.g. inverse-
frequency with a floor, or a sqrt-tempered inverse frequency. Tune empirically; log the
effective per-dataset sampling rate.

---

## 6. Config changes (`configs/*.yaml`, `TrainingConfig` accelerate_trainer.py ~L56–147)

- Point the data dir at `.../compiled_v4_scaleinv` (was `compiled_v6`).
- Use the new `CellSAM3DatasetV3` reader.
- Keep `image_size=(1008,1008)`, `max_objects_per_image=256`, `min_mask_area=100`.
- Bump `num_queries` 200 → **384** (matches the 256-cell cap headroom; see
  `configs/tissuenet_256ep.yaml`).
- Add sampler + scale-strategy constants (`TARGET_DIAM=48`, `jitter=(0.5,2.0)`,
  `thick_floor=8`).

---

## 7. Implementation checklist

- [ ] `CellSAM3DatasetV3` (npz + manifest reader) alongside the existing class.
- [ ] Count-aware resized-crop transform (§2), incl. centroid summed-area table + thickness-floor
      clamp + 256 retry loop.
- [ ] Swap affine scale/translate → the crop transform in `CellAugmentation`.
- [ ] Asymmetric nuclear-channel dropout (§3); drop channel shuffle.
- [ ] `WeightedRandomSampler` on `dataset` (§5).
- [ ] Config → v4 dir, `num_queries=384`, new reader, scale constants.
- [ ] Sanity: dump a batch, assert apparent diam ∈ ~[24,96] px, ≤256 cells, ≥8 px thickness.

---

## Open items / watch

- **Inference scale**: normalization needs an apparent-size estimate at inference. Users provide
  the tile/scale (already accepted); jitter (0.5–2×) makes the model tolerant to estimate error.
- **CLAHE is baked at native then loader-rescaled** — its tile grid scale shifts post-crop.
  Judged benign (adds CLAHE-scale diversity); monitor.
- **Double interpolation** on tiny-native sets (2b_* 13 px, ~×3.6 upscale) — inherent source
  limit, not fixable in the loader.
