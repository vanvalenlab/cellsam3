# CellSAM Dataset v3 — Build Plan (finalized)

Status: design finalized 2026-07-02. Supersedes the v2 build (`compiled_zarr_256_v2`),
which remains the working dataset until v3 is validated.

## Objective

Enable a **scale-invariant** training strategy (Cellpose-SAM style) instead of v2's
fixed-canvas scale-*normalization*, while respecting the segmentation model's
**detection cap** (384 max object queries → **256 cells/frame is the safe ceiling**)
and a **1008×1008 model input**.

The core inversion vs v2: compile does *minimal* work (native-resolution storage +
CLAHE), and the **training loader owns scale, cropping, cap-enforcement, and all
augmentation**.

## Key decisions (locked)

| Topic | Decision | Rationale |
|---|---|---|
| Strategy | Scale **invariance** via train-time augmentation | Cellpose-SAM approach; removes reliance on an accurate inference diameter |
| Storage scale | **Native resolution, no compile-time rescale** | The loader sets final apparent scale via crop→resize; pre-rescaling only compounds interpolation and can't add detail |
| Size metric (analysis) | equiv-area diameter (primary) + **DT-thickness floor** for elongated cells | Diameter lies for neurites/rods; thickness protects thin processes. NN-spacing = density only, not size |
| Model input | **1008×1008** | Given |
| Detection cap | **≤256 cells per output frame** (384 queries, 256 safe) | Model constraint; enforced per-crop in the loader |
| CLAHE | **Kept at compile**, per existing `to_clahe` flags | TissueNet source is already CLAHE'd; CLAHE-everything keeps the corpus uniform. Moving CLAHE to loader would need a raw TissueNet re-source for modest benefit |
| Image dtype | **uint8** | CLAHE collapses bit depth at compile, so uint8 loses nothing |
| Compile-time tiling + 256 cap | **Dropped** | Replaced by loader count-aware crop |
| Channel handling | Fixed semantic layout; **no channel shuffle** | Pipeline controls channel assignment; shuffle discards a useful prior |
| Channel dropout | **Asymmetric nuclear-only dropout** (p≈0.3–0.5) | Drop only the auxiliary channel (nuclear for WC); never the channel the label depends on. Teaches single-channel robustness without impossible examples |

## Phase 1 findings (size + density survey)

Full table: `/data1/cellsam/phase1_rescale.csv` (48 datasets, cpm15 + akoya excluded).

> **bbbc020 dropped (2026-07-02):** QC of the native masks showed bbbc020's source
> annotation is **partial** — ~30–50% of visible macrophages are unlabeled
> (29/24/27 annotated vs ~44/35/29 nuclei per frame), which would train the model
> to treat real cells as background. Not a loader issue (the compile preserves
> source cells; the loader keeps every annotated cell touching a crop). Corpus
> **rebuilt without bbbc020 (2026-07-02) → 47 datasets** (train 9426 / val 1165 /
> test 1388); loader re-validated (10/10 tests, smoke, sampler rebalanced) with no
> code change (manifest-driven; sqrt-tempered weights recompute automatically).

- **Native cell size spans ~11×** (equiv-diameter 13→143 px); **density spans ~140×**
  (9→1300 cells per 1008 window at native resolution).
- **~28 datasets are at/under the 256 cap natively** (`crop_for_256 > 1`) — many with
  headroom to zoom out (bbbc030 5.3×, MSK_macrophage 4.9×).
- **~19 are over the cap** (`crop_for_256 < 1`) — must be cropped/zoomed in:
  SKOV3 (0.97) → **TissueNet (0.44, densest)**.
- **Elongated sets** (diam/thick > 1.7): SHSY5Y, bact_fluor, bact_phase, 2c_e_coli,
  2d_1_SplineDist, 2d_2_b_subtilis, s2_stardist, MSK_macrophage_cyto. These need the
  thickness floor so zoom-out doesn't drop process width below ~8 px.

Conclusion: no single storage scale works → per-image adaptation in the loader.

## Compile spec — `build_dataset_v3_scaleinv.py` (implemented)

> NB: the old `build_tiled_dataset_v3.py` (Dec 2025) is an unrelated stale file — a
> faster-tiling v2 variant. v3 uses the new `build_dataset_v3_scaleinv.py`.

Per sample:
1. Load **native** raw-normalized image + instance mask.
2. Channel placement (reused from `data_utils.compile_dataset`) + **CLAHE per
   `to_clahe` flag** at native resolution (True for all except the already-CLAHE'd
   TissueNet).
3. Image → **uint8**; mask → **uint16, relabeled contiguous 1..N** (0=bg).
4. Precompute per-sample **centroids** + **cell_count** (drives the loader's O(1)
   count-aware cropping via an integral image) and **median DT thickness** (→ the
   per-dataset zoom-out floor).
5. Store **at native resolution** — no rescale, no fixed-1008 squash, no tiling, no cap.

### Storage layout (ragged / per-sample) — LOCKED

Native images are variable-size (256–1608 px, and variable *within* some datasets), so
storage is **per-sample npz + a per-split manifest CSV** (a single stacked array is
impossible; a zarr group of ~25k member arrays is slow to open):

```
/data1/cellsam/compiled_v3_scaleinv/
  <split>/<idx:06d>.npz     keys: img (uint8 3,H,W), mask (uint16 H,W), centroids (float32 N,2)
  manifest_<split>.csv      cols: idx, dataset, label_type, cell_count, thick, native_h, native_w
  stats.csv                 per-(split,dataset) summary: samples, median_thick
```

The loader reads one npz per `__getitem__`; the manifest drives the WeightedRandomSampler
and the per-dataset zoom-out floor (`z_min = 8 / thick`). Centroids live in the npz for
the integral-image count-aware crop.

## Loader spec (IMPLEMENTED — `dataset_v3.py` in this repo)

> Status 2026-07-02: built as `CellSAM3V3Dataset` in `dataset_v3.py`, wired into
> `accelerate_trainer._setup_data` behind `use_v3: true` (config
> `configs/cellsam3_b300_v3.yaml`). Reuses the zarr object back-end
> (`extract_objects_meta` → `collate_fn_api_onehot` → GPU one-hot), so the
> loss path is unchanged. Tests: `tests/test_v3_loader.py` (7/7),
> `smoke_v3_loader.py` (multi-worker DataLoader → collate → decode, cap held).
> Notes: centroids are stored `(y, x)`; **every cell intersecting the crop is
> kept** (no partial dropping — revised 2026-07-02, see loader spec) so the cap is
> enforced on the true object count (`count_ids_in_window`); val is a deterministic
> centered zoom=1 crop, cap-enforced by a deterministic centered zoom-in, and its
> post-crop GT is exposed to metrics via `V3ValMaskView`/`V3ValImageView`.

Per training sample:
1. **Sample** an image (WeightedRandomSampler on `dataset_label` for class balance).
2. **Count-aware random-resized-crop** (scale aug + cap in one step):
   - Draw a zoom from the invariance range (≈0.25–4×), clamped per-dataset so an
     elongated set's thickness stays ≥ ~8 px on the zoom-out end.
   - `crop_side = 1008 / zoom`; pick a random location.
   - Count cells in the window in O(1) via the precomputed centroid **integral image**;
     if > 256, shrink the window (zoom in more) and retry.
   - Resize crop → **1008** (bilinear image / **nearest** mask), relabel.
   - Edge cells: **keep EVERY cell that intersects the window** (border-truncated
     included) so visible cell pixels never become background. *(Revised
     2026-07-02 from the original "keep if centroid in-window, drop partials" —
     that discarded cells up to 50% in-frame, creating false-negative background.
     Consequence: the cap is enforced on the true object count, not centroid
     count.)* `min_mask_area` still removes sub-100px final fragments.
   - Sparse images that can't reach 256: allowed; zoom-out uses downscale-and-pad.
   - **Empty-crop guard** (`min_cells`, default 1): resample the crop if it holds
     zero surviving objects — either a zoom-in landing on background or a zoom-out
     shrinking all cells below `min_area`. A last-resort crop is anchored on a
     random cell and zoomed in until it clears `min_area`; geometric augmentation
     that would empty a frame is reverted. Net: **a train crop is never
     all-background when the source frame has any cell** (best-effort count for
     genuinely sparse frames).
3. **Augment** (post-CLAHE, since CLAHE is baked):
   - Geometric: rotation −180°→+180°, flips.
   - Degradation: isotropic + anisotropic Gaussian blur, Poisson/shot noise,
     down/upsample.
   - Mild brightness/contrast/gamma (gentle — data is already CLAHE'd).
   - **Asymmetric nuclear-channel dropout** (p≈0.3–0.5): zero the auxiliary (nuclear)
     channel for WC tasks; never the primary channel.
4. Output: `1008×1008`, ≤256 cells, instance mask.

## What changes vs v2

| | v2 (`compiled_zarr_256_v2`) | v3 |
|---|---|---|
| Storage scale | Aspect-preserve → fixed 1008² | **Native**, per-sample |
| Cell density | Tiled to ≤256 at compile | **Loader** count-aware crop to ≤256 |
| Scale aug | none (scale-normalized) | **Count-aware crop = 0.25–4× invariance** |
| CLAHE | compile (per flags) | compile (per flags) — unchanged |
| Compile complexity | tiling + cap + resize | **CLAHE + store native** only |
| LiveCell / bact_fluor / cpm15 | good-only / fixed / removed | inherited (same sources) |

## Open implementation decisions

1. ~~Storage container~~ — **RESOLVED: per-sample npz + manifest CSV** (see Storage layout).
2. **Scale-aug range + zoom-out floor** per dataset — `z_min = 8 / thick` from the manifest;
   thin sets (bacteria thick ≈8.5 → z_min ≈0.94 = ~no zoom-out) vs thick sets (ep_microscopy
   → z_min ≈0.4). Loader clamps the zoom-out end per dataset.
3. **Centroid integral-image** — centroids precomputed at compile (in the npz); the loader
   builds the summed-area table once per sample (cache).
4. **Sampler weights** — re-tune for the new density distribution; ensure the sparse/large-cell
   anchors (bbbc030, MSK_macrophage, mCellSeg, bbbc020) aren't drowned by TissueNet (54%).

## Risks / watch-items

- **Double interpolation** on tiny-native datasets (s2_stardist 256 px, dsb_fixed 256 px):
  zoom-in requires large upscale regardless of storage — inherent source limit, not fixable.
- **Cap vs zoom-out conflict** on dense sets (TissueNet): they can only zoom *in*; the
  reject-shrink loop handles this but they'll rarely contribute low-zoom frames.
- **CLAHE frozen at native, then loader-rescaled**: CLAHE is scale-dependent (tile grid);
  post-crop rescale shifts its effective tile scale. Judged benign (adds CLAHE-scale
  diversity), but monitor.

## Rollout

1. Compute per-dataset metadata (Phase 1 ✓) + zoom-out floors.
2. Write `build_dataset_v3_scaleinv.py` ✓; build to `/data1/cellsam/compiled_v3_scaleinv` ✓
   (9442 train / 1167 val / 1390 test on the cluster).
3. Validate: per-dataset sample QC, centroid/count correctness, loader crop QC.
   ✓ loader crop QC (tests/test_v3_loader.py, smoke_v3_loader.py); centroids
   verified `(y,x)` + counts match manifest. Full per-dataset visual QC still TODO.
4. Write the loader ✓ (`dataset_v3.py`) + trainer wiring ✓ (`use_v3`,
   sqrt-tempered class balancing on). Keep v2 as the working set until a v3
   training run is proven.
