"""Scale-normalize-then-jitter crop geometry (docs/design/V4_LOADER_CHANGES.md).

The baseline zoom is `scale48` (= 48/diam, normalizing cells to a 48px target diameter),
multiplied by a log-uniform jitter. Zoom-out is clamped so thin cells keep >= 8px of process
width; if a window would exceed the query cap it zooms in until it fits.

Split out of `dataset_scaleinv.py` so it can be tested without constructing a Dataset —
tests/test_scaleinv_loader.py exercises these directly.
"""

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np




# =============================================================================
# Crop geometry (pure functions, shared by train + val so val is reproducible)
# =============================================================================

# Scale-normalize-then-jitter (V4_LOADER_CHANGES.md). Per-sample zoom =
# scale48 * LogUniform(GLOBAL_Z_MIN, GLOBAL_Z_MAX), where scale48 = 48/diam
# (precomputed in the manifest) normalizes cells to a 48px target diameter.
# GLOBAL_Z_MIN/MAX are the JITTER multipliers around that baseline, NOT absolute
# zoom bounds: 0.5-2.0 keeps apparent diameter in ~[24, 96]px (>= SAM patch floor).
GLOBAL_Z_MIN = 0.5           # jitter low  -> ~24px apparent diameter
GLOBAL_Z_MAX = 2.0           # jitter high -> ~96px apparent diameter
THICK_FLOOR_PX = 8.0         # keep >= this many px of process width on zoom-out
MIN_CROP_SIDE = 64           # never crop below this many native px
MAX_CROP_RETRIES = 16        # cap-enforcement shrink iterations
MAX_EMPTY_RETRIES = 8        # resamples to avoid an all-background (empty) crop


def count_in_window(cy: np.ndarray, cx: np.ndarray,
                    y0: float, x0: float, side: float) -> int:
    """Number of centroids whose (y, x) falls in [y0, y0+side) x [x0, x0+side).

    O(N) over the stored centroids. No longer used for cap enforcement (we keep
    ALL cells that intersect the window, not just centroid-in ones), but retained
    as a cheap density probe / for tests.
    """
    return int(np.count_nonzero(
        (cy >= y0) & (cy < y0 + side) & (cx >= x0) & (cx < x0 + side)
    ))


def count_ids_in_window(mask: np.ndarray, y0: int, x0: int, side: int,
                        H: int, W: int) -> int:
    """Number of DISTINCT cell ids that have >=1 pixel in the window.

    This is the true post-crop object count (we keep every cell intersecting the
    window, including border-truncated ones), so the 256 cap is enforced on this
    rather than on centroid-in-window count. Windows may extend past the frame
    (padding) -- only the in-frame overlap can contain ids. O(window px) via a
    bincount; a few candidate windows are tested per sample.
    """
    iy0, ix0 = max(0, y0), max(0, x0)
    iy1, ix1 = min(H, y0 + side), min(W, x0 + side)
    if iy1 <= iy0 or ix1 <= ix0:
        return 0
    sub = mask[iy0:iy1, ix0:ix1]
    mx = int(sub.max())
    if mx == 0:
        return 0
    return int(np.count_nonzero(np.bincount(sub.reshape(-1), minlength=mx + 1)[1:]))


def survivors_in_window(mask: np.ndarray, y0: int, x0: int, side: int,
                        H: int, W: int, scale: float, min_area: int) -> int:
    """Number of cells that survive as OBJECTS: in-window and final area >= min_area.

    A cell's final (post-resize) area is ``in_window_px * scale**2`` where
    ``scale = out_size / side``. This matches ``min_mask_area`` applied by
    ``extract_objects_meta`` on the resized mask, so it counts exactly the cells
    that will become training objects -- unlike :func:`count_ids_in_window`, which
    counts every intersecting cell (a heavily zoomed-out cell may intersect yet
    fall below ``min_area`` and be dropped).
    """
    iy0, ix0 = max(0, y0), max(0, x0)
    iy1, ix1 = min(H, y0 + side), min(W, x0 + side)
    if iy1 <= iy0 or ix1 <= ix0:
        return 0
    sub = mask[iy0:iy1, ix0:ix1]
    mx = int(sub.max())
    if mx == 0:
        return 0
    thr_px = max(1, int(np.ceil(min_area / (scale * scale))))  # native px -> final >= min_area
    counts = np.bincount(sub.reshape(-1), minlength=mx + 1)
    counts[0] = 0
    return int(np.count_nonzero(counts >= thr_px))


def _has_object(mask: np.ndarray, min_area: int) -> bool:
    """True if the mask has at least one cell with >= ``min_area`` pixels."""
    if mask.size == 0:
        return False
    mx = int(mask.max())
    if mx == 0:
        return False
    counts = np.bincount(mask.reshape(-1), minlength=mx + 1)
    counts[0] = 0
    return bool((counts >= min_area).any())


def _place_and_cap(mask: np.ndarray, cy: np.ndarray, cx: np.ndarray,
                   H: int, W: int, z0: float, rng: np.random.Generator,
                   out_size: int, cap: int, anchor: Optional[int] = None,
                   ) -> Tuple[int, int, int, int]:
    """Place a window at zoom ``z0`` and zoom in until <= cap cells intersect it.

    Returns ``(side, y0, x0, n)`` where ``n`` is the true object count (cells
    intersecting the window). If ``anchor`` is given, the window is centered on
    that cell (guarantees the cell stays in-window through the cap shrink);
    otherwise the location is random. Terminates because the count is
    non-increasing as the window shrinks.
    """
    z = z0
    for _ in range(MAX_CROP_RETRIES):
        side = int(max(MIN_CROP_SIDE, round(out_size / z)))
        if anchor is None:
            # TRANSLATION MUST HAPPEN IN BOTH BRANCHES.  (Fixed 2026-07-13.)
            #
            # `side <= H` -> the window fits inside the frame, so a random y0 slides it around:
            # translation, as intended.
            #
            # `side > H`  -> the window is BIGGER than the frame (a zoomed-OUT crop), so the image
            # sits inside a padded canvas. The old code hard-centered it: `-((side - H) // 2)`,
            # a CONSTANT. Zero translation, every epoch, forever -- on 12.2% of train samples,
            # while `crop.py` documents itself as "the single source of translation". Those frames
            # were shown at one fixed offset for the entire run.
            #
            # There is no reason to center: any y0 in [-(side - H), 0] keeps the whole image inside
            # the window and just changes WHERE it sits in the padding. So jitter it. Same amount of
            # content, same zoom, real translation.
            y0 = (int(rng.integers(0, H - side + 1)) if side <= H
                  else int(rng.integers(-(side - H), 1)))
            x0 = (int(rng.integers(0, W - side + 1)) if side <= W
                  else int(rng.integers(-(side - W), 1)))
        else:
            y0 = int(round(cy[anchor] - side / 2))
            x0 = int(round(cx[anchor] - side / 2))
        n = count_ids_in_window(mask, y0, x0, side, H, W)
        if n <= cap:
            return side, y0, x0, n
        z *= 1.4  # zoom in and retry

    # Cap still not met: shrink centered on a cell until it is.
    N = len(cy)
    if N == 0:
        side = min(out_size, H, W)
        return side, (H - side) // 2, (W - side) // 2, 0
    a = anchor if anchor is not None else int(rng.integers(0, N))
    side = int(max(MIN_CROP_SIDE, round(out_size / z)))
    for _ in range(MAX_CROP_RETRIES):
        y0 = int(round(cy[a] - side / 2))
        x0 = int(round(cx[a] - side / 2))
        n = count_ids_in_window(mask, y0, x0, side, H, W)
        if n <= cap or side <= MIN_CROP_SIDE:
            return side, y0, x0, n
        side = max(MIN_CROP_SIDE, int(side * 0.8))
    y0, x0 = int(round(cy[a] - side / 2)), int(round(cx[a] - side / 2))
    return side, y0, x0, count_ids_in_window(mask, y0, x0, side, H, W)


def choose_train_crop(mask: np.ndarray, cy: np.ndarray, cx: np.ndarray,
                      H: int, W: int, thick: float, scale48: float,
                      rng: np.random.Generator,
                      out_size: int = 1008, cap: int = 256,
                      z_min: float = GLOBAL_Z_MIN, z_max: float = GLOBAL_Z_MAX,
                      min_cells: int = 1, min_area: int = 100,
                      ) -> Tuple[int, int, int]:
    """Pick a count-aware random-resized-crop: returns (crop_side, y0, x0).

    Scale-normalize-then-jitter (V4_LOADER_CHANGES.md): the baseline zoom is
    ``scale48`` (= 48/diam, normalizing cells to a 48px target diameter),
    multiplied by a log-uniform jitter in ``[z_min, z_max]`` (0.5-2.0). The
    zoom-OUT is clamped to ``>= 8/thick`` so thin/elongated cells keep >= 8px of
    process width. Every cell intersecting the window is kept (border-truncated
    included), and if that true count exceeds ``cap`` the window zooms in until
    it fits.

    **Empty-crop guard:** a crop can hold zero *objects* two ways -- a zoomed-in
    window landing on background (no cell intersects), or a zoomed-out window
    shrinking its cells below ``min_area``. Both are counted by
    :func:`survivors_in_window` (in-window AND final area >= min_area). We
    resample the (zoom, location) up to ``MAX_EMPTY_RETRIES`` times, return the
    first crop with ``>= min_cells`` survivors, and keep the best seen. If none
    reaches ``min_cells`` but the frame has cells, a final crop is anchored on a
    random cell and zoomed in until that cell clears ``min_area`` -- so a train
    crop is **never all-background whenever the frame contains any cell**.
    (Genuinely sparse frames may still yield fewer than ``min_cells``: best-effort.)
    """
    zoom_floor = THICK_FLOOR_PX / max(float(thick), 1e-3)   # min zoom (thin-cell guard)
    base = float(scale48)                                   # 48px-diameter baseline
    lo_zoom = max(base * z_min, zoom_floor)                 # most zoomed-out this sample

    best: Optional[Tuple[int, int, int, int]] = None  # (n_survivors, side, y0, x0)
    for _ in range(MAX_EMPTY_RETRIES):
        jitter = float(np.exp(rng.uniform(np.log(z_min), np.log(z_max))))
        z = max(base * jitter, zoom_floor)
        side, y0, x0, _ = _place_and_cap(mask, cy, cx, H, W, z, rng, out_size, cap)
        n = survivors_in_window(mask, y0, x0, side, H, W, out_size / side, min_area)
        if best is None or n > best[0]:
            best = (n, side, y0, x0)
        if n >= min_cells:
            return side, y0, x0

    # Best-effort exhausted. If still short but the frame has cells, anchor on a
    # random cell and zoom in until it survives min_area (guaranteed non-empty:
    # at MIN_CROP_SIDE the upscale is ~15x so any cell clears min_area).
    if best[0] < min_cells and len(cy) > 0:
        a = int(rng.integers(0, len(cy)))
        side = int(max(MIN_CROP_SIDE, round(out_size / max(1.0, lo_zoom))))
        for _ in range(MAX_CROP_RETRIES):
            y0 = int(round(cy[a] - side / 2))
            x0 = int(round(cx[a] - side / 2))
            if count_ids_in_window(mask, y0, x0, side, H, W) <= cap:
                n = survivors_in_window(mask, y0, x0, side, H, W, out_size / side, min_area)
                if n >= 1:
                    return side, y0, x0
            if side <= MIN_CROP_SIDE:
                break
            side = max(MIN_CROP_SIDE, int(side * 0.8))
    return best[1], best[2], best[3]


def choose_val_crop(mask: np.ndarray, H: int, W: int,
                    scale48: float, thick: float,
                    out_size: int = 1008, cap: int = 256,
                    ) -> Tuple[int, int, int]:
    """Deterministic scale-normalized centered crop at ``zoom = scale48`` (no jitter).

    Matches training's 48px-diameter baseline so train/val see cells at the same
    apparent size (V4_LOADER_CHANGES.md). Zoom-out is clamped to ``>= 8/thick``.
    If more than ``cap`` cells intersect the centered window, shrink it centered
    (deterministic) so validation respects the model's query cap.
    """
    zoom = max(float(scale48), THICK_FLOOR_PX / max(float(thick), 1e-3))
    side = int(max(MIN_CROP_SIDE, round(out_size / zoom)))
    for _ in range(MAX_CROP_RETRIES):
        y0 = (H - side) // 2
        x0 = (W - side) // 2
        if count_ids_in_window(mask, y0, x0, side, H, W) <= cap or side <= MIN_CROP_SIDE:
            return side, y0, x0
        side = max(MIN_CROP_SIDE, int(side * 0.85))
    return side, (H - side) // 2, (W - side) // 2


HALO_DIAMS = 1.5             # val-tile halo, in units of the frame's characteristic cell diameter
MIN_CORE_SIDE = 32           # never let the halo eat the whole window


def enumerate_val_tiles(mask: np.ndarray, H: int, W: int,
                        scale48: float, thick: float,
                        diam: float, cy: np.ndarray, cx: np.ndarray,
                        out_size: int = 1008, cap: int = 256,
                        min_area: int = 100,
                        ) -> List[Tuple[int, int, int, int, int, int, np.ndarray]]:
    """Deterministic HALO tiling of a val frame, with centroid ownership.

    Returns one entry per tile:
        ``(side, y0, x0, core_y0, core_x0, core_side, owned_ids)``
    where ``(side, y0, x0)`` is the WINDOW the model sees (native px, may run off-frame
    and be padded), ``core_*`` is the ownership region inside it, and ``owned_ids`` are
    the native mask ids this tile is responsible for.

    WHY TILING AT ALL. The old val crop was ONE centered window of side ``out_size/zoom``.
    Measured over the real 1,290-sample val set at ``target_diam=80``:

        GT cells in the full frames : 295,008
        GT cells inside the crop    :  83,788  (28.4%)
        GT cells NEVER evaluated    : 211,220  (71.6%)
        val frames with ZERO GT     :      30  (the window landed on background)

    ~7 of every 10 val cells were never scored, and on 30 frames every prediction was a
    false positive with nothing to match. A BIASED estimate, not a noisy one: the window
    is fixed, so the same 28% was measured every epoch and the rest sampled *never*. And
    ``best.pt`` is selected on it. Note the asymmetry -- ``choose_train_crop`` guarantees
    "never all-background whenever the frame contains any cell"; ``choose_val_crop`` only
    ever adapted to too MANY cells. The "too few" case was never written.

    WHY A HALO, AND NOT JUST A GRID. The first attempt used a plain non-overlapping grid.
    That trades a coverage bias for a FRAGMENTATION bias, and it is not small -- measured:

        cells kept in >=2 tiles (double-counted) : 11.0%
        GT entries that are partial fragments    : 19.4%   (<95% of the cell present)
        GT entries with <25% of the cell present :  5.9%
        total GT: 328,455 scored vs 294,724 real -> +11.4% PHANTOM objects

    A cell straddling a tile edge became TWO ground-truth objects, each a fragment. One
    physical cell, counted twice, neither one whole.

    THE FIX. Windows OVERLAP; ownership does not.
      * The window side is still exactly ``out_size / zoom``, so apparent cell size is
        unchanged (~target_diam) and train/val still match. This is not negotiable -- the
        loader is scale-invariant and the model only ever sees cells at one size.
      * Inside each window sits a ``core`` = window shrunk by ``halo`` on all four sides,
        with ``halo = HALO_DIAMS * diam``. The cores tile the frame WITHOUT overlap.
      * A cell is OWNED by the single tile whose core contains its CENTROID -- so every
        cell is scored exactly once, by exactly one tile.
      * Because the window extends a halo beyond its core, a cell whose centroid is in the
        core is FULLY VISIBLE in that window (for any cell up to 2*HALO_DIAMS times the
        frame's characteristic diameter). So it is scored WHOLE, never as a fragment, and
        the model still sees its surrounding context.

    This is the same contract ``inference/halo_tiled_predictor.py`` already uses at
    inference time, so validation now measures the model the way it is actually deployed.

    The caller must ALSO drop predictions whose centroid falls outside the core -- a
    prediction in the halo belongs to a neighbouring tile and is that tile's business.
    Ownership is only sound if it is applied to predictions and ground truth alike.

    Tiles owning zero cells are dropped: that is what kills the empty-GT frames rather
    than multiplying them, and it keeps val in-distribution (training never yields an
    all-background crop either). Cost: false positives on pure background are not
    measured; FPs on any tile that owns cells still are.

    Fully deterministic -- no rng, no epoch, no rank.
    """
    zoom = max(float(scale48), THICK_FLOOR_PX / max(float(thick), 1e-3))
    side = int(max(MIN_CROP_SIDE, round(out_size / zoom)))

    # Halo scales with the cell size, not the image: it must contain a cell centred on the
    # core boundary. Clamped so the core never vanishes on a small (thin-cell-clamped) window.
    halo = int(np.ceil(HALO_DIAMS * max(float(diam), 1.0)))
    halo = max(0, min(halo, (side - MIN_CORE_SIDE) // 2))
    core = max(1, side - 2 * halo)

    ids_all = np.arange(len(cy), dtype=np.int64) + 1   # mask ids are contiguous 1..N

    tiles: List[Tuple[int, int, int, int, int, int, np.ndarray]] = []
    for iy in range(max(1, int(np.ceil(H / core)))):
        for ix in range(max(1, int(np.ceil(W / core)))):
            cy0, cx0 = iy * core, ix * core
            # Cells whose CENTROID lies in this core -> this tile owns them, exclusively.
            sel = ((cy >= cy0) & (cy < cy0 + core) &
                   (cx >= cx0) & (cx < cx0 + core))
            if not sel.any():
                continue
            owned = ids_all[sel]

            y0, x0 = cy0 - halo, cx0 - halo   # window = core + halo on every side
            t_side, t_y0, t_x0 = side, y0, x0
            # Respect the query cap exactly as choose_val_crop did. Measured never to fire
            # on the current val set, but emitting >cap objects would be worse than losing
            # a little context on one tile.
            for _ in range(MAX_CROP_RETRIES):
                if count_ids_in_window(mask, t_y0, t_x0, t_side, H, W) <= cap:
                    break
                if t_side <= MIN_CROP_SIDE:
                    break
                new_side = max(MIN_CROP_SIDE, int(t_side * 0.85))
                t_y0 += (t_side - new_side) // 2
                t_x0 += (t_side - new_side) // 2
                t_side = new_side

            tiles.append((t_side, t_y0, t_x0, cy0, cx0, core, owned))

    if not tiles:
        # Frame has no annotated cell at all. Fall back to the legacy centred window so the
        # sample still exists; it owns nothing, so it contributes no GT.
        s, y0, x0 = choose_val_crop(mask, H, W, scale48, thick, out_size=out_size, cap=cap)
        tiles.append((s, y0, x0, y0, x0, s, np.zeros(0, dtype=np.int64)))
    return tiles


def apply_crop(img_hwc: np.ndarray, mask: np.ndarray,
               side: int, y0: int, x0: int, out_size: int = 1008,
               ) -> Tuple[np.ndarray, np.ndarray]:
    """Crop (with zero-padding for out-of-frame windows), resize, and relabel.

    **Keeps every cell with >=1 pixel in the window**, including border-truncated
    ones -- a clipped cell's visible pixels stay labelled so they never become
    background (false negatives). No centroid/partial filtering. Surviving ids are
    relabelled contiguous ``1..K``; the 256 cap is enforced upstream on the true
    object count (:func:`count_ids_in_window`), so ``K <= cap``.

    Args:
        img_hwc: (H, W, 3) uint8 native image.
        mask:    (H, W) int instance mask, ids contiguous ``1..N``.
        side:    crop side in native px (may exceed the frame -> padded).
        y0, x0:  top-left of the window in native px (may be negative -> padded).
        out_size: resize target (square).

    Returns:
        (img_out (out, out, 3) uint8, mask_out (out, out) uint16).
    """
    H, W = mask.shape
    # Zero canvas at crop resolution; blit the in-frame overlap into it (handles
    # negative offsets and side > frame in one shot).
    img_c = np.zeros((side, side, img_hwc.shape[2]), dtype=img_hwc.dtype)
    mask_c = np.zeros((side, side), dtype=mask.dtype)
    iy0, ix0 = max(0, y0), max(0, x0)
    iy1, ix1 = min(H, y0 + side), min(W, x0 + side)
    if iy1 > iy0 and ix1 > ix0:
        dy, dx = iy0 - y0, ix0 - x0
        img_c[dy:dy + (iy1 - iy0), dx:dx + (ix1 - ix0)] = img_hwc[iy0:iy1, ix0:ix1]
        mask_c[dy:dy + (iy1 - iy0), dx:dx + (ix1 - ix0)] = mask[iy0:iy1, ix0:ix1]

    # Resize to model input. The MASK is always NEAREST -- it carries instance ids, and any
    # interpolation between id 7 and id 9 invents an id 8 that is not a cell.
    #
    # The IMAGE picks its filter by DIRECTION.  (Fixed 2026-07-13.)
    #   side > out_size -> DOWNSCALING. INTER_LINEAR samples a 2x2 neighbourhood regardless of how
    #       far it is decimating, so it ALIASES: at side=2*out_size it reads 4 of every 16 source
    #       pixels and simply discards the rest. On large-cell frames (which is exactly when the
    #       scale-normalising loader zooms OUT, i.e. side > out_size) that turns real texture into
    #       moire, and the model learns to segment an artefact. INTER_AREA averages the full source
    #       footprint of each destination pixel -- it is the correct, standard decimation filter,
    #       and it costs nothing.
    #   side < out_size -> UPSCALING. INTER_AREA degenerates to nearest here; INTER_LINEAR is right.
    if side != out_size:
        interp = cv2.INTER_AREA if side > out_size else cv2.INTER_LINEAR
        img_c = cv2.resize(img_c, (out_size, out_size), interpolation=interp)
        mask_c = cv2.resize(mask_c, (out_size, out_size), interpolation=cv2.INTER_NEAREST)

    # Relabel every id present in the resized window contiguous 1..K (present ids
    # only -> guarantees contiguity even if a cell vanishes under nearest-resize).
    mx = int(mask_c.max())
    uniq = np.unique(mask_c)
    uniq = uniq[uniq > 0]
    remap = np.zeros(mx + 1, dtype=mask.dtype)
    remap[uniq] = np.arange(1, len(uniq) + 1, dtype=mask.dtype)
    return img_c, remap[mask_c]


# =============================================================================
# Dataset
# =============================================================================

