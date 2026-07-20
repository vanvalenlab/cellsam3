#!/usr/bin/env python3
"""
CellSAM3 Metrics - Unified Cell Segmentation Metrics

The canonical metrics package for CellSAM3. Provides mask-based instance
segmentation metrics using Hungarian matching with box IoU pre-filtering.

Metrics computed:
- mask/precision@0.5: Precision at IoU threshold 0.5   (Hungarian match @ operating point)
- mask/recall@0.5: Recall at IoU threshold 0.5         (Hungarian match @ operating point)
- mask/f1@0.5: F1 score at IoU threshold 0.5           (Hungarian match @ operating point)
- mask/AP: real COCO Average Precision, IoU 0.5:0.95, 101-pt interpolated
- mask/AP50, mask/AP75: AP at IoU 0.50 / 0.75
- mask/mAP: alias of mask/AP (COCO's conventional name for AP@[0.5:0.95])
- mask/mean_precision@0.5:0.95: mean precision across IoU thresholds
- mask/mean_matched_iou: Average IoU of matched predictions
- mask/mean_matched_dice: Average Dice of matched predictions

!! CHANGED 2026-07-12 -- `mask/mAP` IS NOT BACK-COMPARABLE ACROSS THIS DATE. !!
Before: `mAP` was the mean over IoU thresholds of PRECISION at a fixed score
threshold -- no ranking, no PR curve, no `fn` term. It could not see a missed cell:
a model that found 1 of 10 cells scored mAP = 1.000 and beat a perfect-recall model
with one false positive (0.909). It rewarded predicting less, and `pred_scores` was
accepted by update() and never read.
After: `mask/mAP` is genuine COCO AP (greedy score-ordered matching + 101-point
interpolated PR integration, validated against pycocotools.COCOeval). The old
quantity is still emitted, under the honest name `mask/mean_precision@0.5:0.95`, so
pre-2026-07-12 runs can still be compared to new ones on a like-for-like basis.
precision/recall/f1 are UNCHANGED (bit-identical) -- they keep the Hungarian matcher
and the same 0.5 operating point.

Feeding AP: callers must hand update() every detection down to a low score tail
(~0.05), NOT just those above the 0.5 operating point -- AP needs the tail to trace
the PR curve. CellMetrics re-applies `score_threshold` internally for the
precision/recall/f1 counts, so the operating point is preserved.

Usage (Training - with Accelerate):
    from cellsam3.training.metrics import CellMetrics

    metrics = CellMetrics(score_threshold=0.5, downsample_size=288)
    for pred_masks, pred_boxes, pred_scores, gt_masks in val_loader:
        metrics.update(pred_masks, pred_boxes, pred_scores, gt_masks)
    results = metrics.compute()

Usage (Offline Evaluation):
    from cellsam3.training.metrics import CellMetrics, extract_gt_masks, extract_pred_masks

    gt_masks = extract_gt_masks(gt_instance_mask)  # (H, W) with 0,1,2,... labels
    pred_masks, pred_scores = extract_pred_masks(pred_logits, pred_mask_logits)

    metrics = CellMetrics()
    metrics.update(pred_masks, None, pred_scores, gt_masks)
    results = metrics.compute()

Distributed Training:
    # Each process accumulates locally
    metrics.update(...)

    # Gather states across processes
    states = accelerator.gather_object([metrics.get_state()])

    # Merge on main process
    if accelerator.is_main_process:
        merged = CellMetrics.merge_states(states)
        results = merged.compute()
"""

import logging
from typing import Dict, List, Tuple, Optional
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import zoom

logger = logging.getLogger(__name__)


# =============================================================================
# Core Functions
# =============================================================================

def downsample_mask(mask: np.ndarray, target_size: int = 288) -> np.ndarray:
    """Downsample a mask to target size using nearest-neighbor interpolation.

    `grid_mode=True` is load-bearing, not a style choice (fixed 2026-07-13).

    scipy's default `grid_mode=False` aligns corner PIXEL CENTRES: it maps the output grid
    onto the input with a factor of (in-1)/(out-1). Training brings masks to the model's
    grid with `interpolate(..., mode="bilinear", align_corners=False)` (loss.py:345), which
    aligns pixel EDGES. Two different grids => a systematic sub-pixel offset between the
    predicted mask and the GT it is scored against, on every single cell.

    It is only the GT that goes through here (predictions already arrive at the model's
    native 288), so the offset never cancels. Measured on 717 real val cells, scoring a
    PERFECT model -- one emitting exactly what training taught it to emit:

        grid_mode=False (was) : mean IoU 0.9026   median 0.9121   p10 0.8246
        grid_mode=True  (now) : mean IoU 1.0000   median 1.0000   p10 1.0000
        cv2 INTER_NEAREST     : mean IoU 0.8326   (worse -- do not "fix" it this way)

    So the metric was capping a flawless model at ~0.90 mean IoU. F1@0.5 mostly survived
    that, but AP@[.5:.95] and every high-IoU threshold were systematically depressed --
    silently, and identically for every checkpoint, which is why nothing ever looked wrong.
    """
    h, w = mask.shape
    if h <= target_size and w <= target_size:
        return mask
    scale = target_size / max(h, w)
    return zoom(mask.astype(np.float32), scale, order=0,
                grid_mode=True, mode="grid-constant") > 0.5


def compute_mask_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute IoU between two binary masks."""
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def compute_mask_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute Dice score between two binary masks."""
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    total = pred_mask.sum() + gt_mask.sum()
    if total == 0:
        return 0.0
    return float(2 * intersection / total)


def compute_box_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute IoU between two boxes in [x1, y1, x2, y2] format."""
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])

    if x2_inter <= x1_inter or y2_inter <= y1_inter:
        return 0.0

    inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area

    if union_area <= 0:
        return 0.0
    return float(inter_area / union_area)


def get_bbox_from_mask(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Get bounding box [x1, y1, x2, y2] from binary mask."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not np.any(rows) or not np.any(cols):
        return (0, 0, 0, 0)
    y1, y2 = np.where(rows)[0][[0, -1]]
    x1, x2 = np.where(cols)[0][[0, -1]]
    return (int(x1), int(y1), int(x2 + 1), int(y2 + 1))


def extract_boxes_from_masks(masks: List[np.ndarray], image_size: Tuple[int, int]) -> np.ndarray:
    """Extract normalized [x1, y1, x2, y2] boxes from binary masks."""
    if not masks:
        return np.array([]).reshape(0, 4)

    h, w = image_size
    boxes = []
    for mask in masks:
        bbox = get_bbox_from_mask(mask)
        # Normalize to [0, 1]
        x1, y1, x2, y2 = bbox
        boxes.append([x1 / w, y1 / h, x2 / w, y2 / h])

    return np.array(boxes, dtype=np.float32)


def compute_box_overlap(box1: Tuple, box2: Tuple) -> bool:
    """Check if two boxes overlap."""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    return not (x2_1 <= x1_2 or x2_2 <= x1_1 or y2_1 <= y1_2 or y2_2 <= y1_1)


# =============================================================================
# Matching Functions
# =============================================================================

def match_by_box_iou(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_threshold: float = 0.5
) -> Tuple[int, int, int]:
    """
    Match predictions to GT using box IoU with greedy matching.

    Returns:
        tp, fp, fn
    """
    if len(pred_boxes) == 0 and len(gt_boxes) == 0:
        return 0, 0, 0
    if len(pred_boxes) == 0:
        return 0, 0, len(gt_boxes)
    if len(gt_boxes) == 0:
        return 0, len(pred_boxes), 0

    # Sort predictions by score (descending)
    sorted_idx = np.argsort(pred_scores)[::-1]
    pred_boxes = pred_boxes[sorted_idx]

    # Greedy matching
    matched_gt = set()
    tp = 0

    for pred_box in pred_boxes:
        best_iou = iou_threshold
        best_gt_idx = -1

        for gt_idx, gt_box in enumerate(gt_boxes):
            if gt_idx in matched_gt:
                continue
            iou = compute_box_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_gt_idx >= 0:
            matched_gt.add(best_gt_idx)
            tp += 1

    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - len(matched_gt)

    return tp, fp, fn


def match_boxes_all_thresholds(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_thresholds: List[float],
) -> Dict[float, Tuple[int, int, int]]:
    """
    Match predictions to GT ONCE and evaluate at all IoU thresholds.

    Returns:
        {iou_thresh: (tp, fp, fn), ...}
    """
    results = {t: (0, 0, 0) for t in iou_thresholds}

    if len(pred_boxes) == 0 and len(gt_boxes) == 0:
        return results
    if len(pred_boxes) == 0:
        return {t: (0, 0, len(gt_boxes)) for t in iou_thresholds}
    if len(gt_boxes) == 0:
        return {t: (0, len(pred_boxes), 0) for t in iou_thresholds}

    # Sort predictions by score (descending)
    sorted_idx = np.argsort(pred_scores)[::-1]
    pred_boxes_sorted = pred_boxes[sorted_idx]

    # Compute IoU matrix ONCE
    iou_matrix = np.zeros((len(pred_boxes_sorted), len(gt_boxes)))
    for i, pred_box in enumerate(pred_boxes_sorted):
        for j, gt_box in enumerate(gt_boxes):
            iou_matrix[i, j] = compute_box_iou(pred_box, gt_box)

    # Greedy matching at lowest threshold to get all potential matches
    min_thresh = min(iou_thresholds)
    matched_pairs = []  # (pred_idx, gt_idx, iou)
    matched_gt = set()

    for pred_idx, pred_box in enumerate(pred_boxes_sorted):
        best_iou = min_thresh
        best_gt_idx = -1

        for gt_idx in range(len(gt_boxes)):
            if gt_idx in matched_gt:
                continue
            iou = iou_matrix[pred_idx, gt_idx]
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_gt_idx >= 0:
            matched_gt.add(best_gt_idx)
            matched_pairs.append((pred_idx, best_gt_idx, best_iou))

    # Evaluate at each threshold
    for iou_thresh in iou_thresholds:
        tp = sum(1 for _, _, iou in matched_pairs if iou >= iou_thresh)
        fp = len(pred_boxes) - tp
        fn = len(gt_boxes) - tp
        results[iou_thresh] = (tp, fp, fn)

    return results


def match_by_mask_iou(
    pred_masks: List[np.ndarray],
    gt_masks: List[np.ndarray],
    iou_threshold: float = 0.5
) -> Tuple[int, int, int, List[float], List[float]]:
    """
    Match predictions to GT using mask IoU with Hungarian matching.
    Uses box overlap filter for efficiency (deepcell-style).

    Returns:
        tp, fp, fn, matched_ious, matched_dices
    """
    if len(pred_masks) == 0 and len(gt_masks) == 0:
        return 0, 0, 0, [], []
    if len(pred_masks) == 0:
        return 0, 0, len(gt_masks), [], []
    if len(gt_masks) == 0:
        return 0, len(pred_masks), 0, [], []

    # Get bboxes for overlap filtering
    pred_boxes = [get_bbox_from_mask(m) for m in pred_masks]
    gt_boxes = [get_bbox_from_mask(m) for m in gt_masks]

    # Compute IoU matrix (only for overlapping boxes)
    iou_matrix = np.zeros((len(pred_masks), len(gt_masks)))
    for i, (pred, pred_box) in enumerate(zip(pred_masks, pred_boxes)):
        for j, (gt, gt_box) in enumerate(zip(gt_masks, gt_boxes)):
            if compute_box_overlap(pred_box, gt_box):
                iou_matrix[i, j] = compute_mask_iou(pred, gt)

    # Hungarian matching
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)

    # Filter by threshold and collect metrics
    matched_ious = []
    matched_dices = []
    matched_preds = set()
    matched_gts = set()

    for r, c in zip(row_ind, col_ind):
        if iou_matrix[r, c] >= iou_threshold:
            matched_preds.add(r)
            matched_gts.add(c)
            matched_ious.append(float(iou_matrix[r, c]))
            matched_dices.append(compute_mask_dice(pred_masks[r], gt_masks[c]))

    tp = len(matched_preds)
    fp = len(pred_masks) - tp
    fn = len(gt_masks) - len(matched_gts)

    return tp, fp, fn, matched_ious, matched_dices


def build_mask_iou_matrix(
    pred_masks: List[np.ndarray],
    gt_masks: List[np.ndarray],
) -> np.ndarray:
    """
    Pairwise mask-IoU matrix, (N_pred, N_gt).

    Box IoU pre-filtering for speed: the expensive mask IoU is only computed for
    pairs whose boxes overlap. Mask IoU can exceed box IoU for sparse/irregular
    shapes, so box IoU is NOT used as an upper bound -- non-overlapping pairs are
    simply skipped (their mask IoU is necessarily 0).

    Extracted so the f1 path (Hungarian) and the AP path (COCO greedy) can share
    one matrix instead of computing it twice. See match_masks_all_thresholds and
    coco_greedy_tp_flags.

    ONE MATMUL, NOT A PYTHON DOUBLE LOOP (2026-07-13). This was 93% of validation time.
    The old body ran `N_pred x N_gt` interpreter-level iterations calling `compute_box_iou`
    per pair -- 384 x 26 ~ 10,000 Python calls PER TILE, ~14M per validation -- purely to
    decide which pairs deserved a real mask IoU. A Python loop pruning work for another
    Python loop.

    The intersection of two binary masks IS a dot product, so the whole matrix is one BLAS
    call:
        inter = P @ G.T                 # (N_pred, HW) @ (HW, N_gt)
        union = area_p + area_g - inter
    which also makes the box pre-filter pointless: non-overlapping pairs fall out as
    inter = 0 for free. Measured ~49x faster on realistic shapes (1796 ms -> 37 ms/tile).

    EXACTLY equal to the old result, not merely close:
      * masks are strictly binary {0, 1}, so every partial sum in the matmul is an integer
        <= HW = 82,944 -- far below float32's 2^24 exact-integer limit, so the products
        accumulate with ZERO rounding;
      * `inter` and `union` are therefore exact integers, and the final divide is done in
        float64 on those integers -- bit-for-bit what `compute_mask_iou`'s
        `logical_and().sum() / logical_or().sum()` produced, since
        |A or B| == |A| + |B| - |A and B| identically for binary masks;
      * a pair whose boxes did not overlap cannot have overlapping masks, so the old code's
        "skip -> leave 0" and the new code's `inter == 0 -> iou 0` agree.
    Verified bit-identical against the old implementation on the real val set.
    """
    n, m = len(pred_masks), len(gt_masks)
    if n == 0 or m == 0:
        return np.zeros((n, m))

    P = np.asarray(pred_masks, dtype=np.float32).reshape(n, -1)
    G = np.asarray(gt_masks, dtype=np.float32).reshape(m, -1)

    inter = np.rint(P @ G.T).astype(np.int64)                    # exact integer counts
    area_p = np.rint(P.sum(axis=1)).astype(np.int64)[:, None]
    area_g = np.rint(G.sum(axis=1)).astype(np.int64)[None, :]
    union = area_p + area_g - inter                              # |A or B|, exactly

    out = np.zeros((n, m), dtype=np.float64)
    nz = union > 0
    out[nz] = inter[nz] / union[nz]                              # float64 divide, as before
    return out


def downsample_labels(labels: np.ndarray, target_size: int = 288) -> np.ndarray:
    """Downsample an INSTANCE MAP once, preserving ids. Same grid as `downsample_mask`.

    `CellMetrics` used to be handed one dense binary mask per cell at full 1008^2 and then
    ran `downsample_mask` on each -- so the identical geometric resampling was recomputed
    once per cell (26x over, on a 26-cell tile), on arrays that were >99% zeros.

    Nearest-neighbour resampling picks, for each output pixel, the value of one specific
    source pixel -- an index that does not depend on the array's CONTENTS. So splitting the
    label map into per-cell binaries and then downsampling each is EXACTLY the same as
    downsampling the label map once and then splitting:
        downsample(labels == c)[p]  ==  (nearest_src(p) == c)  ==  (downsample(labels)[p] == c)
    which is why this is a pure speedup and moves no number. ~50x less work.
    """
    h, w = labels.shape
    if h <= target_size and w <= target_size:
        return labels
    scale = target_size / max(h, w)
    out = zoom(labels.astype(np.float32), scale, order=0,
               grid_mode=True, mode="grid-constant")
    return np.rint(out).astype(labels.dtype)


def match_masks_all_thresholds(
    pred_masks: List[np.ndarray],
    gt_masks: List[np.ndarray],
    iou_thresholds: List[float],
    iou_matrix: Optional[np.ndarray] = None,
) -> Tuple[Dict[float, Tuple[int, int, int]], List[float], List[float]]:
    """
    Match predictions to GT ONCE and evaluate at all IoU thresholds.

    Score-agnostic Hungarian matching. This is the operating-point matcher behind
    precision/recall/f1 -- it is deliberately NOT what AP uses (COCO AP requires
    greedy score-ordered matching; see coco_greedy_tp_flags).

    Args:
        iou_matrix: precomputed (N_pred, N_gt) mask-IoU matrix. Pass it to avoid
            recomputing when the caller already built one; results are identical.

    Returns:
        results_per_threshold: {iou_thresh: (tp, fp, fn), ...}
        matched_ious: IoUs of matched pairs (at lowest threshold)
        matched_dices: Dice scores of matched pairs (at lowest threshold)
    """
    results = {t: (0, 0, 0) for t in iou_thresholds}

    if len(pred_masks) == 0 and len(gt_masks) == 0:
        return results, [], []
    if len(pred_masks) == 0:
        return {t: (0, 0, len(gt_masks)) for t in iou_thresholds}, [], []
    if len(gt_masks) == 0:
        return {t: (0, len(pred_masks), 0) for t in iou_thresholds}, [], []

    if iou_matrix is not None:
        mask_iou_matrix = iou_matrix
        return _match_from_iou_matrix(
            mask_iou_matrix, pred_masks, gt_masks, iou_thresholds
        )

    # Step 1: Extract bboxes from masks (fast)
    pred_boxes = [get_bbox_from_mask(m) for m in pred_masks]
    gt_boxes = [get_bbox_from_mask(m) for m in gt_masks]

    # Step 2: Compute box IoU matrix (fast - just coordinate math)
    box_iou_matrix = np.zeros((len(pred_masks), len(gt_masks)))
    for i, pred_box in enumerate(pred_boxes):
        for j, gt_box in enumerate(gt_boxes):
            box_iou_matrix[i, j] = compute_box_iou(pred_box, gt_box)

    # Step 3: Find candidate pairs where boxes overlap (box_iou > 0)
    # Only compute expensive mask IoU for these pairs
    mask_iou_matrix = np.zeros((len(pred_masks), len(gt_masks)))

    # Only compute mask IoU for pairs where boxes overlap
    # Note: mask IoU can be > box IoU for sparse/irregular shapes, so we can't
    # use box IoU as an upper bound filter. We just skip non-overlapping pairs.
    candidates = np.where(box_iou_matrix > 0)
    for i, j in zip(candidates[0], candidates[1]):
        mask_iou_matrix[i, j] = compute_mask_iou(pred_masks[i], gt_masks[j])

    return _match_from_iou_matrix(
        mask_iou_matrix, pred_masks, gt_masks, iou_thresholds
    )


def _match_from_iou_matrix(
    mask_iou_matrix: np.ndarray,
    pred_masks: List[np.ndarray],
    gt_masks: List[np.ndarray],
    iou_thresholds: List[float],
) -> Tuple[Dict[float, Tuple[int, int, int]], List[float], List[float]]:
    """Hungarian match + per-threshold counting, given a prebuilt IoU matrix.

    ===========================================================================================
    THIS MATCHER MAXIMIZES SUMMED IoU, NOT THE NUMBER OF HITS. THAT IS DELIBERATE. KEEP IT.
    (Investigated and decided 2026-07-13. Do not "fix" it without reading this whole comment.)
    ===========================================================================================

    `linear_sum_assignment(-iou)` finds the pairing with the highest TOTAL IoU. F1, however,
    counts PAIRS ABOVE A THRESHOLD. Those are different objectives, and maximizing the first
    can cost you the second. Verified on this exact function:

        IoU matrix (rows=pred, cols=gt), threshold 0.5:
                    gt0   gt1
            pred0   1.00  0.60
            pred1   0.60  0.30

        this matcher : pairs (0,0),(1,1) -> IoUs [1.00, 0.30], sum 1.30 -> TP=1, f1=0.500
        alternative  : pairs (0,1),(1,0) -> IoUs [0.60, 0.60], sum 1.20 -> TP=2, f1=1.000

    Both cells were matchable at >=0.5. The solver grabs the perfect 1.00 and strands pred1 on
    a sub-threshold 0.30, which then counts as BOTH a false positive and a false negative. The
    error is one-directional -- this can only ever UNDER-report -- so our f1 is a lower bound.
    It fires on a specific geometry: one prediction with a strong match AND a competitive
    second overlap on a neighbour. I.e. touching/clustered cells.

    SO WHY KEEP IT? Because the field does not agree on the answer, and we are on our lab's
    side of the disagreement. Both references were read at source and RUN on the case above:

      * StarDist (stardist/matching.py) maximizes the COUNT, IoU only as a tiebreak:
            costs = -(scores >= thr).astype(float) - scores / (2*n_matched)
        -> scores TP=2 on the case above. Threshold-aware.

      * DeepCell (deepcell-toolbox/metrics.py, THIS LAB'S OWN) minimizes summed (1 - IoU),
        with a rejection option (unmatched costs `cutoff1`=0.4):
            cost = 1 - self.iou_modified
            matrix[:n_true, :n_pred] = cost
            bl = cutoff1*eye(n_pred) + ones(n_pred,n_pred) - eye(n_pred)   # leave pred unmatched
        -> that is the SAME max-summed-IoU objective we use, and it scores TP=1 on the case
           above. DeepCell has the identical pathology. Its rejection option prevents matching
           genuinely bad pairs; it does NOT prevent the strand-the-neighbour failure.

    Our metric is Deepcell-descended by declaration (see the archived original's docstring) and
    by behaviour. Adopting StarDist's rule would silently make CellSAM3's numbers incomparable
    to every DeepCell-family result -- a worse problem than the one it solves.

    KNOWN, ACCEPTED LIMITATION, not a defect. Two caveats a future reader should carry:

      1. We are not bit-comparable to DeepCell anyway. DeepCell's implicit match threshold is
         `1 - cutoff1` = 0.60 (verified by sweep) and its TPs are whatever the assignment
         matched; we apply an explicit 0.5 and the 0.5..0.95 ladder. Same objective, different
         operating point.
      2. The bias is NOT constant across models. It fires as a function of mask boundary
         behaviour, so two arms with the same true F1 but different error geometry can measure
         differently -- and boundary quality is exactly what E2.3 / E5.4 / the mask-loss arms
         move. "All arms share the metric" therefore does NOT fully immunize the deltas. If an
         arm's result ever hinges on a margin this could plausibly cover, re-score it under
         BOTH matchers before believing it.

    Related: the assignment is solved ONCE and reused for all 10 thresholds, though the optimal
    pairing is threshold-dependent. Same decision, same reason: it is what the objective above
    implies. `mask/mAP` is NOT affected -- that goes through the separate COCO greedy
    score-ordered path below, which is correct.
    """
    results = {}
    min_thresh = min(iou_thresholds)

    # Hungarian matching on mask IoU matrix. Maximizes summed IoU -- see the docstring. This is
    # the DeepCell objective, kept on purpose; it is NOT the count-maximizing StarDist rule.
    row_ind, col_ind = linear_sum_assignment(-mask_iou_matrix)

    # Get IoU for each matched pair
    match_ious = [mask_iou_matrix[r, c] for r, c in zip(row_ind, col_ind)]

    # Compute Dice only for pairs that match at lowest threshold
    matched_ious = []
    matched_dices = []
    for idx, (r, c) in enumerate(zip(row_ind, col_ind)):
        if match_ious[idx] >= min_thresh:
            matched_ious.append(float(match_ious[idx]))
            matched_dices.append(compute_mask_dice(pred_masks[r], gt_masks[c]))

    # Evaluate at each threshold (just counting, no recomputation)
    for iou_thresh in iou_thresholds:
        tp = sum(1 for iou in match_ious if iou >= iou_thresh)
        fp = len(pred_masks) - tp
        fn = len(gt_masks) - tp
        results[iou_thresh] = (tp, fp, fn)

    return results, matched_ious, matched_dices


# =============================================================================
# COCO Average Precision
# =============================================================================
#
# WHY THIS EXISTS. Until 2026-07-12 `mask/mAP` was computed as the mean, over IoU
# thresholds, of PRECISION at a single score threshold:
#
#     precision = tp / (tp + fp);  mAP = mean_over_thresholds(precision)
#
# That has no score ranking, no PR-curve integration, and no `fn` term -- so it
# was blind to missed cells. A model that found 1 of 10 cells scored mAP = 1.000
# and BEAT a model with perfect recall and one false positive (0.909). It rewarded
# predicting less. `pred_scores` was accepted by update() and never read.
#
# The functions below implement genuine COCO AP: greedy score-ordered matching,
# then 101-point interpolated PR-curve integration -- validated to agree with
# pycocotools.COCOeval. Two consequences worth knowing:
#   * AP needs the low-score TAIL of the predictions, not just those above the
#     0.5 operating point. Callers must feed detections down to ~0.05.
#   * AP uses greedy score-ordered matching (COCO semantics), NOT the Hungarian
#     matching behind precision/recall/f1. Both matchers run, sharing one IoU
#     matrix; f1 is therefore bit-identical to what it was before this change.

# COCO's 101 recall levels (np.linspace(0, 1, 101)).
COCO_RECALL_THRESHOLDS = np.linspace(0.0, 1.0, 101)


def coco_greedy_tp_flags(
    iou_matrix: np.ndarray,
    pred_scores: np.ndarray,
    iou_thresholds: List[float],
) -> Dict[float, np.ndarray]:
    """
    COCO-style greedy matching: which detections are true positives?

    Detections are considered in DESCENDING score order. Each one claims the
    unmatched GT it overlaps best, provided that IoU >= the threshold; a GT can
    only be claimed once. This mirrors pycocotools' COCOeval.evaluateImg.

    Args:
        iou_matrix: (N_pred, N_gt) mask IoU.
        pred_scores: (N_pred,) confidence scores, in the SAME order as the rows
            of iou_matrix (i.e. NOT pre-sorted).
        iou_thresholds: IoU thresholds to evaluate at.

    Returns:
        {iou_thresh: (N_pred,) bool array, True where that detection is a TP}.
        Flags are in the caller's original detection order, so they stay aligned
        with pred_scores. The global score sort happens later, in compute_coco_ap.
    """
    n_pred, n_gt = iou_matrix.shape

    # Stable descending sort, matching pycocotools' kind='mergesort' on -scores.
    order = np.argsort(-np.asarray(pred_scores, dtype=np.float64), kind="mergesort")

    tp_flags = {}
    for t in iou_thresholds:
        gt_taken = np.zeros(n_gt, dtype=bool)
        tp = np.zeros(n_pred, dtype=bool)
        for d in order:
            # pycocotools seeds the running best at the threshold itself (capped
            # just below 1.0), so a candidate must strictly clear it to be taken.
            best_iou = min(t, 1 - 1e-10)
            best_gt = -1
            for g in range(n_gt):
                if gt_taken[g]:
                    continue
                if iou_matrix[d, g] < best_iou:
                    continue
                best_iou = iou_matrix[d, g]
                best_gt = g
            if best_gt >= 0:
                gt_taken[best_gt] = True
                tp[d] = True
        tp_flags[t] = tp

    return tp_flags


def _average_precision(scores: np.ndarray, tp: np.ndarray, n_gt: int) -> float:
    """
    101-point interpolated AP from a flat pool of scored detections.

    Replicates pycocotools' COCOeval.accumulate(): sort all detections by score,
    walk the PR curve, force precision monotonically non-increasing, then sample
    it at 101 evenly spaced recall levels and average.
    """
    if n_gt == 0:
        return float("nan")  # AP is undefined with no GT; COCO excludes these.
    if len(scores) == 0:
        return 0.0

    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")
    tp_sorted = np.asarray(tp, dtype=np.float64)[order]
    fp_sorted = 1.0 - tp_sorted

    tp_cum = np.cumsum(tp_sorted)
    fp_cum = np.cumsum(fp_sorted)

    recall = tp_cum / n_gt
    precision = tp_cum / (tp_cum + fp_cum + np.spacing(1))

    # Precision envelope: make it monotonically non-increasing, right to left.
    precision = precision.tolist()
    for i in range(len(precision) - 1, 0, -1):
        if precision[i] > precision[i - 1]:
            precision[i - 1] = precision[i]
    precision = np.asarray(precision)

    # Sample the envelope at the 101 recall levels.
    inds = np.searchsorted(recall, COCO_RECALL_THRESHOLDS, side="left")
    q = np.zeros(len(COCO_RECALL_THRESHOLDS))
    for ri, pi in enumerate(inds):
        if pi < len(precision):
            q[ri] = precision[pi]

    return float(np.mean(q))


def compute_coco_ap(
    scores: np.ndarray,
    tp_flags: Dict[float, np.ndarray],
    n_gt: int,
    iou_thresholds: List[float],
    prefix: str = "mask",
) -> Dict[str, float]:
    """
    COCO AP over a pooled set of detections.

    Args:
        scores: (N,) confidence for every detection, pooled across all images.
        tp_flags: {iou_thresh: (N,) bool}, aligned with `scores`.
        n_gt: total GT instances across those same images.

    Returns:
        {prefix}/AP        -- mean AP over the IoU thresholds (COCO's headline)
        {prefix}/AP50      -- AP at IoU 0.50
        {prefix}/AP75      -- AP at IoU 0.75  (absent if 0.75 not in thresholds)
    """
    per_thresh = {t: _average_precision(scores, tp_flags[t], n_gt) for t in iou_thresholds}
    valid = [v for v in per_thresh.values() if not np.isnan(v)]

    out = {f"{prefix}/AP": float(np.mean(valid)) if valid else 0.0}
    if 0.5 in per_thresh:
        ap50 = per_thresh[0.5]
        out[f"{prefix}/AP50"] = 0.0 if np.isnan(ap50) else float(ap50)
    if 0.75 in per_thresh:
        ap75 = per_thresh[0.75]
        out[f"{prefix}/AP75"] = 0.0 if np.isnan(ap75) else float(ap75)
    return out


class APAccumulator:
    """
    Streaming COCO AP over a set of images.

    The one place AP should be computed from, outside CellMetrics. Offline eval
    (compute_validation_metrics.py) and the E3.x post-hoc arms all accumulate
    TP/FP/FN counts, which cannot produce AP -- a PR curve needs every detection's
    score and match status. Feed each sample here and read AP at the end.

    Feed it EVERY detection down to a low score tail (~0.05), not just those above
    the reporting operating point: cutting at 0.5 truncates the PR curve and AP
    collapses toward precision, which is the exact bug this replaces.

        acc = APAccumulator()
        for pred_masks, pred_scores, gt_masks in samples:   # pred_masks >= 0.05
            acc.add_sample(pred_masks, pred_scores, gt_masks)
        metrics.update(acc.compute('mask'))   # -> mask/AP, mask/AP50, mask/AP75, mask/mAP
    """

    def __init__(self, iou_thresholds: Optional[List[float]] = None):
        self.iou_thresholds = list(
            iou_thresholds if iou_thresholds is not None else CellMetrics.IOU_THRESHOLDS
        )
        self.scores: List[np.ndarray] = []
        self.tp: Dict[float, List[np.ndarray]] = {t: [] for t in self.iou_thresholds}
        self.n_gt = 0

    def add_sample(
        self,
        pred_masks: List[np.ndarray],
        pred_scores: np.ndarray,
        gt_masks: List[np.ndarray],
    ):
        """Add one image. Masks must already be at the resolution you want IoU on."""
        self.n_gt += len(gt_masks)
        if len(pred_masks) == 0:
            return
        pred_scores = np.asarray(pred_scores, dtype=np.float64).reshape(-1)
        if len(pred_scores) != len(pred_masks):
            raise ValueError(
                f"pred_scores has {len(pred_scores)} entries but there are "
                f"{len(pred_masks)} pred_masks; AP needs one score per detection."
            )
        if len(gt_masks) == 0:
            iou_matrix = np.zeros((len(pred_masks), 0))
        else:
            iou_matrix = build_mask_iou_matrix(pred_masks, gt_masks)

        flags = coco_greedy_tp_flags(iou_matrix, pred_scores, self.iou_thresholds)
        self.scores.append(pred_scores.astype(np.float32))
        for t in self.iou_thresholds:
            self.tp[t].append(flags[t])

    def compute(self, prefix: str = "mask") -> Dict[str, float]:
        if not self.scores:
            return {f"{prefix}/AP": 0.0, f"{prefix}/AP50": 0.0,
                    f"{prefix}/AP75": 0.0, f"{prefix}/mAP": 0.0}
        scores = np.concatenate(self.scores)
        tp_flags = {t: np.concatenate(self.tp[t]) for t in self.iou_thresholds}
        out = compute_coco_ap(scores, tp_flags, self.n_gt, self.iou_thresholds, prefix)
        out[f"{prefix}/mAP"] = out[f"{prefix}/AP"]
        return out


# =============================================================================
# CellMetrics Class
# =============================================================================

class CellMetrics:
    """
    Unified cell segmentation metrics.

    Computes:
    - box_model/*: Box metrics using model-predicted boxes
    - box_mask/*: Box metrics using mask-derived boxes
    - mask/*: Mask metrics using mask IoU matching
    """

    IOU_THRESHOLDS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

    def __init__(
        self,
        score_threshold: float = 0.5,
        downsample_size: int = 288,
    ):
        """
        Args:
            score_threshold: Confidence threshold defining the OPERATING POINT for
                precision/recall/f1. Applied inside update(): callers should hand in
                every detection down to the AP tail (~0.05) and let this class pick
                the operating-point subset, so AP keeps its low-score tail while
                precision/recall/f1 stay defined at exactly this threshold.
            downsample_size: Size to downsample masks for faster IoU computation
        """
        self.score_threshold = score_threshold
        self.downsample_size = downsample_size
        self.reset()

    def reset(self):
        """Reset all accumulators.

        Counts (TP/FP/FN) drive precision/recall/f1. AP additionally needs, for every
        detection, its score and whether it matched -- counts alone cannot produce a
        PR curve. So we also keep one float + one bool-per-threshold per detection
        (~11 bytes each; a 1,290-image val set runs to a few MB).
        """
        # Aggregated counts per IoU threshold
        self.box_model_counts = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in self.IOU_THRESHOLDS}
        self.box_mask_counts = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in self.IOU_THRESHOLDS}
        self.mask_counts = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in self.IOU_THRESHOLDS}
        # IoU/Dice for matched masks (only at 0.5 threshold)
        self.mask_matched_ious = []
        self.mask_matched_dices = []
        # Per-detection records for COCO AP (score + TP flag per IoU threshold).
        self.ap_scores: List[np.ndarray] = []
        self.ap_tp: Dict[float, List[np.ndarray]] = {t: [] for t in self.IOU_THRESHOLDS}
        self.ap_n_gt = 0
        self.num_samples = 0
        logger.info(f"CellMetrics reset (score_threshold={self.score_threshold})")

    def update(
        self,
        pred_masks: List[np.ndarray],
        pred_boxes: np.ndarray,
        pred_scores: np.ndarray,
        gt_masks: List[np.ndarray],
    ):
        """
        Add one sample's predictions and ground truth.

        Runs TWO matchers over one shared IoU matrix:
          * Hungarian, on detections at/above self.score_threshold -> TP/FP/FN counts
            -> precision / recall / f1. Unchanged behavior.
          * COCO greedy, score-ordered, on ALL detections handed in -> per-detection
            TP flags -> AP.

        Args:
            pred_masks: Binary prediction masks (N_pred, H, W). Hand in EVERY detection
                down to the AP tail (~0.05), not just those above the 0.5 operating
                point -- AP needs the low-score tail to trace out the PR curve, and the
                operating-point filter is applied internally.
            pred_boxes: Model-predicted boxes (N_pred, 4). Unused (box metrics skipped).
            pred_scores: Prediction confidence scores (N_pred,). REQUIRED for AP.
            gt_masks: List of binary GT masks (N_gt, H, W)
        """
        self.num_samples += 1

        # Skip empty samples
        if len(pred_masks) == 0 and len(gt_masks) == 0:
            return

        pred_scores = (
            np.zeros(len(pred_masks), dtype=np.float64)
            if pred_scores is None
            else np.asarray(pred_scores, dtype=np.float64).reshape(-1)
        )
        if len(pred_scores) != len(pred_masks):
            raise ValueError(
                f"pred_scores has {len(pred_scores)} entries but there are "
                f"{len(pred_masks)} pred_masks; AP needs one score per detection."
            )

        # Downsample masks for efficiency
        pred_masks_ds = [
            downsample_mask(m, self.downsample_size) if max(m.shape) > self.downsample_size else m
            for m in pred_masks
        ]
        gt_masks_ds = [
            downsample_mask(m, self.downsample_size) if max(m.shape) > self.downsample_size else m
            for m in gt_masks
        ]

        # === Mask Metrics ONLY (box metrics skipped for speed) ===
        # One IoU matrix over ALL detections, shared by both matchers below.
        self.ap_n_gt += len(gt_masks_ds)
        if len(pred_masks_ds) > 0 and len(gt_masks_ds) > 0:
            iou_matrix = build_mask_iou_matrix(pred_masks_ds, gt_masks_ds)
        else:
            iou_matrix = np.zeros((len(pred_masks_ds), len(gt_masks_ds)))

        # --- AP path: COCO greedy, score-ordered, over EVERY detection ---
        if len(pred_masks_ds) > 0:
            tp_flags = coco_greedy_tp_flags(iou_matrix, pred_scores, self.IOU_THRESHOLDS)
            self.ap_scores.append(pred_scores.astype(np.float32))
            for t in self.IOU_THRESHOLDS:
                self.ap_tp[t].append(tp_flags[t])

        # --- Operating-point path: Hungarian, only at/above score_threshold ---
        # Slicing the shared matrix by `keep` gives numerically identical IoUs to
        # building it from the filtered masks, so f1 is unchanged by the AP work.
        keep = pred_scores >= self.score_threshold
        pred_masks_op = [m for m, k in zip(pred_masks_ds, keep) if k]
        iou_matrix_op = iou_matrix[keep] if len(pred_masks_ds) > 0 else iou_matrix

        mask_results, matched_ious, matched_dices = match_masks_all_thresholds(
            pred_masks_op, gt_masks_ds, self.IOU_THRESHOLDS,
            iou_matrix=iou_matrix_op if len(pred_masks_op) > 0 and len(gt_masks_ds) > 0 else None,
        )
        for iou_thresh in self.IOU_THRESHOLDS:
            tp, fp, fn = mask_results[iou_thresh]
            self.mask_counts[iou_thresh]['tp'] += tp
            self.mask_counts[iou_thresh]['fp'] += fp
            self.mask_counts[iou_thresh]['fn'] += fn

        # IoU/Dice collected at lowest threshold (0.5)
        self.mask_matched_ious.extend(matched_ious)
        self.mask_matched_dices.extend(matched_dices)

    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics from accumulated counts.

        Returns:
            Dictionary with prefixed metric names for wandb logging
        """
        if self.num_samples == 0:
            logger.warning("CellMetrics: No samples to compute")
            return self._empty_metrics()

        # Compute final metrics from pre-accumulated counts
        metrics = {}

        # Mask metrics ONLY (box metrics skipped for speed)
        metrics.update(self._compute_detection_metrics(self.mask_counts, 'mask'))

        # Real COCO AP from the per-detection records.
        metrics.update(self._compute_ap_metrics('mask'))

        # Mask quality metrics
        if self.mask_matched_ious:
            metrics['mask/mean_matched_iou'] = float(np.mean(self.mask_matched_ious))
            metrics['mask/mean_matched_dice'] = float(np.mean(self.mask_matched_dices))
        else:
            metrics['mask/mean_matched_iou'] = 0.0
            metrics['mask/mean_matched_dice'] = 0.0

        # Dataset stats
        metrics['num_samples'] = self.num_samples

        logger.info(f"CellMetrics computed on {self.num_samples} samples")
        logger.info(f"  mask: P={metrics['mask/precision@0.5']:.3f}, "
                   f"R={metrics['mask/recall@0.5']:.3f}, F1={metrics['mask/f1@0.5']:.3f}, "
                   f"IoU={metrics['mask/mean_matched_iou']:.3f}, Dice={metrics['mask/mean_matched_dice']:.3f}")

        return metrics

    def _compute_detection_metrics(
        self,
        results: Dict[float, Dict[str, int]],
        prefix: str
    ) -> Dict[str, float]:
        """Precision, recall, F1 at the operating point, from accumulated TP/FP/FN."""
        metrics = {}

        # Mean precision across IoU thresholds. This used to be reported as
        # '{prefix}/mAP', which it never was -- it has no score ranking and no `fn`
        # term, so a model that found 1 of 10 cells scored 1.000. Kept under an
        # honest name so historical runs remain comparable; the real AP now lives at
        # '{prefix}/AP' (see _compute_ap_metrics).
        precision_per_thresh = []
        for iou_thresh in self.IOU_THRESHOLDS:
            r = results[iou_thresh]
            precision_per_thresh.append(r['tp'] / max(r['tp'] + r['fp'], 1))
        metrics[f'{prefix}/mean_precision@0.5:0.95'] = float(np.mean(precision_per_thresh))

        # Precision, Recall, F1 at IoU 0.5
        r_05 = results[0.5]
        precision = r_05['tp'] / max(r_05['tp'] + r_05['fp'], 1)
        recall = r_05['tp'] / max(r_05['tp'] + r_05['fn'], 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-6)

        metrics[f'{prefix}/precision@0.5'] = precision
        metrics[f'{prefix}/recall@0.5'] = recall
        metrics[f'{prefix}/f1@0.5'] = f1

        return metrics

    def _compute_ap_metrics(self, prefix: str) -> Dict[str, float]:
        """Real COCO AP (mAP/AP50/AP75) from the per-detection score+TP records."""
        if not self.ap_scores:
            out = {f'{prefix}/AP': 0.0, f'{prefix}/AP50': 0.0, f'{prefix}/AP75': 0.0}
            out[f'{prefix}/mAP'] = 0.0
            return out

        scores = np.concatenate(self.ap_scores)
        tp_flags = {t: np.concatenate(self.ap_tp[t]) for t in self.IOU_THRESHOLDS}
        out = compute_coco_ap(scores, tp_flags, self.ap_n_gt, self.IOU_THRESHOLDS, prefix)

        # 'mAP' is the conventional name for COCO's AP@[0.5:0.95]. It now holds the
        # real thing. NOTE: values logged before 2026-07-12 under this key were mean
        # precision and are NOT comparable to these.
        out[f'{prefix}/mAP'] = out[f'{prefix}/AP']
        return out

    def _empty_metrics(self) -> Dict[str, float]:
        """Return empty metrics dict."""
        return {
            'mask/precision@0.5': 0.0,
            'mask/recall@0.5': 0.0,
            'mask/f1@0.5': 0.0,
            'mask/AP': 0.0,
            'mask/AP50': 0.0,
            'mask/AP75': 0.0,
            'mask/mAP': 0.0,
            'mask/mean_precision@0.5:0.95': 0.0,
            'mask/mean_matched_iou': 0.0,
            'mask/mean_matched_dice': 0.0,
            'num_samples': 0,
        }

    def get_state(self) -> Dict:
        """Get serializable state for distributed gathering.

        Returns only counts (memory-efficient), not raw masks.
        """
        # AP records are concatenated per rank before shipping: one float32 array and
        # one packed-bool array per IoU threshold, rather than a list-per-image. Same
        # information, far cheaper to pickle through gather_object.
        ap_scores = np.concatenate(self.ap_scores) if self.ap_scores else np.zeros(0, np.float32)
        ap_tp = {
            t: (np.concatenate(self.ap_tp[t]) if self.ap_tp[t] else np.zeros(0, bool))
            for t in self.IOU_THRESHOLDS
        }
        return {
            'box_model_counts': self.box_model_counts,
            'box_mask_counts': self.box_mask_counts,
            'mask_counts': self.mask_counts,
            'mask_matched_ious': self.mask_matched_ious,
            'mask_matched_dices': self.mask_matched_dices,
            'ap_scores': ap_scores,
            'ap_tp': ap_tp,
            'ap_n_gt': self.ap_n_gt,
            'num_samples': self.num_samples,
        }

    def set_state(self, state: Dict):
        """Restore state from a state dictionary."""
        self.box_model_counts = state['box_model_counts']
        self.box_mask_counts = state['box_mask_counts']
        self.mask_counts = state['mask_counts']
        self.mask_matched_ious = state['mask_matched_ious']
        self.mask_matched_dices = state['mask_matched_dices']
        self.ap_scores = [state['ap_scores']] if len(state.get('ap_scores', [])) else []
        self.ap_tp = {
            t: ([state['ap_tp'][t]] if len(state['ap_tp'][t]) else [])
            for t in self.IOU_THRESHOLDS
        } if 'ap_tp' in state else {t: [] for t in self.IOU_THRESHOLDS}
        self.ap_n_gt = state.get('ap_n_gt', 0)
        self.num_samples = state['num_samples']

    @classmethod
    def merge_states(
        cls,
        states: List[Dict],
        score_threshold: float = 0.5,
        downsample_size: int = 288,
    ) -> "CellMetrics":
        """Merge states from multiple processes by summing counts."""
        merged = cls(score_threshold=score_threshold, downsample_size=downsample_size)

        def _add_state(state: Dict):
            """Add a single state's counts to merged."""
            if 'box_model_counts' not in state:
                return  # Empty or invalid state

            # Sum counts for each IoU threshold
            for iou_thresh in cls.IOU_THRESHOLDS:
                for key in ['tp', 'fp', 'fn']:
                    merged.box_model_counts[iou_thresh][key] += state['box_model_counts'][iou_thresh][key]
                    merged.box_mask_counts[iou_thresh][key] += state['box_mask_counts'][iou_thresh][key]
                    merged.mask_counts[iou_thresh][key] += state['mask_counts'][iou_thresh][key]

            # Extend IoU/Dice lists
            merged.mask_matched_ious.extend(state.get('mask_matched_ious', []))
            merged.mask_matched_dices.extend(state.get('mask_matched_dices', []))
            merged.num_samples += state.get('num_samples', 0)

            # Pool the AP records. AP is NOT an average of per-rank APs -- the PR curve
            # has to be traced over one globally score-sorted pool, so the raw
            # detections from every rank must be concatenated here. (Averaging per-rank
            # AP would be wrong, and silently plausible.)
            ap_scores = state.get('ap_scores', None)
            if ap_scores is not None and len(ap_scores):
                merged.ap_scores.append(np.asarray(ap_scores))
                for iou_thresh in cls.IOU_THRESHOLDS:
                    merged.ap_tp[iou_thresh].append(np.asarray(state['ap_tp'][iou_thresh]))
            merged.ap_n_gt += state.get('ap_n_gt', 0)

        for state in states:
            if isinstance(state, list):
                for s in state:
                    _add_state(s)
            else:
                _add_state(state)

        return merged


# =============================================================================
# Convenience Functions for Offline Evaluation
# =============================================================================

def extract_gt_masks(instance_mask: np.ndarray) -> List[np.ndarray]:
    """
    Extract individual binary masks from an instance segmentation label.

    Args:
        instance_mask: (H, W) array where 0=background, 1,2,3...=instance IDs

    Returns:
        List of binary masks, one per instance
    """
    if instance_mask is None:
        return []

    instance_ids = np.unique(instance_mask)
    instance_ids = instance_ids[instance_ids > 0]  # Exclude background

    masks = []
    for inst_id in instance_ids:
        mask = (instance_mask == inst_id).astype(np.uint8)
        masks.append(mask)

    return masks


def extract_pred_masks(
    pred_logits: "torch.Tensor",
    pred_mask_logits: "torch.Tensor",
    score_threshold: float = 0.5,
    mask_threshold: float = 0.5,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Extract binary masks and scores from SAM3 model predictions.

    Args:
        pred_logits: (N, num_classes) classification logits
        pred_mask_logits: (N, H, W) mask logits
        score_threshold: Minimum score to keep a prediction
        mask_threshold: Threshold for binarizing masks

    Returns:
        masks: List of binary masks
        scores: Array of confidence scores for kept masks
    """
    import torch

    # Get scores via sigmoid
    if torch.is_tensor(pred_logits):
        scores = pred_logits.sigmoid().max(dim=-1)[0].detach().cpu().numpy()
    else:
        scores = 1 / (1 + np.exp(-pred_logits.max(axis=-1)))

    # Filter by score
    valid_idx = scores >= score_threshold
    scores = scores[valid_idx]

    # Get masks
    if torch.is_tensor(pred_mask_logits):
        mask_logits = pred_mask_logits[valid_idx].detach().cpu().numpy()
    else:
        mask_logits = pred_mask_logits[valid_idx]

    # Binarize masks
    masks = []
    kept_scores = []
    for i, mask_logit in enumerate(mask_logits):
        # Apply sigmoid
        mask_prob = 1 / (1 + np.exp(-mask_logit))
        binary_mask = (mask_prob > mask_threshold).astype(np.uint8)
        if binary_mask.sum() > 0:  # Skip empty masks
            masks.append(binary_mask)
            kept_scores.append(scores[i])

    return masks, np.array(kept_scores)


def compute_single_image_metrics(
    pred_masks: List[np.ndarray],
    gt_masks: List[np.ndarray],
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute metrics for a single image (convenience function).

    Args:
        pred_masks: List of binary prediction masks
        gt_masks: List of binary ground truth masks
        iou_threshold: IoU threshold for matching

    Returns:
        Dictionary with precision, recall, f1, mean_iou, mean_dice
    """
    if len(pred_masks) == 0 and len(gt_masks) == 0:
        return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0, 'mean_iou': 1.0, 'mean_dice': 1.0}
    if len(pred_masks) == 0:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'mean_iou': 0.0, 'mean_dice': 0.0}
    if len(gt_masks) == 0:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'mean_iou': 0.0, 'mean_dice': 0.0}

    tp, fp, fn, matched_ious, matched_dices = match_by_mask_iou(
        pred_masks, gt_masks, iou_threshold
    )

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-6)

    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
    mean_dice = float(np.mean(matched_dices)) if matched_dices else 0.0

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'mean_iou': mean_iou,
        'mean_dice': mean_dice,
        'tp': tp,
        'fp': fp,
        'fn': fn,
    }
