#!/usr/bin/env python3
"""Offline validation: score a checkpoint over the whole validation set, write JSON.

    python -m cellsam3.training.evaluate \
        --checkpoint /path/to/checkpoint.pt --output results.json

Runs inference on every validation sample and accumulates metrics INCREMENTALLY -- per-image
masks are scored and discarded rather than collected, because holding them for a full split
exhausts host memory long before the split ends.

REPORT BOTH OBJECTIVES. This writes ``f1@0.5`` and COCO ``AP``, and they disagree in a
load-bearing way: f1@0.5 is nearly blind to boundary quality. Quoting one alone hides real
regressions, so quote both, and say which split produced them.

``--ap-score-threshold`` is the low-score tail fed to COCO AP so it can trace the PR curve;
0.05 is the COCO convention. Raising it toward ``--score-threshold`` truncates the curve and
biases AP UPWARD -- it is not a tuning knob.

(Named ``compute_validation_metrics.py`` in the training repo; the docstring here used to
still print that name, which pointed at a file this repo does not contain.)
"""

import sys
import os
import json
import gc
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from dataclasses import fields, is_dataclass
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import zoom

# NOTE: no sys.path surgery. SAM3 lives at /opt/sam3 inside the container and is already on
# PYTHONPATH (along with the repo). This file used to insert '/workspace/sam3', which does not
# exist in the image -- a no-op that quietly implied the wrong location to anyone reading it.

from sam3.model_builder import build_sam3_image_model
from sam3.train.data.collator import collate_fn_api
from cellsam3.training.data import CellSAM3FlatDataset


# =============================================================================
# Configuration
# =============================================================================

DEFAULT_CONFIG = {
    'checkpoint_path': '/workspace/checkpoints/tissuenet_unfrozen/latest.pt',
    'bpe_path': '/workspace/sam3/assets/bpe_simple_vocab_16e6.txt.gz',
    'data_dir': '/data1/cellsam/tissuenet_only',
    'output_path': '/workspace/validation_metrics.json',
    'num_queries': 384,
    'score_threshold': 0.5,      # operating point for precision/recall/f1
    'ap_score_threshold': 0.05,  # low tail COCO AP needs to trace the PR curve
    'downsample_size': 288,
    'logit_clamp_value': 10.0,
}

IOU_THRESHOLDS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

# Real COCO AP lives in metrics.py -- the single implementation shared by the trainer,
# this script, and the E3.x arms. Before 2026-07-12 each of them hand-rolled a "mAP"
# that was really mean PRECISION (no ranking, no PR curve, no `fn`), so a model that
# found 1 of 10 cells scored 1.000.
from cellsam3.training.metrics import APAccumulator


# =============================================================================
# Metric primitives — imported, NOT redefined.
# =============================================================================
# These nine helpers used to be copy-pasted into this file. That is exactly how the
# "mAP" bug survived: the same formula lived in two places and only one got fixed.
# There is now one implementation, in metrics.py, and this script uses it.
from cellsam3.training.metrics import (
    downsample_mask,
    compute_mask_iou,
    compute_mask_dice,
    compute_box_iou,
    get_bbox_from_mask,
    compute_box_overlap,
    extract_boxes_from_masks,
    match_by_box_iou,
    match_by_mask_iou,
)



def process_sample_metrics(pred_masks, pred_boxes, pred_scores, gt_masks, downsample_size):
    """
    Process a single sample and return accumulated metrics.
    Does NOT store masks - computes immediately and returns counts.
    """
    results = {
        'box_model': {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in IOU_THRESHOLDS},
        'box_mask': {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in IOU_THRESHOLDS},
        'mask': {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in IOU_THRESHOLDS},
        'matched_ious': [],
        'matched_dices': [],
    }

    if len(pred_masks) == 0 and len(gt_masks) == 0:
        return results

    # Downsample masks immediately
    pred_masks_ds = [
        downsample_mask(m, downsample_size) if max(m.shape) > downsample_size else m
        for m in pred_masks
    ]
    gt_masks_ds = [
        downsample_mask(m, downsample_size) if max(m.shape) > downsample_size else m
        for m in gt_masks
    ]

    # Get image size
    if pred_masks_ds:
        img_size = pred_masks_ds[0].shape
    elif gt_masks_ds:
        img_size = gt_masks_ds[0].shape
    else:
        img_size = (downsample_size, downsample_size)

    # Extract boxes from masks
    pred_boxes_from_mask = extract_boxes_from_masks(pred_masks_ds, img_size)
    gt_boxes = extract_boxes_from_masks(gt_masks_ds, img_size)

    # Box Model metrics
    for iou_thresh in IOU_THRESHOLDS:
        if len(pred_boxes) > 0:
            tp, fp, fn = match_by_box_iou(pred_boxes, pred_scores, gt_boxes, iou_thresh)
        else:
            tp, fp, fn = 0, 0, len(gt_boxes)
        results['box_model'][iou_thresh]['tp'] = tp
        results['box_model'][iou_thresh]['fp'] = fp
        results['box_model'][iou_thresh]['fn'] = fn

    # Box Mask metrics
    for iou_thresh in IOU_THRESHOLDS:
        if len(pred_boxes_from_mask) > 0:
            tp, fp, fn = match_by_box_iou(pred_boxes_from_mask, pred_scores, gt_boxes, iou_thresh)
        else:
            tp, fp, fn = 0, 0, len(gt_boxes)
        results['box_mask'][iou_thresh]['tp'] = tp
        results['box_mask'][iou_thresh]['fp'] = fp
        results['box_mask'][iou_thresh]['fn'] = fn

    # Mask metrics
    for iou_thresh in IOU_THRESHOLDS:
        tp, fp, fn, matched_ious, matched_dices = match_by_mask_iou(
            pred_masks_ds, gt_masks_ds, iou_thresh
        )
        results['mask'][iou_thresh]['tp'] = tp
        results['mask'][iou_thresh]['fp'] = fp
        results['mask'][iou_thresh]['fn'] = fn

        if iou_thresh == 0.5:
            results['matched_ious'] = matched_ious
            results['matched_dices'] = matched_dices

    return results


# =============================================================================
# Helper Functions
# =============================================================================

def move_batch_to_device(batch, device):
    """Recursively move all tensors in batch to device."""
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    elif is_dataclass(batch):
        for field in fields(batch):
            value = getattr(batch, field.name)
            setattr(batch, field.name, move_batch_to_device(value, device))
        return batch
    elif isinstance(batch, dict):
        return {k: move_batch_to_device(v, device) for k, v in batch.items()}
    elif isinstance(batch, list):
        return [move_batch_to_device(item, device) for item in batch]
    elif isinstance(batch, tuple):
        return tuple(move_batch_to_device(item, device) for item in batch)
    else:
        return batch


def expand_query_embeddings(model, num_queries: int, device):
    """Expand query embeddings from default 200 to num_queries."""
    if num_queries <= 200:
        return

    decoder = model.transformer.decoder

    # Expand query_embed
    old_embed = decoder.query_embed.weight.data.clone()
    d_model = old_embed.shape[1]

    decoder.query_embed = nn.Embedding(num_queries, d_model).to(device)
    decoder.query_embed.weight.data[:200] = old_embed
    torch.manual_seed(42)
    sample_indices = torch.randint(0, 200, (num_queries - 200,))
    decoder.query_embed.weight.data[200:] = old_embed[sample_indices]
    decoder.query_embed.weight.data[200:] += torch.randn_like(
        decoder.query_embed.weight.data[200:]
    ) * 0.01

    # Expand reference_points
    old_ref = decoder.reference_points.weight.data.clone()
    decoder.reference_points = nn.Embedding(num_queries, 4).to(device)
    decoder.reference_points.weight.data[:200] = old_ref
    decoder.reference_points.weight.data[200:] = old_ref[sample_indices]
    decoder.reference_points.weight.data[200:] += torch.randn_like(
        decoder.reference_points.weight.data[200:]
    ) * 0.01

    decoder.num_queries = num_queries
    print(f"Expanded query embeddings: 200 -> {num_queries}")


def run_inference(model, datapoint, device, score_threshold, logit_clamp_value):
    """
    Run inference and return predictions for CellMetrics.

    Returns:
        pred_masks_list: List of binary masks as numpy arrays
        pred_boxes: (N, 4) numpy array in [x1, y1, x2, y2] normalized format
        pred_scores: (N,) numpy array of confidence scores
    """
    with torch.no_grad():
        batch_dict = collate_fn_api(
            batch=[datapoint],
            dict_key='all',
            with_seg_masks=True,
            repeats=0
        )

        batch = batch_dict['all']
        batch = move_batch_to_device(batch, device)

        outputs = model(batch)
        last_stage = outputs[-1] if isinstance(outputs, list) else outputs

        pred_logits = last_stage['pred_logits'][0]
        pred_boxes = last_stage['pred_boxes'][0]

        if 'pred_masks' not in last_stage or last_stage['pred_masks'] is None:
            return [], np.array([]).reshape(0, 4), np.array([])

        pred_masks = last_stage['pred_masks'][0]

        # Clamp and compute scores
        pred_logits = pred_logits.clamp(-logit_clamp_value, logit_clamp_value)
        pred_scores = pred_logits.sigmoid().max(dim=-1)[0]

        # Filter by threshold
        valid_idx = pred_scores >= score_threshold

        if not valid_idx.any():
            return [], np.array([]).reshape(0, 4), np.array([])

        pred_scores_np = pred_scores[valid_idx].cpu().numpy()
        pred_boxes_valid = pred_boxes[valid_idx]
        pred_masks_valid = pred_masks[valid_idx]

        # Model boxes are already in xyxy format
        pred_boxes_xyxy = pred_boxes_valid.cpu().numpy()

        # Convert masks to binary
        pred_masks_valid = pred_masks_valid.clamp(-logit_clamp_value, logit_clamp_value)
        pred_masks_np = (pred_masks_valid.sigmoid() > 0.5).cpu().numpy()
        pred_masks_list = [pred_masks_np[i].astype(np.float32) for i in range(len(pred_masks_np))]

        return pred_masks_list, pred_boxes_xyxy, pred_scores_np


# =============================================================================
# Main
# =============================================================================

def main():
    """Parse arguments, score the checkpoint over the validation set, write the JSON.

    Straight-line by design -- build model, expand query embeddings, load the checkpoint (tolerating
    both a raw state dict and a training checkpoint, and stripping any ``module.`` DDP prefix),
    stream the validation set, then write metrics. Loading is ``strict=False`` because a fine-tuned
    checkpoint legitimately omits buffers the builder recreates.
    """
    parser = argparse.ArgumentParser(description='Compute validation metrics')
    parser.add_argument('--checkpoint', type=str, default=DEFAULT_CONFIG['checkpoint_path'],
                        help='Path to model checkpoint')
    parser.add_argument('--data-dir', type=str, default=DEFAULT_CONFIG['data_dir'],
                        help='Path to data directory')
    parser.add_argument('--output', type=str, default=DEFAULT_CONFIG['output_path'],
                        help='Output JSON file path')
    parser.add_argument('--score-threshold', type=float, default=DEFAULT_CONFIG['score_threshold'],
                        help='Operating point for precision/recall/f1')
    parser.add_argument('--ap-score-threshold', type=float,
                        default=DEFAULT_CONFIG['ap_score_threshold'],
                        help='Low score tail fed to COCO AP so it can trace the PR curve. '
                             'Raising this toward --score-threshold truncates the curve and '
                             'biases AP upward; 0.05 is the COCO convention.')
    parser.add_argument('--downsample-size', type=int, default=DEFAULT_CONFIG['downsample_size'],
                        help='Downsample size for mask IoU computation')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Data dir: {args.data_dir}")
    print(f"Score threshold (operating point): {args.score_threshold}")
    print(f"AP score threshold (PR tail):      {args.ap_score_threshold}")
    print()

    # Load model
    print("Loading model...")
    model = build_sam3_image_model(
        bpe_path=DEFAULT_CONFIG['bpe_path'],
        device=device,
        eval_mode=True,
        load_from_HF=False,
        enable_segmentation=True
    )

    expand_query_embeddings(model, DEFAULT_CONFIG['num_queries'], device)

    # Load checkpoint
    print(f"Loading checkpoint: {Path(args.checkpoint).name}")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)

    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        epoch = checkpoint.get('epoch', 'unknown')
        global_step = checkpoint.get('global_step', 'unknown')
        print(f"  Epoch: {epoch}, Step: {global_step}")
    else:
        state_dict = checkpoint
        epoch = 'unknown'
        global_step = 'unknown'

    # Remove DDP prefix if present
    if any(k.startswith('module.') for k in state_dict.keys()):
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

    model.load_state_dict(state_dict, strict=False)
    model.eval()
    print("Model ready")
    print()

    # Load validation dataset
    print("Loading validation dataset...")
    val_dataset = CellSAM3FlatDataset(
        data_dir=args.data_dir,
        split='val',
        text_prompt='wholecell',
        max_objects_per_image=256,
        min_mask_area=100,
        image_size=[1008, 1008],
        apply_augmentation=False,
        data_prefix='combined',
        use_label_types=True
    )
    print(f"Validation samples: {len(val_dataset)}")
    print()

    # Initialize accumulators for incremental computation (MEMORY-EFFICIENT)
    box_model_accum = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in IOU_THRESHOLDS}
    box_mask_accum = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in IOU_THRESHOLDS}
    mask_accum = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in IOU_THRESHOLDS}
    all_matched_ious = []
    all_matched_dices = []
    # Real COCO AP needs per-detection score + match status, which the count
    # accumulators above throw away. See metrics.APAccumulator.
    ap_accum = APAccumulator(IOU_THRESHOLDS)

    # Process all samples
    print("Running inference on validation set...")
    print("(Memory-efficient mode: computing metrics incrementally)")
    num_preds_total = 0
    num_gt_total = 0

    for idx in tqdm(range(len(val_dataset)), desc="Processing"):
        datapoint = val_dataset[idx]

        # Run inference down to the AP TAIL, not the reporting operating point:
        # AP integrates a PR curve and needs the low-score detections. The
        # operating-point subset is taken below for the count-based metrics.
        pred_masks_list, pred_boxes, pred_scores = run_inference(
            model, datapoint, device,
            args.ap_score_threshold,
            DEFAULT_CONFIG['logit_clamp_value']
        )

        # Get GT masks
        image_obj = datapoint.images[0]
        gt_objects = image_obj.objects

        if len(gt_objects) > 0:
            gt_masks_tensor = torch.stack([obj.segment.float() for obj in gt_objects])
            gt_masks_np = gt_masks_tensor.cpu().numpy()
            gt_masks_list = [gt_masks_np[i] for i in range(len(gt_masks_np))]
        else:
            gt_masks_list = []

        # --- AP path: every detection, incl. the low-score tail (score-ordered) ---
        ap_pred_ds = [
            downsample_mask(m, args.downsample_size)
            if max(m.shape) > args.downsample_size else m
            for m in pred_masks_list
        ]
        ap_gt_ds = [
            downsample_mask(m, args.downsample_size)
            if max(m.shape) > args.downsample_size else m
            for m in gt_masks_list
        ]
        ap_accum.add_sample(ap_pred_ds, pred_scores, ap_gt_ds)

        # --- Operating-point path: counts -> precision/recall/f1, unchanged ---
        op_keep = np.asarray(pred_scores) >= args.score_threshold
        op_masks = [m for m, k in zip(pred_masks_list, op_keep) if k]
        op_boxes = pred_boxes[op_keep] if len(pred_boxes) else pred_boxes
        op_scores = np.asarray(pred_scores)[op_keep]

        # Compute metrics for this sample immediately (no storage)
        sample_results = process_sample_metrics(
            op_masks, op_boxes, op_scores, gt_masks_list,
            args.downsample_size
        )

        # Accumulate results
        for t in IOU_THRESHOLDS:
            box_model_accum[t]['tp'] += sample_results['box_model'][t]['tp']
            box_model_accum[t]['fp'] += sample_results['box_model'][t]['fp']
            box_model_accum[t]['fn'] += sample_results['box_model'][t]['fn']

            box_mask_accum[t]['tp'] += sample_results['box_mask'][t]['tp']
            box_mask_accum[t]['fp'] += sample_results['box_mask'][t]['fp']
            box_mask_accum[t]['fn'] += sample_results['box_mask'][t]['fn']

            mask_accum[t]['tp'] += sample_results['mask'][t]['tp']
            mask_accum[t]['fp'] += sample_results['mask'][t]['fp']
            mask_accum[t]['fn'] += sample_results['mask'][t]['fn']

        all_matched_ious.extend(sample_results['matched_ious'])
        all_matched_dices.extend(sample_results['matched_dices'])

        num_preds_total += len(op_masks)  # at the operating point, not the AP tail
        num_gt_total += len(gt_masks_list)

        # Aggressive memory cleanup every 50 samples
        if idx % 50 == 0:
            del pred_masks_list, gt_masks_list, sample_results
            gc.collect()
            torch.cuda.empty_cache()

    print(f"\nTotal predictions: {num_preds_total}")
    print(f"Total GT objects: {num_gt_total}")
    print()

    # Compute final metrics from accumulated counts
    print("Computing final metrics...")

    def compute_detection_metrics(accum, prefix):
        """Turn a threshold-keyed tp/fp/fn accumulator into reported metrics.

        ``mean_precision@0.5:0.95`` is mean PRECISION and is named that deliberately. It was reported
        as ``mAP`` until 2026-07-12, which it never was -- no score ranking, no PR integration and no
        ``fn`` term, so a model that found 1 of 10 cells scored a perfect 1.000. Real AP comes from the
        COCO accumulator instead.
        """
        metrics = {}
        # Mean precision across IoU thresholds. Reported as '{prefix}/mAP' until
        # 2026-07-12, which it never was -- no score ranking, no PR integration, no
        # `fn` term. Kept under its honest name; real AP comes from ap_accum below.
        precision_per_thresh = []
        for t in IOU_THRESHOLDS:
            r = accum[t]
            precision = r['tp'] / max(r['tp'] + r['fp'], 1)
            precision_per_thresh.append(precision)
        metrics[f'{prefix}/mean_precision@0.5:0.95'] = float(np.mean(precision_per_thresh))

        r_05 = accum[0.5]
        precision = r_05['tp'] / max(r_05['tp'] + r_05['fp'], 1)
        recall = r_05['tp'] / max(r_05['tp'] + r_05['fn'], 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-6)

        metrics[f'{prefix}/precision@0.5'] = precision
        metrics[f'{prefix}/recall@0.5'] = recall
        metrics[f'{prefix}/f1@0.5'] = f1
        return metrics

    results = {}
    results.update(compute_detection_metrics(box_model_accum, 'box_model'))
    results.update(compute_detection_metrics(box_mask_accum, 'box_mask'))
    results.update(compute_detection_metrics(mask_accum, 'mask'))
    # Real COCO AP: mask/AP, mask/AP50, mask/AP75, and mask/mAP (= mask/AP).
    results.update(ap_accum.compute('mask'))

    if all_matched_ious:
        results['mask/mean_matched_iou'] = float(np.mean(all_matched_ious))
        results['mask/mean_matched_dice'] = float(np.mean(all_matched_dices))
    else:
        results['mask/mean_matched_iou'] = 0.0
        results['mask/mean_matched_dice'] = 0.0

    results['num_samples'] = len(val_dataset)

    # Add metadata
    results['metadata'] = {
        'checkpoint': str(args.checkpoint),
        'checkpoint_epoch': epoch,
        'checkpoint_step': global_step,
        'data_dir': str(args.data_dir),
        'num_samples': len(val_dataset),
        'score_threshold': args.score_threshold,
        'downsample_size': args.downsample_size,
        'total_predictions': num_preds_total,
        'total_gt_objects': num_gt_total,
        'computed_at': datetime.now().isoformat(),
    }

    # Print summary
    print()
    print("="*70)
    print("CELLMETRICS RESULTS")
    print("="*70)
    print(f"Samples: {len(val_dataset)}")
    print()
    print("Box Model (model-predicted boxes):")
    print(f"  F1@0.5: {results['box_model/f1@0.5']:.4f}")
    print(f"  Precision@0.5: {results['box_model/precision@0.5']:.4f}")
    print(f"  Recall@0.5: {results['box_model/recall@0.5']:.4f}")
    print()
    print("Box Mask (mask-derived boxes):")
    print(f"  F1@0.5: {results['box_mask/f1@0.5']:.4f}")
    print(f"  Precision@0.5: {results['box_mask/precision@0.5']:.4f}")
    print(f"  Recall@0.5: {results['box_mask/recall@0.5']:.4f}")
    print()
    print("Mask (mask IoU matching):")
    print(f"  F1@0.5: {results['mask/f1@0.5']:.4f}")
    print(f"  Precision@0.5: {results['mask/precision@0.5']:.4f}")
    print(f"  Recall@0.5: {results['mask/recall@0.5']:.4f}")
    print(f"  Mean Matched IoU: {results['mask/mean_matched_iou']:.4f}")
    print(f"  Mean Matched Dice: {results['mask/mean_matched_dice']:.4f}")
    print("="*70)

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {output_path}")


if __name__ == '__main__':
    main()
