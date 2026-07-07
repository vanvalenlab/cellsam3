#!/usr/bin/env python3
"""
Compute CellMetrics on the full validation dataset using multi-GPU inference.

Uses HuggingFace Accelerate for distributed data-parallel inference.
Each GPU processes a subset of the validation data, results are gathered at the end.

Usage:
    accelerate launch --num_processes=2 compute_validation_metrics_accelerate.py \
        --checkpoint /path/to/checkpoint.pt --output results.json

    # Or with defaults (inside Docker with 2 GPUs):
    accelerate launch --num_processes=2 compute_validation_metrics_accelerate.py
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
from accelerate import Accelerator
from accelerate.utils import gather_object

# Add paths
sys.path.insert(0, '/workspace/sam3')
sys.path.insert(0, '/workspace')

from sam3.model_builder import build_sam3_image_model
from sam3.train.data.collator import collate_fn_api
from dataset import CellSAM3Dataset


# =============================================================================
# Configuration
# =============================================================================

DEFAULT_CONFIG = {
    'checkpoint_path': '/workspace/checkpoints/tissuenet_unfrozen/latest.pt',
    'bpe_path': '/workspace/sam3/assets/bpe_simple_vocab_16e6.txt.gz',
    'data_dir': '/data1/cellsam/tissuenet_only',
    'output_path': '/workspace/validation_metrics.json',
    'num_queries': 384,
    'score_threshold': 0.5,
    'downsample_size': 288,
    'logit_clamp_value': 10.0,
}

IOU_THRESHOLDS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]


# =============================================================================
# Inline Metric Functions
# =============================================================================

def downsample_mask(mask: np.ndarray, target_size: int = 288) -> np.ndarray:
    """Downsample a mask to target size using nearest-neighbor interpolation."""
    h, w = mask.shape
    if h <= target_size and w <= target_size:
        return mask
    scale = target_size / max(h, w)
    return zoom(mask.astype(np.float32), scale, order=0) > 0.5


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


def get_bbox_from_mask(mask: np.ndarray):
    """Get bounding box [x1, y1, x2, y2] from binary mask."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not np.any(rows) or not np.any(cols):
        return (0, 0, 0, 0)
    y1, y2 = np.where(rows)[0][[0, -1]]
    x1, x2 = np.where(cols)[0][[0, -1]]
    return (int(x1), int(y1), int(x2 + 1), int(y2 + 1))


def compute_box_overlap(box1, box2) -> bool:
    """Check if two boxes overlap."""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    return not (x2_1 <= x1_2 or x2_2 <= x1_1 or y2_1 <= y1_2 or y2_2 <= y1_1)


def extract_boxes_from_masks(masks, image_size):
    """Extract normalized [x1, y1, x2, y2] boxes from binary masks."""
    if not masks:
        return np.array([]).reshape(0, 4)

    h, w = image_size
    boxes = []
    for mask in masks:
        bbox = get_bbox_from_mask(mask)
        x1, y1, x2, y2 = bbox
        boxes.append([x1 / w, y1 / h, x2 / w, y2 / h])

    return np.array(boxes, dtype=np.float32)


def match_by_box_iou(pred_boxes, pred_scores, gt_boxes, iou_threshold=0.5):
    """Match predictions to GT using box IoU with greedy matching."""
    if len(pred_boxes) == 0 and len(gt_boxes) == 0:
        return 0, 0, 0
    if len(pred_boxes) == 0:
        return 0, 0, len(gt_boxes)
    if len(gt_boxes) == 0:
        return 0, len(pred_boxes), 0

    sorted_idx = np.argsort(pred_scores)[::-1]
    pred_boxes = pred_boxes[sorted_idx]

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


def match_by_mask_iou(pred_masks, gt_masks, iou_threshold=0.5):
    """Match predictions to GT using mask IoU with Hungarian matching."""
    if len(pred_masks) == 0 and len(gt_masks) == 0:
        return 0, 0, 0, [], []
    if len(pred_masks) == 0:
        return 0, 0, len(gt_masks), [], []
    if len(gt_masks) == 0:
        return 0, len(pred_masks), 0, [], []

    pred_boxes = [get_bbox_from_mask(m) for m in pred_masks]
    gt_boxes = [get_bbox_from_mask(m) for m in gt_masks]

    iou_matrix = np.zeros((len(pred_masks), len(gt_masks)))
    for i, (pred, pred_box) in enumerate(zip(pred_masks, pred_boxes)):
        for j, (gt, gt_box) in enumerate(zip(gt_masks, gt_boxes)):
            if compute_box_overlap(pred_box, gt_box):
                iou_matrix[i, j] = compute_mask_iou(pred, gt)

    row_ind, col_ind = linear_sum_assignment(-iou_matrix)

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


def run_inference(model, datapoint, device, score_threshold, logit_clamp_value):
    """
    Run inference and return predictions for CellMetrics.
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

        # Model boxes are already in xyxy format (not cxcywh as variable name suggests)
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
    parser = argparse.ArgumentParser(description='Compute validation metrics with multi-GPU')
    parser.add_argument('--checkpoint', type=str, default=DEFAULT_CONFIG['checkpoint_path'],
                        help='Path to model checkpoint')
    parser.add_argument('--data-dir', type=str, default=DEFAULT_CONFIG['data_dir'],
                        help='Path to data directory')
    parser.add_argument('--output', type=str, default=DEFAULT_CONFIG['output_path'],
                        help='Output JSON file path')
    parser.add_argument('--score-threshold', type=float, default=DEFAULT_CONFIG['score_threshold'],
                        help='Score threshold for predictions')
    parser.add_argument('--downsample-size', type=int, default=DEFAULT_CONFIG['downsample_size'],
                        help='Downsample size for mask IoU computation')
    args = parser.parse_args()

    # Initialize Accelerator
    accelerator = Accelerator()
    device = accelerator.device
    is_main = accelerator.is_main_process

    if is_main:
        print(f"="*70)
        print("Multi-GPU Validation Metrics Computation")
        print(f"="*70)
        print(f"Num processes: {accelerator.num_processes}")
        print(f"Device: {device}")
        print(f"Checkpoint: {args.checkpoint}")
        print(f"Data dir: {args.data_dir}")
        print(f"Score threshold: {args.score_threshold}")
        print()

    # Load model on each process
    if is_main:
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
    if is_main:
        print(f"Loading checkpoint: {Path(args.checkpoint).name}")

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)

    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        epoch = checkpoint.get('epoch', 'unknown')
        global_step = checkpoint.get('global_step', 'unknown')
        if is_main:
            print(f"  Epoch: {epoch}, Step: {global_step}")
    else:
        state_dict = checkpoint
        epoch = 'unknown'
        global_step = 'unknown'

    # Remove DDP prefix if present
    if any(k.startswith('module.') for k in state_dict.keys()):
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

    model.load_state_dict(state_dict, strict=False)
    model.to(device)  # Ensure model is on correct device after loading checkpoint
    model.eval()

    if is_main:
        print("Model ready")
        print()

    # Load validation dataset
    if is_main:
        print("Loading validation dataset...")

    val_dataset = CellSAM3Dataset(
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

    if is_main:
        print(f"Validation samples: {len(val_dataset)}")
        print()

    # Shard indices across processes
    total_samples = len(val_dataset)
    indices = list(range(total_samples))

    # Each process gets its shard
    local_indices = indices[accelerator.process_index::accelerator.num_processes]

    if is_main:
        print(f"Process {accelerator.process_index}: processing {len(local_indices)} samples")

    # Initialize local accumulators
    box_model_accum = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in IOU_THRESHOLDS}
    box_mask_accum = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in IOU_THRESHOLDS}
    mask_accum = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in IOU_THRESHOLDS}
    all_matched_ious = []
    all_matched_dices = []
    num_preds_local = 0
    num_gt_local = 0

    # Process local samples
    pbar = tqdm(local_indices, desc=f"GPU {accelerator.process_index}", disable=not is_main)
    for idx in pbar:
        datapoint = val_dataset[idx]

        # Run inference
        pred_masks_list, pred_boxes, pred_scores = run_inference(
            model, datapoint, device,
            args.score_threshold,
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

        # Compute metrics immediately
        sample_results = process_sample_metrics(
            pred_masks_list, pred_boxes, pred_scores, gt_masks_list,
            args.downsample_size
        )

        # Accumulate locally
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

        num_preds_local += len(pred_masks_list)
        num_gt_local += len(gt_masks_list)

        # Memory cleanup
        if len(local_indices) > 0 and local_indices.index(idx) % 50 == 0:
            del pred_masks_list, gt_masks_list, sample_results
            gc.collect()
            torch.cuda.empty_cache()

    # Wait for all processes
    accelerator.wait_for_everyone()

    # Gather results from all processes
    if is_main:
        print("\nGathering results from all processes...")

    # Pack local results into a dictionary for gathering
    local_results = {
        'box_model': box_model_accum,
        'box_mask': box_mask_accum,
        'mask': mask_accum,
        'matched_ious': all_matched_ious,
        'matched_dices': all_matched_dices,
        'num_preds': num_preds_local,
        'num_gt': num_gt_local,
    }

    # Gather all results
    all_results = gather_object([local_results])

    # Compute final metrics on main process
    if is_main:
        # Aggregate from all processes
        final_box_model = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in IOU_THRESHOLDS}
        final_box_mask = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in IOU_THRESHOLDS}
        final_mask = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in IOU_THRESHOLDS}
        final_matched_ious = []
        final_matched_dices = []
        num_preds_total = 0
        num_gt_total = 0

        for proc_results in all_results:
            for t in IOU_THRESHOLDS:
                final_box_model[t]['tp'] += proc_results['box_model'][t]['tp']
                final_box_model[t]['fp'] += proc_results['box_model'][t]['fp']
                final_box_model[t]['fn'] += proc_results['box_model'][t]['fn']

                final_box_mask[t]['tp'] += proc_results['box_mask'][t]['tp']
                final_box_mask[t]['fp'] += proc_results['box_mask'][t]['fp']
                final_box_mask[t]['fn'] += proc_results['box_mask'][t]['fn']

                final_mask[t]['tp'] += proc_results['mask'][t]['tp']
                final_mask[t]['fp'] += proc_results['mask'][t]['fp']
                final_mask[t]['fn'] += proc_results['mask'][t]['fn']

            final_matched_ious.extend(proc_results['matched_ious'])
            final_matched_dices.extend(proc_results['matched_dices'])
            num_preds_total += proc_results['num_preds']
            num_gt_total += proc_results['num_gt']

        print(f"\nTotal predictions: {num_preds_total}")
        print(f"Total GT objects: {num_gt_total}")
        print()

        # Compute final metrics
        def compute_detection_metrics(accum, prefix):
            metrics = {}
            ap_per_thresh = []
            for t in IOU_THRESHOLDS:
                r = accum[t]
                precision = r['tp'] / max(r['tp'] + r['fp'], 1)
                ap_per_thresh.append(precision)
            metrics[f'{prefix}/mAP'] = float(np.mean(ap_per_thresh))

            r_05 = accum[0.5]
            precision = r_05['tp'] / max(r_05['tp'] + r_05['fp'], 1)
            recall = r_05['tp'] / max(r_05['tp'] + r_05['fn'], 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-6)

            metrics[f'{prefix}/precision@0.5'] = precision
            metrics[f'{prefix}/recall@0.5'] = recall
            metrics[f'{prefix}/f1@0.5'] = f1
            return metrics

        results = {}
        results.update(compute_detection_metrics(final_box_model, 'box_model'))
        results.update(compute_detection_metrics(final_box_mask, 'box_mask'))
        results.update(compute_detection_metrics(final_mask, 'mask'))

        if final_matched_ious:
            results['mask/mean_matched_iou'] = float(np.mean(final_matched_ious))
            results['mask/mean_matched_dice'] = float(np.mean(final_matched_dices))
        else:
            results['mask/mean_matched_iou'] = 0.0
            results['mask/mean_matched_dice'] = 0.0

        results['num_samples'] = total_samples

        # Add metadata
        results['metadata'] = {
            'checkpoint': str(args.checkpoint),
            'checkpoint_epoch': epoch,
            'checkpoint_step': global_step,
            'data_dir': str(args.data_dir),
            'num_samples': total_samples,
            'score_threshold': args.score_threshold,
            'downsample_size': args.downsample_size,
            'total_predictions': num_preds_total,
            'total_gt_objects': num_gt_total,
            'num_gpus': accelerator.num_processes,
            'computed_at': datetime.now().isoformat(),
        }

        # Print summary
        print()
        print("="*70)
        print("CELLMETRICS RESULTS")
        print("="*70)
        print(f"Samples: {total_samples}")
        print(f"GPUs: {accelerator.num_processes}")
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
