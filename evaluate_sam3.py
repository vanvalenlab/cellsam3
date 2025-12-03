#!/usr/bin/env python3
"""
Evaluate SAM3 on CellSAM3 validation set.

Uses multi-GPU for distributed inference, then gathers predictions
on main process for metric computation (avoids NCCL hangs).

Usage:
    # Single GPU:
    python evaluate_sam3.py --data-dir /data1/cellsam/compiled --max-samples 100

    # Multi-GPU with Accelerate:
    accelerate launch --num_processes=2 evaluate_sam3.py --data-dir /data1/cellsam/compiled
"""

import os
import sys
import argparse
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
from tqdm import tqdm
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import gather_object

# Apply patches before importing SAM3
debug_dir = os.path.join(os.path.dirname(__file__), 'debug')
if debug_dir not in sys.path:
    sys.path.insert(0, debug_dir)

try:
    from box_ops_patch import apply_patch as apply_box_ops_patch
    apply_box_ops_patch()
except ImportError:
    pass

# SAM3 imports
from sam3.model_builder import build_sam3_image_model
from sam3.train.data.collator import collate_fn_api
from sam3.model.utils.misc import copy_data_to_device

# Local imports
from dataset import CellSAM3Dataset
from metrics import (
    downsample_mask,
    compute_mask_iou,
    compute_mask_dice,
    get_bbox_from_mask,
    compute_box_overlap,
    match_instances_hungarian,
    extract_instance_masks,
    extract_gt_instance_masks,
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Note: Core metric functions are now imported from metrics module:
# - downsample_mask, compute_mask_iou, compute_mask_dice
# - get_bbox_from_mask, compute_box_overlap, match_instances_hungarian
# - extract_instance_masks, extract_gt_instance_masks


class DistributedSAM3Evaluator:
    """Evaluate SAM3 using distributed inference, local metric computation."""

    def __init__(
        self,
        accelerator: Accelerator,
        model: torch.nn.Module,
        raw_masks: np.ndarray,
        image_size: Tuple[int, int] = (1008, 1008),
        score_threshold: float = 0.5,
        mask_threshold: float = 0.5,
        iou_thresholds: List[float] = None,
    ):
        self.accelerator = accelerator
        self.model = model
        self.raw_masks = raw_masks  # (N, H, W) instance segmentation masks
        self.image_size = image_size
        self.score_threshold = score_threshold
        self.mask_threshold = mask_threshold
        self.iou_thresholds = iou_thresholds or [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

        self.model.eval()

    def _get_sample_index(self, batch, batch_idx: int) -> int:
        """Get the original sample index from batch metadata."""
        if hasattr(batch, 'find_metadatas') and len(batch.find_metadatas) > batch_idx:
            metadata = batch.find_metadatas[batch_idx]
            if hasattr(metadata, 'coco_image_id'):
                idx = metadata.coco_image_id
                if torch.is_tensor(idx):
                    idx = idx.item() if idx.numel() == 1 else idx[0].item()
                return int(idx)
        return -1

    @torch.no_grad()
    def run_inference(
        self,
        dataloader,
        max_samples: Optional[int] = None,
    ) -> List[Dict]:
        """
        Run distributed inference, collecting predictions on each rank.

        Returns:
            List of sample results (predictions + ground truth)
        """
        local_results = []
        num_samples = 0

        pbar = tqdm(
            dataloader,
            desc=f"Inference (rank {self.accelerator.process_index})",
            disable=not self.accelerator.is_main_process,
        )

        for batch in pbar:
            if max_samples and num_samples >= max_samples:
                break

            # Handle batch format
            if isinstance(batch, dict):
                batch = batch.get("all", batch)

            # Move to device
            batch = copy_data_to_device(batch, self.accelerator.device, non_blocking=True)

            # Forward pass (no autocast - SAM3 handles dtypes internally)
            outputs = self.model(batch)

            # Process each sample in batch
            batch_size = len(batch.find_targets) if hasattr(batch, 'find_targets') else 1

            for b_idx in range(batch_size):
                # Get sample index from metadata
                sample_idx = self._get_sample_index(batch, b_idx)

                # Extract predictions
                pred_masks, pred_scores = self._extract_predictions(
                    outputs, b_idx, target_size=self.image_size
                )
                pred_instances = extract_instance_masks(
                    pred_masks, pred_scores,
                    self.score_threshold, self.mask_threshold
                )

                # Get ground truth from raw masks array
                if sample_idx >= 0 and sample_idx < len(self.raw_masks):
                    gt_mask = self.raw_masks[sample_idx]
                    gt_instances = extract_gt_instance_masks(gt_mask)
                else:
                    gt_instances = []

                # Store results (downsample masks and pre-compute bboxes)
                pred_masks_ds = [downsample_mask(m).astype(np.uint8) for m in pred_instances]
                gt_masks_ds = [downsample_mask(m).astype(np.uint8) for m in gt_instances]
                result = {
                    'pred_masks': pred_masks_ds,
                    'gt_masks': gt_masks_ds,
                    'pred_boxes': [get_bbox_from_mask(m) for m in pred_masks_ds],
                    'gt_boxes': [get_bbox_from_mask(m) for m in gt_masks_ds],
                    'num_pred': len(pred_instances),
                    'num_gt': len(gt_instances),
                    'sample_idx': sample_idx,
                }
                local_results.append(result)
                num_samples += 1

            if num_samples % 10 == 0:
                pbar.set_postfix({'samples': num_samples, 'pred': len(pred_instances), 'gt': len(gt_instances)})

        return local_results

    def gather_and_compute_metrics(self, local_results: List[Dict]) -> Dict[str, float]:
        """
        Gather results from all ranks and compute metrics on main process.

        This avoids NCCL hangs by not using distributed ops during metric computation.
        """
        # Wait for all processes
        self.accelerator.wait_for_everyone()

        # Gather results from all processes using Accelerate's gather_object
        # This uses pickle-based gathering which is safer than NCCL for complex objects
        all_results = gather_object(local_results)

        # Only compute metrics on main process
        if not self.accelerator.is_main_process:
            return {}

        # Flatten results from all ranks
        logger.info(f"Gathered {len(all_results)} results from all ranks")

        return self._compute_metrics(all_results)

    def _compute_metrics(self, all_results: List[Dict]) -> Dict[str, float]:
        """Compute metrics from gathered results."""
        # Accumulators for per-threshold metrics
        results_per_threshold = {t: {'tp': 0, 'fp': 0, 'fn': 0} for t in self.iou_thresholds}

        # Accumulators for mask quality
        matched_ious = []
        matched_dices = []

        total_pred_instances = 0
        total_gt_instances = 0

        logger.info(f"Computing metrics on {len(all_results)} samples...")

        for result in tqdm(all_results, desc="Computing metrics"):
            pred_masks = result['pred_masks']
            gt_masks = result['gt_masks']
            pred_boxes = result.get('pred_boxes')
            gt_boxes = result.get('gt_boxes')

            total_pred_instances += len(pred_masks)
            total_gt_instances += len(gt_masks)

            # Compute metrics at each IoU threshold
            for iou_thresh in self.iou_thresholds:
                matches, fp, fn, match_ious = match_instances_hungarian(
                    pred_masks, gt_masks,
                    pred_boxes=pred_boxes,
                    gt_boxes=gt_boxes,
                    iou_threshold=iou_thresh
                )
                results_per_threshold[iou_thresh]['tp'] += len(matches)
                results_per_threshold[iou_thresh]['fp'] += fp
                results_per_threshold[iou_thresh]['fn'] += fn

                # Collect IoUs for matched pairs (at threshold 0.5)
                if iou_thresh == 0.5:
                    matched_ious.extend(match_ious)
                    for pred_idx, gt_idx in matches:
                        dice = compute_mask_dice(pred_masks[pred_idx], gt_masks[gt_idx])
                        matched_dices.append(dice)

        # Compute final metrics
        metrics = {}

        # AP per threshold
        ap_per_thresh = []
        for iou_thresh in self.iou_thresholds:
            r = results_per_threshold[iou_thresh]
            precision = r['tp'] / max(r['tp'] + r['fp'], 1)
            ap_per_thresh.append(precision)
            metrics[f'AP@{iou_thresh:.2f}'] = precision

        # mAP (COCO-style: average over thresholds)
        metrics['mAP'] = np.mean(ap_per_thresh)
        metrics['AP@0.50'] = ap_per_thresh[0]
        metrics['AP@0.75'] = ap_per_thresh[5] if len(ap_per_thresh) > 5 else 0.0

        # Precision, Recall, F1 at IoU 0.5
        r_05 = results_per_threshold[0.5]
        precision_05 = r_05['tp'] / max(r_05['tp'] + r_05['fp'], 1)
        recall_05 = r_05['tp'] / max(r_05['tp'] + r_05['fn'], 1)
        f1_05 = 2 * precision_05 * recall_05 / max(precision_05 + recall_05, 1e-6)

        metrics['precision@0.5'] = precision_05
        metrics['recall@0.5'] = recall_05
        metrics['f1@0.5'] = f1_05

        # Mask quality for matched pairs
        if matched_ious:
            metrics['mean_matched_iou'] = np.mean(matched_ious)
            metrics['mean_matched_dice'] = np.mean(matched_dices)
        else:
            metrics['mean_matched_iou'] = 0.0
            metrics['mean_matched_dice'] = 0.0

        # Dataset statistics
        metrics['num_samples'] = len(all_results)
        metrics['total_predictions'] = total_pred_instances
        metrics['total_gt_instances'] = total_gt_instances
        metrics['avg_pred_per_image'] = total_pred_instances / max(len(all_results), 1)
        metrics['avg_gt_per_image'] = total_gt_instances / max(len(all_results), 1)

        return metrics

    def _extract_predictions(
        self,
        outputs,
        batch_idx: int,
        target_size: Tuple[int, int] = (1008, 1008),
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract prediction masks and scores from SAM3 output.

        SAM3 output structure:
        - outputs.output[batch_idx][0] is a dict with:
          - 'pred_masks': [1, num_queries, H, W] (at 288x288 resolution)
          - 'pred_logits': [1, num_queries, 1]
        """
        pred_masks = None
        pred_scores = None

        # SAM3 output is nested: outputs.output[batch][stage] -> dict
        if hasattr(outputs, 'output') and outputs.output:
            if len(outputs.output) > batch_idx:
                batch_output = outputs.output[batch_idx]
                if isinstance(batch_output, list) and len(batch_output) > 0:
                    # Get the final stage output (usually index 0)
                    stage_output = batch_output[0]

                    if isinstance(stage_output, dict):
                        if 'pred_masks' in stage_output:
                            pred_masks = stage_output['pred_masks']  # [1, num_queries, H, W]
                            # Remove batch dim if present
                            if pred_masks.dim() == 4 and pred_masks.shape[0] == 1:
                                pred_masks = pred_masks.squeeze(0)  # [num_queries, H, W]

                            # Upsample masks to target size (288 -> 1008)
                            if pred_masks.shape[-1] != target_size[-1]:
                                pred_masks = torch.nn.functional.interpolate(
                                    pred_masks.unsqueeze(0).float(),
                                    size=target_size,
                                    mode='bilinear',
                                    align_corners=False,
                                ).squeeze(0)

                        if 'pred_logits' in stage_output:
                            logits = stage_output['pred_logits']  # [1, num_queries, 1]
                            # Remove batch dim and apply sigmoid
                            if logits.dim() == 3:
                                logits = logits.squeeze(0)  # [num_queries, 1]
                            pred_scores = logits.sigmoid().squeeze(-1)  # [num_queries]

        # Fallback: try find_stages (training output format)
        if pred_masks is None and hasattr(outputs, 'find_stages') and outputs.find_stages:
            last_stage = outputs.find_stages[-1]
            if isinstance(last_stage, list) and len(last_stage) > batch_idx:
                stage_output = last_stage[batch_idx]
            elif isinstance(last_stage, dict):
                stage_output = last_stage
            else:
                stage_output = None

            if stage_output and isinstance(stage_output, dict):
                if 'pred_masks' in stage_output:
                    pred_masks = stage_output['pred_masks']
                if 'pred_logits' in stage_output:
                    pred_scores = stage_output['pred_logits'].sigmoid().max(dim=-1)[0]

        # Default scores if we have masks but no scores
        if pred_masks is not None and pred_scores is None:
            pred_scores = torch.ones(len(pred_masks), device=pred_masks.device)

        return pred_masks, pred_scores


def main():
    parser = argparse.ArgumentParser(description="Evaluate SAM3 on validation set")
    parser.add_argument("--data-dir", type=str, default="/data1/cellsam/compiled",
                        help="Path to compiled dataset")
    parser.add_argument("--data-prefix", type=str, default="combined",
                        help="Dataset prefix")
    parser.add_argument("--bpe-path", type=str,
                        default="./sam3/assets/bpe_simple_vocab_16e6.txt.gz",
                        help="Path to BPE vocab")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Max samples to evaluate (None = all)")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Batch size per GPU")
    parser.add_argument("--score-threshold", type=float, default=0.5,
                        help="Confidence threshold for predictions")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to checkpoint to load (None = vanilla SAM3)")
    args = parser.parse_args()

    # Initialize Accelerate
    ddp_kwargs = DistributedDataParallelKwargs(static_graph=True)
    accelerator = Accelerator(
        mixed_precision="no",  # We'll handle AMP manually
        kwargs_handlers=[ddp_kwargs],
    )

    if accelerator.is_main_process:
        logger.info(f"Number of processes: {accelerator.num_processes}")
        logger.info(f"Loading SAM3 model...")

    # Build model
    model = build_sam3_image_model(
        bpe_path=args.bpe_path,
        device="cpu",  # Start on CPU, Accelerate will move to correct device
        eval_mode=True,
        load_from_HF=True,
        enable_segmentation=True,
    )

    # Load checkpoint if specified
    if args.checkpoint:
        if accelerator.is_main_process:
            logger.info(f"Loading checkpoint: {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location=accelerator.device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

    if accelerator.is_main_process:
        logger.info(f"Model loaded: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")

    # Load validation dataset
    if accelerator.is_main_process:
        logger.info(f"Loading validation dataset from {args.data_dir}...")

    image_size = (1008, 1008)
    val_dataset = CellSAM3Dataset(
        data_dir=args.data_dir,
        split='val',
        data_prefix=args.data_prefix,
        use_label_types=True,
        text_prompt='wholecell',
        max_objects_per_image=256,
        min_mask_area=100,
        image_size=image_size,
        apply_augmentation=False,
    )

    # Load raw masks for GT lookup (memory-mapped for efficiency)
    masks_path = Path(args.data_dir) / f"{args.data_prefix}_val_masks.npy"
    raw_masks = np.load(masks_path, mmap_mode='r')
    if accelerator.is_main_process:
        logger.info(f"Loaded raw masks: {raw_masks.shape}")

    if accelerator.is_main_process:
        logger.info(f"Loaded {len(val_dataset)} validation samples")

    # Create collate function with dict_key
    def collate_fn(batch):
        return collate_fn_api(batch, dict_key="all")

    # Create dataloader
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    # Prepare with Accelerate
    model, val_loader = accelerator.prepare(model, val_loader)

    # Create evaluator
    evaluator = DistributedSAM3Evaluator(
        accelerator=accelerator,
        model=model,
        raw_masks=raw_masks,
        image_size=image_size,
        score_threshold=args.score_threshold,
    )

    # Run distributed inference
    if accelerator.is_main_process:
        logger.info(f"Running distributed inference...")

    local_results = evaluator.run_inference(val_loader, max_samples=args.max_samples)

    if accelerator.is_main_process:
        logger.info(f"Rank 0 collected {len(local_results)} local results")

    # Gather and compute metrics on main process
    metrics = evaluator.gather_and_compute_metrics(local_results)

    # Print results (only on main process)
    if accelerator.is_main_process and metrics:
        checkpoint_name = Path(args.checkpoint).stem if args.checkpoint else "vanilla_sam3"
        print("\n" + "=" * 60)
        print(f"EVALUATION RESULTS ({checkpoint_name})")
        print("=" * 60)
        print(f"Samples evaluated: {metrics['num_samples']}")
        print(f"Total predictions: {metrics['total_predictions']}")
        print(f"Total GT instances: {metrics['total_gt_instances']}")
        print(f"Avg pred/image: {metrics['avg_pred_per_image']:.1f}")
        print(f"Avg GT/image: {metrics['avg_gt_per_image']:.1f}")
        print("-" * 60)
        print(f"mAP (0.5:0.95): {metrics['mAP']:.4f}")
        print(f"AP@0.50: {metrics['AP@0.50']:.4f}")
        print(f"AP@0.75: {metrics['AP@0.75']:.4f}")
        print("-" * 60)
        print(f"Precision@0.5: {metrics['precision@0.5']:.4f}")
        print(f"Recall@0.5: {metrics['recall@0.5']:.4f}")
        print(f"F1@0.5: {metrics['f1@0.5']:.4f}")
        print("-" * 60)
        print(f"Mean matched IoU: {metrics['mean_matched_iou']:.4f}")
        print(f"Mean matched Dice: {metrics['mean_matched_dice']:.4f}")
        print("=" * 60)

    return metrics


if __name__ == "__main__":
    main()
