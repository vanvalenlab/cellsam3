"""
Test trained CellSAM3 model on training data samples.

This script loads a trained checkpoint and runs inference to evaluate performance.
Run this inside the Docker container.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import argparse

# SAM3 imports
from sam3.model_builder import build_sam3_image_model
from sam3.model import box_ops

# CellSAM3 imports
from cellsam3_dataset import CellSAM3Dataset, CellSAM3DatasetConfig
from sam3.train.data.collator import collate_fn_api


def compute_mask_iou(pred_masks, gt_masks):
    """
    Compute IoU between predicted and ground truth masks.

    Args:
        pred_masks: (N, H, W) binary or logit masks
        gt_masks: (N, H, W) binary masks

    Returns:
        IoU per mask and mean IoU
    """
    if pred_masks.shape[0] == 0:
        return np.array([]), 0.0

    # Binarize predictions if needed
    if pred_masks.dtype == torch.float32:
        pred_binary = (pred_masks.sigmoid() > 0.5).float()
    else:
        pred_binary = pred_masks.float()

    # Compute intersection and union
    intersection = (pred_binary * gt_masks).sum(dim=(1, 2))
    union = ((pred_binary + gt_masks) > 0).float().sum(dim=(1, 2))

    # IoU = intersection / union
    iou = intersection / (union + 1e-6)
    return iou.cpu().numpy(), iou.mean().item()


def compute_dice_score(pred_masks, gt_masks):
    """
    Compute Dice score between predicted and ground truth masks.

    Args:
        pred_masks: (N, H, W) logit masks
        gt_masks: (N, H, W) binary masks

    Returns:
        Dice score per mask and mean Dice
    """
    if pred_masks.shape[0] == 0:
        return np.array([]), 0.0

    # Sigmoid prediction
    pred_sigmoid = pred_masks.sigmoid().flatten(1)
    gt_flat = gt_masks.flatten(1)

    # Compute Dice: 2 * intersection / (pred + gt)
    numerator = 2 * (pred_sigmoid * gt_flat).sum(1)
    denominator = pred_sigmoid.sum(1) + gt_flat.sum(1)
    dice = (numerator + 1) / (denominator + 1)

    return dice.cpu().numpy(), dice.mean().item()


def compute_bbox_metrics(pred_boxes, gt_boxes):
    """
    Compute IoU and GIoU between predicted and ground truth boxes.

    Args:
        pred_boxes: (N, 4) boxes in xyxy format
        gt_boxes: (N, 4) boxes in xyxy format

    Returns:
        dict with bbox_iou and bbox_giou
    """
    if pred_boxes.shape[0] == 0:
        return {'bbox_iou': 0.0, 'bbox_giou': 0.0}

    # Compute box IoU
    iou = box_ops.fast_diag_box_iou(pred_boxes, gt_boxes)

    # Compute GIoU
    giou = box_ops.fast_diag_generalized_box_iou(pred_boxes, gt_boxes)

    return {
        'bbox_iou': iou.mean().item(),
        'bbox_giou': giou.mean().item(),
    }


def run_inference(model, dataloader, device, num_samples=10):
    """
    Run inference on dataset samples.

    Args:
        model: SAM3 model
        dataloader: Data loader
        device: Device to run on
        num_samples: Number of samples to process

    Returns:
        List of result dictionaries
    """
    model.eval()
    results = []

    print(f"Running inference on {num_samples} samples...")

    with torch.no_grad():
        for i, batch in enumerate(tqdm(dataloader, total=num_samples)):
            if i >= num_samples:
                break

            # Get datapoint
            datapoint = batch['all'][0]

            # Move to device
            image = datapoint.image.image_data.to(device)

            # Run inference through model
            try:
                # Forward pass
                outputs = model(batch)

                # Extract predictions
                # Note: This depends on your model's output format
                # You may need to adjust based on SAM3's actual output structure
                pred_masks = outputs.get('pred_masks', None)
                pred_boxes = outputs.get('pred_boxes', None)

            except Exception as e:
                print(f"Warning: Inference failed for sample {i}: {e}")
                pred_masks = None
                pred_boxes = None

            # Extract ground truth
            gt_masks = []
            gt_boxes = []
            for query in datapoint.find_queries:
                for obj in query.objects:
                    if obj.mask is not None:
                        gt_masks.append(obj.mask)
                    if obj.box is not None:
                        gt_boxes.append(obj.box)

            # Store results
            result = {
                'image': image.cpu().numpy(),
                'gt_masks': gt_masks,
                'gt_boxes': gt_boxes,
                'pred_masks': pred_masks,
                'pred_boxes': pred_boxes,
                'dataset_name': datapoint.dataset_name,
            }
            results.append(result)

    return results


def compute_metrics(results):
    """
    Compute metrics across all results.

    Args:
        results: List of result dictionaries

    Returns:
        Dictionary of aggregated metrics
    """
    all_mask_ious = []
    all_dice_scores = []
    all_bbox_ious = []
    all_bbox_gious = []

    for result in results:
        if result['pred_masks'] is not None and len(result['gt_masks']) > 0:
            # Stack ground truth
            gt_masks = torch.stack([m.to(result['pred_masks'].device) for m in result['gt_masks']])

            # Compute metrics
            _, mask_iou = compute_mask_iou(result['pred_masks'], gt_masks)
            _, dice = compute_dice_score(result['pred_masks'], gt_masks)

            all_mask_ious.append(mask_iou)
            all_dice_scores.append(dice)

        if result['pred_boxes'] is not None and len(result['gt_boxes']) > 0:
            # Stack ground truth
            gt_boxes = torch.stack([b.to(result['pred_boxes'].device) for b in result['gt_boxes']])

            # Compute bbox metrics
            bbox_metrics = compute_bbox_metrics(result['pred_boxes'], gt_boxes)
            all_bbox_ious.append(bbox_metrics['bbox_iou'])
            all_bbox_gious.append(bbox_metrics['bbox_giou'])

    return {
        'mask_iou_mean': np.mean(all_mask_ious) if all_mask_ious else 0.0,
        'mask_iou_std': np.std(all_mask_ious) if all_mask_ious else 0.0,
        'dice_mean': np.mean(all_dice_scores) if all_dice_scores else 0.0,
        'dice_std': np.std(all_dice_scores) if all_dice_scores else 0.0,
        'bbox_iou_mean': np.mean(all_bbox_ious) if all_bbox_ious else 0.0,
        'bbox_iou_std': np.std(all_bbox_ious) if all_bbox_ious else 0.0,
        'bbox_giou_mean': np.mean(all_bbox_gious) if all_bbox_gious else 0.0,
        'bbox_giou_std': np.std(all_bbox_gious) if all_bbox_gious else 0.0,
        'num_samples': len(results),
    }


def main():
    parser = argparse.ArgumentParser(description='Test trained CellSAM3 model')
    parser.add_argument('--checkpoint', type=str,
                       default='/home/vanvalen/libraries/cellsam3/experiments/a549_toy/checkpoints/checkpoint.pt',
                       help='Path to checkpoint file')
    parser.add_argument('--data-dir', type=str,
                       default='/data1/cellsam/compiled_a549',
                       help='Path to data directory')
    parser.add_argument('--text-prompt', type=str, default='a549',
                       help='Text prompt for dataset')
    parser.add_argument('--num-samples', type=int, default=10,
                       help='Number of samples to test')
    parser.add_argument('--batch-size', type=int, default=1,
                       help='Batch size')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')

    args = parser.parse_args()

    # Setup
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load dataset
    print("Loading dataset...")
    dataset_config = CellSAM3DatasetConfig(
        data_dir=args.data_dir,
        split='train',
        text_prompt=args.text_prompt,
        max_objects_per_image=50,
        min_mask_area=100,
        image_size=(1008, 1008),
        apply_augmentation=False,
    )
    dataset = CellSAM3Dataset(dataset_config)
    print(f"✓ Dataset loaded: {len(dataset)} samples")

    # Create dataloader
    collate_fn = collate_fn_api(dict_key='all', with_seg_masks=True, repeats=1)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    # Load model
    print("Loading SAM3 model...")
    model = build_sam3_image_model(
        device=device,
        eval_mode=True,
        enable_segmentation=True,
    )

    # Load checkpoint
    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.exists():
        print(f"Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=device)

        # Extract model state dict (SAM3 checkpoints may have nested structure)
        if 'model' in checkpoint:
            model_state = checkpoint['model']
        elif 'model_state_dict' in checkpoint:
            model_state = checkpoint['model_state_dict']
        else:
            model_state = checkpoint

        model.load_state_dict(model_state, strict=False)
        epoch = checkpoint.get('epoch', 'unknown')
        print(f"✓ Loaded checkpoint from epoch {epoch}")
    else:
        print(f"⚠ Checkpoint not found at {checkpoint_path}")
        print("Using base SAM3 model without fine-tuning")

    model.to(device)
    model.eval()

    # Run inference
    results = run_inference(model, dataloader, device, args.num_samples)

    # Compute metrics
    print("\nComputing metrics...")
    metrics = compute_metrics(results)

    # Print results
    print("\n" + "="*60)
    print("Evaluation Results")
    print("="*60)
    print(f"Number of samples: {metrics['num_samples']}")
    print(f"\nMask Metrics:")
    print(f"  IoU:  {metrics['mask_iou_mean']:.4f} ± {metrics['mask_iou_std']:.4f}")
    print(f"  Dice: {metrics['dice_mean']:.4f} ± {metrics['dice_std']:.4f}")
    print(f"\nBBox Metrics:")
    print(f"  IoU:  {metrics['bbox_iou_mean']:.4f} ± {metrics['bbox_iou_std']:.4f}")
    print(f"  GIoU: {metrics['bbox_giou_mean']:.4f} ± {metrics['bbox_giou_std']:.4f}")
    print("="*60)

    return results, metrics


if __name__ == '__main__':
    main()
