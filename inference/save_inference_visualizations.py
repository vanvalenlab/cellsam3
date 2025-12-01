#!/usr/bin/env python
"""
Save inference visualizations as PNG files for sharing.

Usage:
    python save_inference_visualizations.py --num-samples 8 --output-dir inference_results
"""

import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch
from pathlib import Path
import cv2

# Add SAM3 to path
sys.path.insert(0, '/workspace/sam3')
sys.path.insert(0, '/workspace')

from sam3.model_builder import build_sam3_image_model
from sam3.train.data.collator import collate_fn_api
from cellsam3_dataset import CellSAM3Dataset


def move_batch_to_device(batch, device):
    """Recursively move all tensors in batch to device."""
    from dataclasses import fields, is_dataclass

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


def run_inference_on_datapoint(model, datapoint, device, confidence_threshold=0.3):
    """Run inference on a SAM3 Datapoint."""
    with torch.no_grad():
        # Use SAM3's collate function
        batch_dict = collate_fn_api(
            batch=[datapoint],
            dict_key='all',
            with_seg_masks=True,
            repeats=0
        )

        batch = batch_dict['all']
        batch = move_batch_to_device(batch, device)

        # Run model
        outputs = model(batch)
        last_stage = outputs[-1] if isinstance(outputs, list) else outputs

        # Extract predictions
        pred_logits = last_stage['pred_logits'][0]
        pred_boxes = last_stage['pred_boxes'][0]
        pred_masks = last_stage.get('pred_masks', [None])[0]

        # Filter by confidence
        pred_scores = pred_logits.sigmoid().max(dim=-1)[0]
        valid_idx = pred_scores >= confidence_threshold

        boxes_valid = pred_boxes[valid_idx].cpu().numpy()
        scores_valid = pred_scores[valid_idx].cpu().numpy()

        if pred_masks is not None:
            masks_valid = (pred_masks[valid_idx].sigmoid() > 0.5).cpu().numpy()
        else:
            masks_valid = None

        return {
            'boxes': boxes_valid,
            'scores': scores_valid,
            'masks': masks_valid,
            'num_predictions': valid_idx.sum().item()
        }


def denormalize_image(image):
    """Denormalize image from [-1, 1] or [0, 1] to [0, 1]"""
    if image.min() < 0:
        return (image + 1.0) / 2.0
    return image


def masks_to_instance_mask(masks, target_size):
    """Convert list of binary masks to instance segmentation mask."""
    if masks is None or len(masks) == 0:
        return None

    h, w = target_size
    instance_mask = np.zeros((h, w), dtype=np.int32)

    for i, mask in enumerate(masks):
        if mask.shape != (h, w):
            mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        instance_mask[mask > 0] = i + 1

    return instance_mask


def plot_result(result, figsize=(20, 5)):
    """Visualize one inference result."""
    image = denormalize_image(result['image']).transpose(1, 2, 0)
    h, w = image.shape[:2]

    # Convert GT boxes from normalized [x1, y1, x2, y2] to pixel coordinates
    gt_boxes_norm = result['gt_boxes']
    if len(gt_boxes_norm) > 0:
        gt_boxes_xyxy = gt_boxes_norm.copy()
        gt_boxes_xyxy[:, [0, 2]] *= w  # x1, x2
        gt_boxes_xyxy[:, [1, 3]] *= h  # y1, y2
    else:
        gt_boxes_xyxy = gt_boxes_norm

    # Convert predicted boxes (try both interpretations)
    pred_boxes_norm = result['pred_boxes']
    if len(pred_boxes_norm) > 0:
        # Try as normalized [x1, y1, x2, y2] first (same as GT)
        pred_boxes_xyxy = pred_boxes_norm.copy()
        pred_boxes_xyxy[:, [0, 2]] *= w
        pred_boxes_xyxy[:, [1, 3]] *= h

        # If boxes look wrong, try [cx, cy, w, h] format
        # (You can toggle this based on which works better)
        USE_CXCYWH = False  # Set to True if boxes still look wrong
        if USE_CXCYWH:
            cx, cy, bw, bh = pred_boxes_norm[:, 0], pred_boxes_norm[:, 1], pred_boxes_norm[:, 2], pred_boxes_norm[:, 3]
            x1 = (cx - bw / 2) * w
            y1 = (cy - bh / 2) * h
            x2 = (cx + bw / 2) * w
            y2 = (cy + bh / 2) * h
            pred_boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
    else:
        pred_boxes_xyxy = np.array([]).reshape(0, 4)

    # Create instance masks
    gt_mask = masks_to_instance_mask(result['gt_masks'], (h, w))
    pred_mask = masks_to_instance_mask(result['pred_masks'], (h, w))

    # Create figure
    fig, axes = plt.subplots(1, 4, figsize=figsize)

    # 1. Original image
    axes[0].imshow(image[..., 2], cmap='gray')
    axes[0].set_title(f"Original Image\n(Sample {result['index']})", fontsize=12)
    axes[0].axis('off')

    # 2. Ground truth
    axes[1].imshow(image[..., 2], cmap='gray')
    if gt_mask is not None and gt_mask.max() > 0:
        axes[1].imshow(gt_mask, alpha=0.4, cmap='tab20', vmin=0, vmax=20)
    for box in gt_boxes_xyxy:
        x1, y1, x2, y2 = box
        rect = plt.Rectangle((x1, y1), x2-x1, y2-y1,
                            fill=False, color='lime', linewidth=1.5)
        axes[1].add_patch(rect)
    axes[1].set_title(f"Ground Truth\n({result['num_gt']} cells)", fontsize=12)
    axes[1].axis('off')

    # 3. Predictions
    axes[2].imshow(image[..., 2], cmap='gray')
    if pred_mask is not None and pred_mask.max() > 0:
        axes[2].imshow(pred_mask, alpha=0.4, cmap='tab20', vmin=0, vmax=20)
    for box, score in zip(pred_boxes_xyxy, result['pred_scores']):
        x1, y1, x2, y2 = box
        color = 'red' if score > 0.7 else 'orange'
        rect = plt.Rectangle((x1, y1), x2-x1, y2-y1,
                            fill=False, color=color, linewidth=1.5)
        axes[2].add_patch(rect)
        axes[2].text(x1, y1-3, f'{score:.2f}',
                    color='white', fontsize=7,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor=color, alpha=0.8, linewidth=0))
    axes[2].set_title(f"Predictions\n({result['num_pred']} cells)", fontsize=12)
    axes[2].axis('off')

    # 4. Overlay
    axes[3].imshow(image[..., 2], cmap='gray')
    overlay = np.zeros((h, w, 3), dtype=np.float32)
    if gt_mask is not None:
        overlay[gt_mask > 0, 1] = 0.5  # Green for GT
    if pred_mask is not None:
        overlay[pred_mask > 0, 0] = 0.5  # Red for predictions
    axes[3].imshow(overlay, alpha=0.6)
    axes[3].set_title("Overlay\n(GT=Green, Pred=Red, Yellow=Match)", fontsize=11)
    axes[3].axis('off')

    plt.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description='Save inference visualizations as PNG files')
    parser.add_argument('--checkpoint-dir', type=str,
                        default='/workspace/experiments/a549_toy/checkpoints',
                        help='Directory containing checkpoints')
    parser.add_argument('--data-dir', type=str,
                        default='/data1/cellsam/compiled_a549',
                        help='Data directory')
    parser.add_argument('--bpe-path', type=str,
                        default='/workspace/sam3/assets/bpe_simple_vocab_16e6.txt.gz',
                        help='BPE vocabulary path')
    parser.add_argument('--output-dir', type=str,
                        default='/workspace/inference_results',
                        help='Output directory for PNG files')
    parser.add_argument('--num-samples', type=int, default=8,
                        help='Number of samples to visualize')
    parser.add_argument('--confidence-threshold', type=float, default=0.3,
                        help='Confidence threshold for predictions')
    parser.add_argument('--text-prompt', type=str, default='a549',
                        help='Text prompt for dataset')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for sample selection')
    parser.add_argument('--dpi', type=int, default=150,
                        help='DPI for saved images')

    args = parser.parse_args()

    # Setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    print(f"Device: {device}")
    print(f"Output directory: {output_dir}")

    # Find latest checkpoint
    checkpoint_files = sorted(Path(args.checkpoint_dir).glob("checkpoint_*.pt"))
    if checkpoint_files:
        checkpoint_numbers = [int(f.stem.split('_')[-1]) for f in checkpoint_files]
        latest_idx = np.argmax(checkpoint_numbers)
        latest_checkpoint = checkpoint_files[latest_idx]
        print(f"✓ Found checkpoint: {latest_checkpoint.name}")
    else:
        checkpoint_path = Path(args.checkpoint_dir) / "checkpoint.pt"
        if checkpoint_path.exists():
            latest_checkpoint = checkpoint_path
            print(f"✓ Found checkpoint: {latest_checkpoint.name}")
        else:
            print("⚠️  No checkpoint found! Using pretrained SAM3.")
            latest_checkpoint = None

    # Build model
    print("\nBuilding SAM3 model...")
    model = build_sam3_image_model(
        bpe_path=args.bpe_path,
        device=device,
        eval_mode=True,
        load_from_HF=False if latest_checkpoint else True,
        enable_segmentation=True
    )

    # Load checkpoint
    if latest_checkpoint:
        print(f"Loading trained weights from {latest_checkpoint.name}...")
        checkpoint = torch.load(latest_checkpoint, map_location=device, weights_only=False)

        if 'model' in checkpoint:
            state_dict = checkpoint['model']
            if 'epoch' in checkpoint:
                epoch = checkpoint['epoch']
                print(f"  Checkpoint from epoch: {epoch}")
        else:
            state_dict = checkpoint
            epoch = "unknown"

        if any(k.startswith('module.') for k in state_dict.keys()):
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

        model.load_state_dict(state_dict, strict=False)
        print(f"  ✓ Loaded checkpoint")

    model.eval()

    # Load dataset
    print("\nLoading dataset...")
    dataset = CellSAM3Dataset(
        data_dir=args.data_dir,
        split='train',
        text_prompt=args.text_prompt,
        max_objects_per_image=50,
        min_mask_area=100,
        image_size=[1008, 1008],
        apply_augmentation=False
    )
    print(f"✓ Dataset loaded: {len(dataset)} images")

    # Select samples
    np.random.seed(args.seed)
    sample_indices = np.random.choice(len(dataset),
                                     size=min(args.num_samples, len(dataset)),
                                     replace=False)
    print(f"Selected {len(sample_indices)} samples: {sample_indices.tolist()}")

    # Run inference
    print("\nRunning inference and saving visualizations...")
    results = []

    for idx in sample_indices:
        datapoint = dataset[idx]

        # Run inference
        preds = run_inference_on_datapoint(model, datapoint, device, args.confidence_threshold)

        # Extract ground truth
        image_obj = datapoint.images[0]
        gt_objects = image_obj.objects

        gt_boxes = torch.stack([obj.bbox for obj in gt_objects]).cpu().numpy()
        gt_masks = torch.stack([obj.segment.float() for obj in gt_objects]).cpu().numpy()
        image_tensor = image_obj.data.cpu().numpy()

        result = {
            'index': idx,
            'image': image_tensor,
            'gt_boxes': gt_boxes,
            'gt_masks': gt_masks,
            'pred_boxes': preds['boxes'],
            'pred_masks': preds['masks'],
            'pred_scores': preds['scores'],
            'num_gt': len(gt_objects),
            'num_pred': preds['num_predictions']
        }

        # Generate and save figure
        fig = plot_result(result)
        output_path = output_dir / f"sample_{idx:04d}.png"
        fig.savefig(output_path, dpi=args.dpi, bbox_inches='tight')
        plt.close(fig)

        print(f"  Sample {idx}: GT={len(gt_objects)} cells, Pred={preds['num_predictions']} cells → {output_path.name}")
        results.append(result)

    # Save summary
    summary_path = output_dir / "summary.txt"
    with open(summary_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("INFERENCE SUMMARY\n")
        f.write("=" * 70 + "\n")
        f.write(f"Model: {latest_checkpoint.name if latest_checkpoint else 'Pretrained SAM3'}\n")
        if latest_checkpoint and 'epoch' in locals():
            f.write(f"Epoch: {epoch}\n")
        f.write(f"Dataset: {args.data_dir}\n")
        f.write(f"Text prompt: '{args.text_prompt}'\n")
        f.write(f"Confidence threshold: {args.confidence_threshold}\n")
        f.write(f"Number of samples: {len(results)}\n\n")

        gt_counts = [r['num_gt'] for r in results]
        pred_counts = [r['num_pred'] for r in results]

        f.write("Ground Truth Cells:\n")
        f.write(f"  Mean:  {np.mean(gt_counts):.1f} ± {np.std(gt_counts):.1f}\n")
        f.write(f"  Range: [{min(gt_counts)}, {max(gt_counts)}]\n\n")

        f.write("Predicted Cells:\n")
        f.write(f"  Mean:  {np.mean(pred_counts):.1f} ± {np.std(pred_counts):.1f}\n")
        f.write(f"  Range: [{min(pred_counts)}, {max(pred_counts)}]\n\n")

        all_confidences = np.concatenate([r['pred_scores'] for r in results if len(r['pred_scores']) > 0])
        if len(all_confidences) > 0:
            f.write("Prediction Confidence:\n")
            f.write(f"  Mean: {all_confidences.mean():.3f} ± {all_confidences.std():.3f}\n")
            f.write(f"  Median: {np.median(all_confidences):.3f}\n")
            f.write(f"  Range: [{all_confidences.min():.3f}, {all_confidences.max():.3f}]\n\n")

        count_errors = np.array(pred_counts) - np.array(gt_counts)
        f.write("Cell Count Accuracy:\n")
        f.write(f"  Mean error: {count_errors.mean():.1f}\n")
        f.write(f"  Mean absolute error: {np.abs(count_errors).mean():.1f}\n")
        f.write(f"  Median absolute error: {np.median(np.abs(count_errors)):.1f}\n")
        f.write("=" * 70 + "\n")

    print(f"\n✓ Saved {len(results)} visualizations to {output_dir}")
    print(f"✓ Summary saved to {summary_path}")


if __name__ == '__main__':
    main()
