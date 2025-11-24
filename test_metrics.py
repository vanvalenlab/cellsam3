"""
Test script for mask and bbox metrics.

Tests the metric computation functions with dummy data to verify correctness.
"""

import torch
import numpy as np
from train import CellSAM3Trainer, TrainingConfig


def test_mask_iou():
    """Test mask IoU computation"""
    print("Testing Mask IoU...")

    # Create dummy trainer
    config = TrainingConfig()
    config.wandb_enabled = False
    trainer = CellSAM3Trainer(config)

    # Perfect match case
    pred_masks = torch.ones(5, 100, 100)  # logits (before sigmoid)
    gt_masks = torch.ones(5, 100, 100)
    iou = trainer.compute_mask_iou(pred_masks, gt_masks)
    assert abs(iou - 1.0) < 0.01, f"Expected IoU ~1.0, got {iou}"
    print(f"  ✓ Perfect match: IoU = {iou:.4f}")

    # No overlap case
    pred_masks = torch.ones(2, 100, 100) * 10  # High logits
    gt_masks = torch.zeros(2, 100, 100)
    iou = trainer.compute_mask_iou(pred_masks, gt_masks)
    assert abs(iou - 0.0) < 0.01, f"Expected IoU ~0.0, got {iou}"
    print(f"  ✓ No overlap: IoU = {iou:.4f}")

    # Partial overlap (50%)
    pred_masks = torch.zeros(1, 100, 100)
    pred_masks[0, :50, :] = 10  # Left half
    gt_masks = torch.zeros(1, 100, 100)
    gt_masks[0, 25:75, :] = 1  # Middle half
    iou = trainer.compute_mask_iou(pred_masks, gt_masks)
    # Intersection = 25*100 = 2500, Union = 75*100 = 7500, IoU = 0.333
    assert 0.3 < iou < 0.4, f"Expected IoU ~0.33, got {iou}"
    print(f"  ✓ Partial overlap: IoU = {iou:.4f}")

    print("✓ Mask IoU tests passed!\n")


def test_bbox_iou():
    """Test bbox IoU computation"""
    print("Testing Bbox IoU...")

    config = TrainingConfig()
    config.wandb_enabled = False
    trainer = CellSAM3Trainer(config)

    # Perfect match
    pred_boxes = torch.tensor([[10, 10, 50, 50]], dtype=torch.float32)
    gt_boxes = torch.tensor([[10, 10, 50, 50]], dtype=torch.float32)
    iou = trainer.compute_bbox_iou(pred_boxes, gt_boxes)
    assert abs(iou - 1.0) < 0.01, f"Expected IoU ~1.0, got {iou}"
    print(f"  ✓ Perfect match: IoU = {iou:.4f}")

    # No overlap
    pred_boxes = torch.tensor([[10, 10, 20, 20]], dtype=torch.float32)
    gt_boxes = torch.tensor([[30, 30, 40, 40]], dtype=torch.float32)
    iou = trainer.compute_bbox_iou(pred_boxes, gt_boxes)
    assert abs(iou - 0.0) < 0.01, f"Expected IoU ~0.0, got {iou}"
    print(f"  ✓ No overlap: IoU = {iou:.4f}")

    # Partial overlap (50%)
    pred_boxes = torch.tensor([[0, 0, 20, 20]], dtype=torch.float32)  # Area = 400
    gt_boxes = torch.tensor([[10, 0, 30, 20]], dtype=torch.float32)   # Area = 400
    # Intersection = 10*20 = 200, Union = 400+400-200 = 600, IoU = 0.333
    iou = trainer.compute_bbox_iou(pred_boxes, gt_boxes)
    assert 0.3 < iou < 0.4, f"Expected IoU ~0.33, got {iou}"
    print(f"  ✓ Partial overlap: IoU = {iou:.4f}")

    print("✓ Bbox IoU tests passed!\n")


def test_dice_score():
    """Test Dice score computation"""
    print("Testing Dice Score...")

    config = TrainingConfig()
    config.wandb_enabled = False
    trainer = CellSAM3Trainer(config)

    # Perfect match
    pred_masks = torch.ones(3, 100, 100) * 10  # High logits
    gt_masks = torch.ones(3, 100, 100)
    dice = trainer.compute_dice_score(pred_masks, gt_masks)
    assert abs(dice - 1.0) < 0.01, f"Expected Dice ~1.0, got {dice}"
    print(f"  ✓ Perfect match: Dice = {dice:.4f}")

    # No overlap
    pred_masks = torch.ones(2, 100, 100) * 10
    gt_masks = torch.zeros(2, 100, 100)
    dice = trainer.compute_dice_score(pred_masks, gt_masks)
    assert dice < 0.01, f"Expected Dice ~0.0, got {dice}"
    print(f"  ✓ No overlap: Dice = {dice:.4f}")

    print("✓ Dice score tests passed!\n")


def test_giou():
    """Test GIoU computation"""
    print("Testing GIoU...")

    config = TrainingConfig()
    config.wandb_enabled = False
    trainer = CellSAM3Trainer(config)

    # Perfect match
    pred_boxes = torch.tensor([[10, 10, 50, 50]], dtype=torch.float32)
    gt_boxes = torch.tensor([[10, 10, 50, 50]], dtype=torch.float32)

    from sam3.model import box_ops
    giou = box_ops.fast_diag_generalized_box_iou(pred_boxes, gt_boxes)
    assert abs(giou.item() - 1.0) < 0.01, f"Expected GIoU ~1.0, got {giou.item()}"
    print(f"  ✓ Perfect match: GIoU = {giou.item():.4f}")

    # No overlap (GIoU can be negative)
    pred_boxes = torch.tensor([[0, 0, 10, 10]], dtype=torch.float32)
    gt_boxes = torch.tensor([[50, 50, 60, 60]], dtype=torch.float32)
    giou = box_ops.fast_diag_generalized_box_iou(pred_boxes, gt_boxes)
    # GIoU should be negative for non-overlapping boxes
    assert giou.item() < 0, f"Expected negative GIoU, got {giou.item()}"
    print(f"  ✓ No overlap: GIoU = {giou.item():.4f} (negative as expected)")

    print("✓ GIoU tests passed!\n")


def test_full_metrics():
    """Test compute_metrics function with all metrics"""
    print("Testing full metrics computation...")

    config = TrainingConfig()
    config.wandb_enabled = False
    trainer = CellSAM3Trainer(config)

    # Create dummy predictions and ground truth
    pred_masks = torch.ones(5, 100, 100) * 5  # logits
    pred_boxes = torch.tensor([
        [10, 10, 50, 50],
        [60, 60, 90, 90],
        [20, 20, 40, 40],
        [100, 100, 150, 150],
        [200, 200, 250, 250],
    ], dtype=torch.float32)

    gt_masks = torch.ones(5, 100, 100)  # binary
    gt_boxes = torch.tensor([
        [10, 10, 50, 50],  # Perfect match
        [65, 65, 95, 95],  # Partial overlap
        [20, 20, 40, 40],  # Perfect match
        [100, 100, 150, 150],  # Perfect match
        [205, 205, 255, 255],  # Partial overlap
    ], dtype=torch.float32)

    metrics = trainer.compute_metrics(pred_masks, pred_boxes, gt_masks, gt_boxes)

    print(f"  Mask IoU: {metrics['mask_iou']:.4f}")
    print(f"  Mask Dice: {metrics['mask_dice']:.4f}")
    print(f"  Bbox IoU: {metrics['bbox_iou']:.4f}")
    print(f"  Bbox GIoU: {metrics['bbox_giou']:.4f}")

    assert all(0 <= v <= 1 for k, v in metrics.items() if 'iou' in k.lower() or 'dice' in k.lower()), \
        "Metrics should be in [0, 1] range (except GIoU which can be negative)"

    print("✓ Full metrics test passed!\n")


def main():
    """Run all metric tests"""
    print("=" * 60)
    print("Testing CellSAM3 Metrics")
    print("=" * 60 + "\n")

    test_mask_iou()
    test_bbox_iou()
    test_dice_score()
    test_giou()
    test_full_metrics()

    print("=" * 60)
    print("All tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
