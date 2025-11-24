"""
Fixed inference code for CellSAM3.
Paste this into the notebook to replace the inference cell.
"""

def run_inference_on_datapoint(model, datapoint, confidence_threshold=0.3):
    """
    Run inference on a SAM3 Datapoint.

    Args:
        model: SAM3 model in eval mode
        datapoint: SAM3 Datapoint object from dataset
        confidence_threshold: Confidence threshold for filtering predictions

    Returns:
        Dictionary with predictions
    """
    import torch

    with torch.no_grad():
        # Extract image from datapoint
        # datapoint.images is a list, get first image
        image_obj = datapoint.images[0]
        img_tensor = image_obj.data  # (3, H, W)

        # Prepare batch (add batch dimension)
        img_batch = img_tensor.unsqueeze(0).to(DEVICE)  # (1, 3, H, W)

        # Create batch dict - SAM3 expects a Datapoint with proper structure
        # We need to pass the entire datapoint but modify it for batching
        from sam3.train.data.sam3_image_dataset import Datapoint, Image

        # Create batched version
        batched_images = [image_obj]
        batched_queries = datapoint.find_queries

        batch = Datapoint(
            images=batched_images,
            find_queries=batched_queries,
            raw_images=None
        )

        # Run model forward pass
        outputs = model(batch)

        # Extract predictions from last stage
        last_stage = outputs[-1] if isinstance(outputs, list) else outputs

        # Get predictions for first (and only) image in batch
        pred_logits = last_stage['pred_logits'][0]  # (N_queries, num_classes)
        pred_boxes = last_stage['pred_boxes'][0]    # (N_queries, 4) normalized [cx, cy, w, h]

        # Get masks if available
        if 'pred_masks' in last_stage and last_stage['pred_masks'] is not None:
            pred_masks = last_stage['pred_masks'][0]  # (N_queries, H, W)
        else:
            pred_masks = None

        # Compute confidence scores
        pred_scores = pred_logits.sigmoid().max(dim=-1)[0]  # (N_queries,)

        # Filter by confidence
        valid_idx = pred_scores >= confidence_threshold

        # Extract valid predictions
        boxes_valid = pred_boxes[valid_idx].cpu().numpy()
        scores_valid = pred_scores[valid_idx].cpu().numpy()

        if pred_masks is not None:
            masks_valid = pred_masks[valid_idx]
            masks_valid = (masks_valid.sigmoid() > 0.5).cpu().numpy()  # Binarize
        else:
            masks_valid = None

        return {
            'boxes': boxes_valid,  # (N, 4) normalized [cx, cy, w, h]
            'scores': scores_valid,  # (N,)
            'masks': masks_valid,  # (N, H, W) or None
            'num_predictions': valid_idx.sum().item()
        }


# Run inference on all selected samples
print("\nRunning inference...")
results = []

for idx in sample_indices:
    datapoint = dataset[idx]

    # Run inference
    preds = run_inference_on_datapoint(model, datapoint, CONFIDENCE_THRESHOLD)

    # Extract ground truth from datapoint
    image_obj = datapoint.images[0]
    gt_objects = image_obj.objects

    # Extract boxes and masks
    import torch
    import numpy as np

    gt_boxes = torch.stack([obj.bbox for obj in gt_objects]).cpu().numpy()  # (N_gt, 4)
    gt_masks = torch.stack([obj.segment.float() for obj in gt_objects]).cpu().numpy()  # (N_gt, H, W)

    # Get the image
    image_tensor = image_obj.data.cpu().numpy()  # (3, H, W)

    results.append({
        'index': idx,
        'image': image_tensor,  # (3, H, W)
        'gt_boxes': gt_boxes,
        'gt_masks': gt_masks,
        'pred_boxes': preds['boxes'],
        'pred_masks': preds['masks'],
        'pred_scores': preds['scores'],
        'num_gt': len(gt_objects),
        'num_pred': preds['num_predictions']
    })

    print(f"  Sample {idx}: GT={len(gt_objects)} cells, Pred={preds['num_predictions']} cells")

print(f"\n✓ Inference complete on {len(results)} samples!")
