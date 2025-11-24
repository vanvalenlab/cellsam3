#!/usr/bin/env python
# coding: utf-8

# # CellSAM3 Inference and Visualization
# 
# This notebook loads a trained CellSAM3 model and visualizes inference results on test images.

# In[ ]:


import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from pathlib import Path

# Add SAM3 to path
sys.path.insert(0, '/workspace/sam3')
sys.path.insert(0, '/workspace')

from sam3.model_builder import build_sam3_image_model
from cellsam3_dataset import CellSAM3Dataset

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")


# ## 1. Load the Trained Model

# In[ ]:


# Configuration
CHECKPOINT_DIR = "/home/vanvalen/libraries/cellsam3/experiments/a549_toy/checkpoints"
BPE_PATH = "/workspace/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
DATA_DIR = "/data1/cellsam/compiled_a549"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Find the latest checkpoint
checkpoint_files = sorted(Path(CHECKPOINT_DIR).glob("*.pth"))
if checkpoint_files:
    latest_checkpoint = checkpoint_files[-1]
    print(f"Loading checkpoint: {latest_checkpoint}")
else:
    print("No checkpoint found! Using pretrained SAM3.")
    latest_checkpoint = None


# In[ ]:


# Build model
print("Building SAM3 model...")
model = build_sam3_image_model(
    bpe_path=BPE_PATH,
    device=DEVICE,
    eval_mode=True,
    load_from_HF=True,
    enable_segmentation=True
)

# Load trained weights if available
if latest_checkpoint:
    print(f"Loading trained weights from {latest_checkpoint.name}...")
    checkpoint = torch.load(latest_checkpoint, map_location=DEVICE)

    # Extract model state dict (checkpoint might have extra keys)
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    # Remove 'module.' prefix if present (from DDP training)
    if any(k.startswith('module.') for k in state_dict.keys()):
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

    model.load_state_dict(state_dict, strict=False)
    print("✓ Weights loaded successfully")

model.eval()
print(f"Model on device: {next(model.parameters()).device}")


# ## 2. Load Test Data

# In[ ]:


# Load dataset (using train split since toy dataset has no test split)
print("Loading dataset...")
dataset = CellSAM3Dataset(
    data_dir=DATA_DIR,
    split='train',
    text_prompt='a549',
    max_objects_per_image=50,
    min_mask_area=100,
    image_size=[1008, 1008],
    apply_augmentation=False
)

print(f"Dataset size: {len(dataset)} images")

# Get a few random samples
np.random.seed(42)
sample_indices = np.random.choice(len(dataset), size=min(5, len(dataset)), replace=False)
print(f"Selected sample indices: {sample_indices}")


# ## 3. Run Inference

# In[ ]:


def run_inference(model, sample, device):
    """
    Run inference on a single sample.

    Args:
        model: SAM3 model
        sample: Dataset sample dictionary
        device: Device to run on

    Returns:
        predictions: Dictionary with predicted boxes, masks, scores
    """
    with torch.no_grad():
        # Prepare input
        image = sample['image'].unsqueeze(0).to(device)  # (1, 3, H, W)
        text_prompt = [sample['text_prompt']]

        # Run model
        outputs = model({
            'img_batch': image,
            'find_targets': [sample['target']]
        })

        # Extract predictions from last stage
        last_stage = outputs[-1] if isinstance(outputs, list) else outputs

        pred_logits = last_stage['pred_logits'][0]  # (N_queries, num_classes)
        pred_boxes = last_stage['pred_boxes'][0]    # (N_queries, 4) [cx, cy, w, h]
        pred_masks = last_stage.get('pred_masks', None)

        # Compute scores
        pred_scores = pred_logits.sigmoid().max(dim=-1)[0]  # (N_queries,)

        # Filter by confidence threshold
        confidence_threshold = 0.5
        valid_idx = pred_scores >= confidence_threshold

        pred_boxes_filtered = pred_boxes[valid_idx].cpu().numpy()
        pred_scores_filtered = pred_scores[valid_idx].cpu().numpy()

        # Process masks if available
        if pred_masks is not None:
            pred_masks_filtered = pred_masks[0][valid_idx]  # (N_valid, H, W)
            pred_masks_filtered = (pred_masks_filtered.sigmoid() > 0.5).cpu().numpy()
        else:
            pred_masks_filtered = None

        return {
            'boxes': pred_boxes_filtered,
            'scores': pred_scores_filtered,
            'masks': pred_masks_filtered,
            'num_predictions': valid_idx.sum().item()
        }

# Run inference on selected samples
results = []
for idx in sample_indices:
    sample = dataset[idx]
    print(f"\nProcessing sample {idx}...")
    preds = run_inference(model, sample, DEVICE)
    print(f"  Detected {preds['num_predictions']} cells")
    results.append({
        'sample': sample,
        'predictions': preds,
        'index': idx
    })

print("\n✓ Inference complete!")


# ## 4. Visualization Functions

# In[ ]:


def denormalize_image(image):
    """Denormalize image from [-1, 1] to [0, 1]"""
    return (image + 1.0) / 2.0

def box_cxcywh_to_xyxy(boxes):
    """Convert boxes from [cx, cy, w, h] to [x1, y1, x2, y2]"""
    if len(boxes) == 0:
        return boxes
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return np.stack([x1, y1, x2, y2], axis=1)

def create_instance_mask_from_boxes(boxes, image_shape, scores=None):
    """Create instance segmentation mask from bounding boxes"""
    mask = np.zeros(image_shape[:2], dtype=np.int32)
    boxes_xyxy = box_cxcywh_to_xyxy(boxes)

    # Sort by score (if provided) to draw higher confidence boxes on top
    if scores is not None:
        order = np.argsort(scores)
    else:
        order = np.arange(len(boxes))

    for i, box_idx in enumerate(order):
        x1, y1, x2, y2 = boxes_xyxy[box_idx]
        x1, y1 = int(x1 * image_shape[1]), int(y1 * image_shape[0])
        x2, y2 = int(x2 * image_shape[1]), int(y2 * image_shape[0])
        mask[y1:y2, x1:x2] = i + 1

    return mask

def plot_inference_result(result, figsize=(20, 5)):
    """
    Visualize inference result with original image, ground truth, and predictions.
    """
    sample = result['sample']
    preds = result['predictions']
    idx = result['index']

    # Prepare image
    image = denormalize_image(sample['image'].numpy()).transpose(1, 2, 0)  # (H, W, 3)

    # Get ground truth mask
    gt_mask = sample['masks'].numpy()  # (H, W)

    # Create prediction mask from boxes
    if preds['masks'] is not None and len(preds['masks']) > 0:
        # Use predicted masks if available
        pred_mask = np.zeros_like(gt_mask, dtype=np.int32)
        for i, mask in enumerate(preds['masks']):
            pred_mask[mask > 0] = i + 1
    elif len(preds['boxes']) > 0:
        # Fall back to boxes if no masks
        pred_mask = create_instance_mask_from_boxes(
            preds['boxes'], 
            image.shape,
            preds['scores']
        )
    else:
        pred_mask = np.zeros_like(gt_mask)

    # Create figure
    fig, axes = plt.subplots(1, 4, figsize=figsize)

    # Original image
    axes[0].imshow(image)
    axes[0].set_title(f"Original Image (Sample {idx})", fontsize=14)
    axes[0].axis('off')

    # Ground truth
    axes[1].imshow(image)
    axes[1].imshow(gt_mask, alpha=0.5, cmap='tab20')
    gt_cells = len(np.unique(gt_mask)) - 1  # Subtract background
    axes[1].set_title(f"Ground Truth ({gt_cells} cells)", fontsize=14)
    axes[1].axis('off')

    # Predictions
    axes[2].imshow(image)
    axes[2].imshow(pred_mask, alpha=0.5, cmap='tab20')
    axes[2].set_title(f"Predictions ({preds['num_predictions']} cells)", fontsize=14)
    axes[2].axis('off')

    # Overlay comparison
    axes[3].imshow(image)
    # Show GT in green, predictions in red
    gt_binary = (gt_mask > 0).astype(float)
    pred_binary = (pred_mask > 0).astype(float)
    overlay = np.zeros((*image.shape[:2], 3))
    overlay[:, :, 1] = gt_binary  # Green for GT
    overlay[:, :, 0] = pred_binary  # Red for predictions
    axes[3].imshow(overlay, alpha=0.5)
    axes[3].set_title("Overlay (GT=Green, Pred=Red)", fontsize=14)
    axes[3].axis('off')

    plt.tight_layout()
    return fig


# ## 5. Visualize Results

# In[ ]:


# Plot all results
for result in results:
    fig = plot_inference_result(result)
    plt.show()
    print(f"\nSample {result['index']}:")
    print(f"  Ground truth cells: {len(np.unique(result['sample']['masks'].numpy())) - 1}")
    print(f"  Predicted cells: {result['predictions']['num_predictions']}")
    if len(result['predictions']['scores']) > 0:
        print(f"  Mean confidence: {result['predictions']['scores'].mean():.3f}")
        print(f"  Max confidence: {result['predictions']['scores'].max():.3f}")
        print(f"  Min confidence: {result['predictions']['scores'].min():.3f}")
    print()


# ## 6. Summary Statistics

# In[ ]:


# Compute summary statistics
gt_counts = []
pred_counts = []
mean_confidences = []

for result in results:
    gt_count = len(np.unique(result['sample']['masks'].numpy())) - 1
    pred_count = result['predictions']['num_predictions']
    gt_counts.append(gt_count)
    pred_counts.append(pred_count)
    if len(result['predictions']['scores']) > 0:
        mean_confidences.append(result['predictions']['scores'].mean())

print("=" * 60)
print("SUMMARY STATISTICS")
print("=" * 60)
print(f"Number of samples: {len(results)}")
print(f"\nGround Truth Cells:")
print(f"  Mean: {np.mean(gt_counts):.1f}")
print(f"  Std: {np.std(gt_counts):.1f}")
print(f"  Range: [{min(gt_counts)}, {max(gt_counts)}]")
print(f"\nPredicted Cells:")
print(f"  Mean: {np.mean(pred_counts):.1f}")
print(f"  Std: {np.std(pred_counts):.1f}")
print(f"  Range: [{min(pred_counts)}, {max(pred_counts)}]")
if mean_confidences:
    print(f"\nPrediction Confidence:")
    print(f"  Mean: {np.mean(mean_confidences):.3f}")
    print(f"  Std: {np.std(mean_confidences):.3f}")
print("=" * 60)

