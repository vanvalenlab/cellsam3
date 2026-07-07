"""
Run inference and save visualization images.
Modified from inference_visualization.ipynb to save images instead of displaying.
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import torch
from pathlib import Path

# Add SAM3 to path
sys.path.insert(0, '/workspace/sam3')
sys.path.insert(0, '/workspace')

from sam3.model_builder import build_sam3_image_model

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")

# Configuration
CHECKPOINT_PATH = "/workspace/checkpoints/tissuenet_unfrozen/best.pt"
BPE_PATH = "/workspace/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
DATA_DIR = "/data1/cellsam/tissuenet_only"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = "/workspace/inference_results"
TEXT_PROMPT = "wholecell"  # Default, will use per-sample label_types if available
NUM_QUERIES = 384  # Match training config

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

import torch.nn as nn

def expand_query_embeddings(model, num_queries: int, device):
    """Expand query embeddings from default 200 to num_queries."""
    if num_queries <= 200:
        return

    decoder = model.transformer.decoder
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

    old_ref = decoder.reference_points.weight.data.clone()
    decoder.reference_points = nn.Embedding(num_queries, 4).to(device)
    decoder.reference_points.weight.data[:200] = old_ref
    decoder.reference_points.weight.data[200:] = old_ref[sample_indices]
    decoder.reference_points.weight.data[200:] += torch.randn_like(
        decoder.reference_points.weight.data[200:]
    ) * 0.01

    decoder.num_queries = num_queries

# Build model
print("Building SAM3 model...")
model = build_sam3_image_model(
    bpe_path=BPE_PATH,
    device=DEVICE,
    eval_mode=True,
    load_from_HF=False,  # Don't load HF weights, we'll load our checkpoint
    enable_segmentation=True
)

# Expand query embeddings to match training config
expand_query_embeddings(model, NUM_QUERIES, DEVICE)

# Load trained weights
print(f"Loading checkpoint: {CHECKPOINT_PATH}")
checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)

# Extract model state dict
if 'model_state_dict' in checkpoint:
    state_dict = checkpoint['model_state_dict']
    epoch = checkpoint.get('epoch', 'unknown')
    step = checkpoint.get('global_step', 'unknown')
    print(f"  Epoch: {epoch}, Step: {step}")
elif 'model' in checkpoint:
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

# Load dataset using CellSAM3Dataset
print("Loading dataset...")
from dataset import CellSAM3Dataset

dataset = CellSAM3Dataset(
    data_dir=DATA_DIR,
    split='val',  # Use validation set for inference
    text_prompt=TEXT_PROMPT,
    max_objects_per_image=256,  # Match training config
    min_mask_area=100,
    image_size=[1008, 1008],
    apply_augmentation=False,
    data_prefix='combined',  # TissueNet uses combined_ prefix
    use_label_types=True  # Use per-sample text prompts
)

print(f"✓ Loaded {len(dataset)} samples")

# Get a few random samples
np.random.seed(42)
num_samples = min(5, len(dataset))
sample_indices = np.random.choice(len(dataset), size=num_samples, replace=False)
print(f"Selected sample indices: {sample_indices}")


def run_inference(model, sample, device):
    """Run inference on a single sample."""
    with torch.no_grad():
        # Handle both dict and Datapoint types
        # Try to access as Datapoint first (has .images attribute, which is a list)
        try:
            images = sample.images  # Datapoint object (note: plural, returns list)
            image = images[0] if isinstance(images, list) else images
            # Convert torchvision Image/Datapoint to tensor
            if isinstance(image, torch.Tensor):
                pass  # Already a tensor
            elif hasattr(image, 'data'):
                image = image.data
            elif hasattr(image, '__torch_function__'):
                # torchvision wrapper - try to unwrap
                image = torch.as_tensor(image)
            target = sample.target if hasattr(sample, 'target') else None
        except (AttributeError, TypeError):
            # Fall back to dict access
            image = sample['image']
            target = sample.get('target', None)

        # Prepare input
        image = image.unsqueeze(0).to(device)  # (1, 3, H, W)

        # Run model
        outputs = model({
            'img_batch': image,
            'find_targets': [target] if target is not None else None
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


def denormalize_image(image):
    """Denormalize image from [-1, 1] to [0, 1]"""
    return (image + 1.0) / 2.0


def create_instance_mask_from_boxes(boxes, image_shape, scores=None):
    """Create instance segmentation mask from bounding boxes"""
    mask = np.zeros(image_shape[:2], dtype=np.int32)
    # Model boxes are already in xyxy format
    boxes_xyxy = boxes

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
    """Visualize inference result and save to file."""
    sample = result['sample']
    preds = result['predictions']
    idx = result['index']

    # Handle both dict and Datapoint types
    try:
        images = sample.images  # Datapoint object (note: plural, returns list)
        image_tensor = images[0] if isinstance(images, list) else images
        # Convert torchvision Image/Datapoint to tensor
        if isinstance(image_tensor, torch.Tensor):
            pass  # Already a tensor
        elif hasattr(image_tensor, 'data'):
            image_tensor = image_tensor.data
        elif hasattr(image_tensor, '__torch_function__'):
            # torchvision wrapper - try to unwrap
            image_tensor = torch.as_tensor(image_tensor)
        gt_mask = sample.masks
    except (AttributeError, TypeError):
        image_tensor = sample['image']  # dict
        gt_mask = sample['masks']

    # Prepare image
    image = denormalize_image(image_tensor.numpy()).transpose(1, 2, 0)  # (H, W, 3)

    # Get ground truth mask
    gt_mask = gt_mask.numpy()  # (H, W)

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


# Run inference on selected samples
print("\n" + "="*60)
print("RUNNING INFERENCE")
print("="*60)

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

# Save visualizations
print("\n" + "="*60)
print("SAVING VISUALIZATIONS")
print("="*60)

for result in results:
    fig = plot_inference_result(result)
    output_path = os.path.join(OUTPUT_DIR, f"inference_sample_{result['index']}.png")
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {output_path}")

    # Print stats
    sample = result['sample']
    try:
        gt_masks_np = sample.masks.numpy()  # Datapoint
    except (AttributeError, TypeError):
        gt_masks_np = sample['masks'].numpy()  # dict

    print(f"\nSample {result['index']}:")
    print(f"  Ground truth cells: {len(np.unique(gt_masks_np)) - 1}")
    print(f"  Predicted cells: {result['predictions']['num_predictions']}")
    if len(result['predictions']['scores']) > 0:
        print(f"  Mean confidence: {result['predictions']['scores'].mean():.3f}")
        print(f"  Max confidence: {result['predictions']['scores'].max():.3f}")
        print(f"  Min confidence: {result['predictions']['scores'].min():.3f}")

# Compute summary statistics
gt_counts = []
pred_counts = []
mean_confidences = []

for result in results:
    sample = result['sample']
    try:
        gt_masks_np = sample.masks.numpy()  # Datapoint
    except (AttributeError, TypeError):
        gt_masks_np = sample['masks'].numpy()  # dict

    gt_count = len(np.unique(gt_masks_np)) - 1
    pred_count = result['predictions']['num_predictions']
    gt_counts.append(gt_count)
    pred_counts.append(pred_count)
    if len(result['predictions']['scores']) > 0:
        mean_confidences.append(result['predictions']['scores'].mean())

print("\n" + "="*60)
print("SUMMARY STATISTICS")
print("="*60)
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
print("="*60)

print(f"\n✓ All visualizations saved to: {OUTPUT_DIR}")
print(f"  Generated {len(results)} image files")
