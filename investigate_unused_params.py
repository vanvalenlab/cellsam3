"""
Investigate which model components aren't being used in training.

This script examines the SAM3 model architecture to understand why certain
parameters don't receive gradients during our cell segmentation task.
"""
import sys
sys.path.insert(0, '/workspace/sam3')
sys.path.insert(0, '/workspace')

import torch
from sam3.model_builder import build_sam3_image_model

# Load model
print("="*80)
print("SAM3 Model Component Investigation")
print("="*80)

model = build_sam3_image_model(
    device='cpu',  # Use CPU to save memory
    eval_mode=False,
    enable_segmentation=True,
)

print("\n" + "="*80)
print("UNUSED PARAMETERS IDENTIFIED BY DDP:")
print("="*80)

unused_params = [
    "segmentation_head.semantic_seg_head.bias",
    "segmentation_head.semantic_seg_head.weight",
    "segmentation_head.pixel_decoder.norms.2.bias",
    "segmentation_head.pixel_decoder.norms.2.weight",
    "segmentation_head.pixel_decoder.conv_layers.2.bias",
    "segmentation_head.pixel_decoder.conv_layers.2.weight",
    "backbone.language_backbone.encoder.text_projection",
    "backbone.vision_backbone.convs.3.conv_3x3.bias",
    "backbone.vision_backbone.convs.3.conv_3x3.weight",
    "backbone.vision_backbone.convs.3.conv_1x1.bias",
    "backbone.vision_backbone.convs.3.conv_1x1.weight",
]

for param_name in unused_params:
    print(f"  - {param_name}")

# Categorize unused components
print("\n" + "="*80)
print("CATEGORIZED UNUSED COMPONENTS:")
print("="*80)

categories = {
    "Semantic Segmentation Head": [
        "segmentation_head.semantic_seg_head.bias",
        "segmentation_head.semantic_seg_head.weight",
    ],
    "Pixel Decoder Layer 2": [
        "segmentation_head.pixel_decoder.norms.2.bias",
        "segmentation_head.pixel_decoder.norms.2.weight",
        "segmentation_head.pixel_decoder.conv_layers.2.bias",
        "segmentation_head.pixel_decoder.conv_layers.2.weight",
    ],
    "Language Backbone Text Projection": [
        "backbone.language_backbone.encoder.text_projection",
    ],
    "Vision Backbone Convolutions Layer 3": [
        "backbone.vision_backbone.convs.3.conv_3x3.bias",
        "backbone.vision_backbone.convs.3.conv_3x3.weight",
        "backbone.vision_backbone.convs.3.conv_1x1.bias",
        "backbone.vision_backbone.convs.3.conv_1x1.weight",
    ],
}

for category, params in categories.items():
    print(f"\n{category}:")
    print(f"  Parameters: {len(params)}")
    for param in params:
        print(f"    - {param}")

# Examine model structure
print("\n" + "="*80)
print("MODEL STRUCTURE ANALYSIS:")
print("="*80)

# Check segmentation head structure
print("\n1. SEGMENTATION HEAD:")
if hasattr(model, 'segmentation_head'):
    seg_head = model.segmentation_head
    print(f"   Type: {type(seg_head)}")

    if hasattr(seg_head, 'semantic_seg_head'):
        print(f"   ✗ Has semantic_seg_head: {seg_head.semantic_seg_head}")
        print(f"     This is for SEMANTIC segmentation (not instance segmentation)")

    if hasattr(seg_head, 'pixel_decoder'):
        print(f"   ✓ Has pixel_decoder")
        pixel_decoder = seg_head.pixel_decoder

        if hasattr(pixel_decoder, 'conv_layers'):
            print(f"     - conv_layers: {len(pixel_decoder.conv_layers)} layers")
            for i, layer in enumerate(pixel_decoder.conv_layers):
                print(f"       Layer {i}: {layer}")

        if hasattr(pixel_decoder, 'norms'):
            print(f"     - norms: {len(pixel_decoder.norms)} layers")
else:
    print("   Model has no segmentation_head attribute")

# Check language backbone
print("\n2. LANGUAGE BACKBONE:")
if hasattr(model, 'backbone') and hasattr(model.backbone, 'language_backbone'):
    lang_backbone = model.backbone.language_backbone
    print(f"   Type: {type(lang_backbone)}")

    if hasattr(lang_backbone, 'encoder') and hasattr(lang_backbone.encoder, 'text_projection'):
        text_proj = lang_backbone.encoder.text_projection
        print(f"   ✗ Has text_projection: {text_proj.shape if hasattr(text_proj, 'shape') else text_proj}")
        print(f"     This is typically used for CLIP-style vision-language alignment")
        print(f"     Our 'find' task may not use this projection")
else:
    print("   No language_backbone found")

# Check vision backbone convolutions
print("\n3. VISION BACKBONE CONVOLUTIONS:")
if hasattr(model, 'backbone') and hasattr(model.backbone, 'vision_backbone'):
    vis_backbone = model.backbone.vision_backbone

    if hasattr(vis_backbone, 'convs'):
        print(f"   Total conv layers: {len(vis_backbone.convs)}")
        print(f"   ✗ Layer 3 (unused): {vis_backbone.convs[3]}")
        print(f"     This may be for multi-scale feature extraction")
        print(f"     at a resolution not used by our task")
else:
    print("   No vision_backbone.convs found")

# Analysis
print("\n" + "="*80)
print("ANALYSIS:")
print("="*80)

print("""
Based on the unused parameters, here's what's happening:

1. SEMANTIC SEGMENTATION HEAD (2 params):
   - SAM3 has a separate head for semantic segmentation (pixel-wise classification)
   - Our task uses INSTANCE segmentation (individual object masks)
   - The semantic_seg_head is not invoked for 'find' queries
   - This head would be used for different task types

2. PIXEL DECODER LAYER 2 (4 params):
   - The pixel decoder has multiple convolutional layers
   - Layer 2 may be for a specific feature scale
   - Only certain layers may be used depending on the segmentation mode
   - This could be related to multi-scale processing

3. LANGUAGE BACKBONE TEXT PROJECTION (1 param):
   - This projection is typically for CLIP-style contrastive learning
   - Maps text features to a shared vision-language space
   - Not needed for our simple text-conditioned segmentation task
   - Our text prompt is just used to select objects, not for retrieval

4. VISION BACKBONE CONVOLUTIONS LAYER 3 (4 params):
   - These are likely part of a multi-scale feature pyramid
   - Different layers extract features at different resolutions
   - Layer 3 may correspond to a scale not used in our configuration
   - Related to the FPN (Feature Pyramid Network) structure

SUMMARY:
The unused components are auxiliary features designed for:
- Different task types (semantic vs instance segmentation)
- Multi-scale processing at resolutions we don't use
- Vision-language alignment for retrieval tasks
- Additional feature pyramid levels

These are NOT errors - they're simply parts of the full SAM3 model
that aren't activated by our specific 'find' task configuration.

SOLUTION OPTIONS:
1. Enable find_unused_parameters=True (tells DDP to ignore these)
2. Freeze these components to explicitly exclude from optimization
3. Accept that these parameters exist but won't be trained
""")

print("\n" + "="*80)
print("PARAMETER COUNTS:")
print("="*80)

# Count all parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

# Count unused parameters
unused_param_count = 0
for name, param in model.named_parameters():
    if name in unused_params:
        unused_param_count += param.numel()

print(f"Total parameters:     {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Unused parameters:    {unused_param_count:,}")
print(f"Unused percentage:    {100 * unused_param_count / total_params:.2f}%")

print("\n" + "="*80)
