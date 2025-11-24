"""
Identify which parameters correspond to indices 1088 and 1089
"""
import sys
sys.path.insert(0, '/workspace/sam3')
sys.path.insert(0, '/workspace')

from sam3.model_builder import build_sam3_image_model

# Load model
model = build_sam3_image_model(
    device='cpu',
    eval_mode=False,
    enable_segmentation=True,
)

# Enumerate all parameters
print("="*80)
print("Finding parameters 1088 and 1089:")
print("="*80)

for idx, (name, param) in enumerate(model.named_parameters()):
    if idx in [1088, 1089]:
        print(f"\nParameter index {idx}:")
        print(f"  Name: {name}")
        print(f"  Shape: {param.shape}")
        print(f"  Requires grad: {param.requires_grad}")

print("\n" + "="*80)
