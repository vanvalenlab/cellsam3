"""
Debug script to print tensor shapes during SAM3 forward pass
"""
import sys
sys.path.insert(0, '/workspace/sam3')
sys.path.insert(0, '/workspace')

import torch
from sam3.model_builder import build_sam3_image_model
from cellsam3_dataset import CellSAM3Dataset, CompiledCellDatasetConfig
from sam3.train.data.collator import collate_fn_api

# Load model
print("Loading SAM3 model...")
model = build_sam3_image_model(
    device='cuda',
    eval_mode=False,
    enable_segmentation=True,
)
model = model.cuda()
print(f"Model loaded: {model.__class__.__name__}")

# Load one sample
print("\nLoading dataset sample...")
dataset = CellSAM3Dataset(
    data_dir="/data1/cellsam/compiled",
    split="train",
    text_prompt="wholecell",
    max_objects_per_image=50,
    min_mask_area=100,
    image_size=(1024, 1024),
    apply_augmentation=False,
)
sample = dataset[0]

print(f"Sample loaded:")
print(f"  - Images: {len(sample.images)}")
print(f"  - Image shape: {sample.images[0].data.shape}")
print(f"  - Objects: {len(sample.images[0].objects)}")
print(f"  - Find queries: {len(sample.find_queries)}")

# Collate into batch
print("\nCollating batch...")
batch = collate_fn_api([sample, sample], dict_key='all', with_seg_masks=True)
print(f"Batch keys: {batch.keys()}")
print(f"Image batch shape: {batch['all'].img_batch.shape}")

# Patch the reshape_for_broadcast function to print shapes
print("\nPatching reshape_for_broadcast to print shapes...")
import sam3.model.vitdet as vitdet

original_reshape = vitdet.reshape_for_broadcast

def debug_reshape(freqs_cis, x):
    print(f"\n[DEBUG reshape_for_broadcast]")
    print(f"  freqs_cis.shape: {freqs_cis.shape}")
    print(f"  x.shape: {x.shape}")
    print(f"  Expected: freqs_cis.shape == ({x.shape[-2]}, {x.shape[-1]})")
    print(f"  Match: {freqs_cis.shape == (x.shape[-2], x.shape[-1])}")
    return original_reshape(freqs_cis, x)

vitdet.reshape_for_broadcast = debug_reshape

# Try forward pass
print("\n" + "="*80)
print("Running forward pass...")
print("="*80)
try:
    with torch.no_grad():
        # The batch is a dict with key 'all', model expects batch['all']
        # Move batch to CUDA
        batch_input = batch['all'].to('cuda')
        output = model(batch_input)
    print("\n✓ Forward pass succeeded!")
except Exception as e:
    print(f"\n✗ Forward pass failed:")
    print(f"  Error: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
