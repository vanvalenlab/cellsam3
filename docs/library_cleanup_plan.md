# CellSAM3 Library Cleanup Plan

## Current State

The codebase has grown organically during development. We need to organize it for production use.

### Files to Keep (Core)
- `accelerate_trainer.py` - Main trainer with all stability fixes
- `cellsam3_dataset.py` - Dataset loading
- `cellsam3_loss.py` - Custom loss functions with clamping
- `cellsam3_metrics.py` - Instance segmentation metrics
- `run_accelerate_training.py` - Training entry point

### Files to Keep (Patches/Stability)
- `box_ops_patch.py` - Fixes for box IoU numerical stability
- `matcher_patch.py` - Fixes for Hungarian matcher NaN handling

### Files to Remove/Archive (Debug/Experimental)
- `run_training_nan_debug.py` - Debug script (move to debug/)
- `nan_detection_patch.py` - Debug tool (move to debug/)
- `evaluate_sam3.py` - Move to inference/

### Configs to Keep
- `cellsam3_tissuenet_neck_clamped.yaml` - Production config (rename to example)
- `cellsam3_loss_clamped.yaml` - Loss config with clamping

### Configs to Remove/Archive
Many experimental configs should be archived:
- `cellsam3_accelerate*.yaml` - Early experiments
- `cellsam3_a549*.yaml` - Dataset-specific tests
- `cellsam3_tissuenet_8gpu*.yaml` - Superseded configs
- `cellsam3_v13*.yaml` - Experimental Hydra config

## SAM3 Library Modification

### Current Modification
We modified `sam3/model_builder.py` to accept `num_queries` parameter:
```python
def build_sam3_image_model(
    num_queries: int = 200,  # Added this parameter
    ...
)
```

### Options to Avoid Local Modification

**Option 1: Monkey-patch at runtime** (Preferred)
Create a wrapper that patches `build_sam3_image_model` before calling it:
```python
# In accelerate_trainer.py or a new sam3_patches.py
def patch_sam3_model_builder():
    """Patch SAM3 model builder to accept num_queries."""
    from sam3 import model_builder
    original_build = model_builder.build_sam3_image_model

    def patched_build(num_queries=200, **kwargs):
        # Build model with default 200 queries
        model = original_build(**kwargs)
        # Expand query embeddings if needed
        if num_queries != 200:
            _expand_query_embeddings(model, num_queries)
        return model

    model_builder.build_sam3_image_model = patched_build
```

**Option 2: Post-load expansion**
Build model with 200 queries, then expand embeddings after loading:
```python
def expand_model_queries(model, num_queries):
    """Expand query embeddings from 200 to num_queries."""
    decoder = model.transformer.decoder
    old_embed = decoder.query_embed.weight.data
    old_ref = decoder.reference_points.weight.data

    # Create new embeddings
    decoder.query_embed = nn.Embedding(num_queries, decoder.d_model)
    decoder.reference_points = nn.Embedding(num_queries, 4)

    # Copy and expand
    decoder.query_embed.weight.data[:200] = old_embed
    decoder.query_embed.weight.data[200:] = old_embed[torch.randint(200, (num_queries-200,))]
    # Similar for reference_points
```

**Option 3: Keep local modification** (Current)
Keep the modified sam3 as a submodule. Document the change clearly.

### Recommendation
Use **Option 2** (post-load expansion) as it:
- Requires no SAM3 source modification
- Is transparent and self-documenting
- Allows SAM3 to be installed from GitHub directly

## Directory Structure (Proposed)

```
cellsam3/
├── README.md                    # Project overview
├── CLAUDE.md                    # AI assistant instructions
├── Dockerfile                   # Container definition
├── requirements.txt             # Dependencies
│
├── cellsam3/                    # Main package (NEW)
│   ├── __init__.py
│   ├── trainer.py               # AccelerateTrainer (renamed)
│   ├── dataset.py               # CellSAM3Dataset
│   ├── loss.py                  # Custom clamped losses
│   ├── metrics.py               # Instance segmentation metrics
│   └── patches/                 # Stability patches
│       ├── __init__.py
│       ├── box_ops.py
│       └── matcher.py
│
├── configs/                     # Configuration files
│   ├── README.md                # Config documentation (NEW)
│   ├── example_training.yaml    # Example training config
│   └── loss_clamped.yaml        # Loss configuration
│
├── scripts/                     # Entry points (NEW)
│   ├── train.py                 # Training script
│   └── evaluate.py              # Evaluation script
│
├── debug/                       # Debug utilities
│   ├── nan_detection.py
│   └── run_nan_debug.py
│
├── inference/                   # Inference utilities
│   └── evaluate_sam3.py
│
└── docs/                        # Documentation
    ├── LAMBDA_TRAINING_SOP.md
    ├── CONFIG_REFERENCE.md      # Config documentation (NEW)
    └── plans/                   # Development plans (archive)
```

## Tasks

1. **Clean up cellsam3_loss.py** - Add detailed comments about clamping
2. **Create configs/README.md** - Document configuration options
3. **Implement query expansion** - Remove need for SAM3 modification
4. **Organize files** - Move to proper directories
5. **Update imports** - Fix any broken imports after reorg
6. **Test** - Verify training still works

## Priority Order

1. Clean up cellsam3_loss.py (quick win, documents our fix)
2. Create configs/README.md (documents usage)
3. Implement post-load query expansion (removes SAM3 dependency)
4. File reorganization (can be done incrementally)
