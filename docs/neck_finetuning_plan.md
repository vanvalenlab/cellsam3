# Plan: Selective SAM3 Neck Fine-Tuning

## Goal

Enable fine-tuning of the SAM3 instance segmentation neck (`convs`) with its own learning rate, while keeping the ViT backbone frozen.

**Breaking change**: `freeze_vision_backbone` will now only freeze the ViT trunk, not the necks.

## Architecture Reference

```
model.backbone.vision_backbone
├── trunk (ViT)              ← freeze_vision_backbone controls this
├── convs (SAM3 neck)        ← NEW: freeze_sam3_neck controls this
├── sam2_convs (SAM2 neck)   ← NEW: freeze_sam2_neck controls this
└── position_encoding        ← NEW: freeze_position_encoding controls this
```

## New Default Behavior

| Component | Default | Trainable by Default |
|-----------|---------|---------------------|
| ViT trunk | frozen | No |
| SAM3 neck | unfrozen | **Yes** |
| SAM2 neck | frozen | No |
| Position encoding | frozen | No |
| Transformer decoder | unfrozen | **Yes** |
| Segmentation head | unfrozen | **Yes** |

## Configuration Changes

### New options in `TrainingConfig`

```python
# Granular freezing (replaces old freeze_vision_backbone behavior)
freeze_vision_backbone: bool = True    # NOW: only freezes ViT trunk
freeze_sam3_neck: bool = False         # NEW: SAM3 neck for segmentation
freeze_sam2_neck: bool = True          # NEW: SAM2 neck for tracking
freeze_position_encoding: bool = True  # NEW: positional encodings

# Learning rates (add new one for SAM3 neck)
lr_transformer: float = 2.0e-5
lr_sam3_neck: float = 2.0e-5           # NEW: separate LR for SAM3 neck
lr_vision_backbone: float = 2.0e-5     # Only used if backbone unfrozen
lr_language_backbone: float = 1.0e-6
```

## Code Changes

### 1. `accelerate_trainer.py`

#### Replace `_freeze_vision_backbone_if_needed()` with `_configure_freezing()`

```python
def _configure_freezing(self):
    """Configure which model components are frozen/trainable."""
    vision_backbone = self.model.backbone.vision_backbone

    # ViT trunk
    if self.config.freeze_vision_backbone:
        for param in vision_backbone.trunk.parameters():
            param.requires_grad = False

    # SAM3 neck (instance segmentation)
    if self.config.freeze_sam3_neck:
        for param in vision_backbone.convs.parameters():
            param.requires_grad = False

    # SAM2 neck (tracking) - if it exists
    if self.config.freeze_sam2_neck and vision_backbone.sam2_convs is not None:
        for param in vision_backbone.sam2_convs.parameters():
            param.requires_grad = False

    # Position encoding
    if self.config.freeze_position_encoding:
        for param in vision_backbone.position_encoding.parameters():
            param.requires_grad = False

    self._log_trainable_parameters()
```

#### Update `_setup_optimizer()` to add SAM3 neck param group

```python
def _setup_optimizer(self):
    sam3_neck_params = []
    # ... existing param groups ...

    for name, param in self.model.named_parameters():
        if not param.requires_grad:
            continue
        if 'backbone.vision_backbone.convs' in name:
            sam3_neck_params.append(param)
        elif 'backbone.vision_backbone.trunk' in name:
            vision_backbone_params.append(param)
        # ... etc

    param_groups = [
        {'params': other_params, 'lr': self.config.lr_transformer},
        {'params': sam3_neck_params, 'lr': self.config.lr_sam3_neck},
        {'params': vision_backbone_params, 'lr': self.config.lr_vision_backbone},
        {'params': language_backbone_params, 'lr': self.config.lr_language_backbone},
    ]
```

#### Add `_log_trainable_parameters()` for visibility

```python
def _log_trainable_parameters(self):
    """Log which components are trainable and parameter counts."""
    components = {
        'ViT trunk': 'backbone.vision_backbone.trunk',
        'SAM3 neck': 'backbone.vision_backbone.convs',
        'SAM2 neck': 'backbone.vision_backbone.sam2_convs',
        'Position encoding': 'backbone.vision_backbone.position_encoding',
        'Transformer': 'transformer',
        'Segmentation head': 'segmentation_head',
    }
    # Log trainable/frozen status and param counts for each
```

### 2. `cellsam3_trainer.py`

Mirror the same changes for consistency.

### 3. YAML Config Updates

Update existing configs to use new defaults explicitly:

```yaml
# Freezing configuration
freeze_vision_backbone: true      # Freeze ViT trunk
freeze_sam3_neck: false           # Train SAM3 neck
freeze_sam2_neck: true            # Freeze SAM2 neck
freeze_position_encoding: true    # Freeze pos encoding

# Learning rates
lr_transformer: 2.0e-5
lr_sam3_neck: 2.0e-5              # SAM3 neck LR
```

## Files to Modify

1. `accelerate_trainer.py` - Main changes
2. `cellsam3_trainer.py` - Mirror changes
3. `configs/*.yaml` - Update existing configs

## Breaking Change Notice

**`freeze_vision_backbone` behavior change:**

- **Before**: Froze entire `vision_backbone` (trunk + necks + pos encoding)
- **After**: Only freezes `vision_backbone.trunk` (ViT)

Users with existing configs using `freeze_vision_backbone: true` will now have trainable necks by default. They should add `freeze_sam3_neck: true` if they want the old behavior.
