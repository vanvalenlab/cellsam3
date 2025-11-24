# SAM3 Training Infrastructure Analysis

## Summary

**Verdict: Build our own custom training loop** ✅

SAM3's training infrastructure is designed for open-vocabulary object detection, which is **significantly more complex** than what we need for cell instance segmentation.

## What SAM3's Training Does

### Architecture & Forward Pass
```python
# Line 501 in trainer.py
find_stages = model(batch)  # Forward pass
find_targets = [model.back_convert(x) for x in batch.find_targets]
loss = self._find_loss(key)(find_stages, find_targets)
```

**Input batch structure (BatchedDatapoint):**
- `img_batch`: Images
- `find_queries`: List of FindQuery objects with:
  - `query_text`: Text prompt (e.g., "cell", "nucleus")
  - `object_ids_output`: List of object IDs to predict
  - `input_bbox`: Optional bounding box prompts
  - `input_points`: Optional point prompts
  - `is_exhaustive`: Whether all instances are annotated
- `find_metadatas`: Metadata for evaluation

**Output (SAM3Output):**
- Predicted boxes
- Predicted masks (if using mask head)
- Class scores
- Presence scores

### Loss Functions (DETR-style)

**From config (lines 76-145):**
```yaml
loss:
  _target_: sam3.train.loss.sam3_loss.Sam3LossWrapper
  matcher:  # Hungarian matching
  o2m_matcher:  # One-to-many matching
  loss_fns_find:
    - Boxes:  # Bounding box loss
        loss_bbox: 5.0  (L1 loss)
        loss_giou: 2.0  (GIoU loss)
    - IABCEMdetr:  # Classification loss
        loss_ce: 20.0  (cross-entropy)
        presence_loss: 20.0  (presence token)
    - Masks:  # Mask loss (optional)
        loss_mask: 200.0  (focal loss on masks)
        loss_dice: 10.0  (dice loss)
```

**Key features:**
- **Hungarian matching**: Bipartite matching between predictions and ground truth
- **One-to-many matching**: Each GT can match multiple predictions
- **Presence tokens**: Discriminate between similar text prompts
- **Auxiliary losses**: Losses at each decoder layer

### Data Format Requirements

**COCO JSON structure:**
```json
{
  "images": [{"id": 1, "file_name": "img.jpg", "height": 1024, "width": 1024}],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [x, y, w, h],
      "segmentation": {"size": [H, W], "counts": "..."},  // RLE format
      "area": 1234.5
    }
  ],
  "categories": [{"id": 1, "name": "cell", "supercategory": "biology"}]
}
```

**Text queries:**
Each sample needs a text prompt (e.g., "cell", "nucleus", "mitochondria")

### Training Configuration Complexity

**From config:**
- Hydra-based configuration system
- Submitit for cluster execution
- Distributed training with DDP
- Mixed precision training
- Gradient accumulation
- Hungarian matcher configuration
- Transform pipelines (resize, pad, normalize, filter, etc.)
- Multiple dataset loaders
- Tensorboard + optional Wandb
- Checkpoint management with best model tracking
- Meter system for evaluation metrics

## What We Actually Need for CellSAM3

### Our Task
- **Input**: Cell images (already 1024x1024, normalized)
- **Output**: Instance segmentation masks (0, 1, 2, 3... for each cell)
- **Prompts**: Optional (centroids, boxes, or just segment everything)
- **No text needed**: All objects are "cells"

### Proposed Simple Approach

```python
# 1. Dataset (use existing from CellSAM2)
from cellsam2.compiled_dataset import CompiledCellDataset

train_dataset = CompiledCellDataset(
    split='train',
    data_dir='/data1/cellsam/compiled',
    dataset_type='wholecell',
    max_cells_per_image=3,
    apply_augmentation=True
)

# 2. Model
from sam3.model_builder import build_sam3_image_model

model = build_sam3_image_model(bpe_path=bpe_path)

# Freeze backbone (probably)
for name, param in model.named_parameters():
    if 'backbone' in name:
        param.requires_grad = False

# 3. Simple trainer
class SAM3CellTrainer:
    def forward(self, image, masks):
        # Option A: Use processor API
        processor = Sam3Processor(model)
        state = processor.set_image(image)
        # Generate prompts from masks
        boxes = extract_boxes_from_masks(masks)
        for box in boxes:
            state = processor.add_geometric_prompt(
                state=state, box=box, label=True
            )

        # Option B: Direct model call (better for gradients?)
        # batch = prepare_batch(image, masks)
        # output = model(batch)

        return predicted_masks

    def training_step(self, batch):
        images, masks = batch['image'], batch['masks']
        pred_masks = self.forward(images, masks)

        # Simple losses (from CellSAM2)
        dice = dice_loss(pred_masks, masks)
        focal = focal_loss(pred_masks, masks)
        loss = dice + 20 * focal

        loss.backward()
        optimizer.step()

        return loss

# 4. Training loop
for epoch in range(num_epochs):
    for batch in dataloader:
        loss = trainer.training_step(batch)
        if step % 100 == 0:
            print(f"Step {step}, Loss: {loss:.4f}")
```

## Key Unknowns to Investigate

### 1. Can we bypass text prompts?
- SAM3 architecture expects text, visual, or geometric prompts
- Can we use **empty text** + **geometric prompts only**?
- Or: Use a generic text like "object" for all cells?

### 2. Gradient flow with Sam3Processor
- `Sam3Processor` is designed for inference
- Does it preserve gradients for training?
- May need to call model directly instead

### 3. What to freeze?
```python
# Likely freezing strategy:
model.backbone.visual  # Freeze ViT (large, pre-trained)
model.backbone.text    # Freeze text encoder (don't need)
# Train:
model.transformer.decoder  # Learn to decode for cells
model.segmentation_head    # Learn to generate masks
```

### 4. How to generate masks from SAM3 output?
- SAM3 outputs boxes + class scores + (optionally) masks
- Need to understand output format
- May need to process through segmentation head

### 5. Do we need Hungarian matching?
- SAM3 uses DETR-style matching (predictions → GT)
- For simple segmentation, we might not need this
- Could directly supervise on instance masks

## Complexity Comparison

| Aspect | SAM3 Training | Our Custom Approach |
|--------|---------------|---------------------|
| **Data format** | COCO JSON + text queries | .npy memory-mapped arrays |
| **Loss functions** | 5+ losses (bbox, giou, ce, presence, mask, dice) | 2 losses (dice, focal) |
| **Matching** | Hungarian + O2M matchers | Direct mask supervision |
| **Config system** | Hydra (100s of parameters) | Simple dataclass |
| **Code complexity** | 44KB trainer.py + configs | ~500 lines total |
| **Setup time** | 1-2 weeks | 2-3 days |
| **Debugging** | Complex (multi-component) | Simple (direct flow) |

## Recommendation

**Build our own training loop** for these reasons:

1. **Simpler**: No COCO JSON, no text queries, no Hungarian matching
2. **Faster**: 2-3 days vs 1-2 weeks
3. **Proven**: CellSAM2's Dice+Focal losses work well
4. **Data ready**: Already have .npy compiled datasets
5. **More control**: Direct access to all components
6. **Easier debugging**: Fewer moving parts

## Next Steps

1. **Test basic inference** (1 hour)
   - Load SAM3 model
   - Run inference on cell image
   - Understand output format

2. **Test gradient flow** (2 hours)
   - Create simple training example
   - Verify backpropagation works
   - Check which components need unfreezing

3. **Build minimal trainer** (1 day)
   - Adapt dataset from CellSAM2
   - Implement forward pass
   - Add Dice + Focal losses
   - Test on 5 images

4. **Full training pipeline** (1 day)
   - Add logging (Wandb)
   - Add checkpointing
   - Add validation loop
   - Test on full dataset

5. **Optimization** (as needed)
   - Mixed precision
   - Gradient accumulation
   - Learning rate scheduling
