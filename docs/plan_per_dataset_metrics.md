# Plan: Per-Dataset Metrics with DeepCell Benchmarking

## Overview

Add per-dataset segmentation metrics using DeepCell's metrics package, with comprehensive wandb logging to track performance across different cell types and imaging modalities.

---

## Phase 1: Understand Current Metrics Infrastructure

### 1.1 Review existing metrics code
- `cell_segmentation_metrics.py` - Current CellSegmentationMetrics class
- `cellsam3_trainer.py` - How metrics are called during validation
- `wandb_logger.py` - Current logging implementation

### 1.2 Review data structure
- `combined_*_dataset_labels.npy` - Contains source dataset name per sample
- Map dataset labels to categories (e.g., "tissuenet_nuclear" → nuclear, "livecell" → wholecell)

---

## Phase 2: Integrate DeepCell Metrics

### 2.1 Add deepcell-toolbox dependency
- Add to `requirements.txt`: `deepcell-toolbox>=0.12.0`
- Key module: `deepcell_toolbox.metrics`

### 2.2 DeepCell metrics to incorporate
```
- detection_metrics(): Precision, Recall, F1 for object detection
- stats.split(): Measures over/under-segmentation
- stats.merge(): Measures merged cells
- ObjectAccuracy(): Per-object IoU-based accuracy
- SEG metric: Standard cell tracking challenge metric
```

### 2.3 Create DeepCellMetricsWrapper class
- Location: `deepcell_metrics.py`
- Wraps deepcell functions to work with our prediction format
- Handles batch processing of predictions
- Computes: SEG, detection F1, split/merge errors, per-object IoU

---

## Phase 3: Per-Dataset Metric Tracking

### 3.1 Modify validation data flow
- During validation, track `dataset_label` for each sample
- Group predictions by dataset before computing metrics

### 3.2 Create PerDatasetMetrics class
```python
class PerDatasetMetrics:
    def __init__(self, metric_fn, dataset_names):
        # metric_fn: the underlying metric (DeepCell or existing)
        # dataset_names: list of all possible dataset names

    def update(self, preds, targets, dataset_labels):
        # Route each sample to appropriate dataset accumulator

    def compute(self) -> Dict[str, Dict[str, float]]:
        # Returns: {dataset_name: {metric_name: value}}
```

### 3.3 Dataset groupings to track
- **By source**: tissuenet, livecell, cellpose, etc.
- **By label type**: nuclear vs wholecell
- **By modality**: fluorescence vs phase/brightfield (if available in metadata)
- **Overall**: aggregated across all datasets

---

## Phase 4: Wandb Logging Enhancement

### 4.1 Structured metric logging
```python
# Per-dataset metrics
wandb.log({
    "val/tissuenet_nuclear/SEG": 0.85,
    "val/tissuenet_nuclear/F1": 0.92,
    "val/tissuenet_nuclear/split_rate": 0.03,
    "val/livecell/SEG": 0.78,
    "val/livecell/F1": 0.88,
    # ...
})
```

### 4.2 Wandb Tables for comparison
- Create summary table at end of each epoch
- Columns: Dataset, SEG, F1, Precision, Recall, Split%, Merge%, N_samples
- Enables sorting/filtering in wandb UI

### 4.3 Wandb custom charts
- Bar chart comparing SEG across datasets
- Radar chart for multi-metric comparison
- Training curves per dataset (not just overall)

### 4.4 Best model tracking
- Track best checkpoint per dataset (some datasets may peak at different epochs)
- Log `best_val/{dataset}/SEG` for each dataset

---

## Phase 5: Config Updates

### 5.1 New config options
```yaml
cellsam_config:
  metrics:
    use_deepcell: true
    per_dataset: true
    dataset_groupings:
      - by_source      # tissuenet, livecell, etc.
      - by_label_type  # nuclear, wholecell
    confidence_thresholds: [0.3, 0.5, 0.7]  # Compute at multiple thresholds
```

### 5.2 Wandb config additions
```yaml
trainer:
  logging:
    wandb_writer:
      log_per_dataset_metrics: true
      create_comparison_tables: true
```

---

## Phase 6: Implementation Order

1. **Add deepcell dependency** and verify import works in Docker
2. **Create DeepCellMetricsWrapper** with basic SEG and detection metrics
3. **Add dataset_label tracking** through validation pipeline
4. **Create PerDatasetMetrics** wrapper class
5. **Update wandb_logger** with structured per-dataset logging
6. **Add wandb Tables** for epoch summaries
7. **Update configs** with new options
8. **Test on small validation run** before full training

---

## Files to Modify/Create

| File | Action |
|------|--------|
| `requirements.txt` | Add deepcell-toolbox |
| `deepcell_metrics.py` | **NEW** - DeepCell wrapper |
| `per_dataset_metrics.py` | **NEW** - Per-dataset accumulator |
| `cell_segmentation_metrics.py` | Integrate with new classes |
| `cellsam3_trainer.py` | Pass dataset_labels through validation |
| `cellsam3_dataset.py` | Return dataset_label in __getitem__ |
| `wandb_logger.py` | Add table logging, structured metrics |
| `configs/*.yaml` | Add metrics config section |

---

## Expected Wandb Dashboard

After implementation, the wandb dashboard would show:
- **Overall metrics** (existing): SEG, F1, loss curves
- **Per-dataset panels**: Separate line charts for each dataset
- **Comparison table**: Sortable table updated each epoch
- **Best checkpoints**: Which epoch was best for each dataset

This enables identifying which datasets the model struggles with and whether training is improving uniformly or overfitting to certain data sources.
