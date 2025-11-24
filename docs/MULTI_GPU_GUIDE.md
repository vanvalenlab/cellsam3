# Multi-GPU Training Guide for CellSAM3

## Quick Start

Your configs are now set to use **2 GPUs** (both RTX 6000 Ada GPUs).

### Run Multi-GPU Training

```bash
# A549 toy dataset (2 GPUs)
docker exec -it cellsam3 python train_multigpu.py --config cellsam3_a549_toy.yaml

# Wholecell dataset (2 GPUs)
docker exec -it cellsam3 python train_multigpu.py --config configs/cellsam3_wholecell.yaml

# Override GPU count from command line
docker exec -it cellsam3 python train_multigpu.py --config cellsam3_a549_toy.yaml --num-gpus 1
```

## What Changed

### 1. Config Files Updated
- `cellsam3_a549_toy.yaml`: `gpus_per_node: 2`
- `configs/cellsam3_wholecell.yaml`: `gpus_per_node: 2`

### 2. New Training Script
- `train_multigpu.py`: Multi-GPU launcher using PyTorch DDP
- Uses `torch.multiprocessing.spawn()` to create one process per GPU
- Each GPU gets its own process with proper environment variables

### 3. Checkpoint Paths Fixed
- Checkpoints save to `/workspace/experiments/<experiment_name>/checkpoints/`
- Persists to host: `/home/vanvalen/libraries/cellsam3/experiments/`

## How Multi-GPU Works

### Data Parallelism with DDP
- Model is replicated on each GPU
- Batch is split across GPUs (batch_size=2 per GPU = 4 total)
- Forward pass runs in parallel
- Gradients are synchronized across GPUs before optimizer step
- Only Rank 0 saves checkpoints and logs to Wandb

### Effective Batch Size
```
Effective Batch Size = batch_size × num_gpus
```

With `train_batch_size: 2` and 2 GPUs:
- Per-GPU batch: 2 samples
- Total batch: 4 samples per step

### Memory Benefits
- 2× RTX 6000 Ada = 94 GB total VRAM
- Can train larger models or use bigger batches
- Roughly 2× faster training (depends on communication overhead)

## Architecture Details

### DistributedDataParallel (DDP)
SAM3's trainer uses PyTorch DDP with these settings:
```yaml
distributed:
  backend: nccl  # Optimized for NVIDIA GPUs
  find_unused_parameters: True  # Handles unused model parameters
  gradient_as_bucket_view: True  # Memory optimization
  static_graph: True  # Graph structure doesn't change (faster)
```

### Process Layout
```
Master Process (Rank 0)
├── GPU 0: Training Process 0 (saves checkpoints, logs to Wandb)
└── GPU 1: Training Process 1 (trains only)
```

## Scaling Learning Rate

When scaling to more GPUs, you may want to adjust learning rates:

```yaml
# Linear scaling rule (optional)
# If going from 1 → 2 GPUs, multiply LR by 2

scratch:
  lr_transformer: 1.6e-4  # was 8.0e-5 × 2
  lr_vision_backbone: 5.0e-5  # was 2.5e-5 × 2
  lr_language_backbone: 1.0e-5  # was 5.0e-6 × 2
```

**Note:** This is optional. Many practitioners keep LR the same and just benefit from larger effective batch size.

## Troubleshooting

### Out of Memory
- Reduce `train_batch_size` (per-GPU batch size)
- Enable gradient checkpointing if available
- Reduce max_objects_per_image

### Slow Training
- Check GPU utilization: `nvidia-smi dmon -s u`
- Ensure data loading isn't bottleneck: increase `num_workers`
- Check for gradient synchronization overhead

### Communication Errors
- Ensure all GPUs are visible: `docker run --gpus all`
- Check network connectivity between GPUs
- Try different port with `--port` flag

### Checkpoint Issues
- Only Rank 0 saves checkpoints (by design)
- Checkpoints should appear in `/workspace/experiments/.../checkpoints/`
- Verify mount: `/workspace` → `/home/vanvalen/libraries/cellsam3`

## Monitoring

### Watch GPU Utilization
```bash
# From host
watch -n 1 nvidia-smi

# Detailed monitoring
nvidia-smi dmon -s ucm
```

### Check Training Progress
```bash
# View logs
docker logs cellsam3 -f

# Check checkpoints
ls -lh /home/vanvalen/libraries/cellsam3/experiments/a549_toy/checkpoints/
```

### Wandb Dashboard
- Training logs appear from Rank 0 only
- Metrics are already synchronized across GPUs before logging
- View at: https://wandb.ai/your-username/cellsam3

## Performance Expectations

### Speed Improvement
With 2 GPUs, expect:
- **Best case:** 1.8-1.9× speedup (90-95% scaling efficiency)
- **Typical:** 1.6-1.7× speedup (80-85% efficiency)
- **Overhead:** Communication, gradient synchronization, data loading

### When to Use Multiple GPUs
- ✅ Large datasets (training is compute-bound)
- ✅ Need larger effective batch sizes
- ✅ Want faster iteration cycles
- ❌ Very small models (communication overhead dominates)
- ❌ Debugging (use single GPU for easier debugging)

## Alternative: Use SAM3's Native Script

SAM3's built-in training script also supports multi-GPU:

```bash
docker exec -it cellsam3 python -m sam3.train.train \
  --config /workspace/cellsam3_a549_toy.yaml \
  --num-gpus 2
```

This does the same thing as `train_multigpu.py` but uses SAM3's launcher directly.

## Summary

**What's involved:**
1. ✅ Updated configs: `gpus_per_node: 2`
2. ✅ Created `train_multigpu.py` with proper multi-GPU support
3. ✅ Fixed checkpoint paths to persist outside Docker
4. ✅ Configs use container paths (`/workspace/...`)

**To train with 2 GPUs:**
```bash
docker exec -it cellsam3 python train_multigpu.py --config cellsam3_a549_toy.yaml
```

**Effective batch size:** 4 (2 per GPU × 2 GPUs)

**Expected speedup:** ~1.6-1.8× faster than single GPU
