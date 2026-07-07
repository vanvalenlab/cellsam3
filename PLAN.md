# Implementation Plan: Complete Training Resumption [IMPLEMENTED]

## Problem Statement

Currently, training can be resumed from checkpoints but with limitations:
- Training always restarts at the beginning of the saved epoch (batch 0)
- Random state is not preserved, leading to different augmentation sequences
- DataLoader sampling order is not reproducible across resumes

**Goal**: Enable exact resumption from any checkpoint, reproducing the exact same training trajectory as if training had never been interrupted.

## Current Checkpoint State

**What IS saved** (`accelerate_trainer.py:1707-1715`):
```python
checkpoint = {
    'epoch': self.epoch,
    'global_step': self.global_step,
    'model_state_dict': unwrapped_model.state_dict(),
    'optimizer_state_dict': self.optimizer.state_dict(),
    'scheduler_state_dict': self.scheduler.state_dict(),
    'metrics': metrics,
    'config': vars(self.config),
}
```

**What is MISSING**:
1. Random number generator states (torch, numpy, python random)
2. CUDA RNG state for GPU operations
3. Within-epoch batch position (`batch_idx`)
4. DataLoader/Sampler state for deterministic iteration order
5. `best_metric` as explicit field

---

## Implementation Plan

### Step 1: Extend Checkpoint Dictionary

**File**: `accelerate_trainer.py`
**Method**: `save_checkpoint()` (lines 1695-1729)

Add these fields to the checkpoint:

```python
checkpoint = {
    # Existing fields
    'epoch': self.epoch,
    'global_step': self.global_step,
    'model_state_dict': unwrapped_model.state_dict(),
    'optimizer_state_dict': self.optimizer.state_dict(),
    'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
    'metrics': metrics,
    'config': vars(self.config) if hasattr(self.config, '__dict__') else str(self.config),

    # NEW: Explicit best metric tracking
    'best_metric': self.best_metric,

    # NEW: Random state for reproducibility
    'rng_state': {
        'torch': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        'numpy': np.random.get_state(),
        'python': random.getstate(),
    },

    # NEW: Within-epoch position (for mid-epoch checkpoints)
    'batch_idx': batch_idx,  # Must be passed to save_checkpoint

    # NEW: Sampler seed for this epoch
    'sampler_epoch': self.epoch,
}
```

### Step 2: Modify `save_checkpoint()` Signature

**Current signature**:
```python
def save_checkpoint(self, metrics: Dict[str, float]):
```

**New signature**:
```python
def save_checkpoint(self, metrics: Dict[str, float], batch_idx: Optional[int] = None):
```

- `batch_idx=None` indicates end-of-epoch checkpoint (no mid-epoch resumption needed)
- `batch_idx=<int>` indicates mid-epoch checkpoint, resume from that batch

### Step 3: Update `load_checkpoint()` to Restore RNG State

**File**: `accelerate_trainer.py`
**Method**: `load_checkpoint()` (lines 1730-1788)

Add RNG state restoration:

```python
def load_checkpoint(self, checkpoint_path: str):
    checkpoint = torch.load(checkpoint_path, map_location=self.accelerator.device)

    # ... existing loading code ...

    # NEW: Restore random state
    if 'rng_state' in checkpoint:
        rng_state = checkpoint['rng_state']

        if rng_state.get('torch') is not None:
            torch.set_rng_state(rng_state['torch'])

        if rng_state.get('torch_cuda') is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng_state['torch_cuda'])

        if rng_state.get('numpy') is not None:
            np.random.set_state(rng_state['numpy'])

        if rng_state.get('python') is not None:
            random.setstate(rng_state['python'])

        if self.accelerator.is_main_process:
            logger.info("Restored RNG state from checkpoint")

    # NEW: Restore best_metric explicitly
    if 'best_metric' in checkpoint:
        self.best_metric = checkpoint['best_metric']

    # NEW: Store batch_idx for mid-epoch resumption
    self.resume_batch_idx = checkpoint.get('batch_idx', None)
```

### Step 4: Implement Deterministic DataLoader Sampling

**Issue**: Accelerate wraps the DataLoader with a DistributedSampler that shuffles based on epoch.

**Solution**: Set the sampler epoch explicitly for reproducibility.

**In `train_epoch()`** (around line 1163):

```python
def train_epoch(self) -> Dict[str, float]:
    self.model.train()

    # NEW: Set sampler epoch for reproducible shuffling
    if hasattr(self.train_loader, 'sampler') and hasattr(self.train_loader.sampler, 'set_epoch'):
        self.train_loader.sampler.set_epoch(self.epoch)

    # ... rest of method ...
```

### Step 5: Implement Mid-Epoch Resume in Training Loop

**File**: `accelerate_trainer.py`
**Method**: `train_epoch()` (lines 1163-1284)

Modify to skip batches when resuming mid-epoch:

```python
def train_epoch(self) -> Dict[str, float]:
    self.model.train()

    # Set sampler epoch for reproducible shuffling
    if hasattr(self.train_loader, 'sampler') and hasattr(self.train_loader.sampler, 'set_epoch'):
        self.train_loader.sampler.set_epoch(self.epoch)

    total_loss = 0.0
    num_batches = 0

    # NEW: Determine starting batch (for mid-epoch resume)
    start_batch_idx = getattr(self, 'resume_batch_idx', None) or 0
    if start_batch_idx > 0 and self.accelerator.is_main_process:
        logger.info(f"Resuming epoch {self.epoch} from batch {start_batch_idx}")

    pbar = tqdm(
        enumerate(self.train_loader),
        total=len(self.train_loader),
        desc=f"Epoch {self.epoch}",
        disable=not self.accelerator.is_main_process,
    )

    for batch_idx, batch in pbar:
        # NEW: Skip batches before resume point
        if batch_idx < start_batch_idx:
            continue

        # ... existing training code ...

    # NEW: Clear resume point after epoch completes
    self.resume_batch_idx = None

    # ... rest of method ...
```

### Step 6: Add Periodic Mid-Epoch Checkpoints (Optional Enhancement)

Add a config option for saving checkpoints during long epochs:

**In `TrainingConfig`**:
```python
# Checkpoint settings
save_freq: int = 1  # Save every N epochs
save_steps_freq: Optional[int] = None  # Save every N steps within epoch (optional)
```

**In training loop**:
```python
# Save mid-epoch checkpoint if configured
if (self.config.save_steps_freq and
    self.global_step % self.config.save_steps_freq == 0 and
    self.accelerator.sync_gradients):
    self.save_checkpoint(current_metrics, batch_idx=batch_idx)
```

### Step 7: Update `train()` Method

**File**: `accelerate_trainer.py`
**Method**: `train()` (lines 1868-1913)

Handle epoch-level resume correctly:

```python
def train(self):
    if self.accelerator.is_main_process:
        logger.info(f"Starting training for {self.config.num_epochs} epochs")
        if hasattr(self, 'resume_batch_idx') and self.resume_batch_idx is not None:
            logger.info(f"Resuming from epoch {self.epoch}, batch {self.resume_batch_idx}")

    for epoch in range(self.epoch, self.config.num_epochs):
        self.epoch = epoch

        # Train
        train_metrics = self.train_epoch()

        # ... rest of method unchanged ...
```

---

## Summary of Changes

| File | Method | Change |
|------|--------|--------|
| `accelerate_trainer.py` | `save_checkpoint()` | Add RNG states, batch_idx, best_metric |
| `accelerate_trainer.py` | `load_checkpoint()` | Restore RNG states, set resume_batch_idx |
| `accelerate_trainer.py` | `train_epoch()` | Set sampler epoch, skip batches on resume |
| `accelerate_trainer.py` | `train()` | Log resume position |
| `accelerate_trainer.py` | `TrainingConfig` | Add `save_steps_freq` option (optional) |

---

## Additional Considerations

### Multi-GPU Synchronization
- RNG state is per-process; Accelerate handles this via `set_seed()` initially
- When restoring, each process loads its own checkpoint and sets its own RNG
- For distributed training, the sampler epoch must match across processes

### Accelerate's `save_state()` / `load_state()`
- Accelerate provides built-in `accelerator.save_state()` and `accelerator.load_state()` methods
- These automatically handle model, optimizer, scheduler, and RNG state
- **Alternative approach**: Switch to using Accelerate's state management instead of manual checkpointing
- This would require restructuring checkpoint directory layout

### Backward Compatibility
- Old checkpoints without new fields should still load
- Use `.get()` with defaults for all new checkpoint fields
- Log warning when loading old-format checkpoint

---

## Testing Strategy

1. **Unit test**: Save/load checkpoint and verify all RNG states match
2. **Integration test**: Train for N batches, save, load, verify next batch is identical
3. **Mid-epoch test**: Interrupt training mid-epoch, resume, verify loss trajectory continues
4. **Multi-GPU test**: Verify consistent behavior across distributed workers
