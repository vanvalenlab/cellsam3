# Docker Setup for CellSAM3

## Phase 1 Complete ✅

Successfully built and tested the CellSAM3 Docker environment.

### Build Command

```bash
cd /home/vanvalen/libraries/cellsam3
docker build -t cellsam3:latest .
```

**Build time**: ~10-15 minutes
**Image size**: 15.9 GB

### Run Command (Tested & Working)

```bash
docker run --gpus all -d --name cellsam3-test \
  -v /home/vanvalen/libraries/cellsam3:/workspace \
  -v /home/vanvalen/libraries/sam3:/workspace/sam3:ro \
  -v /data1/cellsam:/data1/cellsam:ro \
  -v /home/vanvalen/libraries/cellsam3/models/huggingface:/root/.cache/huggingface/hub \
  --env-file /home/vanvalen/libraries/cellsam3/.env \
  cellsam3:latest sleep infinity
```

**Key volume mounts**:
- `/home/vanvalen/libraries/cellsam3:/workspace` - Project code
- `/home/vanvalen/libraries/sam3:/workspace/sam3:ro` - SAM3 source (editable install)
- `/data1/cellsam:/data1/cellsam:ro` - Compiled training data (read-only)
- `/home/vanvalen/libraries/cellsam3/models/huggingface:/root/.cache/huggingface/hub` - Persistent HuggingFace model cache (3.3GB SAM3 checkpoint)

**Environment variables** (from `.env`):
- `HF_TOKEN` - HuggingFace authentication for SAM3 checkpoints
- `WANDB_API_KEY` - Weights & Biases experiment tracking

### Persistent Model Cache

The SAM3 checkpoint (3.3GB) is stored locally to avoid re-downloading:

**Location**: `/home/vanvalen/libraries/cellsam3/models/huggingface/`

**Benefits**:
- ✅ No re-download on container restart (saves 3.3GB bandwidth)
- ✅ Faster startup (~10 seconds vs several minutes)
- ✅ Works offline after initial download
- ✅ Shared across container rebuilds

**First-time setup** (already done):
```bash
# The checkpoint is already cached at:
# /home/vanvalen/libraries/cellsam3/models/huggingface/models--facebook--sam3/
```

**For new checkpoints** (if you download additional models):
They'll automatically be saved to the mounted cache directory.

### Verified Functionality

✅ **GPU Access**
- 2x NVIDIA RTX 6000 Ada Generation (49GB each)
- CUDA 12.6
- cuDNN 9.5

✅ **SAM3 Installation**
```bash
docker exec cellsam3-test python3 -c "import sam3; print('✓ SAM3 works')"
```
- 840.5M parameter model
- Model builder imports successfully

✅ **HuggingFace Authentication**
```bash
docker exec cellsam3-test python3 -c "from sam3.model_builder import build_sam3_image_model; model = build_sam3_image_model(); print('✓ Model loaded')"
```
- Checkpoint downloads work
- HF_TOKEN recognized

✅ **Data Access**
- Training: 11,858 samples (149GB images, 99GB masks)
- Validation: ~1,463 samples (18GB images)
- Test: ~1,762 samples (22GB images)
- Memory-mapped loading verified

**Data format**:
- Images: `(N, 3, 1024, 1024)` float32, range [0, 1]
- Masks: `(N, 1024, 1024)` int64, instance segmentation (0=bg, 1,2,3...=cells)
- Labels: Source dataset names

**Current dataset**: `wholecell` only (nucleus dataset TBD)

### Container Management

```bash
# Execute commands
docker exec -it cellsam3-test bash
docker exec cellsam3-test python3 script.py

# Stop/start
docker stop cellsam3-test
docker start cellsam3-test

# Remove
docker rm -f cellsam3-test

# View logs
docker logs cellsam3-test
```

### For RunPod Deployment

When deploying to RunPod or other cloud platforms:

1. **Push to Docker Hub** (optional, for sharing):
   ```bash
   docker tag cellsam3:latest yourusername/cellsam3:v1
   docker push yourusername/cellsam3:v1
   ```

2. **Or use local image** directly on cloud GPU:
   ```bash
   docker save cellsam3:latest | gzip > cellsam3_v1.tar.gz
   # Upload to cloud storage, then load:
   docker load < cellsam3_v1.tar.gz
   ```

3. **Set environment variables** in RunPod:
   ```
   HF_TOKEN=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
   WANDB_API_KEY=6ee623be619fc82ee386dd6bf7db2638ba77e8e0
   ```

4. **Mount data volume** (upload compiled dataset to cloud storage first)

### Next Steps: Phase 2

Now ready to implement the dataset and dataloader:
1. Create `CompiledCellDataset` class
2. Implement albumentations augmentation pipeline
3. Convert data to SAM3's `Datapoint` format
4. Implement collate function for batching

See `IMPLEMENTATION_PLAN.md` Phase 2 for details.
