# Lambda Cloud Training SOP

Standard Operating Procedure for launching CellSAM3 training jobs on Lambda Cloud.

---

## Prerequisites

Before starting, ensure you have:

1. **Lambda API Key** stored in `.lambda.env`:
   ```
   LAMBDA_API_KEY=secret_spark_...
   ```

2. **Wandb API Key** stored in `.env`:
   ```
   WANDB_API_KEY=...
   ```

3. **HuggingFace Token** stored in `.env` (optional, prefer model cache transfer):
   ```
   HF_TOKEN=hf_...
   ```

4. **SSH key** configured for Lambda Cloud instances

5. **Local SAM3 model cache** at `~/.cache/huggingface/hub/models--facebook--sam3/`

---

## Step-by-Step Procedure

### Step 1: Launch Lambda Instance

```bash
cd /home/vanvalen/libraries/cellsam3

# Check available instance types
LAMBDA_API_KEY=$(grep LAMBDA_API_KEY .lambda.env | cut -d= -f2) python -c "
import sys; sys.path.insert(0, 'lambda')
from lambda_api import LambdaCloudAPI
api = LambdaCloudAPI()
print(api.get_available_instances())
"

# Launch instance (modify instance_type and region as needed)
LAMBDA_API_KEY=$(grep LAMBDA_API_KEY .lambda.env | cut -d= -f2) python -c "
import sys; sys.path.insert(0, 'lambda')
from lambda_api import LambdaCloudAPI
api = LambdaCloudAPI()
result = api.launch_instances(
    instance_type='gpu_8x_h100_sxm5',  # or 'gpu_4x_h100', 'gpu_1x_h100', etc.
    region='us-south-3',               # us-south-2, us-south-3, us-west-3
    quantity=1,
    name='cellsam3-training'
)
print(result)
"
```

Wait for instance to boot (1-2 minutes), then get the IP address:

```bash
LAMBDA_API_KEY=$(grep LAMBDA_API_KEY .lambda.env | cut -d= -f2) python -c "
import sys; sys.path.insert(0, 'lambda')
from lambda_api import LambdaCloudAPI
api = LambdaCloudAPI()
instances = api.list_instances()
for inst in instances:
    print(f\"{inst['id']}: {inst['ip']} ({inst['status']})\")
"
```

Set the instance IP for subsequent commands:
```bash
export INSTANCE_IP=<YOUR_INSTANCE_IP>
```

---

### Step 2: Transfer Codebase

Sync the CellSAM3 codebase (excludes large files):

```bash
rsync -avz --progress \
    -e "ssh -o StrictHostKeyChecking=no" \
    --exclude='*.npy' \
    --exclude='.git' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='wandb/' \
    --exclude='experiments/' \
    --exclude='.env' \
    /home/vanvalen/libraries/cellsam3/ \
    ubuntu@$INSTANCE_IP:/home/ubuntu/CellSAM3/
```

---

### Step 3: Transfer SAM3 Model Cache

SAM3 is a gated model. Instead of authenticating with HF_TOKEN (which can be unreliable), transfer the cached model files:

```bash
rsync -avz --progress \
    -e "ssh -o StrictHostKeyChecking=no" \
    ~/.cache/huggingface/hub/models--facebook--sam3/ \
    ubuntu@$INSTANCE_IP:/home/ubuntu/.cache/huggingface/hub/models--facebook--sam3/
```

This is ~3.3GB and takes a few minutes.

---

### Step 4: Transfer Training Data

Transfer the compiled dataset to the instance:

```bash
# For compiled_v5 dataset (~275GB, ~30 min at 150MB/s)
rsync -avz --progress \
    -e "ssh -o StrictHostKeyChecking=no" \
    /data1/cellsam/compiled_v5/ \
    ubuntu@$INSTANCE_IP:/home/ubuntu/data/compiled_v5/

# For a549 dataset (~smaller)
rsync -avz --progress \
    -e "ssh -o StrictHostKeyChecking=no" \
    /data1/cellsam/compiled_a549/ \
    ubuntu@$INSTANCE_IP:/home/ubuntu/data/compiled_a549/
```

**Alternative: Persistent Filesystem (us-south-2 only)**

If using the `CellSAM3` persistent filesystem in us-south-2, attach it during instance launch and data will be available at `/home/ubuntu/CellSAM3/`.

---

### Step 5: Build Docker Image

SSH into the instance and build the Docker image:

```bash
ssh ubuntu@$INSTANCE_IP "cd /home/ubuntu/CellSAM3 && sudo docker build -t cellsam3 ."
```

This takes 5-10 minutes depending on cache.

---

### Step 6: Prepare Config File

Ensure your training config has the correct paths for Lambda:

```yaml
# Example: configs/cellsam3_lambda.yaml
data_dir: /data1/cellsam/compiled_v5      # Maps to /home/ubuntu/data/compiled_v5
experiment_dir: /workspace/experiments
bpe_path: /workspace/sam3/assets/bpe_simple_vocab_16e6.txt.gz
```

Note: Docker mounts map:
- `/home/ubuntu/CellSAM3` -> `/workspace`
- `/home/ubuntu/data/compiled_v5` -> `/data1/cellsam/compiled_v5`
- `/home/ubuntu/.cache/huggingface` -> `/root/.cache/huggingface`

---

### Step 7: Launch Training

Read API keys and launch training:

```bash
# Get API keys from local .env files
WANDB_KEY=$(grep WANDB_API_KEY /home/vanvalen/libraries/cellsam3/.env | cut -d= -f2)

# Single GPU training
ssh ubuntu@$INSTANCE_IP "sudo docker run --gpus all -d \
    --name cellsam3-training \
    --shm-size=64g \
    -v /home/ubuntu/CellSAM3:/workspace \
    -v /home/ubuntu/data/compiled_v5:/data1/cellsam/compiled_v5:ro \
    -v /home/ubuntu/.cache/huggingface:/root/.cache/huggingface:ro \
    -e WANDB_API_KEY=$WANDB_KEY \
    cellsam3 \
    python run_training.py --config configs/cellsam3_lambda.yaml"

# Multi-GPU training (e.g., 4x H100)
ssh ubuntu@$INSTANCE_IP "sudo docker run --gpus all -d \
    --name cellsam3-training \
    --shm-size=64g \
    -v /home/ubuntu/CellSAM3:/workspace \
    -v /home/ubuntu/data/compiled_v5:/data1/cellsam/compiled_v5:ro \
    -v /home/ubuntu/.cache/huggingface:/root/.cache/huggingface:ro \
    -e WANDB_API_KEY=$WANDB_KEY \
    cellsam3 \
    torchrun --nproc_per_node=4 run_training.py --config configs/cellsam3_multigpu.yaml"

# Multi-GPU with Accelerate (recommended)
ssh ubuntu@$INSTANCE_IP "sudo docker run --gpus all -d \
    --name cellsam3-training \
    --shm-size=64g \
    -v /home/ubuntu/CellSAM3:/workspace \
    -v /home/ubuntu/data/compiled_v5:/data1/cellsam/compiled_v5:ro \
    -v /home/ubuntu/.cache/huggingface:/root/.cache/huggingface:ro \
    -e WANDB_API_KEY=$WANDB_KEY \
    cellsam3 \
    accelerate launch --num_processes=4 run_accelerate_training.py --config configs/cellsam3_lambda.yaml"
```

---

### Step 8: Monitor Training

```bash
# Check GPU utilization
ssh ubuntu@$INSTANCE_IP "nvidia-smi"

# View training logs (live)
ssh ubuntu@$INSTANCE_IP "sudo docker logs -f cellsam3-training"

# View last 100 lines
ssh ubuntu@$INSTANCE_IP "sudo docker logs --tail 100 cellsam3-training"

# Check container status
ssh ubuntu@$INSTANCE_IP "sudo docker ps -a"

# Monitor Wandb dashboard
# https://wandb.ai/dvanva/cellsam3
```

---

### Step 9: Download Checkpoints (if needed)

After training completes, download checkpoints:

```bash
rsync -avz --progress \
    -e "ssh -o StrictHostKeyChecking=no" \
    ubuntu@$INSTANCE_IP:/home/ubuntu/CellSAM3/experiments/ \
    /home/vanvalen/libraries/cellsam3/experiments_lambda/
```

---

### Step 10: Terminate Instance

**Important: Always terminate instances when done to avoid charges!**

```bash
LAMBDA_API_KEY=$(grep LAMBDA_API_KEY .lambda.env | cut -d= -f2) python -c "
import sys; sys.path.insert(0, 'lambda')
from lambda_api import LambdaCloudAPI
api = LambdaCloudAPI()
# Get instance ID first
instances = api.list_instances()
for inst in instances:
    print(f\"{inst['id']}: {inst['ip']} ({inst['status']})\")
"

# Then terminate by ID
LAMBDA_API_KEY=$(grep LAMBDA_API_KEY .lambda.env | cut -d= -f2) python -c "
import sys; sys.path.insert(0, 'lambda')
from lambda_api import LambdaCloudAPI
api = LambdaCloudAPI()
result = api.terminate_instances(['<INSTANCE_ID>'])
print(result)
"
```

---

## Quick Reference: One-Liner Commands

```bash
# Set instance IP
export INSTANCE_IP=192.222.xx.xx

# Transfer everything in parallel (run in separate terminals)
# Terminal 1: Code
rsync -avz --progress -e "ssh -o StrictHostKeyChecking=no" --exclude='*.npy' --exclude='.git' --exclude='__pycache__' --exclude='wandb/' /home/vanvalen/libraries/cellsam3/ ubuntu@$INSTANCE_IP:/home/ubuntu/CellSAM3/

# Terminal 2: Model cache
rsync -avz --progress -e "ssh -o StrictHostKeyChecking=no" ~/.cache/huggingface/hub/models--facebook--sam3/ ubuntu@$INSTANCE_IP:/home/ubuntu/.cache/huggingface/hub/models--facebook--sam3/

# Terminal 3: Data
rsync -avz --progress -e "ssh -o StrictHostKeyChecking=no" /data1/cellsam/compiled_v5/ ubuntu@$INSTANCE_IP:/home/ubuntu/data/compiled_v5/

# Build Docker
ssh ubuntu@$INSTANCE_IP "cd /home/ubuntu/CellSAM3 && sudo docker build -t cellsam3 ."

# Launch training
WANDB_KEY=$(grep WANDB_API_KEY .env | cut -d= -f2) && ssh ubuntu@$INSTANCE_IP "sudo docker run --gpus all -d --name cellsam3-training --shm-size=64g -v /home/ubuntu/CellSAM3:/workspace -v /home/ubuntu/data/compiled_v5:/data1/cellsam/compiled_v5:ro -v /home/ubuntu/.cache/huggingface:/root/.cache/huggingface:ro -e WANDB_API_KEY=$WANDB_KEY cellsam3 accelerate launch --num_processes=4 run_accelerate_training.py --config configs/cellsam3_lambda.yaml"
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `GatedRepoError` for SAM3 | Transfer HF cache instead of using HF_TOKEN (Step 3) |
| `wandb: 401 Unauthorized` | Verify WANDB_API_KEY is correct in .env |
| Instance stuck "booting" | Terminate and try different region |
| Docker build fails | Check Dockerfile, ensure base image is available |
| OOM errors | Reduce batch_size or enable gradient checkpointing |
| NCCL errors (multi-GPU) | Increase --shm-size, check GPU visibility |
| Training crashes silently | Check `docker logs`, look for Python errors |

---

## Cost Reference

| Instance Type | GPUs | Cost/Hour | Typical Use |
|--------------|------|-----------|-------------|
| gpu_1x_h100 | 1x H100 | ~$2.50 | Testing, small runs |
| gpu_4x_h100 | 4x H100 | ~$10.00 | Standard training |
| gpu_8x_h100_sxm5 | 8x H100 | ~$20.00 | Large-scale training |

**Always terminate instances when training completes!**

---

## Checklist

- [ ] Lambda instance launched and IP obtained
- [ ] Codebase transferred
- [ ] SAM3 model cache transferred
- [ ] Training data transferred
- [ ] Docker image built
- [ ] Config file paths verified
- [ ] Training launched with correct WANDB_API_KEY
- [ ] Wandb dashboard showing metrics
- [ ] Instance terminated after training
