# Lambda Cloud Training CLI

Minimal CLI tool to launch CellSAM3 training on Lambda Cloud GPU instances.

## Quick Start

```bash
# 1. Setup credentials (one-time)
cp .lambda.env.example .lambda.env
# Edit .lambda.env with your credentials

# 2. Check available instances
python lambda/lambda_train.py list-instances

# 3. Launch training
python lambda/lambda_train.py launch \
    --instance-type gpu_2x_a100 \
    --config configs/cellsam3_combined_v2.yaml \
    --name my-training-run

# 4. When done
python lambda/lambda_train.py download-checkpoints my-training-run ./checkpoints/
python lambda/lambda_train.py terminate my-training-run
```

## Setup

### 1. Get Lambda Cloud Credentials

1. **API Key**: https://cloud.lambdalabs.com/api-keys
2. **SSH Key**: https://cloud.lambdalabs.com/ssh-keys (add your public key)
3. **Filesystem** (optional): https://cloud.lambdalabs.com/file-systems

### 2. Configure Environment

```bash
# Copy template
cp .lambda.env.example .lambda.env

# Edit with your credentials
nano .lambda.env
```

Required variables:
```bash
LAMBDA_API_KEY=your_api_key_here
LAMBDA_SSH_KEY_NAME=your_ssh_key_name

# For training
WANDB_API_KEY=your_wandb_key
HF_TOKEN=your_hf_token
```

## CLI Commands

### List Available Instances

```bash
python lambda/lambda_train.py list-instances
```

Shows all instance types and which regions have capacity.

### Check Running Instances

```bash
python lambda/lambda_train.py status
```

### Launch Training Instance

```bash
python lambda/lambda_train.py launch \
    --instance-type gpu_2x_a100 \
    --region us-west-1 \           # Optional, auto-selected if not specified
    --config configs/my_config.yaml \
    --filesystem cellsam-data \    # Optional, attach persistent storage
    --name my-run \                # Optional, auto-generated if not specified
    --setup                        # Optional, run setup script after launch
```

### SSH Into Instance

```bash
python lambda/lambda_train.py ssh my-run
```

### Download Checkpoints

```bash
python lambda/lambda_train.py download-checkpoints my-run ./local/checkpoints/
```

### Terminate Instance

```bash
python lambda/lambda_train.py terminate my-run
```

### List SSH Keys

```bash
python lambda/lambda_train.py ssh-keys
```

### List Filesystems

```bash
python lambda/lambda_train.py filesystems
```

## Data Upload

### Option 1: Upload to Running Instance

```bash
# Get instance IP
python lambda/lambda_train.py status

# Upload data
./lambda/upload_data.sh 54.123.45.67 /data1/cellsam/compiled_v3
```

### Option 2: Use Persistent Filesystem

1. Create filesystem at https://cloud.lambdalabs.com/file-systems
2. Launch instance with `--filesystem your-fs-name`
3. Upload data once, reuse across runs

## Manual Training Workflow

If you prefer more control:

```bash
# 1. Launch instance
python lambda/lambda_train.py launch -t gpu_2x_a100 -c configs/my_config.yaml

# 2. SSH in
python lambda/lambda_train.py ssh my-run

# 3. On the instance:
cd /home/ubuntu/cellsam3
./lambda/setup_instance.sh

# 4. Upload data (from local machine)
./lambda/upload_data.sh <instance-ip>

# 5. Start training (on instance)
./lambda/launch_training.sh /tmp/config.yaml my-run

# 6. When done, download and terminate (from local machine)
python lambda/lambda_train.py download-checkpoints my-run ./checkpoints/
python lambda/lambda_train.py terminate my-run
```

## Instance Types

Common options for CellSAM3 training:

| Type | GPUs | VRAM | Price/hr | Notes |
|------|------|------|----------|-------|
| `gpu_1x_a10` | 1x A10 | 24GB | ~$0.60 | Debugging, small runs |
| `gpu_1x_a100` | 1x A100 | 40GB | ~$1.10 | Standard training |
| `gpu_2x_a100` | 2x A100 | 80GB | ~$2.20 | Faster training |
| `gpu_8x_a100` | 8x A100 | 320GB | ~$8.80 | Large batch sizes |

Check current availability with `python lambda/lambda_train.py list-instances`.

## Troubleshooting

### "LAMBDA_API_KEY not set"

Make sure you've created `.lambda.env` and it's in the repository root.

### "No capacity available"

Try:
1. Different region: `--region us-east-1`
2. Different instance type: `--instance-type gpu_1x_a100`
3. Wait and retry (capacity changes frequently)

### SSH Connection Refused

Instances take 5-15 minutes to boot. Check status:
```bash
python lambda/lambda_train.py status
```

Wait until status shows "active" with an IP address.

### Docker Build Fails

SSH into instance and check logs:
```bash
python lambda/lambda_train.py ssh my-run
# On instance:
cd /home/ubuntu/cellsam3
sudo docker build -t cellsam3 . 2>&1 | tee build.log
```

### Out of Memory

1. Reduce batch size in config
2. Use larger instance type
3. Enable gradient checkpointing

## Cost Estimation

| Operation | Instance | Duration | Cost |
|-----------|----------|----------|------|
| Data upload | 1x A10 | 2 hrs | ~$1.20 |
| Training run | 2x A100 | 8 hrs | ~$18 |
| Storage (500GB) | - | 1 month | ~$100 |

**Tip**: Always terminate instances when done!

## Files

```
lambda/
├── lambda_train.py      # Main CLI entrypoint
├── lambda_api.py        # Lambda Cloud API wrapper
├── setup_instance.sh    # Instance setup script
├── launch_training.sh   # Training launcher
├── upload_data.sh       # Data upload script
└── README.md            # This file
```
