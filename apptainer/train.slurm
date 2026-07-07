#!/bin/bash
#SBATCH --job-name=cellsam3
#SBATCH --gres=gpu:8              # GPUs per node — adjust to your partition
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=logs/cellsam3_%j.out
#SBATCH --error=logs/cellsam3_%j.err
# Submit with:  sbatch apptainer/train.slurm configs/tissuenet_unfrozen.yaml
set -euo pipefail

CONFIG="${1:-configs/tissuenet_unfrozen.yaml}"
NUM_GPUS=$(echo "${SLURM_GPUS_ON_NODE:-8}")

# --- Paths (edit for your cluster) ---
# REPO defaults to the dir you ran `sbatch` from (portable across machines); override
# by exporting REPO before submitting. Bind-mounted to /workspace.
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
SIF=$REPO/cellsam3_b300.sif                  # Blackwell B200/B300 image (CUDA 12.9 / torch 2.8)
DATA=/data1/cellsam                          # bind-mounted read-only

cd "$REPO"
mkdir -p logs

# Secrets from a git-ignored .env (WANDB_API_KEY=..., HF_TOKEN=...)
if [ -f .env ]; then set -a; . ./.env; set +a; fi

# Pass secrets + cache locations into the container.
export APPTAINERENV_WANDB_API_KEY="${WANDB_API_KEY:-}"
export APPTAINERENV_HF_TOKEN="${HF_TOKEN:-}"
export APPTAINERENV_HF_HOME=/workspace/.cache/huggingface
export APPTAINERENV_TRITON_CACHE_DIR=/workspace/.cache/triton

echo "Config: $CONFIG | GPUs: $NUM_GPUS"

apptainer exec --nv \
    -B "$REPO":/workspace \
    -B "$DATA":"$DATA":ro \
    "$SIF" \
    accelerate launch --num_processes="$NUM_GPUS" \
        accelerate_trainer.py --config "$CONFIG"
