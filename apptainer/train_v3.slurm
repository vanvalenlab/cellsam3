#!/bin/bash
# ============================================================================
# CellSAM3 v3 training — sbatch launcher (8x B300, apptainer).
#
# Usage:
#   sbatch apptainer/train_v3.slurm                             # default v3 config
#   sbatch apptainer/train_v3.slurm configs/cellsam3_b300_v3.yaml
#   sbatch apptainer/train_v3.slurm configs/cellsam3_b300_v3.yaml <checkpoint.pt>  # resume
#
# Submit from the repo root so SLURM_SUBMIT_DIR points at it. Watch progress:
#   tail -f logs/cellsam3_v3_<jobid>.out
# ============================================================================
#SBATCH --job-name=cellsam3_v3
#SBATCH --partition=vanvalen
#SBATCH --account=vanvalenlab
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1                 # accelerate spawns the 8 GPU procs itself (no srun)
#SBATCH --gres=gpu:8              # if the scheduler wants a type: gpu:nvidia:8
#SBATCH --cpus-per-task=96        # >= num_workers(8) x num_gpus(8) = 64, plus headroom
#SBATCH --mem=0                  # all memory on the (dedicated) node
#SBATCH --time=7-00:00:00        # 256 ep ~ 2 days at bs16; margin for val. Resumable.
#SBATCH --output=logs/cellsam3_v3_%j.out
#SBATCH --error=logs/cellsam3_v3_%j.err
set -euo pipefail

CONFIG="${1:-configs/cellsam3_b300_v3.yaml}"
RESUME="${2:-}"                              # optional checkpoint path to resume from
NUM_GPUS="${SLURM_GPUS_ON_NODE:-8}"

# --- Paths (this cluster) ---
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
SIF="$REPO/cellsam3_b300.sif"                # Blackwell B300 image (CUDA 12.9 / torch 2.8)
DATA=/resnick/scratch/vanvalen/data/cellsam  # -> /data1/cellsam in-container
HFCACHE=/resnick/scratch/vanvalen/hf_cache
EXP=/resnick/scratch/vanvalen/experiments    # checkpoints land under here (per config)

cd "$REPO"
mkdir -p logs

# --- Preflight ---
[ -f "$SIF" ]    || { echo "ERROR: SIF not found: $SIF"; exit 1; }
[ -f "$CONFIG" ] || { echo "ERROR: config not found: $CONFIG"; exit 1; }
[ -d "$DATA/compiled_v4_scaleinv" ] || { echo "ERROR: v4 dataset not found under $DATA"; exit 1; }

# apptainer is not on PATH by default on this cluster — load the module.
source /etc/profile.d/modules.sh
module load apptainer/1.3.3-gcc-13.2.0-i5n6b74

# Secrets (WANDB_API_KEY, HF_TOKEN) from the git-ignored .env.
if [ -f .env ]; then set -a; . ./.env; set +a; fi

RESUME_ARG=""
[ -n "$RESUME" ] && RESUME_ARG="--resume $RESUME"

echo "=================================================================="
echo " node     : $(hostname)"
echo " gpus     : $NUM_GPUS   config: $CONFIG"
echo " resume   : ${RESUME:-<none>}"
echo " started  : $(date)"
echo "=================================================================="

# accelerate launches the 8 GPU processes inside one container invocation.
# run_accelerate_training.py applies the B300 (sm_103a) image fixes via
# b300_patch (Triton ptxas, addmm_act, hf_hub); TRITON_PTXAS_PATH is set too as
# a belt-and-suspenders for the sm_103a ptxas issue.
apptainer exec --nv \
  -B "$DATA":/data1/cellsam \
  -B "$HFCACHE":/hf_cache \
  -B "$EXP":"$EXP" \
  -B "$REPO":"$REPO" \
  --pwd "$REPO" \
  --env PYTHONPATH="$REPO/.devdeps:$REPO" \
  --env HF_TOKEN="${HF_TOKEN:-}" \
  --env WANDB_API_KEY="${WANDB_API_KEY:-}" \
  --env HF_HOME=/hf_cache \
  --env MPLCONFIGDIR=/tmp/mpl \
  --env TRITON_CACHE_DIR=/tmp/triton \
  --env XDG_CACHE_HOME=/tmp/xdg \
  --env TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
  "$SIF" \
  accelerate launch --num_processes="$NUM_GPUS" \
    run_accelerate_training.py --config "$CONFIG" $RESUME_ARG

echo "finished: $(date)"
