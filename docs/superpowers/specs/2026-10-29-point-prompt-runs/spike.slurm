#!/bin/bash
#SBATCH --job-name=pp_spike
#SBATCH --partition=gpu
#SBATCH --account=vanvalenlab
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --output=/resnick/scratch/xwang3/claude-tmp/pp_spike/logs/spike_%j.out
#SBATCH --error=/resnick/scratch/xwang3/claude-tmp/pp_spike/logs/spike_%j.err
set -uo pipefail
CODE=/resnick/home/xwang3/Projects/cellsam3-deploy
SP=/resnick/scratch/xwang3/claude-tmp/pp_spike
SIF=/resnick/groups/vanvalenlab/etsou/cellsam3_b300.sif
module load apptainer/1.3.3-gcc-13.2.0-i5n6b74 2>/dev/null
SUID="$(dirname "$(command -v apptainer)")/../libexec/apptainer/bin/starter-suid"
if [ ! -u "$SUID" ]; then export PATH=/central/software/apptainer/1.0.1/bin:$PATH; fi
echo "node=$(hostname) commit=$(git -C $CODE rev-parse --short HEAD) $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
apptainer exec --nv -B /resnick:/resnick -B /home/xwang3:/home/xwang3 --pwd "$CODE" \
  --env PYTHONPATH="$CODE" --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --env MPLCONFIGDIR=/tmp/mpl --env PYTHONUNBUFFERED=1 "$SIF" \
  python "$SP/spike.py" "$SP/out_${SLURM_JOB_ID}"
echo "exit=$? $(date)"
