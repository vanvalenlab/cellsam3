#!/bin/bash
#SBATCH --job-name=cs3diag
#SBATCH --partition=gpu
#SBATCH --account=vanvalenlab
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=01:15:00
#SBATCH --output=/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill/_deploy_verify/capped/diag/logs/diag_%j.out
#SBATCH --error=/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill/_deploy_verify/capped/diag/logs/diag_%j.err
#
# Task 6b diagnostic. c2 (CAP_GIB=30, the fitter chunked to 16 frames) COMPLETED with window
# peaks of 28.3-28.4 GiB, against the ~35 GiB "floor" of the calibration. Which factor lowered
# the peak: the 16-frame chunks, or the cap (an allocator / cuDNN fallback under pressure)?
#   d1  no cap,     --chunk-frames 16 --no-auto-fit --max-gpu-gib 500  (chunks alone)
#   d2  CAP_GIB=30, --no-auto-fit --max-gpu-gib 500, 64 frames per pass (cap alone)
#   d3  CAP_GIB=23, --max-gpu-gib 22.8, fitter on                       (a 24 GB card)
# Same movie, flags and weights as scripts/verify_capped.slurm; code = the frozen worktree.
set -uo pipefail
CODE=/home/xwang3/Projects/cellsam3-deploy/.worktrees/verify2
MYOUT=/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill
G=/resnick/groups/vanvalenlab/etsou
SIF="$G/cellsam3_b300.sif"
OUT="$MYOUT/_deploy_verify/capped/diag"
WRAP="$OUT/diag_run.py"
WEIGHTS=(--weights "$MYOUT/ckpt_final_step03500.pt"
         --backbone-ckpt "$MYOUT/experiments/retrain_cont_final/soup_15_34.pt"
         --tracker-ckpt "$G/hf_cache/sam3.1_multiplex.pt")
MACRO="$MYOUT/_adhoc/msk_20260911/ctc/MSK-3t3_death_1/fov1"
FLAGS=(--diameter 99.2 --prompt wholecell)
JOB="${SLURM_JOB_ID:-manual}"

module load apptainer/1.3.3-gcc-13.2.0-i5n6b74
SUID="$(dirname "$(command -v apptainer)")/../libexec/apptainer/bin/starter-suid"
if [ ! -u "$SUID" ]; then
  export PATH=/central/software/apptainer/1.0.1/bin:$PATH
  echo "apptainer: module starter-suid not setuid -> $(apptainer --version)"
fi
echo "diag job $JOB  code=$CODE ($(git -C "$CODE" rev-parse --short HEAD))  node=$(hostname)  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

RUN=(apptainer exec --nv -B /resnick:/resnick -B /home/xwang3:/home/xwang3 --pwd "$CODE"
     --env PYTHONPATH="$CODE" --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
     --env MPLCONFIGDIR=/tmp/mpl "$SIF")

diag() {
  local name="$1" cap="$2"; shift 2
  local log="$OUT/logs/${name}_${JOB}.log"
  echo "=== $name: CAP_GIB=${cap:-none} $*  $(date)"
  rm -rf "$OUT/${name}_RES"
  "${RUN[@]}" env CAP_GIB="$cap" python "$WRAP" --input "$MACRO" --output "$OUT/${name}_RES" \
    "${WEIGHTS[@]}" "${FLAGS[@]}" "$@" --report "$OUT/${name}.json" > "$log" 2>&1
  local rc=$?
  grep -E "run_capped:|predicted per-window|fit:|peak=|CUDA OOM|stopped:|assembled|diag:" "$log"
  echo "--- last 2 lines:"; tail -n 2 "$log"
  echo "=== $name rc=$rc  $(date)"
}

diag d1 "" --chunk-frames 16 --no-auto-fit --max-gpu-gib 500
diag d2 30 --no-auto-fit --max-gpu-gib 500
diag d3 23 --max-gpu-gib 22.8
echo "DONE diag job $JOB  $(date)"
