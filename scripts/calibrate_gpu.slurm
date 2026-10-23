#!/bin/bash
#SBATCH --job-name=cs3calib
#SBATCH --partition=gpu
#SBATCH --account=vanvalenlab
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=03:00:00
#SBATCH --output=/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill/_deploy_calib/logs/calib_%A_%a.out
#SBATCH --error=/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill/_deploy_calib/logs/calib_%A_%a.err
#
# GPU peak calibration for cellsam3/video/fit.py (plan Task 6). One array task = one
# {sequence} x {lever setting}; every window prints `peak=…GiB`, which the fit reads back.
#
#   mkdir -p $OUT/logs; sbatch --array=0-5 scripts/calibrate_gpu.slurm     # arms without offload
#   sbatch --array=6-7 scripts/calibrate_gpu.slurm                          # offload arms (need --offload, so CODE= the merged branch, not the frozen snapshot)
#
# Cluster-specific paths live here; override CODE to point at another checkout.
set -euo pipefail
CODE="${CODE:-/home/xwang3/Projects/cellsam3-deploy/.worktrees/calib}"
MYOUT=/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill
G=/resnick/groups/vanvalenlab/etsou
SIF="$G/cellsam3_b300.sif"
OUT="$MYOUT/_deploy_calib"
WEIGHTS=(--weights "$MYOUT/ckpt_final_step03500.pt"
         --backbone-ckpt "$MYOUT/experiments/retrain_cont_final/soup_15_34.pt"
         --tracker-ckpt "$G/hf_cache/sam3.1_multiplex.pt")

MACRO="$MYOUT/_adhoc/msk_20260911/ctc/MSK-3t3_death_1/fov1"   # 64 frames, 2867^2, d 99.2
HELA="$G/datasets/ctc/Fluo-N2DL-HeLa/02"                       # 92 frames, d 23.3

# arm index -> sequence, tag, extra flags. --chunk-when-capped 0 keeps the capped re-track out
# of the measurement so every peak line belongs to the stated pool and frames-per-pass.
case "${SLURM_ARRAY_TASK_ID:?}" in
  0) SEQ="$MACRO"; TAG=macro_p768;        EXTRA=(--max-num-objects 768 --chunk-when-capped 0) ;;
  1) SEQ="$MACRO"; TAG=macro_p384;        EXTRA=(--max-num-objects 384 --chunk-when-capped 0) ;;
  2) SEQ="$MACRO"; TAG=macro_p768_c32;    EXTRA=(--max-num-objects 768 --chunk-frames 32) ;;
  3) SEQ="$HELA";  TAG=hela_p768;         EXTRA=(--max-num-objects 768 --chunk-when-capped 0) ;;
  4) SEQ="$HELA";  TAG=hela_p384;         EXTRA=(--max-num-objects 384 --chunk-when-capped 0) ;;
  5) SEQ="$HELA";  TAG=hela_p768_c32;     EXTRA=(--max-num-objects 768 --chunk-frames 32) ;;
  6) SEQ="$MACRO"; TAG=macro_p384_offload; EXTRA=(--max-num-objects 384 --chunk-when-capped 0 --offload) ;;
  7) SEQ="$HELA";  TAG=hela_p384_offload;  EXTRA=(--max-num-objects 384 --chunk-when-capped 0 --offload) ;;
  *) echo "unknown arm ${SLURM_ARRAY_TASK_ID}"; exit 2 ;;
esac
case "$SEQ" in
  "$MACRO") DIAM=(--diameter 99.2 --prompt wholecell) ;;
  "$HELA")  DIAM=(--diameter 23.3) ;;
esac

# the spack apptainer-1.3.3 module's starter-suid lost its setuid bit (2026-09-21); 1.0.1 works
module load apptainer/1.3.3-gcc-13.2.0-i5n6b74
SUID="$(dirname "$(command -v apptainer)")/../libexec/apptainer/bin/starter-suid"
if [ ! -u "$SUID" ]; then
  export PATH=/central/software/apptainer/1.0.1/bin:$PATH
  echo "apptainer: module starter-suid not setuid -> $(apptainer --version)"
fi

mkdir -p "$OUT/logs"
echo "arm $SLURM_ARRAY_TASK_ID $TAG  seq=$SEQ  code=$CODE ($(git -C "$CODE" rev-parse --short HEAD 2>/dev/null || echo '?'))  node=$(hostname)  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

apptainer exec --nv -B /resnick:/resnick -B /home/xwang3:/home/xwang3 --pwd "$CODE" \
  --env PYTHONPATH="$CODE" --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --env MPLCONFIGDIR=/tmp/mpl "$SIF" \
  python -m cellsam3.video.run --input "$SEQ" --output "$OUT/${TAG}_RES" \
    "${WEIGHTS[@]}" "${DIAM[@]}" "${EXTRA[@]}" --max-gpu-gib 500 --report "$OUT/$TAG.json"
echo "DONE $TAG rc=$?  $(date)"
