#!/bin/bash
#SBATCH --job-name=pp_gate
#SBATCH --partition=gpu
#SBATCH --account=vanvalenlab
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=02:00:00
#SBATCH --output=/resnick/scratch/xwang3/claude-tmp/pp_gate/logs/gate_%j.out
#SBATCH --error=/resnick/scratch/xwang3/claude-tmp/pp_gate/logs/gate_%j.err
#
# Real-model gate for click-only tracking (PR 1): scripts/verify_point_prompts.py on
# Fluo-N2DL-HeLa/01, one model load, four runs (text reference; clicks on frame 0; the same
# with chunk_frames=32; clicks on frame 45). Outputs in $SP/out_<job>/, summary.json holds the
# gate checks. Exit code of the driver: 0 = gate passed, 1 = gate failed, 2 = wrong checkout.
#
# PR=2: the gate for text tracking plus clicks (detect=True, driver `--pr 2`): run 0 text
# only, run 0b (run 0 again: the determinism control), run A (clicks on the cells that run 0
# misses, plus 10 cells it finds on frame 0), run B (run 3's clicks on frame 45). PR=2 needs
# COMMIT (the frozen PR 2 head). COMPARE is a PR 1 output folder for the per-cell comparison
# (default: job 5680657's).
#
# The code under test is a frozen `git archive` of $COMMIT in $CODE, so edits to the repo
# cannot change the run; the driver is copied into the log folder at job start.
#
#   mkdir -p /resnick/scratch/xwang3/claude-tmp/pp_gate/logs
#   mkdir -p $CODE && git archive $COMMIT | tar -x -C $CODE     # once, from the repo root
#   sbatch scripts/verify_point_prompts.slurm                   # from the repo root
#   CODE=<folder> COMMIT=<sha> sbatch scripts/verify_point_prompts.slurm
#   PR=2 COMMIT=<sha> sbatch --job-name=pp_gate2 scripts/verify_point_prompts.slurm
set -uo pipefail  # not -e: the summary line runs whatever the driver returns
SP=/resnick/scratch/xwang3/claude-tmp/pp_gate
PR="${PR:-1}"
case "$PR" in
  1) MODE=() ;;
  2) if [ -z "${COMMIT:-}" ]; then
       echo "PR=2 needs COMMIT=<sha>: the default checkout has no detect=True"; exit 2
     fi
     COMPARE="${COMPARE:-$SP/out_5680657}"
     MODE=(--pr 2 --compare "$COMPARE") ;;
  *) echo "PR must be 1 or 2, not $PR"; exit 2 ;;
esac
COMMIT="${COMMIT:-e33061e}"
CODE="${CODE:-$SP/code_$COMMIT}"
DRIVER="${DRIVER:-/resnick/home/xwang3/Projects/cellsam3-deploy/scripts/verify_point_prompts.py}"
MYOUT=/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill
G=/resnick/groups/vanvalenlab/etsou
SIF="$G/cellsam3_b300.sif"
WEIGHTS=(--weights "$MYOUT/ckpt_final_step03500.pt"
         --backbone-ckpt "$MYOUT/experiments/retrain_cont_final/soup_15_34.pt"
         --tracker-ckpt "$G/hf_cache/sam3.1_multiplex.pt")
JOB="${SLURM_JOB_ID:-manual}"
OUT="$SP/out_$JOB"

# the spack apptainer-1.3.3 module's starter-suid lost its setuid bit (2026-09-21); 1.0.1 works
module load apptainer/1.3.3-gcc-13.2.0-i5n6b74
SUID="$(dirname "$(command -v apptainer)")/../libexec/apptainer/bin/starter-suid"
if [ ! -u "$SUID" ]; then
  export PATH=/central/software/apptainer/1.0.1/bin:$PATH
  echo "apptainer: module starter-suid not setuid -> $(apptainer --version)"
fi

if [ ! -f "$CODE/cellsam3/video/api.py" ]; then
  echo "no frozen checkout at $CODE (see the header of this script)"; exit 2
fi
mkdir -p "$SP/logs" "$OUT"
# the run uses this copy: an edit to scripts/ while the job waits or runs cannot split it
PY="$SP/logs/verify_point_prompts_${JOB}.py"
cp "$DRIVER" "$PY"
echo "pp_gate job $JOB  PR=$PR  code=$CODE (commit $COMMIT)  driver $DRIVER" \
     "sha256 $(sha256sum "$PY" | cut -c1-16)  node=$(hostname)  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

apptainer exec --nv -B /resnick:/resnick -B /home/xwang3:/home/xwang3 --pwd "$CODE" \
  --env PYTHONPATH="$CODE" --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --env MPLCONFIGDIR=/tmp/mpl --env PYTHONUNBUFFERED=1 "$SIF" \
  python "$PY" "$OUT" "${WEIGHTS[@]}" --commit "$COMMIT" --code "$CODE" \
  ${MODE[@]+"${MODE[@]}"}
RC=$?

echo "SUMMARY job $JOB PR=$PR code $COMMIT: driver rc=$RC (0 = gate passed, 1 = failed," \
     "2 = wrong checkout, other = error)  out $OUT/summary.json  $(date)"
