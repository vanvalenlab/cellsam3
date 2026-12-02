#!/bin/bash
#SBATCH --job-name=cs3verify
#SBATCH --partition=gpu
#SBATCH --account=vanvalenlab
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=02:00:00
#SBATCH --output=/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill/_deploy_verify/logs/verify_%j.out
#SBATCH --error=/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill/_deploy_verify/logs/verify_%j.err
#
# Real-model verification for the easy-use tracker (plan Task 6, Step 3 (a) and (b)). ONE GPU
# job, in this order:
#   (b)  parity: the arm-0 calibration RES ($ARM0: fov1, --diameter 99.2 --prompt wholecell,
#        pool 768) vs the 2026-10-06 production RES ($PROD) -> $OUT/parity.json
#        (CPU only; exit 3 = $ARM0 unusable -> the re-track below is forced and its parity
#        becomes parity.json)
#   (a)  estimate_diameter on the seven raw MSK movies (read_movie channel 0, one movie in
#        memory at a time), api and track_video paths -> $OUT/diameters.json
#   (b') RETRACK=1 (default): fov1 re-tracked with the code under test ($CODE) and the same
#        flags -> $OUT/fov1_RES, $OUT/fov1_track.json, parity vs $PROD -> $OUT/parity_frozen.json
#        (the arm-0 RES came from the calib worktree at aab8571, not from $CODE)
# Step (c), the --max-gpu-gib 45 auto-fit run, needs the fitted constants: phase 6b, not here.
#
#   mkdir -p /resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill/_deploy_verify/logs
#   sbatch scripts/verify_real_model.slurm                 # from the repo root
#   RETRACK=0 sbatch scripts/verify_real_model.slurm       # skip (b')
#   CODE=<checkout> sbatch scripts/verify_real_model.slurm # test another checkout
set -uo pipefail  # not -e: every step runs and reports its own exit code in SUMMARY
CODE="${CODE:-/home/xwang3/Projects/cellsam3-deploy/.worktrees/verify}"  # frozen at fa96ab6
DRIVER="${DRIVER:-/home/xwang3/Projects/cellsam3-deploy/scripts/verify_real_model.py}"
RETRACK="${RETRACK:-1}"
MYOUT=/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill
G=/resnick/groups/vanvalenlab/etsou
SIF="$G/cellsam3_b300.sif"
OUT="$MYOUT/_deploy_verify"
WEIGHTS=(--weights "$MYOUT/ckpt_final_step03500.pt"
         --backbone-ckpt "$MYOUT/experiments/retrain_cont_final/soup_15_34.pt"
         --tracker-ckpt "$G/hf_cache/sam3.1_multiplex.pt")
MACRO="$MYOUT/_adhoc/msk_20260911/ctc/MSK-3t3_death_1/fov1"                  # 64 frames, d 99.2
PROD="$MYOUT/_adhoc/msk_20260911/_res/msk0911_final/MSK-3t3_death_1/fov1"    # 2026-10-06 run
ARM0="$MYOUT/_deploy_calib/macro_p768_RES"                                   # calib arm 0
JOB="${SLURM_JOB_ID:-manual}"

# the spack apptainer-1.3.3 module's starter-suid lost its setuid bit (2026-09-21); 1.0.1 works
module load apptainer/1.3.3-gcc-13.2.0-i5n6b74
SUID="$(dirname "$(command -v apptainer)")/../libexec/apptainer/bin/starter-suid"
if [ ! -u "$SUID" ]; then
  export PATH=/central/software/apptainer/1.0.1/bin:$PATH
  echo "apptainer: module starter-suid not setuid -> $(apptainer --version)"
fi

mkdir -p "$OUT/logs"
COMMIT="$(git -C "$CODE" rev-parse --short HEAD 2>/dev/null || echo '?')"
DIRTY="$(git -C "$CODE" status --porcelain --untracked-files=no 2>/dev/null | wc -l)"
# every step runs this copy: an edit to scripts/ while the job runs cannot split the job
PY="$OUT/logs/verify_real_model_${JOB}.py"
cp "$DRIVER" "$PY"
echo "verify job $JOB  code=$CODE ($COMMIT, $DIRTY modified tracked files)  driver $DRIVER" \
     "sha256 $(sha256sum "$PY" | cut -c1-16)  node=$(hostname)  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

RUN=(apptainer exec --nv -B /resnick:/resnick -B /home/xwang3:/home/xwang3 --pwd "$CODE"
     --env PYTHONPATH="$CODE" --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
     --env MPLCONFIGDIR=/tmp/mpl "$SIF")

# scipy in the container? Without it the parity step falls back to greedy IoU matching.
"${RUN[@]}" python -c "import scipy; print('scipy', scipy.__version__, 'in the container')" \
  || echo "scipy MISSING in $SIF: parity uses greedy IoU matching"

echo "=== (b) parity: $ARM0 vs $PROD  $(date)"
"${RUN[@]}" python "$PY" parity --new "$ARM0" --prod "$PROD" --out "$OUT/parity.json"
RC_B=$?
NEED_TRACK=0
if [ "$RC_B" -eq 3 ]; then
  NEED_TRACK=1
  echo "arm-0 RES unusable for parity (see $OUT/parity.json): re-tracking fov1 at $CODE"
fi

echo "=== (a) diameters  $(date)"
"${RUN[@]}" python "$PY" diameters --out "$OUT/diameters.json" "${WEIGHTS[@]}" --commit "$COMMIT"
RC_A=$?

RC_T=skip; RC_P2=skip
if [ "$NEED_TRACK" -eq 1 ] || [ "$RETRACK" = 1 ]; then
  echo "=== (b') track fov1 at $CODE  $(date)"
  "${RUN[@]}" python -m cellsam3.video.run --input "$MACRO" --output "$OUT/fov1_RES" \
    "${WEIGHTS[@]}" --no-objects --diameter 99.2 --prompt wholecell --no-auto-fit --max-gpu-gib 500 \
    --report "$OUT/fov1_track.json"
  RC_T=$?
  if [ "$NEED_TRACK" -eq 1 ]; then PJ="$OUT/parity.json"; else PJ="$OUT/parity_frozen.json"; fi
  if [ "$RC_T" -eq 0 ]; then
    "${RUN[@]}" python "$PY" parity --new "$OUT/fov1_RES" --prod "$PROD" --out "$PJ"
    RC_P2=$?
  fi
fi

# rc: 0 = gate passed, 1 = gate failed, 2 = error, 3/4 = RES unusable; skip = not run
echo "SUMMARY job $JOB code $COMMIT: parity(arm0)=$RC_B diameters=$RC_A track=$RC_T" \
     "parity(frozen)=$RC_P2  $(date)"
