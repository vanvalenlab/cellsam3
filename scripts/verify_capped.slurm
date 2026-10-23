#!/bin/bash
#SBATCH --job-name=cs3capped
#SBATCH --partition=gpu
#SBATCH --account=vanvalenlab
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=01:30:00
#SBATCH --output=/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill/_deploy_verify/capped/logs/capped_%j.out
#SBATCH --error=/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill/_deploy_verify/capped/logs/capped_%j.err
#
# The calibrated GPU fit on a simulated smaller card (plan Task 6b). ONE H200 job, three runs of
# `cellsam3.video.run` on the macrophage movie MSK-3t3_death_1/fov1 (--diameter 99.2
# --prompt wholecell), each through scripts/run_capped.py, which caps the CUDA allocator at
# CAP_GIB (torch.cuda.set_per_process_memory_fraction) and checks that the cap is enforced:
#   c1  CAP_GIB=45 --max-gpu-gib 45               auto-fit: must complete; parity vs arm 0
#   c2  CAP_GIB=30 --max-gpu-gib 30               must stop with one clear last line, rc != 0
#   c3  CAP_GIB=45 --max-gpu-gib 45 --no-auto-fit must complete (estimate 37.2 < 45); parity
# Parity is scripts/verify_real_model.py against the calibration arm-0 RES (pixel-identical to
# the 2026-10-06 production RES): mean matched IoU >= 0.95 and tracks within 5%.
#
#   mkdir -p /resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill/_deploy_verify/capped/logs
#   CODE=<frozen worktree> sbatch scripts/verify_capped.slurm      # from the repo root
set -uo pipefail  # not -e: every run reports its own exit code in SUMMARY
CODE="${CODE:?set CODE to a frozen worktree of the commit under test}"
MYOUT=/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill
G=/resnick/groups/vanvalenlab/etsou
SIF="$G/cellsam3_b300.sif"
OUT="$MYOUT/_deploy_verify/capped"
WEIGHTS=(--weights "$MYOUT/ckpt_final_step03500.pt"
         --backbone-ckpt "$MYOUT/experiments/retrain_cont_final/soup_15_34.pt"
         --tracker-ckpt "$G/hf_cache/sam3.1_multiplex.pt")
MACRO="$MYOUT/_adhoc/msk_20260911/ctc/MSK-3t3_death_1/fov1"   # 64 frames, 2867^2
ARM0="$MYOUT/_deploy_calib/macro_p768_RES"                    # calibration arm 0
FLAGS=(--diameter 99.2 --prompt wholecell)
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
echo "capped job $JOB  code=$CODE ($COMMIT, $DIRTY modified tracked files)  node=$(hostname)  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

RUN=(apptainer exec --nv -B /resnick:/resnick -B /home/xwang3:/home/xwang3 --pwd "$CODE"
     --env PYTHONPATH="$CODE" --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
     --env MPLCONFIGDIR=/tmp/mpl "$SIF")

# capped NAME CAP extra flags... -> rc; the run's own stdout+stderr go to $OUT/logs/NAME_JOB.log
capped() {
  local name="$1" cap="$2"; shift 2
  local log="$OUT/logs/${name}_${JOB}.log"
  echo "=== $name: CAP_GIB=$cap $*  $(date)"
  rm -rf "$OUT/${name}_RES"
  "${RUN[@]}" env CAP_GIB="$cap" python scripts/run_capped.py --input "$MACRO" \
    --output "$OUT/${name}_RES" "${WEIGHTS[@]}" "${FLAGS[@]}" "$@" > "$log" 2>&1
  local rc=$?
  grep -E "run_capped:|predicted per-window|fit:|peak=|CUDA OOM|stopped:|assembled|RES ->" "$log"
  echo "--- last 3 lines of $log:"
  tail -n 3 "$log"
  echo "=== $name rc=$rc  $(date)"
  return $rc
}

parity() {
  local name="$1"
  "${RUN[@]}" python scripts/verify_real_model.py parity --new "$OUT/${name}_RES" \
    --prod "$ARM0" --out "$OUT/${name}_parity.json"
}

capped c1 45 --max-gpu-gib 45 --report "$OUT/c1.json"; RC1=$?
P1=skip; if [ "$RC1" -eq 0 ]; then parity c1; P1=$?; fi
capped c2 30 --max-gpu-gib 30 --report "$OUT/c2.json"; RC2=$?
capped c3 45 --max-gpu-gib 45 --no-auto-fit --report "$OUT/c3.json"; RC3=$?
P3=skip; if [ "$RC3" -eq 0 ]; then parity c3; P3=$?; fi

# c2 passes when it fails cleanly: nonzero rc and a `stopped:` message as the last line
C2_LAST="$(tail -n 1 "$OUT/logs/c2_${JOB}.log")"
case "$C2_LAST" in *": stopped: "*) C2_MSG=last ;; *) C2_MSG=NOT_LAST ;; esac
echo "SUMMARY job $JOB code $COMMIT: c1 rc=$RC1 parity=$P1 | c2 rc=$RC2 message=$C2_MSG |" \
     "c3 rc=$RC3 parity=$P3  $(date)"
