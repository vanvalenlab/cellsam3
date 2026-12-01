#!/bin/bash
#SBATCH --job-name=v6_verify
#SBATCH --partition=gpu
#SBATCH --account=vanvalenlab
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/resnick/scratch/xwang3/claude-tmp/v6_verify/logs/v6_%j.out
#SBATCH --error=/resnick/scratch/xwang3/claude-tmp/v6_verify/logs/v6_%j.err
#
# Real-weights check of the deploy package against CTC package v6 on Fluo-N2DL-HeLa/01
# (the H200 run matched all 92 decoded masks and the track file, including 260 parent links),
# WITHOUT passing --tracker-ckpt (verifying standalone assembled-checkpoint loading), plus a
# SAM 3.1 Tri-neck `load_model` + `segment` smoke test on both `soup17.pt` and the v6 graft.
#
#   mkdir -p /resnick/scratch/xwang3/claude-tmp/v6_verify/logs
#   sbatch scripts/verify_v6_cluster.sh                 # from the deploy repo root
#   CODE=<checkout> sbatch scripts/verify_v6_cluster.sh # test another checkout
#   STAGES=1 sbatch scripts/verify_v6_cluster.sh        # per-stage diffs also when step 1 passes
#
# Exit code: 0 = smoke test passes and decoded masks and track file match v6, 1 = mismatch/failure, 2 = setup error.
set -uo pipefail

G=/resnick/groups/vanvalenlab/etsou
MYOUT=/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill
SIF="${SIF:-$G/cellsam3_b300.sif}"
SCRIPT_REPO="$(cd "$(dirname "$0")/.." && pwd)"
CODE="${CODE:-${SLURM_SUBMIT_DIR:-$SCRIPT_REPO}}"
DS="${DS:-Fluo-N2DL-HeLa}"; SEQ="${SEQ:-01}"
IMG="${IMG:-$MYOUT/datasets/ctc_test/$DS/$SEQ}"
V6_CKTXT="${V6_CKTXT:-$MYOUT/_submission_v6/SW/checkpoints.txt}"
GRAFT="${GRAFT:-$MYOUT/ckpt_l140_graft_Ffinal.pt}"
BUNDLE="${BUNDLE:-$MYOUT/_lineage/l140/lineage_p4_final_vis_milp.pt}"
SOUP17="${SOUP17:-$G/experiments/flagship_v8_seed123/checkpoints/soup17.pt}"
TRACKER="${TRACKER:-}"     # optional: empty verifies standalone assembled graft loading!
BACKBONE="${BACKBONE:-}"
V6_RES="${V6_RES:-$MYOUT/_submission_v6/$DS/${SEQ}_RES}"
V6_TRACKER="${V6_TRACKER:-$MYOUT/_submission_v6/_tracker/$DS/${SEQ}_RES}"
V6_SHARD="${V6_SHARD:-$MYOUT/_submission_v6/_shards/${DS}__${SEQ}.npz}"
V6_WORK="${V6_WORK:-$MYOUT/_lineage/l141_v6/_work/$DS/${SEQ}_RES}"
V6_REPORT="${V6_REPORT:-$MYOUT/_lineage/l141_v6/_reports/$DS/${SEQ}_RES.json}"
SP=/resnick/scratch/xwang3/claude-tmp/v6_verify
JOB="${SLURM_JOB_ID:-manual}"
OUT="${OUT:-$SP/out_$JOB}"
STAGES="${STAGES:-0}"
case "$DS" in BF-C2DL-HSC|BF-C2DL-MuSC) DFFLAG=(--df-no-det) ;; *) DFFLAG=() ;; esac

module load apptainer/1.3.3-gcc-13.2.0-i5n6b74 2>/dev/null || true
SUID="$(dirname "$(command -v apptainer)")/../libexec/apptainer/bin/starter-suid"
if [ ! -u "$SUID" ]; then
  export PATH=/central/software/apptainer/1.0.1/bin:$PATH
  echo "apptainer: module starter-suid not setuid -> $(apptainer --version)"
fi

for f in "$CODE/cellsam3/video/pipeline.py" "$GRAFT" "$BUNDLE" "$SIF"; do
  [ -e "$f" ] || { echo "missing: $f"; exit 2; }
done
[ -d "$IMG" ] || { echo "missing image folder: $IMG"; exit 2; }
[ -d "$V6_RES" ] || { echo "missing v6 package RES: $V6_RES"; exit 2; }
for f in "$GRAFT" "$BUNDLE" "$SOUP17"; do
  if [ -s "$V6_CKTXT" ] && grep -q "$(sha256sum "$f" | cut -c1-64)" "$V6_CKTXT"; then
    echo "sha256 ok: $f"
  else
    echo "sha256 of $f NOT found in $V6_CKTXT" >&2
    exit 2
  fi
done
mkdir -p "$OUT"
COMMIT="$(git -C "$CODE" rev-parse --short HEAD 2>/dev/null || echo '?')"
DIRTY="$(git -C "$CODE" status --porcelain --untracked-files=no 2>/dev/null | wc -l)"
PY="$OUT/verify_v6_cluster.py"
cp "$CODE/scripts/verify_v6_cluster.py" "$PY"
echo "v6 verify job $JOB  code=$CODE ($COMMIT, $DIRTY modified tracked files)  $DS/$SEQ" \
     "node=$(hostname)  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

RUN=(apptainer exec --nv -B /resnick:/resnick -B /home/xwang3:/home/xwang3 --pwd "$CODE"
     --env PYTHONPATH="$CODE:/opt/sam3" --env PYTHONUNBUFFERED=1
     --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --env P4_BUNDLE_THREADS=1
     --env MPLCONFIGDIR=/tmp/mpl "$SIF")

echo "=== 0. Tri-neck load_model + segment smoke on soup17.pt and graft  $(date)"
"${RUN[@]}" python - "$SOUP17" "$GRAFT" "$IMG/t000.tif" <<'PYEOF'
import sys, torch
import cellsam3
from cellsam3 import cli

soup_p, graft_p, frame_p = sys.argv[1:4]
img = cli._read_image(frame_p)
for label, ckpt in [("soup17", soup_p), ("graft_Ffinal", graft_p)]:
    m = cellsam3.load_model(ckpt, device="cuda")
    assert type(m.backbone).__name__ == "SAM3VLBackboneTri", type(m.backbone)
    lab = cellsam3.segment(m, img, cell_diameter="auto", text_prompt="nuclear")
    print(f"  [{label}] Tri-neck ok: segmented {int(lab.max())} nuclei on {img.shape}")
    del m
    torch.cuda.empty_cache()
PYEOF
RC_0=$?
echo "step 0 exit $RC_0"

WEIGHTS=(--weights "$GRAFT")
[ -n "$TRACKER" ] && WEIGHTS+=(--tracker-ckpt "$TRACKER")
[ -n "$BACKBONE" ] && WEIGHTS+=(--backbone-ckpt "$BACKBONE")
TRACKFLAGS=(--dataset "$DS" --no-auto-fit --max-gpu-gib 500)

echo "=== 1. cellsam3 track (four stages, tracker-ckpt='${TRACKER:-<none>}')  $(date)"
T0=$(date +%s)
"${RUN[@]}" python -m cellsam3.cli track "$IMG" "$OUT/cli_RES" "${WEIGHTS[@]}" \
  --lineage-ckpt "$BUNDLE" "${TRACKFLAGS[@]}" ${DFFLAG[@]+"${DFFLAG[@]}"} --report "$OUT/cli_report.json"
RC_T=$?
echo "cellsam3 track exit $RC_T after $(( $(date +%s) - T0 )) s"
RC_1=1
if [ "$RC_T" -eq 0 ]; then
  "${RUN[@]}" python "$PY" compare "$OUT/cli_RES" "$V6_RES"
  RC_1=$?
fi
[ "$RC_1" -eq 0 ] && echo "STEP 1 PASS: decoded masks and track file match the v6 package RES" \
                  || echo "STEP 1 DIFFER (or failed): per-stage diffs follow"

RC_2=skip; RC_3=skip; RC_3T=skip
if [ "$RC_1" -ne 0 ] || [ "$STAGES" = 1 ]; then
  echo "=== 2. stages 2-4 on the v6 tracker RES + v6 shard (CPU)  $(date)"
  if [ -d "$V6_TRACKER" ] && [ -s "$V6_SHARD" ]; then
    "${RUN[@]}" python "$PY" stages --img "$IMG" --tracker-res "$V6_TRACKER" --shard "$V6_SHARD" \
      --bundle "$BUNDLE" --out "$OUT/stages_v6in" --v6-work "$V6_WORK" --v6-res "$V6_RES" \
      --v6-report "$V6_REPORT" ${DFFLAG[@]+"${DFFLAG[@]}"}
    RC_2=$?
  else
    echo "no v6 tracker RES ($V6_TRACKER) or shard ($V6_SHARD): step 2 skipped"
  fi

  echo "=== 3. the tracker of this package alone (GPU), then stages 2-4  $(date)"
  "${RUN[@]}" python "$PY" track --input "$IMG" --output "$OUT/ours" "${WEIGHTS[@]}" "${TRACKFLAGS[@]}"
  RC_3T=$?
  if [ "$RC_3T" -eq 0 ]; then
    V6T=(); [ -d "$V6_TRACKER" ] && V6T=(--v6-tracker "$V6_TRACKER")
    "${RUN[@]}" python "$PY" stages --img "$IMG" --tracker-res "$OUT/ours/tracker_RES" \
      --shard "$OUT/ours/${DS}__${SEQ}.npz" --bundle "$BUNDLE" --out "$OUT/stages_ours" \
      --v6-work "$V6_WORK" --v6-res "$V6_RES" --v6-report "$V6_REPORT" ${V6T[@]+"${V6T[@]}"} ${DFFLAG[@]+"${DFFLAG[@]}"}
    RC_3=$?
  fi
fi

echo "SUMMARY job $JOB $DS/$SEQ code $COMMIT: step0=$RC_0; step1 track rc=$RC_T compare rc=$RC_1" \
     "(0 = decoded masks and track file match); step2 (v6 inputs) rc=$RC_2; step3 track rc=$RC_3T stages rc=$RC_3" \
     "(0 = every stage equal); out $OUT  $(date)"
[ "$RC_0" -eq 0 ] && [ "$RC_1" -eq 0 ] && exit 0 || exit 1
