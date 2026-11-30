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
# Real-weights check of the deploy package against the CTC package v6 on Fluo-N2DL-HeLa/01
# (the sequence of the v6 SW/ dry runs: 93 / 93 files byte-identical on H200, 260 parent links).
# Run it on an H200 node, inside cellsam3_b300.sif:
#
#   mkdir -p /resnick/scratch/xwang3/claude-tmp/v6_verify/logs
#   sbatch scripts/verify_v6_cluster.sh                 # from the deploy repo root
#   CODE=<checkout> sbatch scripts/verify_v6_cluster.sh # test another checkout
#   STAGES=1 sbatch scripts/verify_v6_cluster.sh        # per-stage diffs also when step 1 passes
#
# Steps:
#   1. `cellsam3 track` (this package, all four stages) on the sequence with the v6 weights and
#      the v6 per-dataset settings -> $OUT/cli_RES, then a byte comparison with the v6 package
#      RES ($V6_RES; its `_provenance.json` sidecar is ignored). PASS = every file identical.
#   2. (only when step 1 differs, or STAGES=1) CPU: stages 2-4 of this package on the v6
#      tracker RES + the v6 shard, each stage compared with the v6 intermediates ($V6_WORK:
#      det, term, df; $V6_REPORT: lineage counts) and the output with $V6_RES. This tells if
#      the post-tracking port reproduces v6 on the real data, independent of the tracker.
#   3. (as step 2) GPU: the tracker of this package alone (stage 1, with the detections), its
#      labels compared with the v6 tracker RES ($V6_TRACKER), then step 2 on our tracker RES +
#      our shard against the v6 intermediates. This tells which stage first differs.
#
# The v6 per-dataset settings (training repo `slurm/gpu_submission.slurm` + the v6
# `config.json`, Fluo-N2DL-HeLa: `--diameter 23.3 --max-num-objects 768 --chunk-when-capped 441
# --capped-pool 384 --overlap 0.4 --min-area 40 --min-area-canvas 40 --reseed-every 10
# --stitch-iou 0.5 --min-coobs 8 --bridge-max-gap 8 --assoc sam3 --clahe on --norm sequence`)
# are the `--dataset Fluo-N2DL-HeLa` preset of this package. `--no-auto-fit` keeps the GPU fit
# from changing the chunking (the v6 tracker has no fit). The v6 run also had
# `CLEANROOM_SEED_BUDGET_S=3600`, a time guard that the v6 log records as never reached; this
# package has no such guard. The v6 tracker was built with the soup17 backbone overlaid first;
# set BACKBONE to pass it (`--backbone-ckpt`), else the query count comes from the graft.
#
# Exit code: 0 = step 1 byte-identical, 1 = it differs (see steps 2-3), 2 = setup error.
set -uo pipefail  # not -e: every step runs and reports its own exit code

# ---- paths (edit here) ---------------------------------------------------------------------
G=/resnick/groups/vanvalenlab/etsou
MYOUT=/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill
SIF="${SIF:-$G/cellsam3_b300.sif}"
CODE="${CODE:-/resnick/home/xwang3/Projects/cellsam3-deploy}"   # the deploy repo checkout
DS="${DS:-Fluo-N2DL-HeLa}"; SEQ="${SEQ:-01}"
IMG="${IMG:-$MYOUT/datasets/ctc_test/$DS/$SEQ}"                  # raw t*.tif (no GT)
# v6 weights (SW/checkpoints.txt: graft e280d8ab..., bundle 904140d4... = lineage_p5_final_vis_milp.pt)
V6_CKTXT="${V6_CKTXT:-$MYOUT/_submission_v6/SW/checkpoints.txt}"
GRAFT="${GRAFT:-$MYOUT/ckpt_l140_graft_Ffinal.pt}"
BUNDLE="${BUNDLE:-$MYOUT/_lineage/l140/lineage_p4_final_vis_milp.pt}"
TRACKER="${TRACKER:-$G/hf_cache/sam3.1_multiplex.pt}"
BACKBONE="${BACKBONE:-}"   # e.g. $G/experiments/flagship_v8_seed123/checkpoints/soup17.pt
# v6 outputs (in-place package: the tracker RES was moved to _tracker/, the l141 work kept)
V6_RES="${V6_RES:-$MYOUT/_submission_v6/$DS/${SEQ}_RES}"
V6_TRACKER="${V6_TRACKER:-$MYOUT/_submission_v6/_tracker/$DS/${SEQ}_RES}"
V6_SHARD="${V6_SHARD:-$MYOUT/_submission_v6/_shards/${DS}__${SEQ}.npz}"
V6_WORK="${V6_WORK:-$MYOUT/_lineage/l141_v6/_work/$DS/${SEQ}_RES}"
V6_REPORT="${V6_REPORT:-$MYOUT/_lineage/l141_v6/_reports/$DS/${SEQ}_RES.json}"
SP=/resnick/scratch/xwang3/claude-tmp/v6_verify
JOB="${SLURM_JOB_ID:-manual}"
OUT="${OUT:-$SP/out_$JOB}"
STAGES="${STAGES:-0}"
# --df-no-det for the two bright-field sets, as the v6 package (training repo slurm/_l141_run.sh)
case "$DS" in BF-C2DL-HSC|BF-C2DL-MuSC) DFFLAG=(--df-no-det) ;; *) DFFLAG=() ;; esac
# --------------------------------------------------------------------------------------------

# the spack apptainer-1.3.3 module's starter-suid lost its setuid bit (2026-09-21); 1.0.1 works
module load apptainer/1.3.3-gcc-13.2.0-i5n6b74 2>/dev/null || true
SUID="$(dirname "$(command -v apptainer)")/../libexec/apptainer/bin/starter-suid"
if [ ! -u "$SUID" ]; then
  export PATH=/central/software/apptainer/1.0.1/bin:$PATH
  echo "apptainer: module starter-suid not setuid -> $(apptainer --version)"
fi

for f in "$CODE/cellsam3/video/pipeline.py" "$GRAFT" "$BUNDLE" "$TRACKER" "$SIF"; do
  [ -e "$f" ] || { echo "missing: $f"; exit 2; }
done
[ -d "$IMG" ] || { echo "missing image folder: $IMG"; exit 2; }
[ -d "$V6_RES" ] || { echo "missing v6 package RES: $V6_RES"; exit 2; }
for f in "$GRAFT" "$BUNDLE"; do   # the v6 sha256 values (SW/checkpoints.txt)
  if [ -s "$V6_CKTXT" ] && grep -q "$(sha256sum "$f" | cut -c1-64)" "$V6_CKTXT"; then
    echo "sha256 ok: $f"
  else
    echo "sha256 of $f NOT found in $V6_CKTXT"
  fi
done
mkdir -p "$OUT"
COMMIT="$(git -C "$CODE" rev-parse --short HEAD 2>/dev/null || echo '?')"
DIRTY="$(git -C "$CODE" status --porcelain --untracked-files=no 2>/dev/null | wc -l)"
# every step runs this copy of the helper: an edit while the job runs cannot split the job
PY="$OUT/verify_v6_cluster.py"
cp "$CODE/scripts/verify_v6_cluster.py" "$PY"
echo "v6 verify job $JOB  code=$CODE ($COMMIT, $DIRTY modified tracked files)  $DS/$SEQ" \
     "node=$(hostname)  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

RUN=(apptainer exec --nv -B /resnick:/resnick -B /home/xwang3:/home/xwang3 --pwd "$CODE"
     --env PYTHONPATH="$CODE" --env PYTHONUNBUFFERED=1
     --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --env P4_BUNDLE_THREADS=1
     --env MPLCONFIGDIR=/tmp/mpl "$SIF")
WEIGHTS=(--weights "$GRAFT" --tracker-ckpt "$TRACKER")
[ -n "$BACKBONE" ] && WEIGHTS+=(--backbone-ckpt "$BACKBONE")
TRACKFLAGS=(--dataset "$DS" --no-auto-fit --max-gpu-gib 500)

echo "=== 1. cellsam3 track (four stages)  $(date)"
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
[ "$RC_1" -eq 0 ] && echo "STEP 1 PASS: byte-identical to the v6 package RES" \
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

echo "SUMMARY job $JOB $DS/$SEQ code $COMMIT: step1 track rc=$RC_T compare rc=$RC_1" \
     "(0 = byte-identical); step2 (v6 inputs) rc=$RC_2; step3 track rc=$RC_3T stages rc=$RC_3" \
     "(0 = every stage equal); out $OUT  $(date)"
[ "$RC_1" -eq 0 ] && exit 0 || exit 1
