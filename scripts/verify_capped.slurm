#!/bin/bash
#SBATCH --job-name=v6-memory
#SBATCH --partition=gpu
#SBATCH --account=vanvalenlab
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00

# One full release tracking run per allocation. Set CODE to a frozen source snapshot.
# Examples (use a different OUT directory for every invocation):
#   CAP_GIB=30 DIAMETER=auto OUT=/path/to/run CODE=/path/to/source sbatch scripts/verify_capped.slurm
#   DIAMETER=23.3 OUT=/path/to/reference CODE=/path/to/source sbatch scripts/verify_capped.slurm
# Set REFERENCE to an uncapped RES directory from the same diameter mode to score parity.
# Arguments after the script name go to the tracker (e.g. --chunk-frames 0 --frame-batch-size 4).
set -euo pipefail
: "${CODE:?set CODE to the source under test}" "${OUT:?set OUT to a new run directory}"
ROOT=${CHECKPOINT_ROOT:-/resnick/groups/vanvalenlab/xwang3/_cleanroom_hscfill}
SIF=${SIF:-/resnick/groups/vanvalenlab/etsou/cellsam3_b300.sif}
SEQ=${SEQ:-$ROOT/datasets/ctc_test/Fluo-N2DL-HeLa/01}
WEIGHTS=${WEIGHTS:-$ROOT/ckpt_l140_graft_Ffinal.pt}
LINEAGE=${LINEAGE:-$ROOT/_lineage/l140/lineage_p4_final_vis_milp.pt}
mkdir "$OUT"
module load apptainer/1.3.3-gcc-13.2.0-i5n6b74 2>/dev/null || true
if [[ ! -u "$(dirname "$(command -v apptainer)")/../libexec/apptainer/bin/starter-suid" ]]; then
    export PATH=/central/software/apptainer/1.0.1/bin:$PATH
fi
RUN=(apptainer exec --nv -B /resnick:/resnick -B /home/xwang3:/home/xwang3 --pwd "$CODE"
     --env "PYTHONPATH=$CODE:/opt/sam3" --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
     --env P4_BUNDLE_THREADS=1 --env PYTHONUNBUFFERED=1 "$SIF")
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
manifest="$CODE/cellsam3/deploy_manifest.json"
printf '%s  %s\n' "$(jq -er '.checkpoints.weights.sha256' "$manifest")" "$WEIGHTS" \
                  "$(jq -er '.checkpoints.lineage.sha256' "$manifest")" "$LINEAGE" | sha256sum -c -
flags=("$SEQ" "$OUT/RES" --dataset "${DATASET:-Fluo-N2DL-HeLa}"
       --diameter "${DIAMETER:-23.3}" --weights "$WEIGHTS" --lineage-ckpt "$LINEAGE"
       --strict-objects --report "$OUT/report.json" "$@")
if [[ -n "${CAP_GIB:-}" ]]; then
    flags+=(--max-gpu-gib "$CAP_GIB")
fi
"${RUN[@]}" env CAP_GIB="${CAP_GIB:-}" PEAK_REPORT="$OUT/memory.json" \
    python scripts/run_capped.py "${flags[@]}"
if [[ -n "${REFERENCE:-}" ]]; then
    "${RUN[@]}" python scripts/verify_real_model.py parity --new "$OUT/RES" --prod "$REFERENCE" --out "$OUT/parity.json"
fi
