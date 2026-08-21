#!/bin/bash
# Everything CI would run, in the order that fails fastest. From the repo root:
#
#     bash scripts/run_checks.sh                    # use a container image
#     CELLSAM3_SIF= bash scripts/run_checks.sh      # use the active python instead
#
# Three stages, cheapest first:
#   1. byte-compile  -- syntax, on every tracked .py
#   2. import        -- every cellsam3 submodule, catching circular imports and bad names
#   3. pytest        -- behavior
#
# Expected on a container with neither the [napari] nor the [server] extra:
#   IMPORT_SUMMARY ok=42 fail=1        (fail = cellsam3.napari_plugin, no napari installed)
#   68 passed, 3 skipped               (skips = the napari and server extras)
# A DIFFERENT number of passes is a regression; a different number of SKIPS usually just means
# a different environment. Both counts are worth stating in a PR description.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

SIF="${CELLSAM3_SIF-/resnick/groups/vanvalenlab/etsou/cellsam3_b300.sif}"
if [ -n "$SIF" ] && [ -f "$SIF" ]; then
    source /etc/profile.d/modules.sh 2>/dev/null
    module load apptainer/1.3.3-gcc-13.2.0-i5n6b74 2>/dev/null
    RUN=(apptainer exec -B /resnick:/resnick --pwd "$REPO"
         --env PYTHONPATH="$REPO" --env MPLCONFIGDIR=/tmp/mpl "$SIF" python)
    echo "# running inside $SIF"
else
    RUN=(python)                     # a normal `pip install -e .[local,napari,server]` env
    echo "# running against $(command -v python)"
fi

fail=0
echo "=== 1/3 byte-compile ==="
"${RUN[@]}" -m compileall -q cellsam3 scripts tests || fail=1

echo "=== 2/3 import every module ==="
"${RUN[@]}" - <<'PY' || fail=1
import importlib, pkgutil, cellsam3
ok = bad = 0
for m in pkgutil.walk_packages(cellsam3.__path__, "cellsam3."):
    try:
        importlib.import_module(m.name); ok += 1
    except Exception as e:
        bad += 1; print(f"  IMPORT-FAIL {m.name}: {type(e).__name__}: {e}")
print(f"IMPORT_SUMMARY ok={ok} fail={bad}")
PY

echo "=== 3/3 pytest ==="
"${RUN[@]}" -m pytest tests/ -q --no-header -rs -p no:cacheprovider || fail=1

echo
[ "$fail" -eq 0 ] && echo "ALL CHECKS PASSED" || echo "CHECKS FAILED"
exit "$fail"
