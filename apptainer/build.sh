#!/bin/bash
# Build the CellSAM3 Apptainer image.
#
# Most clusters require --fakeroot (rootless build) or a node where you have
# build privileges. If --fakeroot is unavailable, build on a workstation where
# you have sudo / fakeroot and copy the resulting .sif to the cluster.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SIF="${1:-cellsam3.sif}"

# Keep build temp off a small / partition if needed:
#   export APPTAINER_TMPDIR=/path/with/space
echo "Building $SIF from cellsam3.def in $REPO_ROOT ..."
apptainer build --fakeroot "$SIF" cellsam3.def

echo "Done: $REPO_ROOT/$SIF"
