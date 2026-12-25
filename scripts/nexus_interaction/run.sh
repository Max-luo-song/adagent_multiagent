#!/usr/bin/env bash
# Run from the repository root. Use separate directories for independent replications.
set -euo pipefail
S=scripts/nexus_interaction
export IG_OUT="${IG_OUT:-artifacts/nexus_interaction/replication_$(date -u +%Y%m%d_%H%M%S)}"
export IG_REPORT="${IG_REPORT:-report/nexus_interaction/$(basename "$IG_OUT")}"
export PYTHONPATH="$PWD:$PWD/scripts/pipeline:$PWD/$S:$PWD/third_party/nuplan-devkit"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled MPLBACKEND=Agg
unset EXTRAPOLATE GT_REPLACE IG_MODE
P=../envs/nexus/bin/python
"$P" "$S/test_interaction.py"
"$P" -u "$S/baseline.py"
"$P" -u "$S/maps.py"
"$P" -u "$S/candidates.py"
"$P" -u "$S/evaluate.py"
"$P" -u "$S/candidates.py" --expanded
"$P" -u "$S/audit.py"
IG_MODE=map "$P" -u "$S/baseline.py"
IG_MODE=map "$P" -u "$S/evaluate.py"
"$P" "$S/diagnostics.py"
"$P" "$S/publish.py"
