#!/usr/bin/env bash
# Reuse the fixed 384 scene v1 manifest and both previously scored endpoints.
set -euo pipefail
S=scripts/nexus_interaction
D=artifacts/nexus_interaction/v1
V=artifacts/nexus_interaction/v2
P=../envs/nexus/bin/python
export PYTHONPATH="$PWD:$PWD/scripts/pipeline:$PWD/$S:$PWD/third_party/nuplan-devkit"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled MPLBACKEND=Agg
unset EXTRAPOLATE GT_REPLACE IG_MODE IG_OUT
test -s "$D/map/scores.json"
test -s "$D/scores.json"
mkdir -p "$V"
"$P" -m unittest discover -s "$S" -p 'test*.py'
for mode in map_clip map_sma;do
    IG_MODE=$mode "$P" -u "$S/baseline.py"
    IG_MODE=$mode "$P" -u "$S/evaluate.py"
done
"$P" -u "$S/mine.py"
"$P" -u "$S/verify_events.py"
"$P" -u "$S/upstream.py"
"$P" -u "$S/factorial.py"
"$P" "$S/boundary.py"
export IG_OUT=$V
for script in expand mine verify_events shift upstream oracle_audit cohort;do
    "$P" -u "$S/$script.py"
done
"$P" "$S/cohort.py" --publish
