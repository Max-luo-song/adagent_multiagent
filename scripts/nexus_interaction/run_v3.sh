#!/usr/bin/env bash
# Run from Nexus root, using v1/v2 caches. Independent workers share no model state.
set -euo pipefail
S=scripts/nexus_interaction
T=artifacts/nexus_interaction/v3
P=../envs/nexus/bin/python
export PYTHONPATH="$PWD:$PWD/scripts/pipeline:$PWD/$S:$PWD/third_party/nuplan-devkit"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled MPLBACKEND=Agg
unset IG_OUT IG_MODE EXTRAPOLATE GT_REPLACE
mkdir -p "$T"
"$P" -m unittest discover -s "$S" -p 'test*.py'
(
  "$P" -u "$S/sampler_v3.py"
  "$P" -u "$S/score_v3.py"
) >"$T/sampler_run.log" 2>&1 &
gpu=$!
(
  export IG_OUT=$T
  for script in scan_v3 reverse_v3 dataset_v3 yield_v3 select_v3 export_v3 coverage_v3; do
    "$P" -u "$S/$script.py"
  done
) >"$T/data_run.log" 2>&1 &
cpu=$!
status=0
wait "$gpu" || status=1
wait "$cpu" || status=1
if ((status)); then exit 1; fi
IG_OUT=$T "$P" "$S/publish_v3.py"
