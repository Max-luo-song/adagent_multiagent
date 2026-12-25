#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD:$PWD/scripts/pipeline:$PWD/scripts/nexus_multiagent:$PWD/scripts/nexus_multiagent/risk_single"
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
S=scripts/nexus_multiagent/risk_pair
V=../../report/nexus_multiagent/risk_pair_v2
case "${1:-cached}" in
  sample) ../envs/nexus/bin/python "$S/sample_pair.py"
          ../envs/nexus/bin/python "$S/sample_pair.py" --holdout ;;
  cached) ;;
  *) echo 'Usage: bash run.sh [cached|sample]'; exit 1 ;;
esac
for step in pair audit_pair publish sensitivity; do python3 "$S/$step.py"; done
node "$S/check.js" "$V/index.html"
