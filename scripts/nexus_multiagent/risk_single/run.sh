#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD:$PWD/scripts/pipeline:$PWD/scripts/nexus_multiagent"
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
S=scripts/nexus_multiagent/risk_single
D=artifacts/nexus_multiagent/risk_single_v1
V=../../report/nexus_multiagent/risk_single_v1
case "${1:-cached}" in
  sample) ../envs/nexus/bin/python "$S/sample_bank.py" ;;
  cached) test -s "$D/bank.json" || { echo "Missing bank.json. Run with sample."; exit 1; } ;;
  *) echo 'Usage: bash run.sh [cached|sample]'; exit 1 ;;
esac
python3 "$S/experiment.py"
python3 "$S/report.py"
python3 "$S/audit.py"
node "$S/check_viewer.js" "$V/index.html"
