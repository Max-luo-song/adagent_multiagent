#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
S=scripts/nexus_multiagent/risk_router
D=artifacts/nexus_multiagent/risk_router_v5
V=../../report/nexus_multiagent/risk_router_v5
P=../envs/nexus/bin/python
export PYTHONPATH="$PWD:$PWD/scripts/pipeline:$PWD/scripts/nexus_multiagent:$PWD/scripts/nexus_multiagent/risk_single:$PWD/scripts/nexus_multiagent/risk_pair:$PWD/scripts/nexus_multiagent/risk_lab:$PWD/scripts/nexus_multiagent/risk_joint"
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "${1:-cached}" in
 sample) "$P" -u "$S/generate.py" --follow ;;
 cached) ;;
 *) echo 'Usage: bash run.sh [cached|sample]'; exit 1 ;;
esac
for step in benchmark audit export_pairs sensitivity view; do python3 "$S/$step.py"; done
node "$S/check.js" "$V/index.html"
