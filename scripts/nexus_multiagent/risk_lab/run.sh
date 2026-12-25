#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
S=scripts/nexus_multiagent/risk_lab
V=../../report/nexus_multiagent/risk_lab_v3
P=../envs/nexus/bin/python
export PYTHONPATH="$PWD:$PWD/scripts/pipeline:$PWD/scripts/nexus_multiagent:$PWD/scripts/nexus_multiagent/risk_single:$PWD/scripts/nexus_multiagent/risk_pair"
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "${1:-cached}" in
 sample) "$P" "$S/scenes.py"
         python3 "$S/selection.py"
         "$P" "$S/guide.py"
         "$P" "$S/guide.py" --ablate ;;
 cached) python3 "$S/selection.py" ;;
 *) echo 'Usage: bash run.sh [cached|sample]'; exit 1 ;;
esac
for step in controls evaluate audit view; do python3 "$S/$step.py"; done
node "$S/check.js" "$V/index.html"
