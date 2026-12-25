#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
S=scripts/nexus_multiagent/risk_control
D=artifacts/nexus_multiagent/risk_control_v6
V=../../report/nexus_multiagent/risk_control_v6
P=../envs/nexus/bin/python
export PYTHONPATH="$PWD:$PWD/scripts/pipeline:$PWD/scripts/nexus_multiagent:$PWD/scripts/nexus_multiagent/risk_single:$PWD/scripts/nexus_multiagent/risk_pair:$PWD/scripts/nexus_multiagent/risk_lab:$PWD/scripts/nexus_multiagent/risk_joint:$PWD/scripts/nexus_multiagent/risk_router"
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$D" "$V"
case "${1:-cached}" in
 train) python3 "$S/labels6.py"; "$P" "$S/network6.py"; exit ;;
 sample) "$P" -u "$S/sample6.py" ;;
 risk) "$P" -u "$S/infer6.py" --risk "${2:?pass a risk in [0,1]}" --batch "${3:-0}"; exit ;;
 cached) ;;
 *) echo 'Usage: bash run.sh [cached|train|sample|risk value batch]'; exit 1 ;;
esac
python3 "$S/score6.py"
python3 "$S/verify6.py"
python3 "$S/view6.py"
node "$S/check.js" "$V/index.html"
