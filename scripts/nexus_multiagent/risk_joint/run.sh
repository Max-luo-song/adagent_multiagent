#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
S=scripts/nexus_multiagent/risk_joint
V=../../report/nexus_multiagent/risk_joint_v4
P=../envs/nexus/bin/python
export PYTHONPATH="$PWD:$PWD/scripts/pipeline:$PWD/scripts/nexus_multiagent:$PWD/scripts/nexus_multiagent/risk_single:$PWD/scripts/nexus_multiagent/risk_pair:$PWD/scripts/nexus_multiagent/risk_lab"
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "${1:-cached}" in
 sample) python3 "$S/rank.py"
         "$P" "$S/joint.py"
         "$P" "$S/feedback.py" ;;
 cached) ;;
 *) echo 'Usage: bash run.sh [cached|sample]'; exit 1 ;;
esac
python3 "$S/regression.py"
python3 "$S/measure.py"
python3 "$S/review.py"
node "$S/check.js" "$V/index.html"
