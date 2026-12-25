#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
N=$(realpath ../..)
H="$N"
E=$(realpath "$H/adagent/environments")
P="$H/../envs/nexus/bin/python"
T="$E/agent/.venv/bin/python"
export NEXUS_RUN="run$(date +%Y%m%d%H%M%S)" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
D="$N/artifacts/nexus_multiagent/$NEXUS_RUN"
mkdir "$D"
echo "$D"
export TMPDIR="/tmp/nma_$$"
ln -s "$D" "$TMPDIR"
trap 'unlink "$TMPDIR"' EXIT
unset CLIP_ONLY PAD_HISTORY
export NEXUS_VELOCITY=raw NEXUS_NO_CLIP=1 NEXUS_RADIUS=70 NEXUS_LIMIT=128
for i in 0 1; do
 "$E/simengine/bin/python" scene.py "$i" >"$D/inspect$i"
 "$T" -u run.py "$i" A >"$D/$i/A.log" 2>&1
 PYTHONPATH="$N:$N/scripts/pipeline" MPLBACKEND=Agg WANDB_MODE=disabled "$P" -u infer.py "$i" >"$D/$i/nexus.log" 2>&1
 for g in B C; do "$T" -u run.py "$i" "$g" >"$D/$i/$g.log" 2>&1; done
 "$P" audit.py "$i" | tee "$D/$i/audit.log"
done
"$P" test_adapter.py >"$D/tests.log" 2>&1
