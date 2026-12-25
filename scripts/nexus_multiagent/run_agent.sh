#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
N=$(realpath ../..)
H="$N"
cd "$H/adagent"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$PWD"
export ADAGENT_BACKGROUND_POLICY=nexus_policy
export WORLDENGINE_ROOT="$PWD/mcp_servers/worldengine/core"
export WORLDENGINE_GSPLAT_EXTENSION="$H/adagent/mcp_servers/scene_editing/runtime/case1_reliability_fix01/prebuilt-gsplat/gsplat_cuda.so"
export AGENT_PYTHON="$PWD/environments/agent/.venv/bin/python"
export SIMENGINE_PYTHON="$PWD/environments/simengine/bin/python"
export ALGENGINE_PYTHON="$PWD/environments/algengine/bin/python"
export TORCH_EXTENSIONS_DIR="$N/artifacts/nexus_multiagent/torch"
unset NEXUS_LIVE_DIR NEXUS_RENDER_TRACE NEXUS_IDM_IDS
"$AGENT_PYTHON" - <<'PY'
from api_config import load_credentials
import os
load_credentials()
missing=[k for k in ("MINIMAX_M4_API_KEY","DASHSCOPE_API_KEY") if not os.environ.get(k,"").strip()]
if missing:raise SystemExit("Missing adagent/.env values: "+", ".join(missing))
PY
mkdir -p "$N/artifacts/nexus_multiagent/live"
export TMPDIR="/tmp/nexus_agent_$$"
ln -s "$N/artifacts/nexus_multiagent/live" "$TMPDIR"
trap 'unlink "$TMPDIR"' EXIT
record="${ADAGENT_SIMULATION:?Set ADAGENT_SIMULATION to the evaluation directory}"
resume=()
if [[ -n ${1:-} ]]; then resume=(--resume-from "$1"); fi
"$AGENT_PYTHON" -m agent.main "${resume[@]}" --completion-target closed_loop -- "以 simulation=$record 和 token=1786ef7edac65502 运行真实 Tool01 到 Tool07。先诊断、生成、检索和编辑，Tool06 使用 Tool05 attack_result 传递攻击车 ID，以 nexus_policy 控制普通背景车，保留主车和攻击车策略，调用 Tool07 验收。不要训练或运行 Tool08。"
