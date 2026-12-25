from scene import *
import os

i = int(sys.argv[1])
g = sys.argv[2]
d = D / str(i)
r = row(i)
A = H / "adagent"
C = A / "mcp_servers/worldengine/core"
E = H / "adagent/environments"
os.environ.update(
    WORLDENGINE_ROOT=str(C),
    PYTHONPATH=str(A),
    WORLDENGINE_GSPLAT_EXTENSION=str(
        E.parent
        / "mcp_servers/scene_editing/runtime/case1_reliability_fix01/prebuilt-gsplat/gsplat_cuda.so"
    ),
    SIMENGINE_PYTHON=str(E / "simengine/bin/python"),
    ALGENGINE_PYTHON=str(E / "algengine/bin/python"),
    AGENT_PYTHON=sys.executable,
    WORLDENGINE_LAUNCH_PYTHON=sys.executable,
    PYTHONDONTWRITEBYTECODE="1",
    PYTHONHASHSEED="0",
    TORCH_EXTENSIONS_DIR=str(D / "torch"),
)
assert (
    g in ("A", "B", "C") and not (d / (g + ".render")).exists()
), "Use a fresh NEXUS_RUN directory"
os.environ["NEXUS_RENDER_TRACE"] = str(d / (g + ".render"))
sys.path.insert(0, str(A))
from tools.tool06_policy_runner.real import run

req = dict(
    scenario_data_folder_path=str(d),
    scenario_pkl_file_name=("A" if g == "C" else g) + ".pkl",
    asset_folder_path=str(Path(r["asset_path"]).parent),
    num_history=4,
    max_frame_per_scene=12,
    num_future=8,
    visualize_video=False,
    visualize_BEV=False,
    react_type="NR",
    agent_policy="trajectory_policy",
    agent_navigation="trajectory_navigation",
    timeout=600,
)
os.environ.pop("NEXUS_IDM_IDS", None)
if g == "C":
    os.environ["NEXUS_IDM_IDS"] = ",".join(
        k
        for k, v in json.load(open(d / "roles.json")).items()
        if v["control"] == "Nexus"
    )
print(req, flush=True)
res = run(req)
print(str(res)[:1500])
(d / (g + ".json")).write_text(json.dumps(res, default=str, indent=2))
assert res["status"] == "success" and res["result"]["reports"][0][0]["succeeded"]
