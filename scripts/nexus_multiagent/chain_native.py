from closed_loop import *

setup()
from tools.tool06_policy_runner.real import run

g = sys.argv[1]
d = D / "chain"
z = json.loads((d / "config.json").read_text())
assert g in ("nx", "idm")
for key in (
    "ADAGENT_BACKGROUND_POLICY",
    "NEXUS_IDM_IDS",
    "NEXUS_PROTECT",
    "NEXUS_LIVE_DIR",
):
    os.environ.pop(key, None)
if g == "nx":
    os.environ["NEXUS_LIVE_DIR"] = str(d)
    os.environ["NEXUS_PROTECT"] = ",".join(z["keys"])
    assert not (d / "live.jsonl").exists()
else:
    events = [json.loads(l) for l in (d / "live.jsonl").read_text().splitlines()]
    assert len(events) == 15 and events[3]["commands"]
    os.environ["NEXUS_IDM_IDS"] = ",".join(sorted(events[3]["commands"]))
req = dict(
    scenario_data_folder_path=str(d),
    scenario_pkl_file_name="scene.pkl",
    asset_folder_path=str(Path(z["asset_path"]).parent),
    num_history=4,
    max_frame_per_scene=16,
    num_future=12,
    visualize_video=False,
    visualize_BEV=False,
    react_type="NR",
    agent_policy="nexus_policy" if g == "nx" else "trajectory_policy",
    agent_navigation="trajectory_navigation",
    timeout=900,
    with_dense_reward_manager=False,
    collision_target_track=z["keys"][0],
)
res = run(req)
(d / (g + ".json")).write_text(json.dumps(res, default=str, indent=2))
print(res["status"], str(res.get("error"))[:480])
assert res["status"] == "success" and res["result"]["reports"][0][0]["succeeded"]
