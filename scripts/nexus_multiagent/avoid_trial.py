"""Tool05 derived study. Only the scripted attack track changes."""

from closed_loop import *
import hashlib

root = D / "avoidance_v1"
root.mkdir(exist_ok=True)
ref = (
    A
    / "logs/run_20261217_054710_451014/tools/step_04_attack_vehicle_editor/output.json"
)
r = json.loads(ref.read_text())["result"]
src = r["simulation_input"]
target = r["target_track"]
base = Path(src["scenario_data_folder_path"]) / src["scenario_pkl_file_name"]


def prepare(later=False):
    import pickle, numpy as np

    data = base.read_bytes()
    for name, end in [("stay", -3.55), ("edge", -2.35), ("cut", -0.85)]:
        if later:
            name = "late_" + name
        folder = root / name
        folder.mkdir(exist_ok=True)
        raw = pickle.loads(data)
        a = next(iter(raw.values()))
        s = a["object_track"][target]["state"]
        t = (np.arange(len(s["valid"])) - 3) * 0.5
        u = np.clip((t - (1 if later else 0)) / 3, 0, 1)
        # Same history and longitudinal motion. Only the lateral endpoint varies.
        x = -3.55 + (end + 3.55) * u**3 * (10 - 15 * u + 6 * u * u)
        vx = (end + 3.55) * 10 * u**2 * (1 - u) ** 2
        dt = np.clip(t - 4, 0, 2)
        y = 18.4 + 3.25 * np.minimum(t, 4) + 3.25 * dt - 0.8125 * dt**2
        vy = 3.25 - 1.625 * dt
        if later:
            ramp = np.clip(t, 0, 1)
            coast = np.clip(t - 1, 0, 1.75)
            brake = np.clip(t - 2.75, 0, 2.5)
            y = (
                18.4
                + 3.25 * np.minimum(t, 0)
                + 3.25 * ramp
                + ramp**2
                + 5.25 * (coast + brake)
                - 1.05 * brake**2
            )
            vy = 3.25 + 2 * ramp - 2.1 * brake
        s["position"][:, :2] = np.c_[x, y]
        s["velocity"][:] = np.c_[vx, vy]
        s["heading"][:] = np.arctan2(vy, vx)
        s["heading"][vy == 0] = np.pi / 2
        a["metadata"]["native_export"]["physical_execution_certified"] = False
        path = folder / "scene.pkl"
        assert not path.exists()
        path.write_bytes(pickle.dumps(raw, 4))
        (folder / "source.json").write_text(
            json.dumps(
                dict(
                    source=str(base),
                    sha256=hashlib.sha256(data).hexdigest(),
                    target=target,
                    end=end,
                )
            )
        )


def evaluate(name, frames, mode):
    setup()
    from tools.tool06_policy_runner.real import run
    from tools.tool07_failure_case_filter.real import run as check

    d = root / name
    dest = d / f"{frames}_{mode}"
    dest.mkdir()
    os.environ.pop("ADAGENT_BACKGROUND_POLICY", None)
    os.environ.pop("NEXUS_IDM_IDS", None)
    os.environ.update(
        NEXUS_LIVE_DIR=str(dest),
        NEXUS_RENDER_TRACE=str(dest / "render.jsonl"),
        NEXUS_JOINT_OPT="1",
    )
    os.environ["NEXUS_KINEMATIC"] = "1" if mode == "arc" else "0"
    if mode == "idm":
        live = (d / f"{frames}_nx" / "live.jsonl").read_text().splitlines()
        os.environ["NEXUS_IDM_IDS"] = ",".join(sorted(json.loads(live[3])["commands"]))
    req = dict(
        scenario_data_folder_path=str(d),
        scenario_pkl_file_name="scene.pkl",
        asset_folder_path=src["asset_folder_path"],
        num_history=4,
        max_frame_per_scene=frames,
        num_future=frames - 4,
        visualize_video=False,
        visualize_BEV=False,
        react_type="NR",
        agent_policy="nexus_policy" if mode in ("nx", "arc") else "trajectory_policy",
        agent_navigation="trajectory_navigation",
        timeout=1200,
        with_dense_reward_manager=False,
        collision_target_track=target,
    )
    res = run(req)
    (dest / "tool06.json").write_text(json.dumps(res, default=str, indent=2))
    print(name, res["status"], flush=True)
    assert res["status"] == "success" and res["result"]["reports"][0][0]["succeeded"]
    z = check(
        dict(
            result_dir=res["result"]["result_dir"],
            scenario_pkl=str(d / "scene.pkl"),
            python=str(E / "simengine/bin/python"),
        )
    )
    (dest / "tool07.json").write_text(json.dumps(z, default=str, indent=2))
    assert z["status"] == "success"


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare("later" in sys.argv)
    else:
        evaluate(sys.argv[1], int(sys.argv[2]), sys.argv[3])
