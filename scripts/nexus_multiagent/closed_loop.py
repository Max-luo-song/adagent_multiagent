"""Resume from a real Tool05 result, run native Tool06 and Tool07."""

from scene import H, D, Path, json, sys, os

A = H / "adagent"
E = H / "adagent/environments"
C = A / "mcp_servers/worldengine/core"


def setup():
    os.environ.update(
        WORLDENGINE_ROOT=str(C),
        PYTHONPATH=str(A),
        SIMENGINE_PYTHON=str(E / "simengine/bin/python"),
        ALGENGINE_PYTHON=str(E / "algengine/bin/python"),
        AGENT_PYTHON=sys.executable,
        WORLDENGINE_LAUNCH_PYTHON=sys.executable,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="0",
        TORCH_EXTENSIONS_DIR=str(D / "torch"),
        WORLDENGINE_GSPLAT_EXTENSION=str(
            E.parent
            / "mcp_servers/scene_editing/runtime/case1_reliability_fix01/prebuilt-gsplat/gsplat_cuda.so"
        ),
    )
    sys.path.insert(0, str(A))


def run():
    setup()
    from tools.tool06_policy_runner.real import run as evaluate
    from tools.tool07_failure_case_filter.real import run as check

    src = Path(sys.argv[1])
    policy = sys.argv[2]
    dest = D / "live" / sys.argv[3]
    dest.mkdir()
    raw = json.loads(src.read_text())
    assert raw["status"] == "success"
    attack = raw["result"]
    s = attack["simulation_input"]
    assert attack["target_track"]
    scenario = Path(s["scenario_data_folder_path"]) / s["scenario_pkl_file_name"]
    (dest / "source.json").write_text(
        json.dumps(
            dict(path=str(src), target=attack["target_track"], scene=str(scenario))
        )
    )
    os.environ["NEXUS_RENDER_TRACE"] = str(dest / "render.jsonl")
    os.environ["NEXUS_LIVE_DIR"] = str(dest)
    req = dict(
        attack_result=attack,
        agent_policy=policy,
        agent_navigation="trajectory_navigation",
        react_type="NR",
        num_history=4,
        max_frame_per_scene=16,
        num_future=12,
        visualize_video=False,
        visualize_BEV=False,
        timeout=900,
    )
    if os.getenv("NEXUS_EVAL_ONLY") == "1":
        req["with_dense_reward_manager"] = False
    res = evaluate(req)
    (dest / "tool06.json").write_text(json.dumps(res, default=str, indent=2))
    print("06", res["status"], flush=True)
    assert res["status"] == "success" and res["result"]["reports"][0][0]["succeeded"]
    r = check(
        dict(
            result_dir=res["result"]["result_dir"],
            scenario_pkl=str(scenario),
            python=str(E / "simengine/bin/python"),
        )
    )
    (dest / "tool07.json").write_text(json.dumps(r, default=str, indent=2))
    print("07", r["status"])
    assert r["status"] == "success"


if __name__ == "__main__":
    run()
