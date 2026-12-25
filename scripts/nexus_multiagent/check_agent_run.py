"""Verify a real ADAgent rollout including resumed tool outputs."""

from verify_live import Path, sys, get, lines, np, json, audit_run_for_finish, D


def check(run, policy):
    result = get(policy)["result"]
    collision = result["collision_report"]
    target = collision["target_track"]
    assert target
    root = Path(result["result_dir"])
    files = list(root.parent.parent.rglob("live.jsonl"))
    assert len(files) == 1, files
    trace = lines(files[0])
    states = {s["step"]: s["actors"] for s in lines(Path(collision["states_path"]))}
    assert len(trace) + 1 == len(states)
    seen = set()
    verified = 0
    ids = set()
    latency = []
    for t, event in enumerate(trace):
        assert t == event["step"] and target in event["protected"]
        if "latency" in event:
            latency.append(event["latency"])
            if len(latency) == 1:
                ids = set(event["commands"])
                assert all(event["roles"][k]["role"] == "background" for k in ids)
        for k, v in event["commands"].items():
            assert k in ids and k not in {"ego", target}
            if k in states[t + 1]:
                np.testing.assert_allclose(
                    states[t + 1][k]["box"][:2], v[:2], rtol=0, atol=1e-4
                )
                verified += 1
                seen.add(k)
    assert verified and any(target in f for f in states.values())
    gate = audit_run_for_finish(run, policy_result_ref=str(policy))
    return dict(
        source=str(policy),
        trace=str(files[0]),
        target=target,
        ids=sorted(seen),
        verified=verified,
        latency=latency,
        gate=gate,
    )


if __name__ == "__main__":
    run = Path(sys.argv[1]).resolve()
    folders = [Path(p).resolve() for p in sys.argv[2:]] + [run]
    outputs = [
        p
        for d in folders
        for p in sorted(d.glob("tools/*/output.json"))
        if get(p)["status"] == "success"
    ]
    required = "failure_analyzer scene_instance_generator video_retriever edit_planner attack_vehicle_editor policy_runner failure_case_filter".split()
    passed = {
        name: [str(p) for p in outputs if p.parent.name.endswith("_" + name)]
        for name in required
    }
    reports = [
        check(run, Path(p))
        for p in passed["policy_runner"]
        if get(Path(p))["result"].get("collision_report", {}).get("target_track")
    ]
    dest = D / "live" / (run.name + ".json")
    dest.write_text(
        json.dumps(dict(tools=passed, reports=reports), indent=2, default=str)
    )
    print(
        dest,
        [k for k, v in passed.items() if not v],
        [(len(r["ids"]), r["verified"], r["gate"]["passed"]) for r in reports],
    )
    assert all(passed.values()) and reports
