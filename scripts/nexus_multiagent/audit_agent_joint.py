"""Validate native Nexus commands against actual simulated states and ADAgent results."""

from closed_loop import A, E, Path, json, sys
import subprocess, pickle
import numpy as np


def read(p):
    return json.loads(Path(p).read_text())


def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def verify(p6, p7, folder=None):
    six = read(p6)
    seven = read(p7)
    assert six["status"] == seven["status"] == "success"
    r = six["result"]
    assert r["reports"][0][0]["succeeded"]
    c = r["collision_report"]
    target = c["target_track"]
    assert target
    states = lines(Path(c["states_path"]))
    source = (
        read(p7.with_name("input.json"))["scenario_pkl"]
        if folder is None
        else read(folder / "source.json")["scene"]
    )
    with open(source, "rb") as stream:
        scene = next(iter(pickle.load(stream).values()))
    expired = []
    if folder is None:
        matches = list(Path(r["run_dir"]).rglob("live.jsonl"))
        assert len(matches) == 1, matches
        folder = matches[0].parent
    events = lines(folder / "live.jsonl")
    assert len(events) == len(states) - 1
    predictions = [
        json.loads(x)
        for x in (folder / "nexus.log").read_text(errors="replace").splitlines()
        if x.startswith('{"worker": "joint_v1"')
    ]
    bystep = {d["step"]: d for d in predictions}
    assert (
        sorted(bystep) == [x["step"] for x in events if "latency" in x] and predictions
    )
    first = events[min(bystep)]
    ids = set(first["commands"])
    assert ids
    assert all(first["roles"][k]["role"] == "background" for k in ids)
    assert target in first["protected"]
    checks = 0
    rc = 0
    render = {}
    if (folder / "render.jsonl").exists():
        for t, k, ok, pose in lines(folder / "render.jsonl"):
            if ok:
                render.setdefault(k, []).append(pose[:2])
    for i, x in enumerate(events):
        assert x["step"] == i and not (
            set(x["commands"]) & ({"ego", target} | set(x["protected"]))
        )
        for k, cmd in x["commands"].items():
            assert k in ids
            t = max(t for t in bystep if t <= i)
            d = bystep[t]
            assert k in d["slots"] and len(d["raw"][k]) == 16 and d["history"] <= 5
            np.testing.assert_allclose(cmd, d["commands"][k][i - t], rtol=0, atol=1e-7)
            if k not in states[i + 1]["actors"]:
                assert not scene["object_track"][k]["state"]["valid"][i + 1]
                expired.append([k, i + 1])
                continue
            np.testing.assert_allclose(
                cmd[:2], states[i + 1]["actors"][k]["box"][:2], rtol=0, atol=1e-4
            )
            checks += 1
    for k in ids:
        if k in render:
            positions = [s["actors"][k]["box"][:2] for s in states if k in s["actors"]]
            np.testing.assert_allclose(
                np.diff(positions, axis=0), np.diff(render[k], axis=0), atol=1e-4
            )
            rc += 1
    assert checks
    gate = None
    if p6.name == "output.json":
        code = "from common.scene_pool import audit_run_for_finish;import sys,json;print(json.dumps(audit_run_for_finish(sys.argv[1],policy_result_ref=sys.argv[2]),default=str))"
        gate = json.loads(
            subprocess.check_output(
                [
                    str(E / "agent/.venv/bin/python"),
                    "-c",
                    code,
                    str(p6.parents[2]),
                    str(p6),
                ],
                cwd=A,
                text=True,
            ).splitlines()[-1]
        )
    return dict(
        expired=expired,
        path=str(folder),
        tool06=str(p6),
        tool07=str(p7),
        scene=r["reports"][0][0]["scenario_name"],
        target=target,
        protected=first["protected"],
        ids=sorted(ids),
        checks=checks,
        render_checked=rc,
        steps=sorted(bystep),
        inference_s=[e["latency"] for e in events if "latency" in e],
        collision=c["any_collision_detected"],
        attack_contact=c["target_collision_detected"],
        pdm=seven["result"]["scene_results"][0]["pdm_score"],
        failure=seven["result"]["is_failure_case"],
        scores=r.get("pdm_subscores"),
        finish=gate,
    )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    if (path / "tools").is_dir():
        paths = sorted((path / "tools").glob("step_*/output.json"))
        p7 = next(
            p
            for p in reversed(paths)
            if "failure_case_filter" in str(p) and read(p)["status"] == "success"
        )
        ref = read(p7.with_name("input.json"))
        p6 = next(
            p
            for p in reversed(paths)
            if "policy_runner" in str(p)
            and read(p)["status"] == "success"
            and (str(p) in str(ref) or str(read(p)["result"]["result_dir"]) in str(ref))
        )
        r = verify(p6, p7)
        r["tools"] = {p.parent.name: read(p)["status"] for p in paths}
    else:
        r = verify(path / "tool06.json", path / "tool07.json", path)
    dst.write_text(json.dumps(r, default=str, indent=2))
    print(
        {
            k: v
            for k, v in r.items()
            if k
            in [
                "scene",
                "target",
                "ids",
                "steps",
                "checks",
                "render_checked",
                "pdm",
                "failure",
                "collision",
            ]
        }
    )
