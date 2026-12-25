"""Audit archived Tool01-05 provenance, actual control and native Tool06-07 outputs."""

from closed_loop import *
import numpy as np, statistics

setup()
from common.scene_pool import audit_run_for_finish


def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def get(p):
    return json.loads(p.read_text())


def audit(d, baseline="log1", idm="idm1"):
    src = get(d / "source.json")
    p = Path(src["path"])
    attack = src["target"]
    provenance = {}
    for f in sorted(p.parents[1].glob("step_0[0123]*/output.json")) + [p]:
        raw = get(f)
        assert raw["status"] == "success"
        provenance[f.parent.name] = str(f)
    assert len(provenance) == 5

    def states(folder):
        res = get(folder / "tool06.json")["result"]
        return lines(Path(res["collision_report"]["states_path"]))

    a = states(d.parent / baseline)
    b = states(d)
    assert len(a) == len(b) == 16
    live = lines(d / "live.jsonl")
    assert len(live) == 15
    replans = [x for x in live if "latency" in x]
    assert [x["step"] for x in replans] == [3, 5, 7, 9, 11, 13]
    ids = set(live[3]["commands"])
    assert ids and attack not in ids and "ego" not in ids
    assert all(live[3]["roles"][k]["role"] == "background" for k in ids)
    assert all(attack in z["protected"] for z in live)
    n = 0
    actual = {}
    render = {}
    for t, k, ok, pose in lines(d / "render.jsonl"):
        if ok:
            render.setdefault(k, []).append(pose[:2])
    for k in ids:
        actual[k] = []
    for t, (x, y) in enumerate(zip(a, b)):
        assert x["step"] == y["step"] == t
        assert set(x["actors"]) == set(y["actors"])
        for k, actor in y["actors"].items():
            if t < 4 or k not in ids | {"ego"}:
                np.testing.assert_allclose(
                    actor["box"], x["actors"][k]["box"], atol=1e-5
                )
            if k in ids:
                actual[k].append(actor["box"][:2])
        if t == 0:
            continue
        for k, c in live[t - 1]["commands"].items():
            assert k in ids
            if k in y["actors"]:
                np.testing.assert_allclose(c[:2], y["actors"][k]["box"][:2], atol=1e-5)
                n += 1
    for k in ids:
        np.testing.assert_allclose(
            np.diff(render[k], axis=0), np.diff(actual[k], axis=0), atol=1e-4
        )
    assert n > 0
    results = {}
    for name in [baseline, d.name, idm]:
        z = d.parent / name
        if not (z / "tool07.json").exists():
            continue
        six = get(z / "tool06.json")
        seven = get(z / "tool07.json")
        assert six["status"] == seven["status"] == "success"
        r = six["result"]["collision_report"]
        assert r["target_track"] == attack
        results[name] = dict(
            pdm=seven["result"]["scene_results"][0]["pdm_score"],
            failure=seven["result"]["is_failure_case"],
            contact=r["any_collision_detected"],
            attack_contact=r["target_collision_detected"],
        )
    # Reconstruct only the reference edge consumed by the official finish audit.
    link = d / "audit" / "step_06_policy_runner"
    link.mkdir(exist_ok=True, parents=True)
    (link / "input.json").write_text(json.dumps({"attack_result": str(p)}))
    (link / "output.json").write_text((d / "tool06.json").read_text())
    gate = audit_run_for_finish(
        p.parents[2], policy_result_ref=str(link / "output.json")
    )
    report = dict(
        archived=provenance,
        attack=attack,
        ids=sorted(ids),
        commands_verified=n,
        counts=[len(x["commands"]) for x in live],
        latency_s=[x["latency"] for x in replans],
        results=results,
        finish_audit=gate,
    )
    (d / "verification.json").write_text(json.dumps(report, indent=2, default=str))
    print(
        n,
        report["counts"],
        report["latency_s"],
        results,
        gate["passed"],
        gate["reasons"],
    )


if __name__ == "__main__":
    audit(D / "live" / sys.argv[1], *sys.argv[2:])
