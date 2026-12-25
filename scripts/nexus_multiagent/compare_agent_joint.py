"""Compare matched Tool06/07 native episodes with identical edited traffic."""

from pathlib import Path
import numpy as np, json, sys
from audit import corners, Polygon
from itertools import combinations
from scene import D


def read(p):
    return json.loads(Path(p).read_text())


def load(six, seven):
    d = read(six)
    e = read(seven)
    assert d["status"] == e["status"] == "success"
    r = d["result"]
    assert r["reports"][0][0]["succeeded"]
    c = r["collision_report"]
    fs = [
        json.loads(s)["actors"] for s in Path(c["states_path"]).read_text().splitlines()
    ]
    return fs, dict(
        scene=r["reports"][0][0]["scenario_name"],
        attack=c["target_track"],
        collision=c["any_collision_detected"],
        target_hit=c["target_collision_detected"],
        time=c["first_target_collision_time_s"],
        pdm=e["result"]["scene_results"][0]["pdm_score"],
        failure=e["result"]["is_failure_case"],
        scores=r["pdm_subscores"]["scenes"][r["reports"][0][0]["scenario_name"]],
        run_dir=r["run_dir"],
    )


def compare(report, tag):
    v = read(report)
    ids = set(v["ids"])
    target = v["target"]
    data = {"joint": load(v["tool06"], v["tool07"])}
    for mode in ["log", "idm"]:
        d = D / "live" / f"{tag}_{mode}"
        data[mode] = load(d / "tool06.json", d / "tool07.json")
    ref = data["joint"][0]
    assert len(ref) == 16
    result = {}
    for mode, (fs, r) in data.items():
        assert (
            len(fs) == len(ref) and r["scene"] == v["scene"] and r["attack"] == target
        )
        deviations = []
        protected = []
        contacts = set()
        travel = {k: 0.0 for k in ids}
        for t, (x, y) in enumerate(zip(fs, ref)):
            assert set(x) == set(y), (t, set(x) ^ set(y))
            for k in x:
                box = np.array(x[k]["box"])
                if t < 4 or (k not in ids and k != "ego"):
                    np.testing.assert_allclose(box, y[k]["box"], rtol=0, atol=0.0001)
                if k in ids and t >= 4:
                    deviations.append(np.linalg.norm(box[:2] - y[k]["box"][:2]))
                    if k in fs[t - 1]:
                        travel[k] += np.linalg.norm(box[:2] - fs[t - 1][k]["box"][:2])
            for i, j in combinations(x, 2):
                if not ids.intersection((i, j)):
                    continue
                a, b = x[i]["box"], x[j]["box"]
                if (
                    np.linalg.norm(np.subtract(a[:2], b[:2]))
                    > (np.linalg.norm(a[2:4]) + np.linalg.norm(b[2:4])) / 2
                ):
                    continue
                if (
                    Polygon(corners(a)).intersection(Polygon(corners(b))).area > 0.01
                    and t >= 4
                ):
                    contacts.add(tuple(sorted((i, j))))
        r.update(
            selected_contacts=sorted(contacts),
            mean_difference_vs_joint_m=float(np.mean(deviations)),
            max_difference_vs_joint_m=float(max(deviations)),
            total_selected_distance_m=float(sum(travel.values())),
            positions=len(deviations),
        )
        result[mode] = r
        print(
            mode,
            r["pdm"],
            r["time"],
            r["scores"].get("no_at_fault_collisions"),
            r["scores"].get("drivable_area_compliance"),
            len(contacts),
            r["mean_difference_vs_joint_m"],
        )
    (report.parent / "comparison.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    compare(Path(sys.argv[1]), sys.argv[2])
