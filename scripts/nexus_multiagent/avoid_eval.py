"""Paired trajectory swap is strictly a post-run diagnostic."""

from avoid_trial import root, target, base
from audit import Polygon, corners
import numpy as np, json, pickle, sys, hashlib


def rows(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def get(p):
    return json.loads(p.read_text())


def series(fs, k):
    return np.array([x[k]["box"] for x in fs])


def geometry(e, b):
    def sample(z, u):
        a, c = z[:-1], z[1:]
        d = c - a
        d[:, 4] = np.angle(np.exp(1j * d[:, 4]))
        return (a[:, None, :] + u[None, :, None] * d[:, None, :]).reshape(-1, 5)

    u = np.linspace(0, 1, 11)
    distances = []
    overlap = []
    for x, y in zip(sample(e, u), sample(b, u)):
        a = Polygon(corners(x))
        c = Polygon(corners(y))
        distances.append(a.distance(c))
        overlap.append(a.intersection(c).area)
    return dict(
        gap=min(distances),
        overlap=max(overlap),
        first=next(
            (
                round((i // 11 + i % 11 / 10) * 0.5, 2)
                for i, v in enumerate(overlap)
                if v > 0.01
            ),
            None,
        ),
    )


def load(name):
    d = root / name
    six = get(d / "tool06.json")
    assert six["status"] == "success"
    r = six["result"]
    c = r["collision_report"]
    assert c["target_track"] == target
    states = [v["actors"] for v in rows(__import__("pathlib").Path(c["states_path"]))]
    attack = series(states, target)
    src = get(d.parent / "source.json")
    assert hashlib.sha256(base.read_bytes()).hexdigest() == src["sha256"]
    a = next(iter(pickle.load(open(d.parent / "scene.pkl", "rb")).values()))
    np.testing.assert_allclose(
        attack[:, :2],
        a["object_track"][target]["state"]["position"][: len(attack), :2],
        rtol=0,
        atol=1e-4,
    )
    tokens = [target] + [
        v["render_token"]
        for v in a["metadata"]["native_export"]["added_vehicle_assets"]
        if v["track_id"] == target
    ]
    poses = np.array(
        [v[:2] for t, k, ok, v in rows(d / "render.jsonl") if ok and k in tokens]
    )
    rendered = len(poses) == len(attack) and np.allclose(
        np.diff(poses, axis=0), np.diff(attack[:, :2], axis=0), rtol=0, atol=1e-4
    )
    ids = []
    commands = 0
    if (d / "live.jsonl").exists():
        events = rows(d / "live.jsonl")
        ids = sorted(events[3]["commands"])
        assert ids and target not in ids and "ego" not in ids
        for i, x in enumerate(events):
            for k, v in x["commands"].items():
                if k in states[i + 1]:
                    np.testing.assert_allclose(
                        v[:2], states[i + 1][k]["box"][:2], rtol=0, atol=1e-4
                    )
                    commands += 1
    seven = get(d / "tool07.json")
    assert seven["status"] == "success"
    return states, dict(
        rendered=bool(rendered),
        render_count=len(poses),
        ids=ids,
        commands=commands,
        pdm=seven["result"]["scene_results"][0]["pdm_score"],
        collision=c["any_collision_detected"],
        first=c["first_collision"],
        actual=geometry(series(states, "ego"), attack),
    )


def evaluate(basecase, case):
    f, ref = load(basecase)
    g, r = load(case)
    e = series(f, "ego")
    v = series(g, "ego")
    assert len(f) == len(g)
    for x, y in zip(f[:4], g[:4]):
        assert x.keys() == y.keys()
        for k in x:
            np.testing.assert_allclose(x[k]["box"], y[k]["box"], rtol=0, atol=1e-4)
    if r["ids"]:
        assert ref["ids"] == r["ids"]
    r["counterfactual"] = geometry(e, series(g, target))
    r["baseline"] = basecase
    r["ego_delta_m"] = np.linalg.norm(e[:, :2] - v[:, :2], axis=1).round(4).tolist()
    r["delta_by_id"] = {
        k: [
            (
                round(
                    float(
                        np.linalg.norm(np.subtract(x[k]["box"][:2], y[k]["box"][:2]))
                    ),
                    4,
                )
                if k in x and k in y
                else None
            )
            for x, y in zip(f, g)
        ]
        for k in r["ids"]
    }
    active = r["ids"] or get(root / case.split("/")[0] / "16_nx/eval.json")["ids"]
    if case.endswith("_idm"):
        log = get(root / case / "tool06.json")["result"]["run_dir"]
        from pathlib import Path

        actual = {
            x.split()[-1]
            for x in (Path(log) / "logs/simulation.log").read_text().splitlines()
            if "Scoped IDM " in x
        }
        assert actual == set(active)
    if case.endswith("_arc"):
        logs = [
            json.loads(l)
            for l in (root / case / "nexus.log").read_text().splitlines()
            if l.startswith('{"worker"')
        ]
        assert len(logs) == 6 and all(z["kinematic"] for z in logs)
    end = r["first"]["step"] if r["first"] else len(g)
    r["precontact_end_exclusive"] = end
    r["max_delta_before_contact"] = max(r["ego_delta_m"][:end])
    r["precontact_bg_delta"] = (
        max(
            [x for vs in r["delta_by_id"].values() for x in vs[4:end] if x is not None]
            or [0]
        )
        if r["ids"]
        else None
    )
    slips = []
    gaps = []
    contacts = set()
    from itertools import combinations

    for j in range(4, min(end + 1, len(g))):
        for k in active:
            if k not in g[j] or k not in g[j - 1]:
                continue
            a, b = [np.asarray(g[t][k]["box"]) for t in (j - 1, j)]
            h = a[4] + 0.5 * np.angle(np.exp(1j * (b[4] - a[4])))
            dv = 2 * (b[:2] - a[:2])
            if j < end:
                slips.append(abs(dv @ [-np.sin(h), np.cos(h)]))
            gaps.append(Polygon(corners(b)).distance(Polygon(corners(v[j]))))
        for k, l in combinations(g[j], 2):
            if "ego" in [k, l] or not set(active).intersection([k, l]):
                continue
            a, b = g[j][k]["box"], g[j][l]["box"]
            if (
                np.linalg.norm(np.subtract(a[:2], b[:2])) < 12
                and Polygon(corners(a)).intersection(Polygon(corners(b))).area > 0.01
            ):
                contacts.add(tuple(sorted([k, l])))
    r.update(
        max_slip_mps=max(slips), min_bg_gap=min(gaps), bg_contacts=sorted(contacts)
    )
    r["screen_pass"] = bool(
        r["rendered"]
        and not r["collision"]
        and not ref["collision"]
        and r["actual"]["gap"] > 0.1
        and r["counterfactual"]["overlap"] > 0.01
        and max(r["ego_delta_m"]) > 0.2
    )
    (root / case / "eval.json").write_text(json.dumps(r, indent=2))
    print(case, {k: v for k, v in r.items() if k not in ["ids", "delta_by_id"]})


if __name__ == "__main__":
    for arg in sys.argv[2:]:
        evaluate(sys.argv[1], arg)
