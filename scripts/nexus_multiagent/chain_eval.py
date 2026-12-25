from chain_scan import K, np, Path, json, pickle, H
from audit import corners, Polygon
from itertools import combinations

OUT = H / "report/nexus_multiagent/chain"
import os

if os.environ.get("NEXUS_RUN"):
    OUT = OUT / os.environ["NEXUS_RUN"]
OUT.mkdir(exist_ok=True, parents=True)


def load(p):
    return json.loads(p.read_text())


def paired(seed):
    d = load(K / f"option{seed}.json")
    g = load(K / f"guided{seed}.json")
    assert d["ids"] == g["ids"]
    return {**d, **g}


def interpolate(a, b, u):
    r = {}
    for k, x in a.items():
        if k not in b:
            if u == 0:
                r[k] = np.array(x)
            continue
        delta = np.array(b[k]) - x
        delta[2] = np.angle(np.exp(1j * delta[2]))
        r[k] = x + u * delta
    return r


def box(v):
    return Polygon(corners(np.asarray(v)[[0, 1, 5, 6, 2]]))


def check(d, mode):
    a, b, c, f = d["ids"]
    frames = d[mode]["frames"]
    assert len(frames) == 20
    hits = {}
    dist = 1e6
    for l in range(81):
        t = 3 + l // 5
        q = interpolate(frames[t], frames[min(t + 1, 19)], l % 5 / 5)
        shapes = {k: box(v) for k, v in q.items()}
        dist = min(dist, shapes[b].distance(shapes["ego"]))
        for k in [a, b, c, f, "ego"]:
            for j in q:
                if j == k or np.linalg.norm(q[k][:2] - q[j][:2]) > 9:
                    continue
                if shapes[k].intersection(shapes[j]).area > 0.01:
                    hits.setdefault("/".join(sorted([k, j])), l / 10)
    y = np.array([r[b][1] for r in frames[3:]])
    first = next((i * 0.5 for i, v in enumerate(y) if v > 5.1), None)
    speed = np.array([r[b][3:5] for r in frames[3:]])
    return dict(
        trigger=d[mode]["on"],
        first_cross_s=first,
        end_y=float(y[-1]),
        end_x=frames[-1][b][0],
        min_clearance_m=dist,
        first_hit=min(hits.values(), default=None),
        hits=hits,
        focus_hit=min(
            (
                t
                for pair, t in hits.items()
                if any(k in pair.split("/") for k in ["ego", a, b])
            ),
            default=None,
        ),
        settled=bool(np.all((y[-3:] > 5.1) & (y[-3:] < 8.4))),
        max_accel=float(np.linalg.norm(np.diff(speed, axis=0) * 2, axis=1).max()),
    )


def native():
    a = next(iter(pickle.load(open(K / "scene.pkl", "rb")).values()))
    s = a["object_track"]["ego"]["state"]
    o = s["position"][3, :2]
    h = s["heading"][3]
    R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
    key = "2bffa3ebdb7750c9"
    data = {
        "reference": (
            (a["object_track"][key]["state"]["position"][3:16, :2] - o) @ R
        ).tolist()
    }
    ev = [json.loads(l) for l in (K / "live.jsonl").read_text().splitlines()]
    for g in ("nx", "idm"):
        r = load(K / (g + ".json"))["result"]
        fs = [
            json.loads(l)["actors"]
            for l in Path(r["collision_report"]["states_path"]).read_text().splitlines()
        ]
        if g == "nx":
            for t in range(4, 16):
                np.testing.assert_allclose(
                    fs[t][key]["box"][:2], ev[t - 1]["commands"][key][:2], atol=1e-5
                )
        else:
            assert (
                "Scoped IDM " + key
                in (
                    Path(r["result_dir"]).parents[1] / "logs/simulation.log"
                ).read_text()
            )
        data[g] = ((np.array([x[key]["box"][:2] for x in fs[3:]]) - o) @ R).tolist()
    return data


if __name__ == "__main__":
    rows = []
    for seed in range(8):
        d = paired(seed)
        a, b, c, f = d["ids"]
        for j in range(20):
            for mode in ["option", "shield", "guided"]:
                for k in ["ego", a]:
                    np.testing.assert_allclose(
                        d[mode]["frames"][j][k], d["change"]["frames"][j][k]
                    )
            if j <= 11:
                np.testing.assert_allclose(
                    d["guided"]["frames"][j][b], d["shield"]["frames"][j][b], atol=1e-4
                )
        rows.append(
            {
                mode: check(d, mode)
                for mode in ["stay", "change", "option", "shield", "guided"]
            }
        )
    (OUT / "metrics.json").write_text(
        json.dumps(dict(native=native(), trials=rows), indent=2)
    )
    for g in rows[0]:
        ms = [r[g] for r in rows]
        print(
            g,
            "overlap",
            sum(m["first_hit"] != None for m in ms),
            "focus",
            sum(m["focus_hit"] != None for m in ms),
            "settled",
            sum(m["settled"] and m["first_hit"] == None for m in ms),
            np.round([m["end_y"] for m in ms], 1),
            round(max(m["max_accel"] for m in ms), 2),
        )


def trigger_data(seed):
    d = load(K / f"trigger{seed}.json")
    d["held"] = load(K / f"held{seed}.json")
    return d


def trigger_summary():
    trials = {}
    for seed in range(8, 16):
        d = trigger_data(seed)
        a, b, c, f = d["ids"]
        for t in range(20):
            np.testing.assert_allclose(
                d["held"]["frames"][t][a], d["cut"]["frames"][t][a]
            )
            np.testing.assert_allclose(
                d["held"]["frames"][t]["ego"], d["no_cut"]["frames"][t]["ego"]
            )
            if t <= 9:
                for k in ["ego", a, b, c, f]:
                    np.testing.assert_allclose(
                        d["held"]["frames"][t][k], d["cut"]["frames"][t][k], atol=1e-5
                    )
        stats = {}
        for g in ["no_cut", "held", "cut"]:
            m = check(d, g)
            m["ego_change"] = d[g]["ego_change"]
            m["inside_at_end"] = bool(
                box(np.asarray(d[g]["frames"][-1][b])).bounds[1] > 5.1
                and box(np.asarray(d[g]["frames"][-1][b])).bounds[3] < 8.4
            )
            stats[g] = m
        trials[seed] = stats
    for g in stats:
        q = [s[g] for s in trials.values()]
        print(
            g,
            "ego,trigger,cross,settled,clean,fully inside,any hit,focus hit",
            sum(m["ego_change"] for m in q),
            sum(m["trigger"] is not None for m in q),
            sum(m["first_cross_s"] is not None for m in q),
            sum(m["settled"] for m in q),
            sum(m["settled"] and m["first_hit"] == None for m in q),
            sum(m["inside_at_end"] and m["first_hit"] == None for m in q),
            sum(m["first_hit"] != None for m in q),
            sum(m["focus_hit"] != None for m in q),
        )
    (OUT / "trigger_metrics.json").write_text(json.dumps(trials, indent=2))


if __name__ == "__main__":
    trigger_summary()
