"""Verify native inputs, command alignment and matched baseline. Only post-hoc reads."""

from scene import D, H, json, Path, RUN
from audit import np, Polygon, corners
from itertools import combinations
import hashlib

dest = D / "livev5"
report = H / "report/nexus_multiagent/livev5"
if not RUN:
    report.mkdir(exist_ok=True, parents=True)



def read(p):
    return json.loads(p.read_text())


def rows(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.startswith("{")]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    s = read(p)
    assert s["status"] == "success"
    r = s["result"]
    c = r["collision_report"]
    f = [q["actors"] for q in rows(Path(c["states_path"]))]
    assert len(f) == 16
    return r, f


def run(case, version=5):
    weave=version=="weave"
    assert version in (5, 6, 7, 8) or (weave and RUN.startswith("weaveLive"))
    dest = D if weave else D / f"livev{version}"
    archive = D.parent if weave else D
    report = H / "report/nexus_multiagent" / (RUN if weave else f"livev{version}")
    report.mkdir(exist_ok=True, parents=True)
    attack = case == "attack"
    d = dest / ("live/attack" if attack else "chain")
    if attack:
        ref = archive / "live/joint1797486445_idm"
        assert read(d / "source.json") == read(ref / "source.json")
        src = Path(read(d / "source.json")["scene"])
        target = read(d / "source.json")["target"]
        left, right = d / "tool06.json", ref / "tool06.json"
    else:
        src = d / "scene.pkl"
        assert digest(src) == digest(archive / "chain/scene.pkl")
        target = None
        left, right = d / "nx.json", (d if weave else D/"chain") / "idm.json"
    n, f = load(left)
    b, g = load(right)
    for a, z in zip(f[:4], g[:4]):
        assert a.keys() == z.keys()
        for k in a:
            np.testing.assert_allclose(a[k]["box"], z[k]["box"], rtol=0, atol=0.001)
    if target:
        for a, z in zip(f, g):
            np.testing.assert_allclose(
                a[target]["box"], z[target]["box"], atol=0.001, rtol=0
            )
    log = rows(d / "live.jsonl")
    plans = [
        json.loads(l)
        for l in (d / "nexus.log").read_text().splitlines()
        if l.startswith('{"worker"')
    ]
    assert len(log) == 15 and [p["step"] for p in plans] == list(range(3, 15, 2))
    ids = set(log[3]["commands"])
    refids = {
        l.split()[-1]
        for l in (Path(b["run_dir"]) / "logs/simulation.log").read_text().splitlines()
        if "Scoped IDM " in l
    }
    assert ids == refids, (ids - refids, refids - ids)
    protected = {"ego", target, *log[3]["protected"]}
    assert all(log[3]["roles"][k]["role"] == "background" for k in ids)
    count = 0
    expired = 0
    for p in plans:
        assert p["worker"] == ("weave_v6" if weave else f"lattice_v{version}")
        if weave:
            assert len(p["draws"])==4 and np.argmin(p["costs"])==p["winner"]
            for k,raw in p["raw"].items():
                assert raw==p["draws"][p["winner"]]["model"][k]
                np.testing.assert_allclose(np.array(p["commands"][k])[:,:5],
                                           np.array(p["optimized"][k])[:2,[0,1,3,4,2]])
        assert p["raw"].keys() == p["commands"].keys() == p["optimized"].keys()
        assert not protected.intersection(p["commands"])
        assert p["history"] == min(5, p["step"] + 1)
        for t in [p["step"], p["step"] + 1]:
            for k, cmd in log[t]["commands"].items():
                assert k in ids
                np.testing.assert_allclose(cmd, p["commands"][k][t - p["step"]])
                if k not in f[t + 1]:
                    expired += 1
                    continue
                np.testing.assert_allclose(
                    cmd[:2], f[t + 1][k]["box"][:2], atol=0.0001, rtol=0
                )
                count += 1
    stats = dict(
        case=case,
        ids=sorted(ids),
        protected=sorted(protected - {None}),
        commands=count,
        expired=expired,
        replans=len(plans),
        mean_worker_sec=np.mean([l["latency"] for l in log if "latency" in l]),
        source_sha=digest(src),
    )
    stop = min(
        [
            (r["collision_report"]["first_collision"] or {"step": 15})["step"]
            for r in (n, b)
        ]
    )
    for name, r, fs in [("new", n, f), ("idm", b, g)]:
        hits = {}
        for t in range(3, stop):
            a, z = fs[t : t + 2]
            for k, l in combinations(sorted(a.keys() & z.keys()), 2):
                if not {k, l} & ids:
                    continue
                if (
                    min(
                        np.linalg.norm(np.subtract(q[k]["box"][:2], q[l]["box"][:2]))
                        for q in [a, z]
                    )
                    > 18
                ):
                    continue
                boxes = np.array([[q[i]["box"] for i in (k, l)] for q in (a, z)])
                delta = boxes[1] - boxes[0]
                delta[:, 4] = np.angle(np.exp(1j * delta[:, 4]))
                for j in range(11):
                    u, v = boxes[0] + delta * j / 10
                    if (
                        Polygon(corners(u)).intersection(Polygon(corners(v))).area
                        > 0.01
                    ):
                        hits.setdefault(k + "/" + l, round(t * 0.5 + j * 0.05, 2))
                        break
        stats[name] = dict(
            pdm=r["pdm_subscores"]["overall_average"],
            hit=r["collision_report"]["first_collision"],
            traffic_pairs=hits,
        )
    stats["end_s"] = stop * 0.5
    if weave:
        stats["motion"]={}
        for k in sorted(ids):
            delta=[]
            for t in range(4,stop+1):
                if k not in f[t] or k not in g[t]:
                    continue
                x,y=f[t][k],g[t][k]
                diff=np.subtract(x["box"][:2],y["box"][:2])
                h=y["box"][4]
                delta.append([np.linalg.norm(diff),abs(diff@[-np.sin(h),np.cos(h)]),
                              abs(np.linalg.norm(x["velocity"])-np.linalg.norm(y["velocity"]))])
            if delta:
                stats["motion"][k]=dict(zip(["max_shift_m","max_transverse_m","max_speed_diff_mps"],
                                              np.max(delta,axis=0).tolist()))
    print(
        case,
        len(ids),
        count,
        expired,
        stats["mean_worker_sec"],
        [
            (stats[k]["pdm"]["score"], stats[k]["hit"], len(stats[k]["traffic_pairs"]))
            for k in ("new", "idm")
        ],
    )
    (report / (case + ".json")).write_text(json.dumps(stats, indent=2))
    return f, g, stats


if __name__ == "__main__":
    import sys

    for case in sys.argv[1:] or ["attack", "control"]:
        run(case)
