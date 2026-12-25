from infer import *
from itertools import combinations

I = D / "interact"


def select(a):
    roles, slots = build(a)[4:6]
    T = a["object_track"]
    ids = [
        k
        for k in slots
        if roles[k]["role"] == "background" and roles[k]["distance"] <= 70
    ]
    pairs = []
    for i, j in combinations(ids, 2):
        u, v = [T[k]["state"] for k in [i, j]]
        p = v["position"][3, :2] - u["position"][3, :2]
        dv = v["velocity"][3] - u["velocity"][3]
        h = u["heading"][3]
        l = np.array([np.cos(h), np.sin(h)])
        t = float(np.clip(-p @ dv / (dv @ dv + 1e-8), 0, 4))
        m = float(np.linalg.norm(p + t * dv))
        d = float(np.linalg.norm(p))
        c = np.cos(h - v["heading"][3])
        if c > 0.9 and abs(np.cross(l, p)) < 2.3 and d < 24:
            kind = "follow"
            if p @ l < 0:
                i, j = j, i
        elif abs(c) < 0.85 and 0.5 < t < 4 and m < 4 and d > 5:
            kind = "cross"
        elif c > 0.75 and 0.5 < t < 4 and m < 4 and d > 5:
            kind = "merge"
        else:
            continue
        pairs.append(dict(a=i, b=j, kind=kind, gap=d, min_gap=m))
    return ids, pairs, [k for k in slots if roles[k]["role"] == "key"]


if __name__ == "__main__":
    I.mkdir(exist_ok=True)
    data = pickle.load(open(rows[0]["scenario_path"], "rb"))
    candidates = []
    for r in rows:
        a = data[r["token"]]
        ids, pairs, keys = select(a)
        if not pairs:
            continue
        candidates.append(
            dict(
                ids=ids,
                pairs=pairs,
                keys=keys,
                **{k: r[k] for k in ("token", "short_token", "asset_path")}
            )
        )
    candidates.sort(key=lambda z: (-len(z["pairs"]), -len(z["ids"]), z["token"]))
    (I / "ranking.json").write_text(json.dumps(candidates, indent=2))
    for n, z in enumerate(candidates[:6]):
        d = I / str(n)
        d.mkdir(exist_ok=True)
        tok = z["token"]
        print(
            n,
            z["short_token"],
            len(z["ids"]),
            len(z["pairs"]),
            [p["kind"] for p in z["pairs"]],
            len(z["keys"]),
        )
        pickle.dump({tok: data[tok]}, open(d / "scene.pkl", "wb"), 4)
