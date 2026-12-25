"""Retrospective candidate search. Score future motion outside the model."""

from scene import *
import numpy as np

dest = D / "lane3921"
data = pickle.load(open(rows[0]["scenario_path"], "rb"))


def hist(T, i):
    f = {}
    for k, b in T.items():
        s = b["state"]
        if b["type"] == "VEHICLE" and s["valid"][i]:
            f[k] = [
                *s["position"][i, :2],
                s["heading"][i],
                *s["velocity"][i, :2],
                float(s["length"][i, 0]),
                float(s["width"][i, 0]),
            ]
    return f


cases = []
for token, a in data.items():
    T = a["object_track"]
    e = T["ego"]["state"]
    h = e["heading"][3]
    R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
    for k, b in T.items():
        s = b["state"]
        if k == "ego" or b["type"] != "VEHICLE" or not s["valid"][:16].all():
            continue
        p = (s["position"][:16, :2] - e["position"][3, :2]) @ R
        if (
            abs(p[3, 1]) < 7
            and -50 < p[3, 0] < 18
            and 2.4 < abs(p[15, 1] - p[3, 1]) < 4.8
            and p[15, 0] - p[3, 0] > 10
            and np.cos(s["heading"][3] - h) > 0.97
            and np.cos(s["heading"][15] - h) > 0.92
        ):
            cases.append(dict(token=token, id=k, xy=p.tolist()))
(dest / "candidates.json").write_text(json.dumps(cases))
print(len(data), len(cases), flush=True)
from direct_worker import load, sample, features

m = load()
m.diffuser.constrain_mode = ["map"]
m.diffuser.constraint_gamma = [1.0]
with open(dest / "samples.jsonl", "w") as fp:
    for c in cases:
        a = data[c["token"]]
        k = c["id"]
        T = a["object_track"]
        H4 = [hist(T, i) for i in range(4)]
        roads = a["map_features"]
        roles = features(H4, roads)[-1]
        if roles.get(k, {}).get("role") != "background":
            continue
        h = H4[-1]["ego"][2]
        for seed in range(4):
            pred, _ = sample(m, H4, seed, 3, roads, [k])
            if k not in pred["model"]:
                continue
            p = np.array(pred["model"][k])[:, :2]
            lat = (p - H4[-1][k][:2]) @ np.array([-np.sin(h), np.cos(h)])
            truth = np.array(c["xy"])[4 : 4 + len(p), 1] - c["xy"][3][1]
            rec = dict(
                token=c["token"],
                id=k,
                seed=seed,
                lat=lat.tolist(),
                truth=truth.tolist(),
                prediction=pred,
            )
            fp.write(json.dumps(rec) + "\n")
            fp.flush()
