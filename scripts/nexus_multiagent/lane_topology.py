from scene import *
import numpy as np
from scipy.spatial import cKDTree
from infer import build

results = []
for token, a in pickle.load(open(rows[0]["scenario_path"], "rb")).items():
    lanes = {
        k: v
        for k, v in a["map_features"].items()
        if v["type"].startswith("LANE_SURFACE")
        and "polyline" in v
        and len(v["polyline"]) > 1
    }
    if not lanes:
        continue
    points = np.vstack([v["polyline"][:, :2] for v in lanes.values()])
    ids = np.concatenate([np.repeat(k, len(v["polyline"])) for k, v in lanes.items()])
    tree = cKDTree(points)
    T = a["object_track"]
    e = T["ego"]["state"]
    h = e["heading"][3]
    R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
    roles = None

    def connected(k):
        visited = {k}
        for _ in range(8):
            visited.update(
                str(j)
                for i in list(visited)
                for j in lanes.get(i, {}).get("exit_lanes", []) or []
            )
        return visited

    for k, b in T.items():
        s = b["state"]
        if k == "ego" or b["type"] != "VEHICLE" or not s["valid"][:16].all():
            continue
        p = (s["position"][:16, :2] - e["position"][3, :2]) @ R
        if (
            abs(p[3, 1]) > 9
            or not -55 < p[3, 0] < 35
            or p[15, 0] - p[3, 0] < 8
            or np.cos(s["heading"][3] - h) < 0.92
        ):
            continue
        ds, js = tree.query(s["position"][3:16, :2])
        path = ids[js]
        if max(ds[0], ds[-1]) > 1.2 or path[-1] in connected(path[0]):
            continue
        if roles is None:
            roles = build(a)[4]
        if roles[k]["role"] != "background":
            continue
        src = connected(path[0])
        gaps = [
            np.linalg.norm(
                lanes[i]["polyline"][:, :2] - s["position"][15, :2], axis=1
            ).min()
            for i in src
            if i in lanes
        ]
        if min(gaps) < 2:
            continue
        r = dict(
            token=token,
            id=k,
            xy=p.tolist(),
            lanes=path.tolist(),
            distance=ds.tolist(),
            gap=float(min(gaps)),
        )
        results.append(r)
        print(
            token[-16:],
            k,
            p[[3, 15]].ravel().round(1),
            path[0],
            path[-1],
            round(min(gaps), 1),
            flush=True,
        )
(D / "lane3921/topology.json").write_text(json.dumps(results))
