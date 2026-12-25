from chain_scan import *
from infer import build


def candidates(a):
    T = a["object_track"]
    e = T["ego"]["state"]
    o = e["position"][3, :2]
    h = e["heading"][3]
    R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
    ego = (e["position"][:16, :2] - o) @ R
    if abs(ego[:, 1]).max() > 2 or ego[-1, 0] < 9:
        return []
    paths = {}
    for k, b in T.items():
        s = b["state"]
        if (
            b["type"] != "VEHICLE"
            or k == "ego"
            or not s["valid"][:16].all()
            or np.cos(s["heading"][3] - h) < 0.92
        ):
            continue
        p = (s["position"][:16, :2] - o) @ R
        if p[-1, 0] - p[3, 0] < 12 or abs(p[3, 1]) > 10:
            continue
        paths[k] = p
    result = []
    for k, p in paths.items():
        side = np.sign(p[3, 1])
        if not (2.3 < abs(p[3, 1]) < 4.6 and -42 < p[3, 0] < -7):
            continue
        lane = [
            q
            for q in a["map_features"].values()
            if q["type"].startswith("LANE_SURFACE") and "polyline" in q
        ]
        pts = np.vstack([q["polyline"][:, :2] for q in lane])
        pts = (pts - o) @ R
        third = sum(
            np.min(np.linalg.norm(pts - [x, 6.9 * side], axis=1)) < 2
            for x in [-10, 0, 10, 20]
        )
        if third < 2:
            continue
        if any(
            abs(q[3, 1] - 6.9 * side) < 1.5 and abs(q[3, 0] - p[3, 0]) < 8
            for q in paths.values()
        ):
            continue
        lead = [
            j
            for j, q in paths.items()
            if j != k and abs(q[3, 1] - p[3, 1]) < 1.4 and 5 < q[3, 0] - p[3, 0] < 35
        ]
        cut = [
            j
            for j, q in paths.items()
            if q[0, 1] * side < -2 and q[3, 0] > 4 and abs(q[9, 1]) < 1.5
        ]
        result.append(
            dict(
                k=k,
                side=int(side),
                p=p[[0, 3, 7, 11, 15]].round(2).tolist(),
                dy=round(float(side * (p[-1, 1] - p[3, 1])), 2),
                third=int(third),
                lead=lead,
                cut=cut,
            )
        )
    if result:
        roles = build(a)[4]
        for r in result:
            r["role"] = roles[r["k"]]["role"]
    return result


if __name__ == "__main__":
    K.mkdir(exist_ok=True, parents=True)
    data = pickle.load(open(rows[0]["scenario_path"], "rb"))
    matches = [dict(token=k, **r) for k, a in data.items() for r in candidates(a)]
    matches.sort(key=lambda z: -z["dy"])
    for tok, scene in data.items():
        if tok.endswith("3921f38b62d55f1a"):
            pickle.dump({tok: scene}, open(K / "scene.pkl", "wb"), 4)
            roles = build(scene)[4]
            z = dict(
                keys=[k for k, r in roles.items() if r["role"] == "key"],
                asset_path=rows[0]["asset_path"],
            )
            (K / "config.json").write_text(json.dumps(z))
    print(len(matches))
    for r in matches[:20]:
        print(
            r["token"][-16:],
            r["k"][:6],
            r["role"],
            r["p"][1],
            r["dy"],
            r["third"],
            len(r["lead"]),
            len(r["cut"]),
        )
    (K / "candidates.json").write_text(json.dumps(matches, indent=2))
