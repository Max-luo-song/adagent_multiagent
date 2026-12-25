"""Matched noise intervention on lead history, outside the native score runs."""

from rolling_worker import *
from scene import D
import copy, random

I = D / "interact"
records = []
model = load()
for i, z in enumerate(json.loads((I / "ranking.json").read_text())[:3]):
    d = I / str(i)
    ev = [json.loads(x) for x in (d / "live.jsonl").read_text().splitlines()]
    ids = set(ev[3]["commands"])
    roads = next(iter(pickle.load(open(d / "scene.pkl", "rb")).values()))[
        "map_features"
    ]
    hist = [e["frame"] for e in ev[:4]]

    def speed(history, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        scene = prepare(history, roads)
        y, roles, slots, o, R, h = predict(model, scene)
        out = {}
        for k in ids:
            s = scene["object_track"][k]["state"]
            v = plan(s, y[slots.index(k)], R, h)[1][2:4]
            phi = s["heading"][-1]
            out[k] = float(np.dot(v, [np.cos(phi), np.sin(phi)]))
        return out, slots

    for seed in [0, 1, 2]:
        base, slots = speed(hist, seed)
        for pair in z["pairs"]:
            k, j = pair["a"], pair["b"]
            if pair["kind"] != "follow" or not {k, j} <= ids:
                continue
            alt = copy.deepcopy(hist)
            # 2 m/s^2 extra braking in last second, anchored to identical final position.
            vel = np.array(hist[-1][j][3:5])
            norm = np.linalg.norm(vel)
            if norm < 3:
                continue
            unit = vel / norm
            for t, x in enumerate(alt):
                dt = max(0, (t - 1) * 0.5)
                x[j][:2] = (np.array(x[j][:2]) + (1 - dt * dt) * unit).tolist()
                x[j][3:5] = (np.array(x[j][3:5]) - 2 * dt * unit).tolist()
            other, s2 = speed(alt, seed)
            assert s2 == slots
            records.append(
                dict(
                    scene=i,
                    seed=seed,
                    follower=k,
                    lead=j,
                    base=base[k],
                    brake=other[k],
                    delta=other[k] - base[k],
                )
            )
            (I / "probe.json").write_text(json.dumps(records, indent=2))
