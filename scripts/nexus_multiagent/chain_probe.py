"""Controlled ego motion study, independent of the native VADv2 evaluation."""

from rolling_worker import *
import rolling_worker as rw

orders = {}


def fixed_slots(scene):
    X, U, M, V, roles, slots, o, R, h = build(scene)
    target = orders.setdefault(tick, slots)
    assert set(target) == set(slots)
    idx = [slots.index(k) for k in target] + list(range(len(slots), len(X)))
    for j, k in enumerate(target):
        roles[k]["slot"] = j
    return X[idx], U[idx], M, V, roles, target, o, R, h


rw.build = fixed_slots
from scene import D
import random
from shapely.geometry import Polygon
from audit import corners

K = D / "chain"
raw = next(iter(pickle.load(open(D / "interact/0/scene.pkl", "rb")).values()))
T = raw["object_track"]
A, B, C = [next(k for k in T if k.startswith(s)) for s in ("fb7a", "ce56", "52a0")]
o = T["ego"]["state"]["position"][3, :2]
h = T["ego"]["state"]["heading"][3]
R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])


def logframe(t):
    f = {}
    for k, v in T.items():
        s = v["state"]
        if v["type"] == "VEHICLE" and s["valid"][t]:
            f[k] = [
                *s["position"][t, :2],
                s["heading"][t],
                *s["velocity"][t, :2],
                float(s["length"][t, 0]),
                float(s["width"][t, 0]),
            ]
    return f


def ego(dt, change):
    # common longitudinal profile, speed 9.5 to 4.1 m/s, no lookahead
    u = min(1.0, dt / 3.5)
    y = -3.45 * u**3 * (10 - 15 * u + 6 * u * u) * change
    vy = -3.45 / 3.5 * 30 * u * u * (1 - u) ** 2 * change
    v0 = np.linalg.norm(T["ego"]["state"]["velocity"][3])
    vx = v0 - 1.45 * min(dt, 4)
    x = v0 * dt - 0.725 * min(4, dt) ** 2 - 5.8 * max(0, dt - 4)
    return [
        *(np.array([x, y]) @ R.T + o),
        h + np.arctan2(vy, vx),
        *(np.array([vx, vy]) @ R.T),
        *logframe(3)["ego"][-2:],
    ]


def local(v):
    return np.array(
        [*((np.array(v[:2]) - o) @ R), v[2] - h, *(np.array(v[3:5]) @ R), *v[5:]]
    ).tolist()


def roll(m, seed, mode):
    global tick
    hist = [logframe(t) for t in range(4)]
    result = []
    for t in range(3, 15):
        if t % 2:
            tick = t
            scene = prepare(hist[-4:], raw["map_features"])
            torch.manual_seed(seed * 100 + t)
            np.random.seed(seed * 100 + t)
            random.seed(seed * 100 + t)
            y, roles, slots, _, r, phi = predict(m, scene)
            if t == 3:
                assert all(roles[k]["role"] == "background" for k in [B, C])
            plans = {
                k: plan(scene["object_track"][k]["state"], y[slots.index(k)], r, phi)
                for k in (B, C)
            }
        f = logframe(t + 1)
        f["ego"] = ego((t - 2) * 0.5, mode)
        for k in (B, C):
            x, y, vx, vy, yaw, w = plans[k][(t - 3) % 2]
            prev = hist[-1][k]
            f[k] = [x, y, yaw, vx, vy, *prev[5:]]
            np.testing.assert_allclose(
                np.array([x, y]) - prev[:2],
                0.25 * (np.array([vx, vy]) + prev[3:5]),
                atol=1e-5,
            )
        hist.append(f)
    return [{k: local(v) for k, v in f.items()} for f in hist]


if __name__ == "__main__":
    m = load()
    for seed in range(8):
        data = {
            name: roll(m, seed, mode) for mode, name in enumerate(["stay", "change"])
        }
        (K / f"pair{seed}.json").write_text(json.dumps(dict(ids=[A, B, C], **data)))
