"""Controlled cut-in on a local straight section. Ego and intruder are scenario inputs."""

from rolling_worker import *
import random
from scene import D
from shapely.geometry import Polygon
from audit import corners

K = D / "chain"
raw = next(iter(pickle.load(open(K / "scene.pkl", "rb")).values()))
T = raw["object_track"]
B, C, F = [
    next(k for k in T if k.startswith(s)) for s in ("2bffa3", "dfac1f", "629900")
]
A = "cut_in"
o = T["ego"]["state"]["position"][3, :2]
h = T["ego"]["state"]["heading"][3]
R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])


def local(v):
    return [*((np.array(v[:2]) - o) @ R), v[2] - h, *(np.array(v[3:5]) @ R), *v[5:]]


def world(x, y, vx, vy, l, w):
    return [
        *(np.array([x, y]) @ R.T + o),
        h + np.arctan2(vy, vx),
        *(np.array([vx, vy]) @ R.T),
        l,
        w,
    ]


def smooth(t, d):
    u = np.clip(t / d, 0, 1)
    return u**3 * (10 - 15 * u + 6 * u * u), 30 * u * u * (1 - u) ** 2 / d


def frame(i, change):
    f = {}
    for k, b in T.items():
        s = b["state"]
        if b["type"] == "VEHICLE" and s["valid"][i]:
            f[k] = [
                *s["position"][i, :2],
                s["heading"][i],
                *s["velocity"][i, :2],
                s["length"][i, 0],
                s["width"][i, 0],
            ]
    t = (i - 3) * 0.5
    u, du = smooth(t, 3.5)
    f[A] = world(
        7.5 + 3.3 * min(4, t) - 0.4125 * np.clip(t, 0, 4) ** 2,
        -3.35 * (1 - u),
        3.3 - 0.825 * np.clip(t, 0, 4),
        3.35 * du,
        4.3,
        1.85,
    )
    if t > 0:
        v0 = np.linalg.norm(T["ego"]["state"]["velocity"][3])
        v1 = 0.62
        tau = min(t, 2.0)
        x = v0 * tau - (v0 - v1) * tau * tau / 4 + v1 * (t - tau)
        vx = v0 - (v0 - v1) * tau / 2
        if change:
            u, du = smooth(t - 3, 3.6)
            s = max(t - 3, 0)
            x += 0.17 * s * s
            vx += 0.34 * s
        else:
            x -= v1 * max(t - 3, 0)
            vx = 0 if t >= 3 else vx
            u = du = 0
        f["ego"] = world(x, 3.4 * u, vx, 3.4 * du, 5.176, 2.297)
    return f


def choose(f):
    # Straight parallel lanes of this scene only. Require closing risk and projected clearance.
    b = local(f[B])
    e = local(f["ego"])
    dv = b[3] - e[3]
    dx = e[0] - b[0]
    if not (
        0 < dx < 36
        and dv > 0
        and (dx - 5) / dv < 4.5
        and abs(e[1] + 1.5 * e[4] - 3.4) < 2
    ):
        return False
    for k, s in f.items():
        if k == B:
            continue
        v = local(s)
        if (
            abs(v[1] - 6.8) < 1.9
            and min(abs(v[0] - b[0] + t * (v[3] - b[3])) for t in range(4)) < 9
        ):
            return False
    return True


orders = {}


@torch.inference_mode()
def sample(m, scene, idx, goal, urgent=False):
    X, U, M, V, roles, slots, origin, r, phi = build(scene)
    keys = orders.setdefault(idx, slots)
    assert set(keys) == set(slots)
    perm = [slots.index(k) for k in keys] + list(range(len(keys), len(X)))
    X = X[perm]
    U = U[perm]
    j = keys.index(B)
    mask = np.zeros_like(X)
    mask[:, :5] = 1
    if goal:
        b = local(current[B])
        duration = 2.0 if urgent else 3.5
        jgoal = 4 + int(2 * duration)
        v = max(3, b[3] - (1.8 if urgent else 0))
        target = world(b[0] + duration * 0.5 * (b[3] + v), 6.8, v, 0, *b[-2:])
        X[j, jgoal] = [
            *((target[:2] - origin) @ r),
            np.cos(h - phi),
            np.sin(h - phi),
            *(target[3:5] @ r),
            *target[-2:],
        ]
        mask[j, jgoal] = 1
    M[..., :2] = (M[..., :2] - np.array(FEATURE_MEANS)[:2]) / (
        2 * np.array(FEATURE_STD)[:2]
    )
    X = encode_scene_tensor(X).astype("f")
    X[mask == 0] = 0
    X[U == 0] = 0
    sc = SceneTensor(
        **{
            k: torch.from_numpy(v)[None].cuda()
            for k, v in dict(
                tensor=X, validity=U, road_graph=M, road_graph_validity=V
            ).items()
        }
    )
    y, _ = m.diffuser.sample(
        scene_tensor=sc.tensor,
        valid_mask=sc.validity,
        global_context=m.global_encoder(sc),
        z_t=None,
        keep_mask=torch.from_numpy(mask)[None].cuda(),
        raw_map=m.extract_raw_map(sc),
    )
    decoded = decode_scene_tensor(y)[0].cpu().numpy()
    return {
        k: plan(scene["object_track"][k]["state"], decoded[keys.index(k)], r, phi)
        for k in [B, C, F]
    }


def shield(k, current, command, active):
    # Longitudinal limit in the local road frame. No lateral command supplied here.
    b = local(current[k])
    v = local([command[0], command[1], command[4], command[2], command[3], *b[-2:]])
    vx = max(v[3], 0.0)
    for j, other in current.items():
        if j == k:
            continue
        q = local(other)
        gap = q[0] - b[0] - 0.5 * (b[5] + q[5])
        crossing = j == "ego" and k == B and q[4] > 0.2 and b[1] < 5.6
        if q[0] <= b[0] or (
            abs(q[1] - b[1]) > (b[6] + q[6]) * 0.5 + 0.35 and not crossing
        ):
            continue
        speed = max(q[3], 0.0)
        safe = np.sqrt(max(0, speed**2 + 4.4 * max(0, gap - 1.6))) - 0.65
        vx = min(vx, max(0, safe))
        if crossing and gap < 13:
            vx = min(vx, max(0, b[3] - 1.25))
    vx = np.clip(vx, max(0, b[3] - 1.8), b[3] + 1.25)
    x = b[0] + 0.25 * (vx + b[3])
    # Preserve orientation at a standstill and cap steering by travelled distance.
    yaw = b[2]
    if vx > 0.25:
        limit = min(0.22, 0.09 * (vx + b[3]) * 0.25)
        yaw += np.clip(np.arctan2(v[4], vx) - yaw, -limit, limit)
    vy = vx * np.tan(yaw)
    y = b[1] + 0.25 * (vy + b[4])
    return [
        *(np.array([x, y]) @ R.T + o),
        h + yaw,
        *(np.array([vx, vy]) @ R.T),
        *b[-2:],
    ]


def roll(m, seed, mode):
    global current
    hist = [frame(i, False) for i in range(4)]
    on = None
    for i in range(3, 19):
        current = hist[-1]
        if i % 2:
            if mode in ("option", "guided") and on is None and choose(current):
                on = i
            torch.manual_seed(100 * seed + i)
            np.random.seed(100 * seed + i)
            random.seed(100 * seed + i)
            plans = sample(
                m,
                prepare(hist[-4:], raw["map_features"]),
                i,
                on is not None,
                mode == "guided",
            )
        f = frame(i + 1, mode != "stay")
        for k in plans:
            x, y, vx, vy, yaw, w = plans[k][(i - 3) % 2]
            prev = current[k]
            f[k] = [x, y, yaw, vx, vy, *prev[5:]]
            if mode in ("guided", "shield"):
                f[k] = shield(k, current, plans[k][(i - 3) % 2], on is not None)
                x, y, _, vx, vy = f[k][:5]
            np.testing.assert_allclose(
                np.array([x, y]) - prev[:2],
                0.25 * (np.array([vx, vy]) + prev[3:5]),
                atol=1e-5,
            )
        hist.append(f)
    return dict(on=on, frames=[{k: local(v) for k, v in f.items()} for f in hist])


if __name__ == "__main__":
    m = load()
    for seed in range(8):
        if "--all" in sys.argv:
            base = {mode: roll(m, seed, mode) for mode in ["stay", "change", "option"]}
            (K / f"option{seed}.json").write_text(
                json.dumps(dict(ids=[A, B, C, F], **base), default=float)
            )
        d = {mode: roll(m, seed, mode) for mode in ["shield", "guided"]}
        (K / f"guided{seed}.json").write_text(
            json.dumps(dict(ids=[A, B, C, F], **d), default=float)
        )
