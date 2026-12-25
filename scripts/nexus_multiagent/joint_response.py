from joint_geometry import risk

"""Single decision, local parallel lanes. Joint feasibility search without a lane-change trigger."""

from scene import D, json, pickle
import numpy as np

out = D / "joint_response"
out.mkdir(exist_ok=True)
root = D / "joint_v4"
road = next(iter(pickle.load(open(D / "chain/scene.pkl", "rb")).values()))
e = road["object_track"]["ego"]["state"]
o = e["position"][3, :2]
h = e["heading"][3]
R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
times = np.arange(1, 11) * 0.5


def local(seq):
    z = np.array(seq[:10])
    return np.column_stack(((z[:, :2] - o) @ R, z[:, 2] - h, z[:, 3:5] @ R))


def paths(v):
    x, y, _, speed, _, l, w = v
    # Same lattice for every controlled actor, including keeping current offset.
    for acc in np.arange(-5, 1.1, 0.25):
        t = times
        u = np.minimum(t, speed / -acc) if acc < 0 else t
        vx = np.maximum(0, speed + acc * t)
        px = x + speed * u + 0.5 * acc * u**2
        for goal in sorted(set([y, 0.0, 3.4, 6.8])):
            if abs(goal - y) > 4:
                continue
            for duration in [3.0] if y == goal else [2.3, 2.5, 3.0, 3.5, 4.0]:
                r = np.minimum(t / duration, 1.0)
                py = y + (goal - y) * r**3 * (10 - 15 * r + 6 * r * r)
                vy = (goal - y) * 30 * r * r * (1 - r) ** 2 / duration
                if (
                    np.any(abs(vy) > 0.42 * vx)
                    or abs(goal - y) * 5.78 / duration**2 > 3.8
                ):
                    continue
                yaw = np.arctan2(vy, vx)
                yield np.column_stack(
                    [px, py, yaw, vx, vy, np.full(10, l), np.full(10, w)]
                )


def search(frame, ids, ego, prior):
    others = []
    for k, v in frame.items():
        if k in ids or abs(v[1]) > 12:
            continue
        q = np.tile(np.array(v, float), (10, 1))
        q[:, :2] += times[:, None] * q[:, 3:5]
        # Conservative stop before the current queue for trailing context traffic.
        leaders = [
            b
            for b in frame.values()
            if b[0] > v[0] and abs(v[1] - b[1]) < 1.7 and b[3] < v[3]
        ]
        if (
            leaders
            and v[3] > 0
            and min((b[0] - v[0] - 5) / (v[3] - b[3]) for b in leaders) < times[-1]
        ):
            lead = min(leaders, key=lambda b: b[0])
            free = max(1, lead[0] - v[0] - 0.5 * (lead[5] + v[5]) - 2)
            dec = min(4.0, v[3] ** 2 / (2 * free))
            u = np.minimum(times, v[3] / dec)
            q[:, 0] = v[0] + v[3] * u - 0.5 * dec * u * u
        others.append(ego if k == "ego" else q)
    options = []
    for k in ids:
        v = frame[k]
        p = np.array(list(paths(v)))
        ref = (
            prior[k][:, :2]
            if prior is not None
            else np.array(v[:2]) + times[:, None] * v[3:5]
        )
        cost = np.mean(((p[:, :, :2] - ref) ** 2 * [1.0, 1.0]).sum(-1), 1)
        # Penalize lateral acceleration even when lane center endpoints are feasible.
        cost += 0.7 * np.mean((2 * np.diff(p[:, :, 4], axis=1)) ** 2, axis=1)
        cost += 0.1 * np.mean((2 * np.diff(p[:, :, 3], axis=1)) ** 2, axis=1)
        for q in others:
            cost += risk(p, q)
        idx = np.argsort(cost)[:32]
        options.append((p[idx], cost[idx]))
    (a, x), (b, y), (c, z) = options
    ab = risk(a[:, None], b)
    ac = risk(a[:, None], c)
    bc = risk(b[:, None], c)
    total = (
        x[:, None, None]
        + y[None, :, None]
        + z[None, None, :]
        + ab[:, :, None]
        + ac[:, None, :]
        + bc[None, :, :]
    )
    pick = np.unravel_index(total.argmin(), total.shape)
    return {k: options[j][0][pick[j]].tolist() for j, k in enumerate(ids)}


def solve(d, branch, cv=False):
    src = d[branch]
    f = src["frames"][4]
    # The paired intervention supplies a prescribed ego action, never log future tracks.
    ego = np.array([q["ego"] for q in src["frames"][5:15]])
    ids = d["ids"][1:]
    pred = src["plans"][0]
    assert pred["t"] == 9
    prior = {k: local(pred["model"][k]) for k in ids}
    for k in ids:
        np.testing.assert_allclose(prior[k][0, :2], src["frames"][5][k][:2], atol=1e-5)
    return search(f, ids, ego, None if cv else prior)


if __name__ == "__main__":
    for gap in (18, 22):
        for seed in range(50, 58):
            d = json.loads((root / f"{gap}_{seed}.json").read_text())
            b = d["ids"][1]
            for mode in ["nx", "cv"] if seed == 50 else ["nx"]:
                r = {
                    g: solve(d, g, mode == "cv")
                    for g in [
                        "open_stay",
                        "open_shift",
                        "occupied_stay",
                        "occupied_shift",
                    ]
                }
                print(
                    gap,
                    seed,
                    mode,
                    [(round(a[b][-1][0], 1), a[b][-1][1]) for a in r.values()],
                    flush=True,
                )
                (out / f"{gap}_{mode}{seed}.json").write_text(json.dumps(r))
