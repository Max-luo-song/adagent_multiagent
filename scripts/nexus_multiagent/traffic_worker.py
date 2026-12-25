"""Predict from executed history only, with explicit synthetic ego plan."""

from merge_cases import *
from rolling_worker import pipe
from merge_refine import refine
from traffic_cruise import apply_cruise
import time, pickle, sys


def world_state(v):
    w = world(
        *v[:2],
        *v[3:],
    )
    w[2] = env.h + v[2]
    return w


def decide(m, hist, t, seed, shift, previous, controlled_ids=None, cruise_targets=None):
    start = time.perf_counter()
    controlled = ids if controlled_ids is None else controlled_ids
    if not controlled or not set(controlled).issubset(ids):
        raise ValueError("Controlled IDs must be a nonempty subset of model IDs")

    def estimate(dt):
        if shift is not None:
            return vehicle(t / 2 + dt, shift)
        x, y, h, vx, vy, l, w = hist[-1]["ego"]
        z = np.exp(-dt / 1.1)
        return world(x + vx * dt, y + 1.1 * vy * (1 - z), vx, vy * z, l, w)

    wh = [{k: world_state(v) for k, v in f.items()} for f in hist]
    if m is None:
        assert shift is None
        a = dict(
            hash="constant",
            model={
                k: [
                    [v[0] + j * 0.5 * v[3], v[1] + j * 0.5 * v[4], *v[2:5]]
                    for j in range(1, 17)
                ]
                for k, v in wh[-1].items()
                if k in ids
            },
        )
    else:
        a, _ = sample(
            m,
            wh,
            seed,
            9 + t,
            raw["map_features"],
            ids,
            True,
            lambda tau: estimate(tau - 3 - t / 2),
            (env.o - 1.461 * env.R[:, 0], env.R, env.h),
        )
    a["fixed"] = [hist[-1]]
    for j in range(1, 17):
        f = {
            k: [v[0] + 0.5 * j * v[3], v[1] + 0.5 * j * v[4], *v[2:]]
            for k, v in hist[-1].items()
            if k not in controlled
        }
        f["ego"] = local(estimate(j / 2))
        a["fixed"].append(f)
    a["prior"] = {k: [local(v) for v in a["model"][k]] for k in controlled}
    if previous:
        for k in controlled:
            for j in range(14):
                weight = 0.8 * min(1, (14 - j) / 6)
                x = a["prior"][k][j]
                x[:2] = (
                    (1 - weight) * np.array(x[:2])
                    + weight * np.array(previous[k][j + 2][:2])
                ).tolist()
    plan, cost, ok = refine(a)
    cruise = apply_cruise(plan, a["fixed"], cruise_targets) if cruise_targets else {}
    return dict(
        observed_only=shift is None,
        plan=plan,
        cost=cost,
        ok=ok,
        hash=a["hash"],
        model=a["model"],
        cruise=cruise,
        elapsed=time.perf_counter() - start,
    )


if __name__ == "__main__":
    if os.getenv("TRAFFIC_CONSTANT") == "1":
        m = None
    else:
        m = load()
        m.diffuser.constrain_mode = ["map"]
        m.diffuser.constraint_gamma = [1.0]
    pickle.dump(
        (
            ids,
            [
                {k: local(v) for k, v in scene(i / 2, 0, 1).items()}
                for i in range(-4, 1)
            ],
            [[local(vehicle(i / 2, s)) for i in range(17)] for s in [0, 1]],
        ),
        pipe,
    )
    pipe.flush()
    while True:
        try:
            req = pickle.load(sys.stdin.buffer)
        except EOFError:
            break
        pickle.dump(decide(m, *req), pipe)
        pipe.flush()
