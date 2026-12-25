"""Controlled parallel-lane probe. No future logs passed to diffusion."""

from brake_trial import *
from free_response import smooth
import json

dst = D / "joint_v4"
dst.mkdir(exist_ok=True)


def plan(t, shift):
    t = max(t, 0)
    u, du = smooth(t, 3.5)
    a = min(t, 4)
    return (
        world(
            4 * a - 0.5 * a * a, 3.4 * u * shift, 4 - a, 3.4 * du * shift, 5.176, 2.297
        )
        if a < 4
        else world(8, 3.4 * shift, 0, 0, 5.176, 2.297)
    )


def state(j, gap, busy, shift):
    f = prescribed(j + 5, False)
    t = (j - 4) * 0.5
    f["ego"] = plan(t, shift) if t > 0 else world(4 * t, 0, 4, 0, 5.176, 2.297)
    # Same scripted attacker in all arms, completed merge as ego reacts.
    u, du = smooth(t + 2, 3.5)
    f[A] = world(
        12 + 1.5 * min(t, 1.5) - 0.5 * np.clip(t, 0, 1.5) ** 2,
        -3.4 * (1 - u),
        1.5 - np.clip(t, 0, 1.5),
        3.4 * du,
        4.3,
        1.85,
    )
    if j <= 4:
        f[B] = world(-gap + 11 * t, 3.4, 11, 0, 5, 2.1)
    if busy:
        a = np.clip(t, 0, 4)
        f["zz_outer"] = world(
            -gap + 11 * min(t, 4) - 1.375 * a * a, 6.8, 11 - 2.75 * a, 0, 4.8, 1.98
        )
    return f


m = load()
m.diffuser.constrain_mode = ["map"]
m.diffuser.constraint_gamma = [1.0]
for gap in [18, 22]:
    for seed in range(50, 58):
        r = dict(ids=[A, *ids], gap=gap, seed=seed)
        for lane in ["open", "occupied"]:
            for g in ["stay", "shift"]:
                sh = g == "shift"
                hist = [state(i, gap, lane == "occupied", sh) for i in range(5)]
                rec, _ = sample(
                    m,
                    hist,
                    seed,
                    9,
                    raw["map_features"],
                    ids,
                    True,
                    lambda t: plan(t - 3, sh),
                    (env.o - 1.461 * env.R[:, 0], env.R, env.h),
                )
                for j in range(5, 15):
                    f = state(j, gap, lane == "occupied", sh)
                    for k in ids:
                        f[k] = rec["model"][k][j - 5] + hist[4][k][5:]
                    hist.append(f)
                r[lane + "_" + g] = dict(
                    frames=[{k: local(v) for k, v in f.items()} for f in hist],
                    plans=[rec],
                )
        (dst / f"{gap}_{seed}.json").write_text(json.dumps(r, default=float))
        print(gap, seed, flush=True)
