"""Controlled paired gap and adjacent traffic experiment. No rear goal."""

import sys, json
from free_response import (
    env,
    ids,
    sample,
    load,
    prescribed,
    ego_plan,
    local,
    world,
    raw,
    B,
    A,
    D,
    np,
)

ROOT = D / "brake_trial"
ROOT.mkdir(exist_ok=True, parents=True)


def setup(i, gap, blocked, shift):
    f = prescribed(i, shift)
    dt = (i - 9) * 0.5
    x0 = local(ego_plan(3, False))[0] - gap
    if i <= 9:
        f[B] = world(x0 + 9.5 * dt, 3.4, 9.5, 0, 5, 2.1)
    if blocked:
        # Parallel vehicle alongside, then slows for the existing queue.
        s = max(0, dt - 1.5)
        f["zz_outer"] = world(
            x0 + 9.5 * dt - 1.15 * s * s, 6.8, 9.5 - 2.3 * s, 0, 4.8, 1.98
        )
    return f


def roll(m, seed, gap, blocked, shift):
    hist = [setup(i, gap, blocked, shift) for i in range(5, 10)]
    plans = []
    for i in range(9, 19):
        if i % 2:
            info, _ = sample(
                m,
                hist[-5:],
                seed,
                i,
                raw["map_features"],
                ids,
                True,
                lambda t: ego_plan(t, shift),
                (env.o - 1.461 * env.R[:, 0], env.R, env.h),
            )
            plans.append(info)
        f = setup(i + 1, gap, blocked, shift)
        for k in ids:
            v = plans[-1]["model"][k][(i - 9) % 2]
            assert np.isfinite(v).all()
            f[k] = v + hist[-1][k][5:]
        hist.append(f)
    return dict(frames=[{k: local(v) for k, v in f.items()} for f in hist], plans=plans)


if __name__ == "__main__":
    m = load()
    m.diffuser.constrain_mode = ["map"]
    m.diffuser.constraint_gamma = [1.0]
    gap = int(sys.argv[1])
    for seed in range(34, 50):
        assert not (ROOT / f"{gap}_{seed}.json").exists(), "Use a fresh NEXUS_RUN"
        out = dict(ids=[A, *ids], gap=gap, seed=seed)
        for lane in ["open", "occupied"]:
            for g in ["stay", "shift"]:
                out[lane + "_" + g] = roll(
                    m, seed, gap, lane == "occupied", g == "shift"
                )
        (ROOT / f"{gap}_{seed}.json").write_text(json.dumps(out, default=float))
