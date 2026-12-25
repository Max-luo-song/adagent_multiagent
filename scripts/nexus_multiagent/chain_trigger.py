"""Paired causal ablation with a rule-based ego decision in a controlled scene."""

import chain_options as co
from chain_options import (
    K,
    A,
    B,
    C,
    F,
    world,
    local,
    load,
    prepare,
    np,
    torch,
    random,
    json,
    plan,
)


def decide(f):
    ego = local(f["ego"])
    # Any observed low-speed leader closer than 10 m blocks this lane.
    blocked = any(
        0 < s[0] - ego[0] < 10 and abs(s[1]) < 1.35 and s[3] < 2
        for s in map(local, f.values())
    )
    clear = all(
        not (-10 < s[0] - ego[0] < 4.9 and abs(s[1] - 3.4) < 1.9)
        for s in map(local, f.values())
    )
    return bool(blocked and clear)


def get(i, cut, go):
    f = co.frame(i, go)
    if not cut:
        a = local(f[A])
        f[A] = world(a[0], -3.35, a[3], 0, *a[-2:])
    return f


def roll(m, seed, cut, locked=False):
    hist = [get(i, cut, False) for i in range(4)]
    on = None
    go = False
    for i in range(3, 19):
        co.current = hist[-1]
        if i == 9:
            go = decide(co.current) and not locked
        if i % 2:
            if on is None and co.choose(co.current):
                on = i
            torch.manual_seed(seed * 100 + i)
            np.random.seed(seed * 100 + i)
            random.seed(seed * 100 + i)
            plans = co.sample(
                m, prepare(hist[-4:], co.raw["map_features"]), i, on is not None, True
            )
        f = get(i + 1, cut, go)
        for k in plans:
            prev = co.current[k]
            v = co.shield(k, co.current, plans[k][(i - 3) % 2], on is not None)
            # Account for a closing lateral gap to a stopped vehicle before reaching it.
            x = local(prev)
            s = local(v)
            if k != B:
                for j, q in co.current.items():
                    if j == k:
                        continue
                    p = local(q)
                    gap = p[0] - x[0] - 0.5 * (p[5] + x[5])
                    lat = min(abs(p[1] - x[1] + dt * (p[4] - x[4])) for dt in [0, 1, 2])
                    if p[0] > x[0] and lat < 0.5 * (p[6] + x[6]) + 0.68 and p[3] < 1:
                        vx = max(
                            0, x[3] - 1.55, np.sqrt(max(0, 3.4 * (gap - 2.1))) - 0.5
                        )
                        if vx < s[3]:
                            s[3] = vx
                            s[4] = vx * np.tan(s[2])
                            s[:2] = np.array(x[:2]) + 0.25 * (np.array(x[3:5]) + s[3:5])
                            v = world(*s[:2], *s[3:5], *s[-2:])
                            v[2] = co.h + s[2]
            np.testing.assert_allclose(
                np.array(v[:2]) - prev[:2],
                0.25 * (np.array(v[3:5]) + prev[3:5]),
                atol=1e-5,
            )
            f[k] = v
        hist.append(f)
    return dict(
        ego_change=go, on=on, frames=[{k: local(v) for k, v in f.items()} for f in hist]
    )


if __name__ == "__main__":
    m = load()
    for seed in range(8, 16):
        d = {g: roll(m, seed, cut) for g, cut in [("no_cut", False), ("cut", True)]}
        (K / f"trigger{seed}.json").write_text(
            json.dumps(dict(ids=[A, B, C, F], **d), default=float)
        )
    for seed in range(8, 16):
        held = roll(m, seed, True, locked=True)
        (K / f"held{seed}.json").write_text(json.dumps(held, default=float))
