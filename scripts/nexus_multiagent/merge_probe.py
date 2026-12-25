from brake_trial import *
from free_response import C, F
from chain_options import smooth
import os

root = D / "merge_probe"
root.mkdir(exist_ok=True)


def vehicle(t, shift):
    u, du = smooth(t, 2.5)
    return world(4 * t, 3.4 * u * shift, 4, 3.4 * du * shift, 5.176, 2.297)


def frame(t, shift, gap):
    return {
        "ego": vehicle(t, shift),
        A: world(10 + 2 * t, 0, 2, 0, 4.3, 1.85),
        B: world(-gap + 11 * t, 3.4, 11, 0, 5, 2.1),
        C: world(52 + 10 * t, 3.4, 10, 0, 4.6, 2),
        F: world(-48 + 10 * t, 6.8, 10, 0, 4.6, 2),
    }


def run(m, seed, shift, gap):
    hist = [frame(i * 0.5, shift, gap) for i in range(-4, 1)]
    info, _ = sample(
        m,
        hist,
        seed,
        9,
        raw["map_features"],
        ids,
        True,
        lambda t: vehicle(t - 3, shift),
        (env.o - 1.461 * env.R[:, 0], env.R, env.h),
    )
    info["xy"] = [local(v) for v in info["model"][B]]
    return info


if __name__ == "__main__":
    m = load()
    m.diffuser.constrain_mode = ["map"]
    m.diffuser.constraint_gamma = [1.0]
    for seed in range(100, 164):
        gap = 24
        p = root / f"{seed}.json"
        if p.exists():
            continue
        d = [run(m, seed, s, gap) for s in (False, True)]
        assert d[0]["hash"] != d[1]["hash"]
        p.write_text(json.dumps(d, default=float))
        print(seed, [[round(v[1], 1) for v in a["xy"][1::2]] for a in d], flush=True)
