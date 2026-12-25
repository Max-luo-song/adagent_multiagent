from merge_probe import *

out = root / "paired"
out.mkdir(exist_ok=True)


def scene(t, shift, blocked):
    f = frame(t, shift, 24)
    f[A] = world(8 + 4 * t, 0, 4, 0, 4.3, 1.85)
    if blocked:
        f["outer"] = world(-24 + 11 * t, 6.8, 11, 0, 4.8, 2)
    return f


if __name__ == "__main__":
    m = load()
    m.diffuser.constrain_mode = ["map"]
    m.diffuser.constraint_gamma = [1.0]
    for seed in range(200, 264):
        for blocked in [0, 1]:
            p = out / f"{seed}_{blocked}.json"
            if p.exists():
                continue
            d = []
            for shift in [0, 1]:
                hist = [scene(i * 0.5, shift, blocked) for i in range(-4, 1)]
                a, _ = sample(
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
                assert set(ids) == set(a["model"])
                a["fixed"] = [
                    {
                        k: local(v)
                        for k, v in scene(i * 0.5, shift, blocked).items()
                        if i == 0 or k not in ids
                    }
                    for i in range(13)
                ]
                a["prior"] = {
                    k: [local(v) for v in vs[:12]] for k, vs in a["model"].items()
                }
                d.append(a)
            assert d[0]["hash"] != d[1]["hash"] and d[0]["fixed"][0] == d[1]["fixed"][0]
            p.write_text(json.dumps(d, default=float))
