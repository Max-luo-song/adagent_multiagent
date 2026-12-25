"""Unconstrained background response to paired prescribed ego interventions."""

import random, hashlib
import chain_options as env
from rolling_worker import (
    np,
    torch,
    prepare,
    load,
    build,
    encode_scene_tensor,
    decode_scene_tensor,
    SceneTensor,
    FEATURE_MEANS,
    FEATURE_STD,
    json,
)
from scene import D
from chain_options import A, B, C, F, local, world, raw, smooth

OUT = D / "free_response"
OUT.mkdir(exist_ok=True, parents=True)
ids = (B, C, F)
import os

fixed = os.getenv("ROAD_FIXED") == "1"
direct = os.getenv("NO_SMA") == "1"
announce = os.getenv("SHOW_EGO_PLAN") == "1"


def prescribed(i, shift):
    f = env.frame(i, False)
    t = 0.5 * (i - 3)
    if t > 0:
        f["ego"] = ego_plan(t, shift)
    return f


def ego_plan(t, shift):
    # Brake identically in both branches.  with an initial speed from history.
    v0 = np.linalg.norm(env.T["ego"]["state"]["velocity"][3])
    v1 = 0.94
    tau = min(t, 1.5)
    x = v0 * tau - 0.5 * (v0 - v1) / 1.5 * tau * tau
    vx = v0 - (v0 - v1) / 1.5 * tau
    r = min(4, max(0, t - 1.5))
    x += v1 * r
    brake = min(1, max(0, t - 5.5))
    x += v1 * (brake - 0.5 * brake**2)
    vx -= v1 * brake
    u, du = smooth(t - 3, 3.5)
    v = world(x, 3.4 * u * shift, vx, 3.4 * du * shift, 5.176, 2.297)
    if t >= 6.5:
        v[2] = env.h
    return v


from direct_worker import sample


def step(model, hist, seed, i, shift):
    plan = (lambda t: ego_plan(t, shift)) if announce else None
    return sample(
        model,
        hist,
        seed,
        i,
        raw["map_features"],
        ids,
        direct,
        plan,
        (env.o - 1.461 * env.R[:, 0], env.R, env.h) if fixed else None,
    )[0]


def roll(m, seed, shift):
    hist = [prescribed(i, shift) for i in range(4)]
    plans = []
    for i in range(3, 19):
        if i % 2:
            plans.append(step(m, hist, seed, i, shift))
        f = prescribed(i + 1, shift)
        for k in ids:
            out = plans[-1]["model"][k][(i - 3) % 2]
            assert np.isfinite(out).all()
            f[k] = out + hist[-1][k][5:]
        hist.append(f)
    return dict(
        frames=[{k: local(v) for k, v in f.items()} for f in hist], plans=plans, on=None
    )


if __name__ == "__main__":
    import sys

    m = load()
    if direct:
        m.diffuser.constrain_mode = ["map"]
        m.diffuser.constraint_gamma = [1.0]
    prefix = (
        ("rawplan" if announce else "raw") if direct else ("plan" if announce else "nx")
    )
    if fixed:
        prefix = "axisplan" if announce else "axis"
    for seed in range(int(sys.argv[1]), int(sys.argv[2])):
        d = {g: roll(m, seed, s) for g, s in [("stay", False), ("shift", True)]}
        for p, q in zip(d["stay"]["plans"], d["shift"]["plans"]):
            assert p["slots"] == q["slots"]
            if not announce and p["t"] <= 9:
                assert p["hash"] == q["hash"] and p["model"] == q["model"]
        (OUT / (prefix + str(seed) + ".json")).write_text(
            json.dumps(dict(ids=[A, B, C, F], **d), default=float)
        )
