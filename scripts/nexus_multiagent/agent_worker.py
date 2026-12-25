"""WorldEngine pipe worker for non-parallel traffic. No scripted future inputs."""

from direct_worker import sample, load, np, sys, json, pickle, pipe, time
import os
from scipy.optimize import minimize


def bounded_step(theta, v, w):
    """Forward arc with curvature and yaw rate bounded at 2 Hz."""
    forward = np.array([np.cos(theta), np.sin(theta)])
    speed0 = max(0.0, float(v @ forward))
    speed1 = max(0.0, float(w @ forward))
    speed1 = float(np.clip(speed1, max(0, speed0 - 1.75), speed0 + 1.75))
    ds = 0.25 * (speed0 + speed1)
    desired = (
        np.arctan2(w[1], w[0]) - theta if speed1 > 0.1 and w @ forward > 0 else 0.0
    )
    cap = min(0.32, 0.16 * ds)
    turn = float(np.clip(np.angle(np.exp(1j * desired)), -cap, cap))
    new = theta + turn
    direction = lambda h: np.array([np.cos(h), np.sin(h)])
    delta = ds * np.sinc(turn / (2 * np.pi)) * direction(theta + turn / 2)
    return delta, speed1 * direction(new), float(np.angle(np.exp(1j * new))), turn


from scipy.spatial import cKDTree


def index_roads(roads):
    points = []
    for r in roads.values():
        if not r["type"].startswith("LANE_SURFACE") or "polyline" not in r:
            continue
        p = np.asarray(r["polyline"])[:, :2]
        for x, y in zip(p, p[1:]):
            if not np.isfinite([x, y]).all():
                continue
            points.extend(
                np.linspace(x, y, max(2, min(300, int(np.linalg.norm(y - x) * 2) + 1)))
            )
    return cKDTree(points) if points else None


def optimize(frame, model, old, tree):
    keys = sorted(model)
    n = len(keys)
    if not n:
        return {}, {}
    other = [
        k
        for k in frame
        if k not in keys
        and any(
            np.linalg.norm(np.subtract(frame[k][:2], frame[j][:2])) < 65 for j in keys
        )
    ]
    states = np.array([frame[k] for k in keys + other], float)
    origin = states[0, :2].copy()
    start = states[:, :2] - origin
    vel = states[:, 3:5]
    h = states[:, 2]
    along = np.stack((np.cos(h), np.sin(h)), 1)
    side = along[:, ::-1] * [-1, 1]
    t = np.arange(1, 9)[None, :, None] * 0.5
    cv = start[:, None] + vel[:, None] * t
    pred = np.array([model[k][:8] for k in keys])[:, :, :2] - origin
    assert np.isfinite(pred).all()
    target = pred.copy()
    for j, k in enumerate(keys):
        if k in old:
            target[j, :6] = 0.45 * target[j, :6] + 0.55 * (
                np.array(old[k][2:]) - origin
            )
    # Preceding executed state and velocity set the initial tangent.
    hist = start[:n, None] + vel[:n, None] * np.array([-1.0, -0.5, 0])[None, :, None]
    mat = np.eye(11)
    a = np.diff(mat, 2, axis=0) * 4
    j = np.diff(mat, 3, axis=0) * 8
    Q = 1.1 * a.T @ a + 0.19 * j.T @ j
    ii, jj = np.triu_indices(len(states), 1)
    keep = ii < n
    ii, jj = ii[keep], jj[keep]
    # Three discs along each vehicle. Joint gradients act only on controlled IDs.
    offsets = (
        np.maximum(0, states[:, 5] - states[:, 6])[:, None, None]
        * 0.5
        * along[:, None]
        * np.array([-1, 0, 1])[None, :, None]
    )
    clearance = (states[ii, 6] + states[jj, 6]) * 0.5 + 0.55
    anchors = target.copy()
    roadweight = np.zeros((*target.shape[:2], 1))
    if tree is not None:
        dist, idx = tree.query(pred + origin)
        anchors = tree.data[idx] - origin
        roadweight[..., 0] = 0.4 * (dist < 3.5)

    def objective(flat):
        x = flat.reshape(pred.shape)
        z = np.concatenate((hist, x), 1)
        g = Q @ z
        val = (g * z).sum() + (
            (x - target) ** 2 + roadweight * (x - anchors) ** 2
        ).sum()
        grad = g[:, 3:] + x - target + roadweight * (x - anchors)
        allx = np.concatenate((x, cv[n:]))
        d = (
            (allx[ii] - allx[jj])[:, :, None, None, :]
            + offsets[ii, None, :, None, :]
            - offsets[jj, None, None, :, :]
        )
        dist = np.sqrt((d * d).sum(-1) + 1e-7)
        err = np.minimum(0, dist - clearance[:, None, None, None])
        val += 250 * (err * err).sum()
        force = 250 * ((err / dist)[..., None] * d).sum((2, 3))
        gg = np.zeros_like(allx)
        np.add.at(gg, ii, force)
        np.add.at(gg, jj, -force)
        return val, 2 * (grad + gg[:n]).ravel()

    best = None
    for mode in (0, -1, 1):
        init = target + mode * side[:n, None] * 3.4 * np.minimum(1, t / 3) ** 2
        r = minimize(
            objective,
            init.ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 180, "ftol": 1e-7},
        )
        if best is None or r.fun < best.fun:
            best = r
        if not mode and best.fun < 1:
            break
    x = best.x.reshape(pred.shape)
    out = {}
    future = {}
    for i, k in enumerate(keys):
        p = start[i].copy()
        v = vel[i].copy()
        theta = h[i]
        seq = []
        for u in range(2):
            dv = (x[i, u] - p) * 4 - 2 * v
            w = v + dv * min(1, 1.75 / max(np.linalg.norm(dv), 1e-9))
            if w @ along[i] < 0:
                w -= along[i] * (w @ along[i])
            if os.getenv("NEXUS_KINEMATIC") == "1":
                delta, v, theta, turn = bounded_step(theta, v, w)
                p += delta
                seq.append([*(p + origin), *v, theta, 2 * turn])
                continue
            p = p + 0.25 * (v + w)
            turn = (
                np.angle(np.exp(1j * (np.arctan2(w[1], w[0]) - theta)))
                if np.linalg.norm(w) > 0.4
                else 0
            )
            turn = float(np.clip(turn, -0.32, 0.32))
            theta = np.angle(np.exp(1j * (theta + turn)))
            seq.append([*(p + origin), *w, theta, 2 * turn])
            v = w
        assert np.isfinite(seq).all()
        out[k] = seq
        future[k] = (x[i] + origin).tolist()
    return out, future


def main():
    roads, protected = pickle.load(sys.stdin.buffer)
    tree = index_roads(roads)
    planner = None
    mode=os.getenv("NEXUS_LATTICE")
    if mode=="5":
        from weave_native import Weave
        planner=Weave(roads,tree)
    elif mode in ("2","3","4"):
        from lane_settle import SettlingPlanner

        planner = SettlingPlanner(roads, tree)
        planner.short_stop = mode in ("3","4")
        planner.braking_only = mode=="4"
    elif os.getenv("NEXUS_LATTICE") == "1":
        from native_joint import Planner

        planner = Planner(roads, tree)
    m = load()
    m.diffuser.constrain_mode = ["map"]
    m.diffuser.constraint_gamma = [1.0]
    chosen = None
    old = {}
    while True:
        try:
            t, hist, active = pickle.load(sys.stdin.buffer)
        except EOFError:
            return
        stamp = time.perf_counter()
        if mode=="5":
            draws,roles=sample(m,hist,0,t,roads,active,draws=4)
            res=draws[0]
        else:
            res, roles = sample(m, hist, 0, t, roads, active)
        if chosen is None:
            chosen = {
                k
                for k in active
                if k not in protected
                and k in roles
                and roles[k]["role"] == "background"
                and roles[k]["distance"] <= 70
            }
        model = {k: v for k, v in res["model"].items() if k in chosen}
        if mode=="5":
            actions,old,index=planner.choose(hist,draws,set(model))
            res=draws[index]
            model={k:res["model"][k] for k in actions}
        elif planner is None:
            actions, old = optimize(hist[-1], model, old, tree)
        else:
            actions, old = planner.plan(hist[-1], model, bounded_step)
        for j, k in enumerate(res["slots"]):
            roles[k]["slot"] = j
        assert not set(actions) & (protected | {"ego"})
        print(
            json.dumps(
                dict(
                    worker="weave_v6" if mode=="5" else "joint_v1" if planner is None else f"lattice_v{4+int(mode)}",
                    **(dict(winner=index,costs=planner.scores,draws=draws) if mode=="5" else {}),
                    kinematic=os.getenv("NEXUS_KINEMATIC") == "1",
                    step=t,
                    history=len(hist),
                    hash=res["hash"],
                    slots=res["slots"],
                    raw=model,
                    optimized=old,
                    commands=actions,
                )
            ),
            file=sys.stderr,
            flush=True,
        )
        pickle.dump((t, actions, roles, time.perf_counter() - stamp), pipe)
        pipe.flush()


if __name__ == "__main__":
    main()
