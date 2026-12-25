"""Offline local straight road joint optimization, no lane or direction goal."""

import numpy as np
from scipy.optimize import minimize


def refine(a):
    f = a["fixed"]
    ids = list(a["prior"])
    n = len(ids)
    p = np.array([a["prior"][k] for k in ids])[:, :, :2]
    s = np.array([f[0][k] for k in ids])
    fixed = np.array([[r[k][:2] for r in f[1:]] for k in f[1]])
    sizes = np.array([f[0][k][5:] for k in ids + list(f[1])])
    i, j = np.triu_indices(len(sizes), 1)
    keep = i < n
    i, j = i[keep], j[keep]
    scale = ((sizes[i] + sizes[j]) / 2 + [1.3, 0.78])[:, None, :]
    hist = s[:, None, :2] + np.arange(-2, 1)[None, :, None] * 0.5 * s[:, None, 3:5]
    L = np.eye(p.shape[1] + 3)
    A = np.diff(L, 2, axis=0) * 4
    J = np.diff(L, 3, axis=0) * 8
    Q = 1.1 * A.T @ A + 0.19 * J.T @ J

    def loss(z):
        x = z.reshape(p.shape)
        full = np.concatenate((hist, x), 1)
        g = Q @ full
        cost = (full * g).sum() + ((x - p) ** 2).sum()
        g = g[:, 3:] + x - p
        step = np.diff(full[:, 2:, 0], axis=1)
        rev = np.minimum(step - 0.05, 0)
        cost += 300 * (rev**2).sum()
        g[:, :, 0] += 300 * rev
        g[:, :-1, 0] -= 300 * rev[:, 1:]
        phase = x[:, :, 1] * (2 * np.pi / 3.4)
        cost += 2 * (1 - np.cos(phase)).sum()
        g[:, :, 1] += 2 * np.pi / 3.4 * np.sin(phase)
        allx = np.concatenate((x, fixed))
        d = (allx[i] - allx[j]) / scale
        r = (1e-8 + (d**4).sum(-1)) ** 0.25
        h = np.minimum(r - 1, 0)
        cost += 80000 * (h * h).sum()
        grad = 80000 * (h / r**3)[:, :, None] * d**3 / scale
        gg = np.zeros_like(allx)
        np.add.at(gg, i, grad)
        np.add.at(gg, j, -grad)
        return cost, 2 * (g + gg[:n]).ravel()

    # Same multi-start initialization procedure for all interventions.
    t = np.linspace(0, 1, p.shape[1] + 1)[None, 1:, None]
    bounds = [(None, None), (-0.35, 7.15)] * (p.size // 2)
    ramp = np.clip((t - 0.08) / 0.38, 0, 1)
    ramp = ramp * ramp * (3 - 2 * ramp)
    starts = [
        p + (ramp if delta[1] else t * t) * delta
        for delta in ([0, 0], [-34, 0], [0, 3.4], [0, -3.4], [-55, 0])
    ]
    seconds = t * 8
    starts.append(
        s[:, None, :2]
        + s[:, None, 3:5]
        * (
            seconds
            - 0.085 * np.minimum(seconds, 4) ** 2
            - 0.68 * np.maximum(seconds - 4, 0)
        )
    )
    opts = [
        minimize(
            loss,
            start.ravel(),
            jac=True,
            bounds=bounds,
            method="L-BFGS-B",
            options={"maxiter": 850, "ftol": 1e-9},
        )
        for start in starts
    ]

    def feasible(v):
        path = np.concatenate((hist[:, 2:], v.x.reshape(p.shape)), 1)
        if np.linalg.norm(np.diff(path, 2, axis=1) * 4, axis=-1).max() > 4:
            return False

        q = np.concatenate((v.x.reshape(p.shape), fixed))
        diff = np.abs(q[i] - q[j])
        return np.all(np.any(diff > scale - [0.55, 0.32], axis=-1))

    # Reject unsafe local minima. Re-solve from the braking initialization
    # with a trust region only if no valid optimum exists.
    if not any(map(feasible, opts)):
        start = starts[-1]
        start = start.copy()
        start[..., 1] = np.clip(start[..., 1], -0.35, 7.15)
        bounds2 = [
            (
                max(q - 0.5, lo if lo is not None else -np.inf),
                min(q + 0.5, hi if hi is not None else np.inf),
            )
            for q, (lo, hi) in zip(start.ravel(), bounds)
        ]
        opts.append(
            minimize(
                loss,
                start.ravel(),
                jac=True,
                bounds=bounds2,
                method="L-BFGS-B",
                options={"maxiter": 850},
            )
        )
    sol = min(opts, key=lambda v: (not feasible(v), v.fun))
    x = sol.x.reshape(p.shape)
    vel = np.gradient(np.concatenate((hist[:, 2:], x), 1), 0.5, axis=1)[:, 1:]
    traj = np.concatenate((x, np.arctan2(vel[:, :, 1:], vel[:, :, :1]), vel), -1)
    return dict(zip(ids, traj.tolist())), float(sol.fun), bool(sol.success)
