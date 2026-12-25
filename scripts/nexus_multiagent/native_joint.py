"""Map-aligned trajectory candidates and joint beam search for a live WorldEngine frame."""

import numpy as np
from scipy.spatial import cKDTree
from joint_geometry import risk

T = np.arange(1, 11) * 0.5


class Planner:
    def __init__(self, roads, tree):
        self.tree = tree
        mids = []
        dirs = []
        for r in roads.values():
            if not r["type"].startswith("LANE_SURFACE") or "polyline" not in r:
                continue
            z = np.asarray(r["polyline"])[:, :2]
            for a, b in zip(z, z[1:]):
                n = np.linalg.norm(b - a)
                if not np.isfinite(n) or n < 1e-4:
                    continue
                for p in np.linspace(a, b, min(100, max(2, int(n)))):
                    mids.append(p)
                    dirs.append((b - a) / n)
        self.lines = cKDTree(mids) if mids else None
        self.dirs = np.array(dirs)
        self.previous = {}

    def goals(self, v, R):
        offsets = [0.0]
        if self.lines is None:
            return offsets
        ids = self.lines.query_ball_point(v[:2], 5.0)
        aligned = [i for i in ids if self.dirs[i] @ R[:, 0] > 0.975]
        for i in sorted(
            aligned, key=lambda i: np.linalg.norm(self.lines.data[i] - v[:2])
        ):
            d = (self.lines.data[i] - v[:2]) @ R[:, 1]
            if abs(d) <= 4.2 and min(abs(d - q) for q in offsets) > 0.8:
                offsets.append(float(d))
        return offsets

    def options(self, k, v, raw):
        x, y, h, vx, vy, l, w = v
        R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
        speed = max(0, np.array([vx, vy]) @ R[:, 0])
        # Track the model on curved sections as well as sampling local parallel lanes.
        ref = np.asarray(raw)[:10, :2]
        assert ref.shape == (10, 2) and np.isfinite(ref).all()
        candidates = []
        for d in self.goals(v, R):
            for dur in [3.0] if d == 0 else [2.5, 3.5, 4.5]:
                if abs(d) * 5.78 / dur**2 > 3.8:
                    continue
                u = np.minimum(T / dur, 1)
                lat = d * u**3 * (10 - 15 * u + 6 * u * u)
                side = d * 30 * u * u * (1 - u) ** 2 / dur
                for acc in [-3.5, -2.5, -1.5, -0.75, 0, 0.75, 1.5]:
                    t = np.minimum(T, speed / -acc) if acc < 0 else T
                    forward = speed * t + 0.5 * acc * t * t
                    vel = np.maximum(0, speed + acc * T)
                    if np.any(abs(side) > 0.42 * vel):
                        continue
                    pos = np.c_[forward, lat] @ R.T + [x, y]
                    candidates.append(
                        np.c_[
                            pos,
                            h + np.arctan2(side, vel),
                            np.c_[vel, side] @ R.T,
                            np.tile([l, w], (10, 1)),
                        ]
                    )
        p = np.array(candidates)
        cost = np.mean(np.sum((p[:, :, :2] - ref) ** 2, axis=2), axis=1)
        cost += 0.2 * np.mean(
            np.sum((2 * np.diff(p[:, :, 3:5], axis=1)) ** 2, axis=2), axis=1
        )
        if self.tree is not None:
            dist = self.tree.query(p[:, :, :2])[0]
            cost += 30 * np.mean(np.maximum(dist - 1.6, 0) ** 2, axis=1)
        if k in self.previous:
            cost += np.mean(
                np.sum((p[:, :4, :2] - self.previous[k][2:6, :2]) ** 2, axis=2), axis=1
            )
        return p, cost

    def plan(self, frame, model, step):
        keys = sorted(model)
        if not keys:
            return {}, {}
        assert "ego" not in keys
        options = []
        costs = []
        pairs = {}
        for i, k in enumerate(keys):
            p, c = self.options(k, frame[k], model[k])
            for other, v in frame.items():
                if other in model:
                    continue
                q = np.tile(np.array(v, float), (10, 1))
                q[:, :2] += T[:, None] * q[:, 3:5]
                if np.min(np.linalg.norm(p[:, :, :2] - q[:, :2], axis=2)) < 14:
                    c += risk(p, q)
            idx = np.argsort(c)[:16]
            options.append(p[idx])
            costs.append(c[idx])
            for j in range(i):
                a, b = options[j], options[i]
                if (
                    np.min(
                        np.linalg.norm(a[:, None, :, :2] - b[None, :, :, :2], axis=-1)
                    )
                    < 14
                ):
                    pairs[j, i] = risk(a[:, None], b[None])
        beam = [(0.0, ())]
        for i, c in enumerate(costs):
            nxt = []
            for s, path in beam:
                z = c + s
                for j, a in enumerate(path):
                    if (j, i) in pairs:
                        z = z + pairs[j, i][a]
                nxt.extend((float(sc), path + (a,)) for a, sc in enumerate(z))
            beam = sorted(nxt)[:64]
        self.previous = {
            k: options[i][a] for i, (k, a) in enumerate(zip(keys, beam[0][1]))
        }
        actions = {}
        for k, p in self.previous.items():
            f = frame[k]
            xy = np.array(f[:2], float)
            v = np.array(f[3:5])
            h = f[2]
            actions[k] = []
            for b in p[:2]:
                dp, v, h, turn = step(h, v, b[3:5])
                xy += dp
                actions[k].append([*xy, *v, h, 2 * turn])
            assert np.isfinite(actions[k]).all()
        return actions, {k: p.tolist() for k, p in self.previous.items()}
