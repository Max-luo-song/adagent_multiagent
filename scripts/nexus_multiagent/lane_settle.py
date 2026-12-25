"""Add smooth lane-aligned options to the native joint planner."""

from native_joint import Planner, T, np


class SettlingPlanner(Planner):
    short_stop = False
    braking_only = False

    def plan(self,frame,model,step):
        result=super().plan(frame,model,step)
        self.last_speed={k:np.linalg.norm(frame[k][3:5]) for k in model}
        return result

    def use_short_stop(self,k,speed):
        if not self.short_stop or speed>=4:
            return False
        if not self.braking_only:
            return True
        # Require a measured speed drop over the previous replan interval.
        return getattr(self,"last_speed",{}).get(k,speed)-speed >= .5

    def anchors(self, v, R, length):
        if self.lines is None:
            return []
        target = np.asarray(v[:2]) + length * R[:, 0]
        indices = self.lines.query_ball_point(target, 5.5)
        found = []
        for i in sorted(
            indices, key=lambda j: np.linalg.norm(self.lines.data[j] - target)
        ):
            u, w = self.dirs[i] @ R
            if u < 0.94:
                continue
            dx, dy = (self.lines.data[i] - target) @ R
            offset = dy - dx * w / u
            if abs(offset) > 4.6 or any(abs(offset - d) < 0.6 for d, _ in found):
                continue
            found.append((offset, w / u))
        return found

    def options(self, k, v, raw):
        p, c = super().options(k, v, raw)
        if self.lines is None:
            return p, c
        x, y, h, vx, vy, l, w = v
        R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
        speed = max(0, np.array([vx, vy]) @ R[:, 0])
        if speed < 0.8:
            return p, c
        short = self.use_short_stop(k,speed)
        extra = []
        for acc in [-3.5, -2.5, -1.5, -0.75, 0, 0.75, 1.5]:
            t = np.minimum(T, speed / -acc) if acc < 0 else T
            s = speed * t + 0.5 * acc * t * t
            vel = np.maximum(0, speed + acc * T)
            for length in np.unique(np.minimum(s[-1], [speed * 2.6, speed * 4])):
                if length < (1.5 if short else 5):
                    continue
                for offset, slope in self.anchors(v, R, length):
                    # Cubic Hermite in distance, matching both endpoint tangents.
                    a = (slope * length - 2 * offset) / length**3
                    b = (3 * offset - slope * length) / length**2
                    u = np.minimum(s, length)
                    lat = a * u**3 + b * u**2 + slope * (s - u)
                    dy = 3 * a * u * u + 2 * b * u
                    if np.max(abs(dy)) > 0.42:
                        continue
                    curvature = np.maximum(abs(2 * b), abs(6 * a * length + 2 * b))
                    if curvature > 0.16 or curvature * speed**2 > 3.8:
                        continue
                    pos = np.c_[s, lat] @ R.T + [x, y]
                    extra.append(
                        np.c_[
                            pos,
                            h + np.arctan(dy),
                            np.c_[vel, vel * dy] @ R.T,
                            np.tile([l, w], (10, 1)),
                        ]
                    )
        if short:
            # A low-speed stop may leave too little room to reach the centerline.
            # Relax terminal lateral position while matching the road tangent.
            for acc in [-3.5, -2.5, -1.5, -0.75, 0.0]:
                t = np.minimum(T, speed / -acc) if acc < 0 else T
                s = speed * t + 0.5 * acc * t * t
                vel = np.maximum(speed + acc * T, 0)
                for length in np.unique(
                    np.minimum(s[-1], [1.65, speed * 1.5, speed * 2.5])
                ):
                    if not 1.0 < length < 12:
                        continue
                    for offset, slope in self.anchors(v, R, length):
                        if (
                            abs(offset) > 2.2
                            or abs(slope) / length > 0.15
                            or abs(slope) * speed**2 / length > 3.5
                        ):
                            continue
                        u = np.minimum(s, length)
                        lat = slope * (u * u / (2 * length) + s - u)
                        side = slope * u / length
                        pos = np.c_[s, lat] @ R.T + [x, y]
                        extra.append(
                            np.c_[
                                pos,
                                h + np.arctan(side),
                                np.c_[vel, vel * side] @ R.T,
                                np.tile([l, w], (10, 1)),
                            ]
                        )
        if extra:
            z = np.array(extra)
            ref = np.array(raw)[:10, :2]
            cost = np.mean(np.sum((z[:, :, :2] - ref) ** 2, axis=2), axis=1)
            cost += 0.2 * np.mean(
                np.sum((2 * np.diff(z[:, :, 3:5], axis=1)) ** 2, axis=2), axis=1
            )
            if self.tree is not None:
                cost += 30 * np.mean(
                    np.maximum(self.tree.query(z[:, :, :2])[0] - 1.6, 0) ** 2, axis=1
                )
            if k in self.previous:
                cost += np.mean(
                    np.sum((z[:, :4, :2] - self.previous[k][2:6, :2]) ** 2, axis=2),
                    axis=1,
                )
            p = np.concatenate([p, z])
            c = np.r_[c, cost]
        dist, idx = self.lines.query(p[:, -3:, :2], k=min(16, len(self.dirs)))
        if dist.ndim == 2:
            dist = dist[..., None]
            idx = idx[..., None]
        direction = self.dirs[idx]
        heading = p[:, -3:, 2, None]
        alignment = (
            np.cos(heading) * direction[..., 0] + np.sin(heading) * direction[..., 1]
        )
        delta = self.lines.data[idx] - p[:, -3:, None, :2]
        cross = delta[..., 0] * direction[..., 1] - delta[..., 1] * direction[..., 0]
        loss = np.where(
            (alignment > 0.9) & (dist < 3),
            3 * cross**2 + (360 if short else 90) * (1 - alignment),
            18,
        )
        return p, c + np.mean(loss.min(axis=-1), axis=1)
