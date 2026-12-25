"""Longitudinal tracking for explicitly selected traffic on the straight-road bench."""

import numpy as np


def half_extent(state, size):
    heading = state[2]
    c, s = abs(np.cos(heading)), abs(np.sin(heading))
    length, width = size
    return np.array([(c * length + s * width) / 2, (s * length + c * width) / 2])


def cruise_plan(snapshot, forecast, key, target_speed):
    """Use predicted lane occupancy to choose a speed and keep the current lane."""
    initial = np.asarray(snapshot[key], dtype=float)
    if abs(initial[2]) > 0.08 or abs(initial[4]) > 0.25 or initial[3] < 0:
        return None, []
    if not np.isfinite(target_speed) or target_speed <= 0:
        raise ValueError("Cruise target must be a positive finite longitudinal speed")
    position, lane_y, _, speed, _, length, width = initial
    horizon = len(next(iter(forecast.values()))) - 1
    commands = []
    leaders = []
    for step in range(1, horizon + 1):
        desired = target_speed
        leader = None
        # Evaluate relative to the follower's position at the same time.
        for other, track in forecast.items():
            if other == key:
                continue
            front = track[step]
            longitudinal, lateral = half_extent(front, snapshot[other][5:7])
            gap = front[0] - (position + 0.5 * speed) - length / 2 - longitudinal
            if (
                front[0] <= position
                or abs(front[1] - lane_y) > width / 2 + lateral + 0.2
            ):
                continue
            following_speed = max(0.0, front[3] + (gap - 3.0 - 1.1 * speed) / 2.0)
            if following_speed < desired:
                desired = following_speed
                leader = other
        next_speed = max(0.0, speed + np.clip(desired - speed, -1.75, 0.75))
        position += 0.25 * (speed + next_speed)
        speed = next_speed
        commands.append([position, lane_y, 0.0, speed, 0.0])
        leaders.append(leader)
    return commands, leaders


def clear_during_execution(snapshot, forecast, key, candidate):
    """Reject an alternative if its inflated boxes could overlap in the next second."""
    start = np.asarray(snapshot[key][:5])
    motion = np.vstack((start, candidate))
    own_size = snapshot[key][5:7]
    for other, track in forecast.items():
        if other == key:
            continue
        size = snapshot[other][5:7]
        for i in range(2):
            for fraction in np.linspace(0, 1, 6):
                a = motion[i] + fraction * (motion[i + 1] - motion[i])
                b = track[i] + fraction * (track[i + 1] - track[i])
                margin = half_extent(a, own_size) + half_extent(b, size) + [0.5, 0.15]
                if np.all(abs(a[:2] - b[:2]) < margin):
                    return False
    return True


def apply_cruise(plan, fixed, targets):
    """Keep the joint lane-selection plan and replace eligible longitudinal motion."""
    initial = fixed[0]
    forecast = {
        key: np.asarray(
            [
                v[:5],
                *(plan[key] if key in plan else [f[key][:5] for f in fixed[1:]]),
            ]
        )
        for key, v in initial.items()
    }
    records = {}
    for key, speed in targets.items():
        if key not in plan:
            raise ValueError(
                f"Traffic cruise vehicle {key} is not controlled by this plan"
            )
        candidate, leaders = cruise_plan(initial, forecast, key, speed)
        applied = candidate is not None and clear_during_execution(
            initial, forecast, key, candidate
        )
        records[key] = {
            "applied": applied,
            "target_mps": speed,
            "leaders_next_second": leaders[:2],
        }
        if applied:
            plan[key] = candidate
            forecast[key][1:] = candidate
    return records
