"""Straight-route speed supervisor for the synthetic CC benchmark."""

import math


def speed_command(key, frame, nominal, desired):
    x, y, h, vx, _, length, width = frame[key]
    sign = 1 if math.cos(h) > 0 else -1
    speed = abs(vx)
    target = max(0.0, 0.75 * desired + 0.25 * nominal)
    reason = "cruise"
    # In a queue, react to the closest vehicle between us and the junction.
    ahead = [
        (sign * (s[0] - x), k)
        for k, s in frame.items()
        if k != key
        and abs(math.sin(s[2])) < 0.05
        and sign * (s[0] - x) > 0
        and abs(s[1] - y) <= (width + s[6]) / 2 + 0.2
    ]
    nearest, leader = min(ahead, default=(math.inf, None))
    for other, state in frame.items():
        if other == key:
            continue
        ox, oy, angle, ux, uy, size, breadth = state
        if abs(math.sin(angle)) < 0.05:
            gap = sign * (ox - x) - (length + size) / 2
            if other != leader:
                continue
            limit = max(0.0, sign * ux + 0.52 * (gap - 3.0 - 1.25 * speed))
        else:
            # Estimate when the cross-traffic rectangle fully clears our lane.
            reach = (
                abs(math.sin(angle)) * size / 2
                + abs(math.cos(angle)) * breadth / 2
                + width / 2
                + 0.5
            )
            if oy > y + reach:
                continue
            if uy < 0.1 and oy < y - reach:
                continue
            center = ox + (y - oy) / math.tan(angle)
            distance = sign * (center - x)
            if nearest < distance:
                continue
            stop_gap = (
                distance
                - length / 2
                - 1.5
                - (breadth + width) / (2 * abs(math.sin(angle)))
            )
            if distance < -length:
                continue
            clearance = (y + reach - oy) / max(0.01, uy)
            if stop_gap > max(speed, desired) * (clearance + 0.35):
                continue
            limit = min(
                max(0.0, stop_gap / max(0.5, clearance + 0.35)),
                math.sqrt(max(0.0, 5.0 * stop_gap)),
            )
        if limit < target:
            reason, target = other, limit
    new = max(0.0, min(speed + 1.0, max(speed - 2.0, target)))
    return [x + sign * 0.25 * (speed + new), y, sign * new, 0.0, h, 0.0], reason


def supervise(frame, plans, initial):
    result = {key: [] for key in plans}
    reasons = []
    for j in range(2):
        nxt, why = {}, {}
        for key in plans:
            command, why[key] = speed_command(
                key, frame, abs(plans[key][j][2]), abs(initial[key][3])
            )
            result[key].append(command)
            x, y, vx, vy, h, _ = command
            nxt[key] = [x, y, h, vx, vy, *frame[key][5:]]
        reasons.append(why)
        for key, s in frame.items():
            if key not in plans:
                nxt[key] = [s[0] + 0.5 * s[3], s[1] + 0.5 * s[4], *s[2:]]
        frame = nxt
    return result, reasons
