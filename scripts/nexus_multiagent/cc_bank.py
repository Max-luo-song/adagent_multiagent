"""Paired synthetic conflict scenarios. All coordinates are metres, radians and seconds."""
import math
from itertools import product
from scene import D

ROOT = D / "cc_bank_v2"
TYPES = {
    "block": "横车在路口急停",
    "opposing": "横车穿越双向车流",
    "diagonal": "斜交路口抢行",
    "parallel": "横车连续穿越两排车",
    "pulse": "领车急刹后重新起步",
    "sweep": "慢车横穿两条同向车道",
}
LAYOUTS = range(6)
CASES = list(product(TYPES, LAYOUTS, [0, 1]))
NAMES = ["lead", "rear", "third", "fourth"]


def car(x, y, v, angle=0.):
    return [x, y, angle, v * math.cos(angle), v * math.sin(angle), 4.7, 1.9]


def setup(kind, layout, event):
    gap = [17, 20, 16, 22, 15, 19][layout]
    v = [7., 8., 6., 8.5, 7., 8.][layout]
    start = [20., 25., 18., 22., 35., 41.][layout]
    paired = kind in ("opposing", "parallel", "sweep")
    initial = {}
    roads = [[[-120, 0], [120, 0]]]
    if paired:
        reverse = kind == "opposing"
        direction = -1 if reverse else 1
        roads.append([[-120 * direction, 3.6], [120 * direction, 3.6]])
    for i, key in enumerate(NAMES):
        second = paired and i >= 2
        x = -start - gap * (i - 2 if second else i)
        if second:
            x -= [6, 1, 10, 4, 4, 1][layout]
            initial[key] = car(x * direction, 3.6, v, math.pi if reverse else 0.)
        else:
            initial[key] = car(x, 0, v)
    if kind == "pulse":
        def ego(t):
            u = max(t - .5, 0.) if event else 0.
            braking = min(2., u)
            recovery = min(2., max(0., u - 3.))
            loss = 2.8 * (braking * (u - braking / 2) - recovery * (u - 3 - recovery / 2))
            return car(v * t - loss, 0., v - 2.8 * (braking - recovery))
        return initial, roads, ego

    angle = math.radians([55, 120, 65, 135, 60, 125][layout]) if kind == "diagonal" else math.pi / 2
    speed = 4.5 if kind == "sweep" else 8.
    distance = speed * [2.6, 3.4, 4.3, 2.9, 2.8, 3.25][layout]
    if kind == "block":
        distance = [15., 17., 16., 14., 16., 18.][layout]
    dx, dy = math.cos(angle), math.sin(angle)
    roads.append([[-90 * dx, -90 * dy], [90 * dx, 90 * dy]])

    def ego(t):
        # The blocking car brakes to rest at the crossing or clears it at constant speed.
        # In the other pairs the control stops upstream and the event goes through.
        stop = event if kind == "block" else not event
        duration = 2 * (distance / speed - .5) if kind == "block" else 1.9
        u = min(duration, max(0., t - .5)) if stop else 0.
        path = speed * t - distance - .5 * speed * u * u / duration
        if stop:
            path -= speed * max(0., t - .5 - duration)
        return car(path * dx, path * dy, speed * (1 - u / duration), angle)
    return initial, roads, ego


def history(initial, ego):
    frames = []
    for j in range(-4, 1):
        t = j * .5
        frames.append(dict(ego=ego(t), **{
            k: [s[0] + t*s[3], s[1] + t*s[4], *s[2:]] for k, s in initial.items()
        }))
    return frames
