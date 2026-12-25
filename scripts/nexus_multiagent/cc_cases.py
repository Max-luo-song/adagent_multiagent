"""Synthetic conflict cases with matched lower-risk controls. Units are SI."""

import json
import math
from itertools import product

from scene import D

OUTPUT = D / "cc_conflicts_v1"
CASES = tuple(product(("queue", "crossing"), (0, 1), (False, True)))
STEPS = 16


def state(x, y, speed, vertical=False):
    return [x, y, math.pi / 2 if vertical else 0., 0. if vertical else speed,
            speed if vertical else 0., 4.7, 1.9]


def setup(kind, variant, risk):
    if kind == "queue":
        speed = 10.
        gap = (22., 17.)[variant]
        initial = {"lead": state(-gap, 0, speed), "rear": state(-2 * gap, 0, speed),
                   "tail": state(-3 * gap, 0, speed)}
        lines = {key: "horizontal" for key in initial}
        def ego(t):
            # Same pre-event history. Post-event leader brakes to a stop.
            u = min(max(0., t - 0.5), speed / 3.2) if risk else 0.
            x = speed * t - 1.6 * u**2 - max(0., t - 0.5 - speed / 3.2) * speed if risk else speed * t
            return state(x, 0, speed - 3.2 * u)
    else:
        start = (32., 21.)[variant]
        initial = {"lead": state(-18, 0, 6), "rear": state(-34, 0, 6),
                   "tail": state(-50, 0, 6)}
        lines = {key: "horizontal" for key in initial}
        def ego(t):
            # Approaching cross traffic either passes through or stops short.
            u = min(max(0., t - 0.5), 2.) if not risk else 0.
            offset = 8 * t - 2 * u**2 - max(0., t - 2.5) * 8 if not risk else 8 * t
            return state(0, offset - start, 8 - 4 * u, True)
    return initial, lines, ego


def history(kind, variant, risk):
    initial, _, ego = setup(kind, variant, risk)
    frames = []
    for i in range(-4, 1):
        t = i * .5
        frames.append(dict(ego=ego(t), **{
            key: [s[0] + t * s[3], s[1] + t * s[4], *s[2:]]
            for key, s in initial.items()
        }))
    return frames


def write(kind, variant, risk, policy, frames, decisions):
    path = OUTPUT / f"{kind}_{variant}_{int(risk)}_{policy}.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(kind=kind, variant=variant, risk=risk, policy=policy,
                                    dt=0.5, frames=frames, decisions=decisions), default=float))
    temp.replace(path)
    print(path.name, flush=True)
