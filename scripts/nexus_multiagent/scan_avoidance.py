"""Retrospective screen. Extrapolated trajectories never enter a policy."""

from pathlib import Path
from scene import H
from audit import Polygon, corners
import numpy as np, json, sys


def scan(p):
    d = json.loads(p.read_text())
    k = d["target_track"]
    rows = [
        json.loads(line)
        for line in p.with_name("native_collision_states.jsonl")
        .read_text()
        .splitlines()
    ]
    a = d["policy_takeover_step"]

    def state(f, j):
        q = f["actors"][j]
        return np.array([*q["box"], *q["velocity"][:2]], float)

    r = dict(
        path=str(p),
        scene=d["scene_id"],
        target=k,
        collision=d["any_collision_detected"],
        steps=len(rows),
    )
    if r["collision"] or k not in rows[a]["actors"]:
        return r
    e = state(rows[a], "ego")
    g = state(rows[a], k)
    R = np.array([[np.cos(e[4]), -np.sin(e[4])], [np.sin(e[4]), np.cos(e[4])]])
    metrics = []

    def poly(q):
        return Polygon(corners(q[:5]))

    for j in range(a, len(rows) - 1):
        if any(k not in z["actors"] for z in rows[j : j + 2]):
            break
        for u in np.linspace(0, 1, 11):
            t = (j + u - a) * 0.5

            def at(key):
                x, y = [state(z, key) for z in rows[j : j + 2]]
                delta = y - x
                delta[4] = np.angle(np.exp(1j * delta[4]))
                return x + u * delta

            v = at("ego")
            b = at(k)
            straight = e.copy()
            straight[:2] += t * e[5:]
            metrics.append(
                [
                    t,
                    poly(v).distance(poly(b)),
                    poly(straight).intersection(poly(b)).area,
                    ((v[:2] - straight[:2]) @ R)[1],
                    np.linalg.norm(v[5:]),
                ]
            )
    if not metrics:
        return r
    m = np.array(metrics)
    idx = m[:, 2].argmax()
    r.update(
        gap=m[:, 1].min(),
        overlap=m[:, 2].max(),
        at=m[idx, 0],
        lat=m[idx, 3],
        speed0=m[0, 4],
        speed=m[idx, 4],
        max_lat=abs(m[:, 3]).max(),
        observed_s=m[-1, 0],
    )
    return r


root = H / "adagent/mcp_servers/worldengine/runtime"
data = [
    scan(p)
    for p in sorted(
        root.glob("*/output/simulation/WE_output/native_collision_report.json")
    )
]
Path(sys.argv[1]).write_text(json.dumps(data, indent=2))
for r in data:
    if "gap" in r:
        print(
            r["scene"][-8:],
            np.round(
                [
                    r[k]
                    for k in (
                        "gap",
                        "overlap",
                        "lat",
                        "speed0",
                        "speed",
                        "max_lat",
                        "observed_s",
                    )
                ],
                2,
            ),
        )
