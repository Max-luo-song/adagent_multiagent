"""One-step intervention on planning context only. Never run against a live engine."""

from native_joint import Planner
from agent_worker import bounded_step, index_roads
from verify_native_joint import rows, report, dest, np, json
import csv, pickle
import sys

tag = "livev8" if "--v8" in sys.argv else "livev7" if "--v7" in sys.argv else "livev6"
if any(arg in sys.argv for arg in ("--v6","--v7","--v8")):
    from lane_settle import SettlingPlanner as Planner

    dest = dest.with_name(tag)
    report = report.with_name(tag)
    report.mkdir(exist_ok=True)
d = dest / "chain"
roads = next(iter(pickle.load(open(d / "scene.pkl", "rb")).values()))["map_features"]
p = Planner(roads, index_roads(roads))
if "--v8" in sys.argv:p.braking_only=True
if "--v7" in sys.argv or "--v8" in sys.argv:
    p.short_stop = True
events = rows(d / "live.jsonl")
plans = [
    json.loads(l)
    for l in (d / "nexus.log").read_text().splitlines()
    if l.startswith('{"worker"')
]
assert len(plans) == 6
k = "f2c07282f22455b8"
queue = {"14d8976e18fc56c6", "320fcd2e718456f5"}
h = events[3]["frame"]["ego"][2]
R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
with open(report / "probe.csv", "w") as fp:
    w = csv.writer(fp)
    w.writerow(["time", "removed", "dx_next", "dy_next", "dx_plan_end", "dy_plan_end"])
    for m in plans:
        t = m["step"]
        frame = events[t]["frame"]
        assert queue.isdisjoint(m["raw"])
        last=getattr(p,"last_speed",{})
        prev = p.previous
        ab, b = p.plan(
            {i: v for i, v in frame.items() if i not in queue}, m["raw"], bounded_step
        )
        p.last_speed=last
        p.previous = prev
        a, z = p.plan(frame, m["raw"], bounded_step)
        for v in a:
            np.testing.assert_allclose(a[v], m["commands"][v], atol=1e-6)
        r = [
            t * 0.5,
            len(queue & frame.keys()),
            *(np.subtract(a[k][-1][:2], ab[k][-1][:2]) @ R),
            *(np.subtract(z[k][-1][:2], b[k][-1][:2]) @ R),
        ]
        w.writerow(r)
        print(np.round(r, 3), flush=True)
