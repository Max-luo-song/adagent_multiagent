from lane_settle import SettlingPlanner
from agent_worker import bounded_step, index_roads
from verify_native_joint import D, rows, json, np
import pickle

d = D / "livev6/chain"
roads = next(iter(pickle.load(open(d / "scene.pkl", "rb")).values()))["map_features"]
p = SettlingPlanner(roads, index_roads(roads))
events = rows(d / "live.jsonl")
plans = [
    json.loads(l)
    for l in (d / "nexus.log").read_text().splitlines()
    if l.startswith('{"worker"')
]
k = "f2c07282f22455b8"
for m in plans:
    f = events[m["step"]]["frame"]
    prev = p.previous
    p.short_stop = True
    a, b = p.plan(f, m["raw"], bounded_step)
    p.previous = prev
    p.short_stop = False
    r, _ = p.plan(f, m["raw"], bounded_step)
    np.testing.assert_allclose(r[k], m["commands"][k], atol=1e-6)
    print(m["step"], np.round(r[k][1][:5], 3), np.round(a[k][1][:5], 3), flush=True)
