from scene import *
import numpy as np
from concurrent.futures import ThreadPoolExecutor

K = D / "chain"
K.mkdir(exist_ok=True)
root = H / "adagent/mcp_servers/worldengine/runtime"


def inspect(d):
    w = d / "output/simulation/WE_output"
    f = w / "native_collision_states.jsonl"
    if not f.is_file():
        return None
    try:
        r = json.loads((w / "native_collision_report.json").read_text())
        k = r["target_track"]
        a = [json.loads(l)["actors"] for l in f.read_text().splitlines()]
        if not k or len(a) < 9:
            return None
        start = 3
        if k not in a[start]:
            return None
        e = np.array([b["ego"]["box"] for b in a])
        h = e[start, 4]
        R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
        p = (e[:, :2] - e[start, :2]) @ R
        q = (
            np.array([b.get(k, {"box": [np.nan, np.nan]})["box"][:2] for b in a])
            - e[start, :2]
        ) @ R
        tc = r.get("first_collision") or {}
        best = -100
        hit = None
        for i in range(4, len(a) - 2):
            if not np.isfinite(q[i]).all() or not -1 < q[i, 0] - p[i, 0] < 32:
                continue
            into = abs(q[3, 1]) - abs(q[i, 1])
            lat = abs(p[i, 1])
            for t in range(i + 2, len(a)):
                dy = abs(p[t, 1]) - lat
                s = (
                    min(3.5, dy)
                    + min(3.5, into)
                    - max(0, abs(q[i, 1]) - 1.5)
                    - max(0, lat - 1)
                    - max(0, 2.5 - abs(q[3, 1]))
                )
                if s > best:
                    best = s
                    hit = [i, t, *q[3], *q[i], *p[i], *p[t]]
        if not hit:
            return None
        return dict(
            run=d.name,
            k=k,
            score=round(best, 3),
            coords=np.round(hit, 2).tolist(),
            contact=tc,
            token=json.loads(f.read_text().splitlines()[0])["scene_id"],
            n=len(a),
        )
    except Exception as ex:
        return dict(error=str(ex)[:100])


if __name__ == "__main__":
    with ThreadPoolExecutor(8) as pool:
        rr = list(pool.map(inspect, sorted(root.glob("run_20*"), reverse=True)))
    valid = sorted([r for r in rr if r and "score" in r], key=lambda r: -r["score"])
    (K / "scan.json").write_text(json.dumps(valid, indent=2))
    print(len(rr), len(valid), len([r for r in rr if r and "error" in r]))
    for r in valid[:10]:
        print(r["run"], r["k"], r["coords"], bool(r["contact"]))
