"""Audit matched native runs. Keep pilot and held-out samples separate."""

import traffic_eval as ev
from traffic_eval import np, json, load, B, out, K
from itertools import product
from chain_eval import box, interpolate


def audit(group, seeds):
    ev.root = K.parent / group
    rows = []
    for seed, b in product([0, *seeds], [0, 1]):
        pair = []
        for s in [0, 1]:
            p = ev.root / f"{seed}_{b}_{s}.json"
            a = load(p)
            r = ev.row(p)
            fs = a["frames"]
            gaps = []
            for tick in range(161):
                j = min(tick // 10, 15)
                q = interpolate(fs[j], fs[j + 1], tick / 10 - j)
                car = box(q[B])
                gaps.extend(car.distance(box(v)) for k, v in q.items() if k != B)
            r["gap"] = round(min(gaps), 3)
            r["group"] = group
            r["paired"] = False
            ds = a["decisions"]
            r["converged"] = sum(d["ok"] for d in ds)
            r["latencies"] = [d["elapsed"] for d in ds]
            if seed:
                assert all(
                    d.get("observed_only", False)
                    == (group in ("traffic_observed", "traffic_constant"))
                    for d in ds
                )
                assert all(
                    (d["hash"] == "constant") == (group == "traffic_constant")
                    for d in ds
                )
            for f in a["frames"]:
                assert all(np.isfinite(x).all() for x in f.values())
            if s == 0:
                before = a
            else:
                assert a["frames"][0] == before["frames"][0]
                if seed and group in ("traffic_observed", "traffic_constant"):
                    d0, d1 = before["decisions"][0], ds[0]
                    assert d0["hash"] == d1["hash"]
                    for k in d0["plan"]:
                        np.testing.assert_allclose(
                            d0["plan"][k][:2], d1["plan"][k][:2], atol=1e-5
                        )
                    if group == "traffic_observed":
                        assert before["decisions"][1]["hash"] != ds[1]["hash"]
                r["paired"] = bool(
                    r["stable"]
                    and not pair[0]["hits"]
                    and pair[0]["lane"] == 1
                    and pair[0]["min_vx"] >= 0
                )
            pair.append(r)
        rows += pair
    return rows


def summarize(rows):
    res = {}
    for name, x in rows.items():
        a = [r for r in x if r["s"]]

        def avg(k):
            return round(float(np.mean([r[k] for r in a])), 3)

        ts = [v for r in a for v in r["latencies"]]
        res[name] = dict(
            n=len(a),
            contacts=sum(bool(r["hits"]) for r in a),
            stable=sum(r["stable"] for r in a),
            paired=sum(r["paired"] for r in a),
            outer=sum(r["paired"] and r["lane"] == 2 for r in a),
            min_gap=min(r["gap"] for r in a),
            progress=avg("progress"),
            brake=avg("peak_brake"),
            jerk=avg("jerk"),
            stay_changes=sum(r["stable"] for r in x if not r["s"]),
            stay_hits=sum(bool(r["hits"]) for r in x if not r["s"]),
            latency=np.round(np.percentile(ts, [50, 95]), 3).tolist() if ts else [],
        )
        print(name, res[name], flush=True)
    return res


if __name__ == "__main__":
    import sys

    groups = {
        "traffic_observed": range(400, 408),
        "traffic_native": [203, 300, 301, 302],
    }
    if "cv" in sys.argv:
        groups["traffic_constant"] = [1]
    if "all" in sys.argv:
        groups["traffic_loop"] = [
            203,
            204,
            217,
            221,
            239,
            245,
            254,
            260,
            *range(300, 316),
        ]
    table = {}
    for group, seeds in groups.items():
        rows = audit(group, seeds)
        (out / (group + ".json")).write_text(json.dumps(rows, indent=2))
        if group == "traffic_observed":
            table["IDM"] = [r for r in rows if not r["seed"]]
        table[group] = [
            r
            for r in rows
            if r["seed"] and (r["seed"] >= 300 or group == "traffic_constant")
        ]
    summary = summarize(table)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
