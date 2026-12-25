from free_eval import np, Path, json, load, H, os, box, interpolate, ROOT
from itertools import product

ROOT = ROOT.parent / "brake_trial"
OUT = H / "report/nexus_multiagent/brake_trial"
if os.environ.get("NEXUS_RUN"):
    OUT = OUT / os.environ["NEXUS_RUN"]
OUT.mkdir(exist_ok=True, parents=True)


def interpolate_at(fs, t):
    u = 4 + t * 2
    i = int(u)
    return interpolate(fs[i], fs[min(i + 1, 14)], u - i)


def contact(fs, k):
    first = {}
    for n in range(101):
        t = n / 20
        f = interpolate_at(fs, t)
        b = box(f[k])
        for j, v in f.items():
            if (
                j != k
                and np.linalg.norm(v[:2] - f[k][:2]) < 9
                and b.intersection(box(v)).area > 0.01
            ):
                first.setdefault(j, t)
    return first


def brake(fs, k, delay=0, change=False):
    # Keep exogenous actors fixed. Test contact with the ego at 50 ms samples.
    times = np.arange(101) * 0.05
    ref = [interpolate_at(fs, t) for t in times]
    b = ref[0][k]
    speed = b[3]

    def sim(a):
        t = times
        dt = np.clip(t - delay, 0, speed / a)
        x = b[0] + speed * (np.minimum(t, delay) + dt) - a * dt**2 / 2
        u = np.clip(t / 3, 0, 1)
        y = b[1] + 3.4 * change * u**3 * (10 - 15 * u + 6 * u * u)
        vy = 3.4 * change * 10 * u * u * (1 - u) ** 2
        angle = np.arctan2(vy, np.maximum(0.00001, speed - a * dt))
        return np.stack(
            [
                x,
                y,
                angle,
                speed - a * dt,
                vy,
                np.full_like(x, b[5]),
                np.full_like(x, b[6]),
            ],
            axis=1,
        )

    ego = [box(r["ego"]) for r in ref]

    def ok(a):
        e = ref[-1]["ego"]
        if b[0] + speed * delay + speed**2 / (2 * a) > e[0] - (b[5] + e[5]) / 2:
            return False
        return all(p.intersection(box(v)).area <= 0.01 for v, p in zip(sim(a), ego))

    if change:
        hits = set()
        for r, v in zip(ref, sim(2.5)):
            for j, x in r.items():
                if (
                    j != k
                    and np.linalg.norm(x[:2] - v[:2]) < 9
                    and box(v).intersection(box(x)).area > 0.01
                ):
                    hits.add(j)
        return sorted(hits)
    lo, hi = 0, 20
    if not ok(hi):
        return None
    for _ in range(15):
        mid = (lo + hi) / 2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return round(hi, 3)


def measure(d, lane):
    b = d["ids"][1]
    g = d["gap"]
    x = d[lane + "_shift"]["frames"]
    y = d[lane + "_stay"]["frames"]
    for i in range(5):
        for k in x[i]:
            np.testing.assert_allclose(x[i][k], y[i][k], atol=1e-5)
    for i in range(15):
        np.testing.assert_allclose(
            np.array(x[i]["ego"])[[0, 3]], np.array(y[i]["ego"])[[0, 3]]
        )
        np.testing.assert_allclose(x[i][d["ids"][0]], y[i][d["ids"][0]])
    assert abs(x[4]["ego"][0] - x[4][b][0] - g) < 1e-5
    assert abs(x[4][b][3] - 9.5) < 1e-5
    r = {}
    for tag, fs in [("shift", x), ("stay", y)]:
        hits = contact(fs, b)
        end = min(hits.values(), default=5.01)
        ys = [f[b][1] for i, f in enumerate(fs) if 4 <= i and (i - 4) * 0.5 < end]
        r[tag] = dict(
            hits=hits,
            cross=max(ys) > 5.1,
            clean=not hits and all(f[b][1] > 5.1 for f in fs[-3:]),
            max_y=max(ys),
        )
    r["dy1"] = x[6][b][1] - y[6][b][1]
    r["dx1"] = x[6][b][0] - y[6][b][0]
    return r


def main():
    from chain_options import local

    report = {}
    for g, lane in product([28, 16], ["open", "occupied"]):
        cases = []
        first = load(ROOT / f"{g}_34.json")
        fs = first[lane + "_shift"]["frames"]
        b = first["ids"][1]
        limits = [brake(fs, b, t) for t in (0, 0.5, 1)]
        probe = brake(fs, b, change=True)
        for seed in range(34, 50):
            d = load(ROOT / f"{g}_{seed}.json")
            assert d["seed"] == seed
            for branch in ["stay", "shift"]:
                run = d[lane + "_" + branch]
                assert len(run["plans"]) == 5 and len(run["frames"]) == 15
                for j, p in enumerate(run["plans"]):
                    for k in d["ids"][1:]:
                        for u in (0, 1):
                            np.testing.assert_allclose(
                                local(p["model"][k][u])[:5],
                                run["frames"][5 + 2 * j + u][k][:5],
                                atol=1e-6,
                            )
                for x, y in zip(
                    d["open_" + branch]["plans"], d["occupied_" + branch]["plans"]
                ):
                    assert x["slots"] == [k for k in y["slots"] if k != "zz_outer"]
            cases.append(measure(d, lane))
        m = dict(
            braking=limits,
            example_hits=probe,
            contact=sum("ego" in r["shift"]["hits"] for r in cases),
            any_hits=sum(bool(r["shift"]["hits"]) for r in cases),
            cross=sum(r["shift"]["cross"] for r in cases),
            clean=sum(r["shift"]["clean"] for r in cases),
            stay_cross=sum(r["stay"]["cross"] for r in cases),
            stay_hit=sum(bool(r["stay"]["hits"]) for r in cases),
            dy1=np.mean([r["dy1"] for r in cases]),
            dx1=np.mean([r["dx1"] for r in cases]),
        )
        m["idm"] = measure(load(ROOT / f"idm{g}.json"), lane)
        print(g, lane, m, flush=True)
        report[f"{g}_{lane}"] = dict(**m, cases=cases)
    (OUT / "scores.json").write_text(json.dumps(report, indent=2))


def historical():
    rows = []
    for i in range(18, 34):
        d = load(
            H
            / f"artifacts/nexus_multiagent/free_response/axisplan{i}.json"
        )
        k = d["ids"][1]
        fs = d["shift"]["frames"][5:]
        b = fs[4][k]
        vx = b[3]
        diff = 2 * (b[0] - fs[3][k][0])
        row = dict(
            seed=i, gap=fs[4]["ego"][0] - b[0], vx=vx, diff=diff, hits=contact(fs, k)
        )
        for name, s in [("decoded", vx), ("position", diff)]:
            b[3] = max(0, s)
            row[name] = [brake(fs, k, t) for t in [0, 0.5]]
        rows.append(row)
    (OUT / "historical.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
    historical()
