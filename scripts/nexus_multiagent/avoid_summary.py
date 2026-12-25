"""Evaluate identical vehicle/time samples up to the earliest recorded ego contact."""

from avoid_eval import load, get, root, target, geometry, series, np, json
from scene import H, RUN
import csv

out = H / "report/nexus_multiagent/avoidance_v1"
if RUN:
    out = out / RUN
out.mkdir(parents=True, exist_ok=True)
cases = [f"late_{a}/16_{b}" for a in ["stay", "edge"] for b in ["nx", "idm", "arc"]]
states = {c: load(c)[0] for c in cases}
metrics = {c: get(root / c / "eval.json") for c in cases}
stop = min(r["precontact_end_exclusive"] for r in metrics.values())
ids = metrics[cases[0]]["ids"]
ref = states[cases[0]]
for c, f in states.items():
    assert len(f) == 16 and metrics[c]["rendered"] and len(ids) == 11
    assert (metrics[c]["ids"] or ids) == ids
    for a, b in zip(f[:4], ref[:4]):
        assert a.keys() == b.keys()
        for k in a:
            np.testing.assert_allclose(a[k]["box"], b[k]["box"], atol=1e-4, rtol=0)
pairs = [
    (k, j)
    for k in ids
    for j in range(4, stop)
    if all(k in f[j] and k in f[j - 1] for f in states.values())
]
results = []
for c, f in states.items():
    r = metrics[c]
    slip = []
    for k, j in pairs:
        a, b = series(f[j - 1 : j + 1], k)
        h = a[4] + 0.5 * np.angle(np.exp(1j * (b[4] - a[4])))
        slip.append(abs(2 * (b[:2] - a[:2]) @ [-np.sin(h), np.cos(h)]))
    hits = []
    for j in range(4, min(16, r["precontact_end_exclusive"] + 1)):
        s = f[j - 1 : j + 1]
        e = series(s, "ego")
        for k in sorted(s[0].keys() & s[1].keys() - {"ego"}):
            z = series(s, k)
            if min(np.linalg.norm((z - e)[:, :2], axis=1)) > 20:
                continue
            t = geometry(e, z)["first"]
            if t is not None:
                hits.append((round((j - 1) * 0.5 + t, 2), k))
    hit = r["first"] or {}
    row = dict(
        case=c,
        pdm=r["pdm"],
        hit=hit.get("track_id"),
        sec=hit.get("time_s"),
        interp=min(hits, default=None),
        red_gap=round(r["actual"]["gap"], 4),
        swap_area=round(r["counterfactual"]["overlap"], 4),
        ego_delta=round(max(r["ego_delta_m"][:stop]), 4),
        bg_pairs=len(r["bg_contacts"]),
        last_sample=(stop - 1) * 0.5,
        n=len(pairs),
        mean_slip=round(np.mean(slip), 5),
        max_slip=round(max(slip), 5),
        passed=r["screen_pass"] and not hits,
    )
    scores = get(root / c / "tool06.json")["result"]["pdm_subscores"]["overall_average"]
    row.update(
        NC=scores["no_at_fault_collisions"],
        DAC=scores["drivable_area_compliance"],
        commands=r["commands"],
        rendered=r["render_count"],
    )
    lead = "a0161beb6cbc52b2"
    baseline = states[r["baseline"]]
    from avoid_eval import Polygon, corners, rows

    delta = {
        k: max(
            [
                np.linalg.norm(
                    np.subtract(f[j][k]["box"][:2], baseline[j][k]["box"][:2])
                )
                for j in range(4, stop)
                if k in f[j] and k in baseline[j]
            ]
            or [0]
        )
        for k in ids
    }
    row.update(
        lead_delta=round(delta[lead], 4),
        changed_over_half_meter=sum(int(x > 0.5) for x in delta.values()),
        max_bg_delta=round(max(delta.values()), 4),
    )
    if hit:
        actors = f[hit["step"]]
        row["first_area"] = round(
            Polygon(corners(actors["ego"]["box"]))
            .intersection(Polygon(corners(actors[hit["track_id"]]["box"])))
            .area,
            6,
        )
    else:
        row["first_area"] = None
    lag = (
        [x["latency"] for x in rows(root / c / "live.jsonl") if x.get("latency")]
        if r["ids"]
        else []
    )
    row["latency_s"] = round(float(np.mean(lag)), 4) if lag else None
    results.append(row)
    print(*row.values())
with open(out / "paired.csv", "w") as fp:
    writer = csv.DictWriter(fp, fieldnames=list(row))
    writer.writeheader()
    writer.writerows(results)
