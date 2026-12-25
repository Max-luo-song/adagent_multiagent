"""Score every seed. Distinguish contacts elsewhere and focal interactions."""

from chain_eval import K, load, check, H, interpolate, box, np, json, Path, os
import sys

ROOT = K.parent / "free_response"
OUT = H / "report/nexus_multiagent/free_response"
if os.environ.get("NEXUS_RUN"):
    OUT = OUT / os.environ["NEXUS_RUN"]
OUT.mkdir(exist_ok=True, parents=True)


def run(name):
    d = load(ROOT / (name + ".json"))
    a, b, c, f = d["ids"]
    out = {}
    for g in ["stay", "shift"]:
        fs = d[g]["frames"]
        if not name.startswith("idm"):
            for l, p in enumerate(d[g]["plans"]):
                assert p["t"] == 3 + 2 * l and p["slots"][0] == "ego"
                for k in [b, c, f]:
                    for j in [0, 1]:
                        xy = np.array(p["model"][k][j][:2])
                        assert np.isfinite(xy).all()
        m = check(d, g)
        x = np.array([v[b][:5] for v in fs[3:]])
        m.update(
            ego_contact=m["hits"].get("/".join(sorted([b, "ego"]))),
            rear_contact=min(
                (t for pair, t in m["hits"].items() if b in pair.split("/")),
                default=None,
            ),
            speed_5s=float(x[10, 3]),
            speed_4s=float(x[8, 3]),
            max_y=float(x[:, 1].max()),
            vel_error=float(
                np.mean(
                    np.linalg.norm(
                        np.diff(x[:, :2], axis=0) * 2
                        - 0.5 * (x[1:, 3:5] + x[:-1, 3:5]),
                        axis=1,
                    )
                )
            ),
        )
        out[g] = m
    fs = d["stay"]["frames"]
    gs = d["shift"]["frames"]
    for i in range(20):
        np.testing.assert_allclose(fs[i][a], gs[i][a])
        np.testing.assert_allclose(
            np.array(fs[i]["ego"])[[0, 3]], np.array(gs[i]["ego"])[[0, 3]]
        )
        if i <= 9 and "plan" not in name:
            for k in [a, b, c, f, "ego"]:
                np.testing.assert_allclose(fs[i][k], gs[i][k])
    out["delta"] = {
        str(t * 0.5): np.round(
            np.array(gs[t + 3][b][:5]) - fs[t + 3][b][:5], 6
        ).tolist()
        for t in range(17)
    }
    return out


def summary(rows):
    report = {}
    for model in ["idm", "nx", "plan", "raw", "rawplan", "axis", "axisplan"]:
        cases = [r for k, r in rows.items() if k.rstrip("0123456789") == model]
        if not cases:
            continue
        m = report[model] = dict(n=len(cases))
        for g in ("stay", "shift"):
            rr = [r[g] for r in cases]
            m[g] = {
                k: sum(x[k] is not None for x in rr)
                for k in ["first_cross_s", "ego_contact", "rear_contact", "first_hit"]
            }
            m[g]["clean_cross"] = sum(
                x["first_cross_s"] is not None and x["rear_contact"] is None for x in rr
            )
            m[g]["first_overlap_s"] = min(
                (x["first_hit"] for x in rr if x["first_hit"] is not None), default=None
            )
            m[g]["max_y"] = max(x["max_y"] for x in rr)
        for t in ["4.0", "4.5", "5.0", "5.5", "6.0", "7.0", "8.0"]:
            vals = [
                x["delta"][t]
                for x in cases
                if all(
                    x[g]["rear_contact"] is None or x[g]["rear_contact"] > float(t)
                    for g in ["stay", "shift"]
                )
            ]
            if vals:
                d = np.array(vals)
                m[t] = dict(
                    n=len(vals),
                    mean_dy=d[:, 1].mean(),
                    mean_dvx=d[:, 3].mean(),
                    slower=int((d[:, 3] < 0).sum()),
                    outward=int((d[:, 1] > 0).sum()),
                )
            valid = [
                x
                for x in cases
                if all(
                    x[g]["first_hit"] is None or x[g]["first_hit"] > float(t)
                    for g in ["stay", "shift"]
                )
            ]
            if valid:
                dy = [x["delta"][t][1] for x in valid]
                vx = [
                    x["delta"][t][0] - x["delta"][str(float(t) - 1)][0] for x in valid
                ]
                m[t]["before_any_contact"] = dict(
                    n=len(valid),
                    dy=np.mean(dy),
                    outward=sum(v > 0 for v in dy),
                    dvx_displacement=np.mean(vx),
                    slower=sum(v < 0 for v in vx),
                    dvx_decoder=np.mean([x["delta"][t][3] for x in valid]),
                )
        print(model, m["shift"], m.get("5.0"), m.get("6.0"))
    return report


if __name__ == "__main__":
    paths = ["idm"] + [
        g + str(i)
        for g in sys.argv[1:] or ["nx", "plan", "raw", "rawplan", "axis", "axisplan"]
        for i in range(18, 34)
    ]
    records = {name: run(name) for name in paths}
    (OUT / "scores.json").write_text(
        json.dumps(dict(summary=summary(records), cases=records), indent=2)
    )
