from joint_check import *
from itertools import combinations

rows = list(csv.DictReader(open(report / "scores.csv")))
assert len(rows) == 144
for mode in ["nx", "cv", "raw", "idm"]:
    r = [x for x in rows if x["mode"] == mode]
    print(
        mode,
        len(r),
        sum(x["hits"] != "[]" for x in r),
        sum(abs(float(x["end_y"]) - 3.4) > 1.7 for x in r),
    )
effects = []
for gap in (18, 22):
    for seed in range(50, 58):
        data = json.loads((root / f"{gap}_{seed}.json").read_text())
        k = data["ids"][1]
        for g in branches:
            f, ids = trial(gap, seed, "nx", g)
            ab, _ = trial(gap, 50, "cv", g)
            raw, _ = trial(gap, seed, "raw", g)
            stay, _ = trial(gap, seed, "raw", g.split("_")[0] + "_stay")
            assert f[0] == stay[0]
            for a, b in zip(f, stay):
                for l in set(a) - set(ids) - {"ego"}:
                    assert a[l] == b[l]
            diffs = [
                max(
                    np.linalg.norm(np.subtract(a[l][:2], b[l][:2]))
                    for a, b in zip(f, ab)
                )
                for l in ids
            ]
            dy = max(abs(a[k][1] - b[k][1]) for a, b in zip(raw, stay))
            effects.append(
                [gap, seed, g, int(abs(f[-1][k][1] - ab[-1][k][1]) > 1.7), *diffs, dy]
            )
            if seed == 50:
                hits = set()
                for i in range(101):
                    j = min(9, i // 10)
                    q = interpolate(f[j], f[j + 1], i / 10 - j)
                    for a, b in combinations(
                        [
                            l
                            for l, v in q.items()
                            if -32 < v[0] < 48 and -1.7 < v[1] < 8.5
                        ],
                        2,
                    ):
                        if (
                            abs(q[a][0] - q[b][0]) < 9
                            and box(q[a]).intersection(box(q[b])).area > 0.01
                        ):
                            hits.add((a, b))
                print(gap, g, hits)
with open(report / "effects.csv", "w") as fp:
    w = csv.writer(fp)
    w.writerow(
        [
            "gap",
            "seed",
            "arm",
            "lane_changed_by_Nexus",
            "max_rear_xy",
            "max_outer_lead_xy",
            "max_middle_lead_xy",
            "raw_rear_max_dy_vs_hold",
        ]
    )
    w.writerows(effects)
print(
    "lane changes vs cv",
    sum(r[3] for r in effects),
    "mean max delta",
    np.mean([r[4:7] for r in effects], 0),
)
