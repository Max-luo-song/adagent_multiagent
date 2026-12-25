from joint_response import *
from scene import H
from chain_eval import box, interpolate
import csv

report = H / "report/nexus_multiagent/joint_v4"
report.mkdir(parents=True, exist_ok=True)
branches = ["open_stay", "open_shift", "occupied_shift", "occupied_stay"]


def trial(gap, seed, mode, g):
    d = json.loads((root / f"{gap}_{seed}.json").read_text())
    ids = d["ids"][1:]
    if mode == "idm":
        d = json.loads((root / f"idm{gap}.json").read_text())
    fs = d[g]["frames"][4:]
    if mode in ("nx", "cv"):
        plan = json.loads((out / f"{gap}_{mode}{seed}.json").read_text())[g]
        for i in range(10):
            fs[i + 1].update({k: plan[k][i] for k in ids})
    return fs, ids


def assess(fs, ids):
    hits = set()
    gap = 100.0
    k = ids[0]
    for i in range(101):
        j = min(i // 10, 9)
        f = interpolate(fs[j], fs[j + 1], i / 10 - j)
        for a in ids:
            b = box(f[a])
            for l, v in f.items():
                if l == a or abs(v[0] - f[a][0]) > 14 or abs(v[1] - f[a][1]) > 10:
                    continue
                q = box(v)
                if a == k:
                    gap = min(gap, b.distance(q))
                if b.intersection(q).area > 0.01:
                    hits.add(tuple(sorted([l, a])))
    return round(gap, 3), sorted(hits)


if __name__ == "__main__":
    with open(report / "scores.csv", "w") as fp:
        w = csv.writer(fp)
        w.writerow(
            ["gap", "mode", "seed", "case", "end_x", "end_y", "min_clearance", "hits"]
        )
        for gap in [18, 22]:
            for mode in ["nx", "cv", "idm", "raw"]:
                for seed in range(50, 58 if mode in ("nx", "raw") else 51):
                    for g in branches:
                        fs, ids = trial(gap, seed, mode, g)
                        k = ids[0]
                        assert np.allclose(fs[0][k][:2], [-gap, 3.4], atol=0.01)
                        w.writerow(
                            [gap, mode, seed, g, *fs[-1][k][:2], *assess(fs, ids)]
                        )
