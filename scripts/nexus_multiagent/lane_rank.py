"""Rank all evaluated examples by mean lateral error, retaining all seeds."""

from scene import *
import numpy as np, csv

d = D / "lane3921"
out = H / "report/nexus_multiagent/lane3921"
out.mkdir(exist_ok=True, parents=True)
samples = [json.loads(l) for l in (d / "samples.jsonl").read_text().splitlines()]
res = []
for c in json.loads((d / "candidates.json").read_text()):
    rec = [x for x in samples if x["id"] == c["id"] and x["token"] == c["token"]]
    if not rec:
        continue
    assert [x["seed"] for x in rec] == list(range(4))
    p = np.array(c["xy"])
    y = np.array([x["lat"] for x in rec])
    t = np.array(rec[0]["truth"])
    y = y[:, : len(t)]
    v = (p[3, 1] - p[2, 1]) * np.arange(1, len(t) + 1)
    err = abs(y - t).mean(axis=1)
    cv = abs(v - t).mean()
    gain = cv - err.mean()
    res.append(
        [
            c["token"][-16:],
            c["id"],
            *np.round(
                [
                    p[3, 0],
                    p[3, 1],
                    p[3, 1] - p[0, 1],
                    t[-1],
                    v[-1],
                    *y[:, -1],
                    cv,
                    err.mean(),
                    gain,
                ],
                3,
            ),
        ]
    )
res.sort(key=lambda r: -r[-1])
with open(out / "rank.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        "scene track x0 y0 history_dy observed_dy cv_dy seed0 seed1 seed2 seed3 cv_MAE nexus_MAE gain".split()
    )
    w.writerows(res)
for r in res:
    print(*r)
