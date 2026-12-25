from chain_eval import load, box, interpolate, K, H, json, np, combinations
from merge_refine import refine
from concurrent.futures import ProcessPoolExecutor

root = K.parent / "merge_probe"
out = H / "report/nexus_multiagent/merge"
import os

if os.getenv("NEXUS_RUN"):
    out = out / os.environ["NEXUS_RUN"]
out.mkdir(exist_ok=True, parents=True)
B = "2bffa3ebdb7750c9"


def score(fs):
    hits = {}
    for i in range(161):
        q = interpolate(fs[i // 10], fs[min(16, i // 10 + 1)], i % 10 / 10)
        for k, l in combinations(q, 2):
            if (
                np.linalg.norm(q[k][:2] - q[l][:2]) < 9
                and box(q[k]).intersection(box(q[l])).area > 0.01
            ):
                hits.setdefault(k + " / " + l, i * 0.05)
    b = np.array([f[B] for f in fs])
    v = np.diff(b[:, :2], axis=0) * 2
    lane = int(round(b[-1, 1] / 3.4))
    stable = bool(
        abs(lane - 1) == 1
        and np.all(abs(b[-3:, 1] - lane * 3.4) < 0.85)
        and abs(v[-1, 1]) < 0.75
        and not hits
        and min(v[:, 0]) >= 0
    )
    return dict(
        lane=lane,
        stable=stable,
        hits=hits,
        change=bool(np.all(b[-3:, 1] > 5.1)),
        end=float(b[-1, 1]),
        vx=float(v[-1, 0]),
        peak_a=float(np.linalg.norm(np.diff(v, axis=0) * 2, axis=1).max()),
        min_vx=float(v[:, 0].min()),
    )


import pickle

state = next(iter(pickle.load(open(K / "scene.pkl", "rb")).values()))["object_track"][
    "ego"
]["state"]
h = state["heading"][3]
o = state["position"][3, :2]
R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])


def local_array(v):
    return np.column_stack(((v[:, :2] - o) @ R, v[:, 2] - h, v[:, 3:5] @ R)).tolist()


def run(path):
    rows = []
    for shift, a in enumerate(load(path)):
        for i in range(13, 17):
            a["fixed"].append(
                {
                    k: [v[0] + 0.5 * v[3], v[1] + 0.5 * v[4], *v[2:]]
                    for k, v in a["fixed"][-1].items()
                }
            )
        a["prior"] = {k: local_array(np.array(v)) for k, v in a["model"].items()}
        for mode in ["raw", "joint", "constant"]:
            f = a["fixed"]
            prior = a["prior"]
            success = True
            if mode == "constant":
                prior = {
                    k: [
                        (
                            np.array(f[0][k][:2]) + t * 0.5 * np.array(f[0][k][3:5])
                        ).tolist()
                        for t in range(1, 17)
                    ]
                    for k in prior
                }
            if mode != "raw":
                prior, _, success = refine(dict(a, prior=prior))
            fs = [f[0]] + [
                {**r, **{k: v[t] + f[0][k][5:] for k, v in prior.items()}}
                for t, r in enumerate(f[1:])
            ]
            assert all(set(r) == set(f[0]) for r in fs)
            rows.append(
                dict(
                    mode=mode,
                    shift=shift,
                    blocked=int(path.stem[-1]),
                    seed=int(path.stem[:3]),
                    success=success,
                    **score(fs),
                )
            )
            (root / f"{path.stem}_{shift}_{mode}.json").write_text(json.dumps(fs))
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        rows = sum(pool.map(run, sorted((root / "paired").glob("*.json"))), [])
    assert len(rows) == 768
    (out / "results.json").write_text(json.dumps(rows, indent=2))
    for m in ("raw", "joint", "constant"):
        for s, b in [(0, 0), (1, 0), (0, 1), (1, 1)]:
            r = [x for x in rows if (x["mode"], x["shift"], x["blocked"]) == (m, s, b)]
            print(
                m,
                s,
                b,
                sum(a["stable"] for a in r),
                sum(bool(a["hits"]) for a in r),
                sum(a["success"] for a in r),
                np.round(
                    [
                        np.mean([a["vx"] for a in r]),
                        max(a["peak_a"] for a in r),
                        min(a["min_vx"] for a in r),
                    ],
                    2,
                ),
            )
