"""Single replan ablation. Mask one leader without changing any other slot."""

import random
import rolling_worker as rw
from rolling_worker import load, prepare, predict, plan, np, torch, json, pickle
from scene import D

I = D / "interact"
real = rw.build
model = load()
records = []
for i, z in enumerate(json.loads((I / "ranking.json").read_text())[:6]):
    d = I / str(i)
    ev = [json.loads(x) for x in (d / "live.jsonl").read_text().splitlines()]
    ids = set(ev[3]["commands"])
    a = pickle.load(open(d / "scene.pkl", "rb"))[z["token"]]
    scene = prepare([e["frame"] for e in ev[:4]], a["map_features"])
    full = real(scene)

    def rollout(seed, hide=None):
        def masked(_):
            X, U, *rest = full
            X, U = X.copy(), U.copy()
            if hide:
                j = full[5].index(hide)
                X[j] = 0
                U[j] = 0
            return X, U, rest[0].copy(), *rest[1:]

        rw.build = masked
        try:
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            y, _, slots, _, R, h = predict(model, scene)
            return {
                k: np.array(
                    plan(scene["object_track"][k]["state"], y[slots.index(k)], R, h)
                )
                for k in ids
                if k != hide
            }
        finally:
            rw.build = real

    for seed in [0, 1, 2]:
        base = rollout(seed)
        for pair in z["pairs"]:
            k, j = pair["a"], pair["b"]
            if pair["kind"] != "follow" or not {k, j} <= ids:
                continue
            if not all(
                a["object_track"][l]["state"]["valid"][4:6].all() for l in [k, j]
            ):
                continue
            alt = rollout(seed, j)
            gt = a["object_track"][k]["state"]["position"][4:6, :2]
            lead = a["object_track"][j]["state"]["position"][4:6, :2]

            def stats(y):
                return dict(
                    ade=float(np.linalg.norm(y[:, :2] - gt, axis=1).mean()),
                    gap=float(
                        np.mean(
                            abs(
                                np.linalg.norm(lead - y[:, :2], axis=1)
                                - np.linalg.norm(lead - gt, axis=1)
                            )
                        )
                    ),
                )

            records.append(
                dict(
                    scene=i,
                    seed=seed,
                    follower=k,
                    lead=j,
                    full=stats(base[k]),
                    hidden=stats(alt[k]),
                    effect_m=float(np.linalg.norm(alt[k][1, :2] - base[k][1, :2])),
                )
            )
            (I / "ablation.json").write_text(json.dumps(records, indent=2))
print(len(records), file=rw.sys.stderr)
