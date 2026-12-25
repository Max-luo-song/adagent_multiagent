from audit import *
from interaction_select import I

OUT = H / "report/nexus_multiagent/interaction"
if os.environ.get("NEXUS_RUN"):
    OUT = OUT / os.environ["NEXUS_RUN"]
groups = ["nx", "idm"]


def read(p):
    return json.loads(p.read_text())


def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def dataset(i):
    d = I / str(i)
    z = read(I / "ranking.json")[i]
    a = pickle.load(open(d / "scene.pkl", "rb"))[z["token"]]
    live = lines(d / "live.jsonl")
    ids = set(live[3]["commands"])
    assert ids and not ids.intersection(z["keys"] + ["ego"])
    runs = {}
    for g in groups:
        res = read(d / (g + ".json"))["result"]
        f = lines(Path(res["collision_report"]["states_path"]))
        assert len(f) == 12 and all(x["step"] == t for t, x in enumerate(f))
        runs[g] = [{k: np.array(b["box"]) for k, b in x["actors"].items()} for x in f]
        if g == "idm":
            log = (
                Path(res["result_dir"]).parents[1] / "logs/simulation.log"
            ).read_text()
            assert all("Scoped IDM " + k in log for k in ids)
    ref = []
    for t in range(12):
        boxes = {}
        for k, v in a["object_track"].items():
            s = v["state"]
            if s["valid"][t] and v["type"] == "VEHICLE":
                boxes[k] = np.r_[
                    s["position"][t, :2], s["length"][t], s["width"][t], s["heading"][t]
                ]
        ref.append(boxes)
        nx = runs["nx"][t]
        idm = runs["idm"][t]
        assert nx.keys() == idm.keys()
        for k in nx:
            if (t < 4 or k not in ids) and k != "ego":
                np.testing.assert_allclose(nx[k], idm[k], rtol=0, atol=1e-4)
            if k in ids and t < 4:
                np.testing.assert_allclose(nx[k][:2], boxes[k][:2], atol=1e-4)
            if k in ids and t >= 4:
                np.testing.assert_allclose(
                    nx[k][:2], live[t - 1]["commands"][k][:2], atol=1e-4
                )
    for g in groups:
        runs[g] = [
            {
                k: b
                for k, b in frame.items()
                if k in a["object_track"] and a["object_track"][k]["type"] == "VEHICLE"
            }
            for frame in runs[g]
        ]
    runs["ref"] = ref
    return z, ids, runs, a


def contacts(frames, ids):
    hits = {}
    for t, f in enumerate(frames[4:], 4):
        shapes = {k: Polygon(corners(v)) for k, v in f.items()}
        for k in ids.intersection(f):
            for j in f:
                if k != j and shapes[k].intersection(shapes[j]).area > 0.01:
                    hits.setdefault("/".join(sorted([k, j])), t)
    return hits


def measure(i):
    z, ids, runs, a = dataset(i)
    result = dict(
        scene=z["short_token"],
        ids=sorted(ids),
        candidate_pairs=len(z["pairs"]),
        pairs=[],
        contacts={g: contacts(f, ids) for g, f in runs.items()},
    )
    for pair in z["pairs"]:
        u, v = pair["a"], pair["b"]
        if not {u, v} <= ids:
            continue
        frames = [
            t for t in range(3, 12) if all({u, v} <= f[t].keys() for f in runs.values())
        ]
        if len(frames) < 3 or frames != list(range(3, frames[-1] + 1)):
            continue
        pos = {
            g: np.array([[f[t][k][:2] for k in [u, v]] for t in frames])
            for g, f in runs.items()
        }
        v0 = np.array(
            [a["object_track"][k]["state"]["velocity"][3, :2] for k in [u, v]]
        )
        pos["cv"] = pos["ref"][0] + 0.5 * np.arange(len(frames))[:, None, None] * v0
        rel = {g: p[:, 1] - p[:, 0] for g, p in pos.items()}
        gap = {g: np.linalg.norm(p, axis=1) for g, p in rel.items()}
        rec = dict(**pair, n=len(frames) - 1)
        rec["touch"] = any(
            set(pair_id.split("/")) & {u, v}
            for events in result["contacts"].values()
            for pair_id in events
        )
        rec["final_gap"] = {g: float(x[-1]) for g, x in gap.items()}
        for g in groups + ["cv"]:
            rec[g] = dict(
                relative_m=np.linalg.norm(rel[g] - rel["ref"], axis=1)[1:].mean(),
                gap_mae_m=abs(gap[g] - gap["ref"])[1:].mean(),
                closing_mae_mps=abs(np.diff(gap[g] - gap["ref"]) * 2).mean(),
                ade_m=np.linalg.norm(pos[g] - pos["ref"], axis=2)[1:].mean(),
            )
        result["pairs"].append(rec)
    return result


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    results = []
    for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 6):
        rec = measure(i)
        results.append(rec)
        print(
            i,
            len(rec["ids"]),
            len(rec["pairs"]),
            {g: len(v) for g, v in rec["contacts"].items()},
        )
        if not rec["pairs"]:
            continue
        for g in groups + ["cv"]:
            print(
                g,
                [
                    round(np.mean([p[g][k] for p in rec["pairs"]]), 3)
                    for k in rec["pairs"][0][g]
                ],
            )
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
