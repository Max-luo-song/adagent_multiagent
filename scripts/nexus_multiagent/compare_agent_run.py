"""Compare a single formal ADAgent Tool06 rollout against matched controls."""

from verify_live import Path, get, lines, sys, D, H, np, json
from live_video import make
import csv


def compare(run, baseline, idem):
    root = D / "live"
    policy = next(run.glob("tools/*policy_runner/output.json"))
    result = get(policy)["result"]
    folder = Path(result["result_dir"])
    trace = next(folder.rglob("live.jsonl"))
    mid = root / run.name
    mid.mkdir(exist_ok=True)
    for name, path in [
        ("tool06.json", policy),
        ("live.jsonl", trace),
        ("source.json", root / baseline / "source.json"),
    ]:
        link = mid / name
        if not link.exists():
            link.symlink_to(path)
        assert link.resolve() == path.resolve()
    selected = set(lines(trace)[3]["commands"])
    assert selected
    target = get(mid / "source.json")["target"]
    stats = {}
    ref = None
    for name in (baseline, run.name, idem):
        r = get(root / name / "tool06.json")["result"]
        d = Path(r["result_dir"])
        req = get(d.parent.parent / "input/request.json")["args"][0]
        data = [
            req.get(k)
            for k in [
                "scenario_data_folder_path",
                "scenario_pkl_file_name",
                "num_history",
                "num_future",
                "max_frame_per_scene",
                "collision_target_track",
                "react_type",
            ]
        ]
        cr = r["collision_report"]
        assert cr["target_track"] == target and target not in selected
        frames = lines(Path(cr["states_path"]))
        if ref is None:
            ref = frames
            settings = data
        assert settings == data and len(ref) == len(frames) == 16
        delta = []
        for t, (a, b) in enumerate(zip(ref, frames)):
            assert a["step"] == b["step"] == t
            assert set(a["actors"]) == set(b["actors"])
            for k, v in a["actors"].items():
                x = np.array(v["box"])
                y = np.array(b["actors"][k]["box"])
                if t < 4 or k not in selected | {"ego"}:
                    np.testing.assert_allclose(x, y, atol=1e-5, rtol=0)
                elif k in selected:
                    delta.append(float(np.linalg.norm(x[:2] - y[:2])))
        with next(d.rglob("all_scenes_pdm_averages*.csv")).open() as f:
            row = next(csv.DictReader(f))
        stats[name] = dict(
            metrics=row,
            contact_s=cr["first_target_collision_time_s"],
            mean_distance_m=np.mean(delta),
            max_distance_m=max(delta),
        )
    out = H / "report/nexus_multiagent/rolling" / run.name
    out.mkdir(exist_ok=True, parents=True)
    (out / "results.json").write_text(json.dumps(stats, indent=2))
    print(stats)
    make(root, out)


if __name__ == "__main__":
    run, base, idm = sys.argv[1:]
    sys.argv[1:] = [base, Path(run).name, idm]
    compare(Path(run).resolve(), base, idm)
