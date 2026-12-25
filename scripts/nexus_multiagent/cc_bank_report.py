"""Build paired, collision-censored response metrics and a portable CC dataset."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from shapely.geometry import LineString, Point

from cc_bank import LAYOUTS, NAMES, ROOT, TYPES, history, setup
from cc_report import score


def audit(d):
    initial, roads, ego = setup(d["kind"], d["layout"], d["event"])
    assert d["centerlines"] == roads and d["history"] == history(initial, ego)
    assert d["frames"][0] == d["history"][-1]
    assert len(d["frames"]) == 17
    for i, f in enumerate(d["frames"]):
        assert set(f) == {"ego", *NAMES}
        np.testing.assert_allclose(f["ego"], ego(i / 2))
    if d["policy"] in ("nexus", "cv"):
        assert len(d["decisions"]) == 8
        for i, row in enumerate(d["decisions"]):
            pred = row["prediction"]
            assert set(pred["model"]) == set(row["actions"]) == set(NAMES)
            if d["policy"] == "nexus":
                assert set(pred["slots"]) == {"ego", *NAMES}
            else:
                assert pred["source"] == "constant_velocity"
            if "supervisor" in d:
                from cc_guard import supervise

                expected, reasons = supervise(
                    d["frames"][2 * i], row["nominal"], initial
                )
                assert reasons == row["limits"]
                for k in initial:
                    np.testing.assert_allclose(
                        expected[k], row["actions"][k], atol=1e-7
                    )
            for key in NAMES:
                for j in (0, 1):
                    x, y, vx, vy, angle, _ = row["actions"][key][j]
                    np.testing.assert_allclose(
                        d["frames"][2 * i + j + 1][key][:5], [x, y, angle, vx, vy]
                    )
    stats = score(d)
    surface = [LineString(line) for line in roads]
    stats["center_outside_lane_frames"] = sum(
        min(line.distance(Point(f[k][:2])) for line in surface) > 1.8
        for f in d["frames"]
        for k in NAMES
    )
    return stats


def responses(a, b, cutoff):
    result = {}
    for key in NAMES:
        speeds = [
            np.linalg.norm(np.asarray([f[key][3:5] for f in frames]), axis=1)
            for frames in (a, b)
        ]
        delta = speeds[1] - speeds[0]
        eligible = np.arange(len(delta)) * 0.5 < cutoff
        active = (abs(delta) > 0.5) & eligible
        starts = np.where(active[:-1] & active[1:] & (delta[:-1] * delta[1:] > 0))[0]
        if len(starts):
            i = int(starts[0])
            result[key] = dict(
                onset=i / 2,
                delta_mps=round(float(delta[i]), 3),
                peak_mps=round(float(abs(delta[eligible]).max()), 3),
            )
    return result


def vehicle_metrics(source, output):
    """Check straight-route dynamics and export one row per background vehicle."""
    rows = []
    for path in sorted(source.glob("*_nexus.json")):
        d = json.loads(path.read_text())
        cv = json.loads(path.with_name(path.name.replace("nexus", "cv")).read_text())
        frames = d["frames"]
        for key in frames[0]:
            if key == "ego":
                continue
            speeds = [abs(q[key][3]) for q in frames]
            accel = [(b - a) * 2 for a, b in zip(speeds, speeds[1:])]
            jerk = [(b - a) * 2 for a, b in zip(accel, accel[1:])]
            constraints = [
                step[key] for decision in d["decisions"] for step in decision["limits"]
            ]
            for i, f in enumerate(frames):
                v = f[key]
                assert abs(v[1] - frames[0][key][1]) < 1e-6
                assert v[3] * frames[0][key][3] >= 0
                assert -4.0001 <= min(accel) <= max(accel) <= 2.0001
                if i:
                    previous = frames[i - 1][key]
                    assert abs(v[0] - previous[0] - 0.25 * (v[3] + previous[3])) < 1e-6
            cv_speed = [abs(f[key][3]) for f in cv["frames"]]
            rows.append(
                dict(
                    case=d["kind"] + "_" + str(d["layout"]),
                    event=d["event"],
                    vehicle=key,
                    min_speed=round(min(speeds), 3),
                    end_speed=round(speeds[-1], 3),
                    distance=round(abs(frames[-1][key][0] - frames[0][key][0]), 3),
                    peak_brake=round(max(0, -min(accel)), 3),
                    abs_jerk_mean=round(mean(map(abs, jerk)), 3),
                    max_speed_difference_cv=round(
                        max(abs(a - b) for a, b in zip(speeds, cv_speed)), 3
                    ),
                    first_affected_by=next(
                        (k for k in constraints if k != "cruise"), ""
                    ),
                    constrained_steps=sum(k != "cruise" for k in constraints),
                )
            )
    with (output / "vehicles.csv").open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main(output, guarded=False):
    output.mkdir(exist_ok=True, parents=True)
    source = ROOT.with_name("cc_bank_v3_queue") if guarded else ROOT
    policies = ("idm", "nexus", "cv", "original") if guarded else ("idm", "nexus")
    manifest = dict(
        dt=0.5,
        lane_width_m=3.6,
        history_start_s=-2,
        columns=["x_m", "y_m", "yaw_rad", "vx_mps", "vy_mps", "length_m", "width_m"],
        roles={"ego": "scripted", **{k: "controlled" for k in NAMES}},
        pairs={},
    )
    rows, files, replay = [], [], {}
    for kind, title in TYPES.items():
        for layout in LAYOUTS:
            name = f"{kind}_{layout}"
            pair = replay[name] = dict(title=title, layout=layout)
            manifest["pairs"][name] = {}
            for policy in policies:
                base = ROOT if policy == "original" else source
                recorded = "nexus" if policy == "original" else policy
                paths = [base / f"{name}_{event}_{recorded}.json" for event in (0, 1)]
                filenames = [f"{name}_{event}_{policy}.json" for event in (0, 1)]
                files.extend(zip(paths, filenames))
                control, event = [json.loads(p.read_text()) for p in paths]
                for flag, d in enumerate((control, event)):
                    assert (d["kind"], d["layout"], d["event"], d["policy"]) == (
                        kind,
                        layout,
                        flag,
                        recorded,
                    )
                    if guarded and policy in ("cv", "nexus"):
                        assert d["supervisor"] == "straight_route_v3"
                assert control["history"] == event["history"]
                if recorded == "nexus":
                    a, b = [d["decisions"][0] for d in (control, event)]
                    assert a["prediction"]["hash"] == b["prediction"]["hash"]
                    assert a["actions"] == b["actions"]
                stats = [audit(d) for d in (control, event)]
                cutoff = min(
                    (
                        s["first_contact_s"]
                        for s in stats
                        if s["first_contact_s"] is not None
                    ),
                    default=9.0,
                )
                effects = responses(control["frames"], event["frames"], cutoff)
                clear = all(
                    not s["contact_pairs"] and not s["center_outside_lane_frames"]
                    for s in stats
                )
                ordered = len({v["onset"] for v in effects.values()}) > 1
                pair["roads"] = control["centerlines"]
                pair[policy] = dict(
                    frames=[control["frames"], event["frames"]],
                    stats=stats,
                    effects=effects,
                    clear=clear,
                    ordered=ordered,
                )
                if guarded and policy in ("nexus", "cv"):
                    pair[policy]["limits"] = [
                        [step for roll in d["decisions"] for step in roll["limits"]]
                        for d in (control, event)
                    ]
                row = dict(
                    case=name,
                    policy=policy,
                    responses=len(effects),
                    ordered=ordered,
                    clear_pair=clear,
                    gap_m=stats[1]["min_gap_m"],
                    contact_s=stats[1]["first_contact_s"],
                    control_contact_s=stats[0]["first_contact_s"],
                    outside=stats[1]["center_outside_lane_frames"],
                    control_outside=stats[0]["center_outside_lane_frames"],
                    **{key: effects.get(key, {}).get("onset") for key in NAMES},
                )
                if guarded:
                    for prefix, run in [("control", control), ("event", event)]:
                        states = np.asarray(
                            [[f[k] for k in NAMES] for f in run["frames"]]
                        )
                        progress = (states[-1, :, 0] - states[0, :, 0]) * np.sign(
                            states[0, :, 3]
                        )
                        speeds = np.linalg.norm(states[:, :, 3:5], axis=2)
                        row[prefix + "_mean_progress_m"] = round(
                            float(progress.mean()), 3
                        )
                        row[prefix + "_min_progress_m"] = round(
                            float(progress.min()), 3
                        )
                        row[prefix + "_stopped_end"] = int((speeds[-1] < 0.5).sum())
                        row[prefix + "_peak_brake"] = round(
                            float(max(0, -np.diff(speeds, axis=0).min() * 2)), 3
                        )
                    if policy in ("cv", "nexus"):
                        linked = 0
                        for limits in pair[policy]["limits"][1]:
                            affected = {"ego"}
                            for _ in NAMES:
                                affected.update(
                                    [
                                        k
                                        for k, reason in limits.items()
                                        if reason in affected
                                    ]
                                )
                            linked = max(linked, len(affected) - 1)
                        row["max_linked_followers"] = linked
                    else:
                        row["max_linked_followers"] = ""
                rows.append(row)
                manifest["pairs"][name][policy] = dict(
                    control=filenames[0],
                    event=filenames[1],
                    responses=effects,
                    stats=stats,
                )
            common = min(
                (
                    s["first_contact_s"]
                    for p in policies
                    for s in pair[p]["stats"]
                    if s["first_contact_s"] is not None
                ),
                default=9.0,
            )
            for row in rows[-len(policies) :]:
                policy = row["policy"]
                same_window = responses(*pair[policy]["frames"], common)
                row["common_end_s"] = min(8.0, common)
                row["common_responses"] = len(same_window)
                manifest["pairs"][name][policy]["common_responses"] = same_window
                pair[policy]["common"] = same_window
                pair[policy]["cutoff"] = common
            if guarded:
                nx, cv = [pair[p]["frames"][1] for p in ("nexus", "cv")]
                differences = {
                    k: max(abs(a[k][0] - b[k][0]) for a, b in zip(nx, cv))
                    for k in NAMES
                }
                manifest["pairs"][name]["max_x_diff_nexus_vs_cv_m"] = differences

    def rank(name):
        nx = replay[name]["nexus"]
        idm = replay[name]["idm"]
        return (
            nx["clear"],
            nx["ordered"],
            min(s["min_gap_m"] for s in nx["stats"]) > 0.1,
            len(nx["effects"]),
            idm["clear"],
            sum(x["peak_mps"] for x in nx["effects"].values()),
        )

    order = sorted(replay, key=rank, reverse=True)
    manifest["display_order"] = order
    manifest["selected"] = [
        k
        for k in order
        if replay[k]["nexus"]["clear"] and replay[k]["nexus"]["ordered"]
    ]
    if guarded:
        manifest["controller"] = (
            "Nexus longitudinal proposal blended with desired speed and constrained by projected conflicts on fixed straight routes"
        )
        manifest["common_window"] = (
            "Earliest contact across all eight traces of each layout, up to 8 seconds"
        )
    manifest["response_rule"] = (
        "Two consecutive same-sign speed differences > 0.5 m/s in magnitude before either run's first contact"
    )
    manifest["selection_rule"] = (
        "Nexus pair without contact or off-road vehicle centers, at least two distinct response times"
    )
    for name in order:
        print(
            name,
            *[
                (
                    p,
                    len(replay[name][p]["effects"]),
                    replay[name][p]["clear"],
                    replay[name][p]["ordered"],
                )
                for p in ("idm", "nexus")
            ],
        )
    template = Path(__file__).with_name("cc_bank.html").read_text()
    payload = json.dumps(
        {k: replay[k] for k in order}, ensure_ascii=False, separators=(",", ":")
    )
    (output / "index.html").write_text(template.replace("__CASES__", payload))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    with (output / "metrics.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    bundle = output / ("cc_bank_v3.zip" if guarded else "cc_bank_v2.zip")
    extras = ["index.html", "manifest.json", "metrics.csv"]
    if guarded:
        vehicle_metrics(source, output)
        extras.extend(k for k in ("README.md", "vehicles.csv") if (output / k).exists())
    with ZipFile(bundle, "w", ZIP_DEFLATED) as archive:
        for file, name in files:
            archive.write(file, name)
        for name in extras:
            archive.write(output / name, name)
    with ZipFile(bundle) as archive:
        assert archive.testzip() is None and len(archive.namelist()) == len(
            files
        ) + len(extras)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--guarded", action="store_true")
    args = parser.parse_args()
    main(args.output, args.guarded)
