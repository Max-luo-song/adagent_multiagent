"""Verify paired trajectories, score contacts and export a standalone replay."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon, box

from cascade_check import corners
from cc_cases import CASES, OUTPUT, STEPS, history, setup


def score(record):
    ids = list(record["frames"][0])
    samples = np.asarray([[f[k] for k in ids] for f in record["frames"]])
    assert samples.shape == (STEPS + 1, len(ids), 7)
    assert np.isfinite(samples).all()
    contacts, occupancy = {}, {k: [] for k in ids}
    minimum = float("inf")
    conflict = box(-1.7, -1.7, 1.7, 1.7)
    for tick in range(STEPS * 10 + 1):
        i = min(tick // 10, STEPS - 1)
        delta = samples[i + 1] - samples[i]
        delta[:, 2] = np.angle(np.exp(1j * delta[:, 2]))
        states = samples[i] + (tick / 10 - i) * delta
        boxes = {k: Polygon(corners(v)) for k, v in zip(ids, states)}
        for a, b in itertools.combinations(ids, 2):
            minimum = min(minimum, boxes[a].distance(boxes[b]))
            if boxes[a].intersection(boxes[b]).area > .01:
                contacts.setdefault(f"{a}/{b}", tick / 20)
        if record["kind"] == "crossing":
            for k, p in boxes.items():
                if p.intersects(conflict):
                    occupancy[k].append(tick / 20)

    speeds = np.linalg.norm(samples[:, 1:, 3:5], axis=2)
    distance = np.abs(samples[:, 1:, 1])
    if record["kind"] == "crossing":
        distance = np.minimum(distance, np.abs(samples[:, 1:, 0]))
    return dict(
        min_gap_m=round(minimum, 3), first_contact_s=min(contacts.values(), default=None),
        contact_pairs=contacts,
        crossing_intervals={k: [v[0], v[-1]] for k, v in occupancy.items() if v},
        min_speed_mps={k: round(float(v), 3) for k, v in zip(ids[1:], speeds.min(axis=0))},
        center_outside_lane_frames=int((distance > 1.7).sum()),
    )


def verify(record, kind, variant, risk, policy):
    initial, _, ego = setup(kind, variant, risk)
    for tick, f in enumerate(record["frames"]):
        assert set(f) == {"ego", *initial}
        np.testing.assert_allclose(f["ego"], ego(tick * .5), atol=1e-7)
    for k, expected in history(kind, variant, risk)[-1].items():
        np.testing.assert_allclose(record["frames"][0][k], expected, atol=1e-7)
    if policy == "nexus":
        assert len(record["decisions"]) == STEPS // 2
        for i, roll in enumerate(record["decisions"]):
            assert set(roll["prediction"]["model"]) == set(initial)
            assert set(roll["actions"]) == set(initial)
            for k in initial:
                for j in range(2):
                    x, y, vx, vy, heading, _ = roll["actions"][k][j]
                    actual = record["frames"][2 * i + 1 + j][k]
                    np.testing.assert_allclose(actual[:5], [x,y,heading,vx,vy])
    else:
        assert not record["decisions"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    data, rows, scenarios = {}, [], {}
    for kind, variant, risk in CASES:
        policy_data = {}
        for policy in ("idm", "nexus"):
            key = f"{kind}_{variant}_{int(risk)}"
            record = json.loads((OUTPUT / f"{key}_{policy}.json").read_text())
            verify(record, kind, variant, risk, policy)
            stats = score(record)
            if risk:
                low = json.loads((OUTPUT / f"{kind}_{variant}_0_{policy}.json").read_text())
                stats["response_s"] = {
                    actor: next((i * .5 for i, (a, b) in enumerate(zip(record["frames"], low["frames"]))
                                 if np.linalg.norm(np.subtract(a[actor][3:5], b[actor][3:5])) > .5), None)
                    for actor in record["frames"][0] if actor != "ego"
                }
            else:
                stats["response_s"] = {}
            rows.append(dict(case=key, policy=policy, **stats))
            policy_data[policy] = dict(frames=record["frames"], stats=stats)
            if policy == "nexus" and risk:
                assert record["decisions"][0]["prediction"]["hash"] == low["decisions"][0]["prediction"]["hash"]
        data[key] = policy_data
        centerlines = [[[-100, 0], [100, 0]]]
        if kind == "crossing":
            centerlines.append([[0, -100], [0, 100]])
        _, _, ego = setup(kind, variant, risk)
        scenarios[key] = dict(
            family=kind, layout=variant, conflict_condition=risk,
            initial_history=history(kind, variant, risk),
            scripted_ego=[ego(i * .5) for i in range(STEPS + 1)],
            lane_centerlines=centerlines, lane_width_m=3.4,
            trajectories={p: f"{key}_{p}.json" for p in policy_data},
        )
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    (args.output / "index.html").write_text(template.replace("__DATA__", json.dumps(data)), encoding="utf-8")
    manifest = dict(
        schema_version=1, dt_seconds=.5, frame_columns=["x_m", "y_m", "heading_rad",
                                                       "vx_mps", "vy_mps", "length_m", "width_m"],
        roles=dict(ego="scripted conflict initiator", lead="first background vehicle",
                   rear="second background vehicle", tail="third background vehicle"),
        scenarios=scenarios,
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
