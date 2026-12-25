"""Compare the optimized native simulation to the original Nexus and IDM runs."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from scene import D
from traffic_compare import (
    VEHICLES,
    box_stats,
    check_rollout,
    load,
    paths,
    write_replay,
)


def lane(y):
    return min(range(3), key=lambda i: abs(y - i * 3.4))


def describe(run, label, seed, occupied, cut):
    data = paths(run)
    green = data[VEHICLES["green"]]
    purple = data[VEHICLES["purple"]]
    purple_vx = np.diff(purple[:, 0]) / 0.5
    purple_accel = np.diff(purple_vx) / 0.5
    purple_jerk = np.diff(purple_accel) / 0.5
    gap, contacts = box_stats(data)
    lane_changes = [
        (i * 0.5, lane(green[i, 1]))
        for i in range(1, len(green))
        if lane(green[i, 1]) != lane(green[i - 1, 1])
    ]
    cruise = [d.get("cruise", {}).get(VEHICLES["purple"]) for d in run["decisions"]]
    cruise = [record for record in cruise if record is not None]
    return dict(
        policy=label,
        seed=seed,
        occupied=int(occupied),
        cut=int(cut),
        green_end_lane=lane(green[-1, 1]),
        green_lane_changes=lane_changes,
        purple_end_kmh=round(3.6 * purple[-1, 3], 3),
        purple_min_kmh=round(3.6 * purple[:, 3].min(), 3),
        purple_travel_m=round(purple[-1, 0] - purple[0, 0], 3),
        purple_peak_decel_mps2=round(max(0, -purple_accel.min()), 3),
        purple_mean_abs_jerk_mps3=round(np.abs(purple_jerk).mean(), 3),
        green_purple_clearance_m=round(gap, 3),
        contacts=";".join(contacts),
        applied_rolls=sum(r["applied"] for r in cruise),
        attempted_rolls=len(cruise),
        leader_rolls=sum(
            r["applied"] and any(r["leaders_next_second"]) for r in cruise
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows, replays = [], {}
    for seed, occupied, cut in itertools.product(
        (400, 407), (False, True), (False, True)
    ):
        original, idm = load(seed, occupied, cut), load(0, occupied, cut)
        path = D / "traffic_cruise" / f"{seed}_{int(occupied)}_{int(cut)}.json"
        optimized = json.loads(path.read_text())
        ref = paths(original)
        actual = paths(optimized)
        check_rollout(optimized, actual, seed)
        for key in ref:
            np.testing.assert_allclose(actual[key][0], ref[key][0], atol=1e-8)
            if key not in VEHICLES.values():
                np.testing.assert_allclose(actual[key], ref[key], atol=1e-8)
        for label, run in [
            ("IDM", idm),
            ("Nexus_original", original),
            ("Nexus_cruise", optimized),
        ]:
            rows.append(describe(run, label, seed, occupied, cut))
        if seed == 400:
            keys = {**VEHICLES, "ego": "ego", "lead": "cut_in"}
            if occupied:
                keys["outer"] = "outer"
            replays[f"{int(occupied)}_{int(cut)}"] = [
                {name: run[key].round(5).tolist() for name, key in keys.items()}
                for run in (ref, actual)
            ]
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_replay(args.output / "index.html", replays, optimized=True)


if __name__ == "__main__":
    main()
