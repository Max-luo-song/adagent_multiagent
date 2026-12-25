"""Audit the saved WorldEngine runs and build an offline side-by-side replay."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from cascade_check import corners
from scene import D

VEHICLES = {
    "green": "2bffa3ebdb7750c9",
    "purple": "629900ac7e1057e7",
    "far": "dfac1ff27dff582e",
}


def load(seed, occupied, cut):
    path = D / "traffic_observed" / f"{seed}_{int(occupied)}_{int(cut)}.json"
    return json.loads(path.read_text())


def paths(run):
    frames = run["frames"]
    assert len(frames) == 17
    result = {key: np.asarray([f[key] for f in frames]) for key in frames[0]}
    assert all(track.shape == (17, 7) and np.isfinite(track).all() for track in result.values())
    return result


def check_rollout(run, trajectories, seed):
    decisions = run["decisions"]
    assert len(decisions) == (8 if seed else 0)
    for tick, decision in enumerate(decisions):
        assert decision["observed_only"] and decision["hash"] != "constant"
        assert set(decision["model"]) == set(VEHICLES.values())
        for key in VEHICLES.values():
            np.testing.assert_allclose(
                trajectories[key][2 * tick + 1 : 2 * tick + 3, :5],
                decision["plan"][key][:2],
                atol=1e-6,
            )


def box_stats(paths_by_id):
    minimum = float("inf")
    contact_pairs = set()
    for tick in range(161):
        i = min(tick // 10, 15)
        fraction = tick / 10 - i
        boxes = {}
        for key, track in paths_by_id.items():
            change = track[i + 1] - track[i]
            change[2] = np.angle(np.exp(1j * change[2]))
            boxes[key] = Polygon(corners(track[i] + fraction * change))
        minimum = min(minimum, boxes[VEHICLES["green"]].distance(boxes[VEHICLES["purple"]]))
        for a, b in itertools.combinations(boxes, 2):
            if boxes[a].intersection(boxes[b]).area > 0.01:
                contact_pairs.add(f"{a}/{b}")
    return minimum, sorted(contact_pairs)


def write_replay(output, replays, optimized=False):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    html = template.replace("__DATA__", json.dumps(replays))
    html = html.replace("__OPTIMIZED__", json.dumps(optimized))
    output.write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows, replays = [], {}
    for occupied in (False, True):
        idm = paths(load(0, occupied, True))
        for seed in (0, *range(400, 408)):
            cut_run = load(seed, occupied, True)
            cut, straight = paths(cut_run), paths(load(seed, occupied, False))
            check_rollout(cut_run, cut, seed)
            for key in cut:
                np.testing.assert_allclose(cut[key][0], idm[key][0], atol=1e-8)
                np.testing.assert_allclose(cut[key][0], straight[key][0], atol=1e-8)
                if key not in VEHICLES.values():
                    np.testing.assert_allclose(cut[key], idm[key], atol=1e-8)
            gap, hits = box_stats(cut)
            row = dict(seed=seed, occupied=occupied, green_end_y=round(cut[VEHICLES["green"]][-1, 1], 3),
                       green_purple_min_gap_m=round(gap, 3), contact_pairs=";".join(hits))
            for name, key in VEHICLES.items():
                row[f"{name}_end_vx_mps"] = round(cut[key][-1, 3], 3)
                row[f"{name}_x_delta_vs_straight_m"] = round(cut[key][-1, 0] - straight[key][-1, 0], 3)
            rows.append(row)
            if seed == 400:
                assert not hits
                assert not box_stats(idm)[1]
                replays[str(int(occupied))] = [
                    {name: run[key].round(5).tolist() for name, key in
                     {**VEHICLES, "ego": "ego", "lead": "cut_in", **({"outer": "outer"} if occupied else {})}.items()}
                    for run in (idm, cut)
                ]
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_replay(args.output / "index.html", replays)


if __name__ == "__main__":
    main()
