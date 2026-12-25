"""Run one Nexus worker for all controlled conflict cases."""

import os

import numpy as np

from agent_worker import index_roads, load, optimize, sample
from cc_cases import CASES, OUTPUT, STEPS, history, setup, write


def road_map(kind):
    distance = np.linspace(-100, 100, 41)
    result = {"horizontal": dict(type="LANE_SURFACE_STREET",
                                 polyline=np.column_stack((distance, np.zeros_like(distance))))}
    if kind == "crossing":
        result["vertical"] = dict(type="LANE_SURFACE_STREET",
                                  polyline=np.column_stack((np.zeros_like(distance), distance)))
    return result


def main():
    OUTPUT.mkdir(exist_ok=True)
    os.environ["NEXUS_KINEMATIC"] = "1"
    model = load()
    model.diffuser.constrain_mode = ["map"]
    model.diffuser.constraint_gamma = [1.]
    for kind, variant, risk in CASES:
        ids, _, ego = setup(kind, variant, risk)
        frames, logs, previous = history(kind, variant, risk), [], {}
        roads = road_map(kind)
        tree = index_roads(roads)
        for i in range(0, STEPS, 2):
            prediction, _ = sample(model, frames[-5:], 10 + variant, i + 4, roads, ids)
            assert set(prediction["model"]) == set(ids)
            actions, previous = optimize(frames[-1], prediction["model"], previous, tree)
            logs.append(dict(prediction=prediction, actions=actions))
            for j in (0, 1):
                frame = {"ego": ego((i + j + 1) * .5)}
                for key, states in actions.items():
                    x, y, vx, vy, heading, _ = states[j]
                    frame[key] = [x, y, heading, vx, vy, *frames[-1][key][5:]]
                frames.append(frame)
        write(kind, variant, risk, "nexus", frames[4:], logs)


if __name__ == "__main__":
    main()
