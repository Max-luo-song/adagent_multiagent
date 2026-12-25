"""Native WorldEngine replay intervention with the purple car driving under IDM."""

import argparse
import json
import os
import pickle
import subprocess
from contextlib import nullcontext
from pathlib import Path

from scene import N
from traffic_compare import VEHICLES, box_stats, load, paths
from traffic_native import (
    BaseAgentManager,
    CenterLane,
    IDMPolicy,
    NS,
    OmegaConf,
    Road,
    Scenario,
    NexusPolicy,
    home,
    initialize_engine,
    initialize_global_config,
    np,
    tracks,
)


def run(engine, held, green_source, worker=None, history=None, seed=0):
    green, purple = VEHICLES["green"], VEHICLES["purple"]
    fixed = [
        {
            key: alternate[green] if key == green else value
            for key, value in frame.items()
        }
        for frame, alternate in zip(held, green_source)
    ]
    replay_ids = set(fixed[0]) - {purple}
    engine.scenario_manager.current_scene = tracks(fixed, replay_ids=replay_ids)
    engine.reset()
    agent = engine.agents[purple]
    y = fixed[0][purple][1]
    line = CenterLane(np.array([[-150, y], [200, y]]), width=3.4)
    agent.navigation = NS(
        map=NS(road_network={}),
        current_lane=line,
        current_ref_lanes=[line],
        update_localization=lambda: None,
        destroy=lambda: None,
    )
    agent.policy = (
        IDMPolicy(agent, random_seed=0) if worker is None else NexusPolicy(agent)
    )

    def read():
        return {
            key: [
                *car.current_position[:2],
                car.current_heading,
                *car.current_velocity[:2],
                car.length,
                car.width,
            ]
            for key, car in engine.agents.items()
        }

    frames = [read()]
    decisions = []
    plan = None
    for tick, target in enumerate(fixed[1:]):
        if worker is not None:
            if tick % 2 == 0:
                observed = [
                    {key: value for key, value in frame.items() if key in fixed[0]}
                    for frame in (history[:-1] + frames)[-5:]
                ]
                pickle.dump((observed, tick, seed, None, plan, [purple]), worker.stdin)
                worker.stdin.flush()
                decision = pickle.load(worker.stdout)
                assert set(decision["model"]) == set(VEHICLES.values())
                assert decision["observed_only"] and set(decision["plan"]) == {purple}
                plan = decision["plan"]
                decisions.append(decision)
            x, y, h, vx, vy = plan[purple][tick % 2]
            agent.policy.command = [x, y, vx, vy, h, 2 * (h - frames[-1][purple][2])]
        engine.before_step({})
        engine.step()
        engine.after_step()
        frame = read()
        for key in replay_ids:
            np.testing.assert_allclose(frame[key], target[key], atol=1e-7)
        if worker is not None:
            np.testing.assert_allclose(
                frame[purple][:5], plan[purple][tick % 2], atol=1e-6
            )
        frames.append(frame)
    return dict(frames=frames, decisions=decisions)


def response_stats(result, baseline):
    key = VEHICLES["purple"]
    observed = paths(result)
    gap, hits = box_stats(observed)
    track = observed[key]
    reference = paths(baseline)[key]
    green = observed[VEHICLES["green"]]
    first = next((i / 2 for i, v in enumerate(green) if v[1] > 5.1), None)
    response = next(
        (
            i / 2
            for i, (x, y) in enumerate(zip(track, reference))
            if abs(x[3] - y[3]) > 0.1
        ),
        None,
    )
    return dict(
        merge_s=first,
        response_s=response,
        min_gap_m=gap,
        contacts=hits,
        vx_end_mps=track[-1, 3],
        dx_vs_baseline_m=track[-1, 0] - reference[-1, 0],
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--nexus",
        action="store_true",
        help="Run a Nexus paired intervention for seeds 400 and 407",
    )
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(home / "configs/default_runner.yaml")
    cfg.update(
        dict(
            ego_policy="trajectory_policy",
            ego_controller="log_play_controller",
            ego_navigation="trajectory_navigation",
            agent_policy="trajectory_policy",
            visualize_BEV=False,
            max_step=16,
            num_history=1,
            output_dir=str(args.output),
        )
    )
    initialize_global_config(cfg)
    engine = initialize_engine(cfg)
    engine.register_manager("scenario_manager", Scenario())
    engine.register_manager("agent_manager", BaseAgentManager())
    map_manager = Scenario()
    map_manager.current_map = NS(road_network=Road())
    engine.register_manager("map_manager", map_manager)
    results = {}
    worker_context = nullcontext()
    if args.nexus:
        env = dict(
            os.environ, PYTHONPATH=f"{N}:{N}/scripts/pipeline", OPENBLAS_NUM_THREADS="1"
        )
        worker_context = subprocess.Popen(
            [
                str(N.parent / "envs/nexus/bin/python"),
                str(Path(__file__).with_name("traffic_worker.py")),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
    try:
        with worker_context as worker:
            try:
                if worker is not None:
                    _, history, _ = pickle.load(worker.stdout)
                    held = load(0, False, True)["frames"]
                    for seed in (400, 407):
                        source = load(seed, False, True)["frames"]
                        baseline = run(engine, held, held, worker, history, seed)
                        result = run(engine, held, source, worker, history, seed)
                        a, b = baseline["decisions"][0], result["decisions"][0]
                        assert a["hash"] == b["hash"]
                        np.testing.assert_allclose(
                            a["plan"][VEHICLES["purple"]], b["plan"][VEHICLES["purple"]]
                        )
                        stats = response_stats(result, baseline)
                        results[seed] = dict(
                            baseline=baseline, intervention=result, stats=stats
                        )
                        print(seed, stats, flush=True)
                else:
                    for occupied in (False, True):
                        held = load(0, occupied, True)["frames"]
                        baseline = run(engine, held, held)
                        key = VEHICLES["purple"]
                        np.testing.assert_allclose(
                            [f[key] for f in baseline["frames"]],
                            [f[key] for f in held],
                            atol=1e-6,
                        )
                        records = dict(baseline=baseline, intervention={})
                        results[str(int(occupied))] = records
                        for seed in range(400, 408):
                            source = load(seed, occupied, True)["frames"]
                            result = run(engine, held, source)
                            stats = response_stats(result, baseline)
                            records["intervention"][seed] = dict(**result, stats=stats)
                            print(occupied, seed, stats, flush=True)
            finally:
                if worker is not None:
                    worker.stdin.close()
    finally:
        engine.close()
    name = "relay_nexus" if args.nexus else "relay_idm"
    temporary = args.output / f"{name}.tmp"
    temporary.write_text(json.dumps(results, default=float))
    temporary.replace(args.output / f"{name}.json")


if __name__ == "__main__":
    main()
