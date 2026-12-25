"""Run the same local-road cases in both policy environments."""

import json
import os
import sys
import numpy as np
from cc_bank import CASES, ROOT, history, setup


def nexus(model, initial, lines, ego, frames, seed, guarded=False):
    from agent_worker import sample, optimize, index_roads

    roads = {
        str(i): dict(type="LANE_SURFACE_STREET", polyline=np.linspace(*line, 81))
        for i, line in enumerate(lines)
    }
    tree = index_roads(roads)
    previous, logs = {}, []
    for tick in range(0, 16, 2):
        if model is None:
            targets = {}
            for key in initial:
                x, y, h, vx, vy = frames[-1][key][:5]
                targets[key] = [
                    [x + j * 0.5 * vx, y + j * 0.5 * vy, h, vx, vy]
                    for j in range(1, 17)
                ]
            pred = dict(model=targets, source="constant_velocity")
        else:
            pred, _ = sample(model, frames[-5:], seed, tick + 4, roads, initial)
        commands, previous = optimize(frames[-1], pred["model"], previous, tree)
        log = dict(prediction=pred)
        if guarded:
            from cc_guard import supervise

            log["nominal"] = commands
            commands, log["limits"] = supervise(frames[-1], commands, initial)
        logs.append(dict(log, actions=commands))
        for j in (0, 1):
            frame = {"ego": ego((tick + j + 1) * 0.5)}
            for k in initial:
                x, y, vx, vy, h, _ = commands[k][j]
                frame[k] = [x, y, h, vx, vy, *initial[k][5:]]
            frames.append(frame)
    return logs


def idm(initial, ego, frames):
    from traffic_sim import Body, CenterLane, NS, StraightIDM, config, engine

    policies, routes = {}, {}
    for k, s in initial.items():
        d = np.sign(s[3])
        routes[k] = CenterLane(np.array([[-150 * d, s[1]], [200 * d, s[1]]]), width=3.6)
    for tick in range(16):
        actors = {}
        for k, s in frames[-1].items():
            actor = Body()
            actor.id, actor.config = k, config
            actor.current_position = np.array(s[:2])
            actor.current_heading = s[2]
            actor.current_velocity = np.array(s[3:5])
            actor.current_speed = np.linalg.norm(actor.current_velocity)
            actor.speed_km_h = actor.current_speed * 3.6
            actor.length, actor.width = s[5:]
            actor.height = 1.5
            actor.object_track = {"valid": np.ones(17)}
            if k in routes:
                actor.navigation = NS(
                    map=NS(road_network={}),
                    current_lane=routes[k],
                    current_ref_lanes=[routes[k]],
                )
            actors[k] = actor
        engine.agents = list(actors.values())
        engine.agent_manager.all_agents = actors
        engine.episode_step = tick
        frame = {"ego": ego(0.5 * (tick + 1))}
        for k in initial:
            if k not in policies:
                policies[k] = StraightIDM(actors[k], random_seed=0)
            policies[k].agent = actors[k]
            plan = policies[k].act()
            frame[k] = [
                *plan.waypoints[1],
                plan.headings[1],
                *plan.velocities[1],
                *initial[k][5:],
            ]
        frames.append(frame)
    return []


def main(policy):
    guarded = os.getenv("CC_GUARD") == "1"
    dest = ROOT.with_name("cc_bank_v3_queue") if guarded else ROOT
    dest.mkdir(exist_ok=True)
    if policy == "nexus":
        from agent_worker import load

        os.environ["NEXUS_KINEMATIC"] = "1"
        model = load()
        model.diffuser.constrain_mode = ["map"]
        model.diffuser.constraint_gamma = [1.0]
    elif guarded and policy == "cv":
        os.environ["NEXUS_KINEMATIC"] = "1"
        model = None
    elif policy != "idm":
        raise ValueError(policy)
    for kind, layout, event in CASES:
        if layout < int(os.getenv("CC_MIN_LAYOUT", "0")):
            continue
        path = dest / f"{kind}_{layout}_{event}_{policy}.json"
        if path.exists():
            continue
        initial, lines, ego = setup(kind, layout, event)
        frames = history(initial, ego)
        seed = 91 + layout
        logs = (
            nexus(model, initial, lines, ego, frames, seed, guarded)
            if policy != "idm"
            else idm(initial, ego, frames)
        )
        result = dict(
            kind=kind,
            layout=layout,
            event=event,
            policy=policy,
            seed=seed if policy == "nexus" else 0,
            dt=0.5,
            centerlines=lines,
            history=frames[:5],
            frames=frames[4:],
            decisions=logs,
        )
        if guarded and policy != "idm":
            result["supervisor"] = "straight_route_v3"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(result, default=float))
        temp.replace(path)
        print(path.name, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
