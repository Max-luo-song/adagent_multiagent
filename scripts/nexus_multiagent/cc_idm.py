"""Evaluate the fixed-lane WorldEngine IDM in the same synthetic cases."""

import numpy as np

from cc_cases import CASES, OUTPUT, STEPS, history, setup, write
from traffic_sim import Body, CenterLane, NS, StraightIDM, config, engine


def main():
    OUTPUT.mkdir(exist_ok=True)
    for kind, variant, risk in CASES:
        initial, _, ego = setup(kind, variant, risk)
        frames = history(kind, variant, risk)
        route = CenterLane(np.array([[-150., 0.], [200., 0.]]), width=3.4)
        policies = {}
        for i in range(STEPS):
            actors = {}
            for key, s in frames[-1].items():
                obj = Body()
                obj.id, obj.config = key, config
                obj.current_position = np.array(s[:2])
                obj.current_heading = s[2]
                obj.current_velocity = np.array(s[3:5])
                obj.length, obj.width = s[5:]
                obj.height = 1.5
                obj.current_speed = np.linalg.norm(obj.current_velocity)
                obj.speed_km_h = obj.current_speed * 3.6
                obj.object_track = {"valid": np.ones(STEPS + 1)}
                if key in initial:
                    obj.navigation = NS(map=NS(road_network={}), current_lane=route,
                                        current_ref_lanes=[route])
                actors[key] = obj
            engine.agents = list(actors.values())
            engine.agent_manager.all_agents = actors
            engine.episode_step = i
            frame = {"ego": ego((i + 1) * .5)}
            for key in initial:
                actor = actors[key]
                if key not in policies:
                    policies[key] = StraightIDM(actor, random_seed=0)
                policy = policies[key]
                policy.agent = actor
                plan = policy.act()
                frame[key] = [*plan.waypoints[1], plan.headings[1], *plan.velocities[1],
                              actor.length, actor.width]
            frames.append(frame)
        write(kind, variant, risk, "idm", frames[4:], [])


if __name__ == "__main__":
    main()
