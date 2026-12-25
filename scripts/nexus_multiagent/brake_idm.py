"""Offline straight-road harness. WorldEngine IDM, no recorded future route."""

import json, sys, inspect, types
from pathlib import Path
import numpy as np
from worldengine.manager.agent_manager import BaseAgentManager
from worldengine.components.agents.policy.idm_policy import IDMPolicy
from worldengine.components.maps.lanes.center_lane import CenterLane
from types import SimpleNamespace as NS
from scene import D, H

home = H / "adagent/mcp_servers/worldengine/core/projects/SimEngine/worldengine"
assert home.resolve() in Path(inspect.getfile(IDMPolicy)).resolve().parents
d = D / "brake_trial"
r = json.loads((d / "16_34.json").read_text())
ids = r["ids"][1:]
cfg = {}
for line in (home / "configs/default_runner.yaml").read_text().splitlines():
    k, _, x = line.partition(":")
    if k.strip() in [
        "NORMAL_SPEED",
        "ACC_FACTOR",
        "DEACC_FACTOR",
        "TIME_STAMPS",
        "dt",
        "DELTA",
        "DISTANCE_WANTED",
        "TIME_WANTED",
        "LANE_CHANGE_FREQ",
    ]:
        cfg[k.strip()] = float(x.split("#")[0].strip())
cfg["TIME_STAMPS"] = int(cfg["TIME_STAMPS"])
cfg["LANE_CHANGE_FREQ"] = int(cfg["LANE_CHANGE_FREQ"])
config = NS(**cfg)


class Agent:
    pass


class StraightIDM(IDMPolicy):
    @property
    def engine(self):
        return engine


class Manager:
    get_surrounding_agents = BaseAgentManager.get_surrounding_agents


engine = NS(agent_manager=Manager())


def rollout(g):
    frames = r[g]["frames"][:5]
    lines = {
        k: CenterLane(
            np.array([[-100.0, frames[4][k][1]], [100.0, frames[4][k][1]]]), width=2
        )
        for k in ids
    }
    policies = {}
    for t in range(4, 14):
        active = {}
        for k, v in frames[-1].items():
            a = Agent()
            a.id = k
            a.config = config
            a.current_position = np.array(v[:2])
            a.current_velocity = np.array(v[3:5])
            a.current_heading = v[2]
            a.height = 1.5
            a.length, a.width = v[5:]
            a.current_speed = np.linalg.norm(a.current_velocity)
            a.speed_km_h = a.current_speed * 3.6
            if k in ids:
                a.navigation = NS(
                    map=NS(road_network={}),
                    current_lane=lines[k],
                    current_ref_lanes=[lines[k]],
                )
            active[k] = a
        engine.agents = list(active.values())
        engine.agent_manager.all_agents = active
        engine.episode_step = t
        f = {k: v for k, v in r[g]["frames"][t + 1].items() if k not in ids}
        for k in ids:
            if k not in policies:
                policies[k] = StraightIDM(active[k], random_seed=0)
            pol = policies[k]
            pol.agent = active[k]
            out = pol.act()
            f[k] = [
                *out.waypoints[1],
                out.headings[1],
                *out.velocities[1],
                active[k].length,
                active[k].width,
            ]
        frames.append(f)
    return dict(frames=frames, on=None)


for gap in (28, 16):
    r = json.loads((d / f"{gap}_34.json").read_text())
    result = dict(ids=r["ids"], gap=gap)
    for lane in ["open", "occupied"]:
        for mode in ["shift", "stay"]:
            key = lane + "_" + mode
            result[key] = rollout(key)
    (d / f"idm{gap}.json").write_text(json.dumps(result, default=float))
