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

from worldengine.components.agents.policy.nexus_policy import NexusPolicy
from worldengine.components.agents.controller.log_play_controller import (
    LogPlayController,
)
import subprocess, pickle, os


class Body(Agent):
    def set_position(self, p):
        self.current_position = p

    def set_velocity(self, v, in_local_frame=False):
        self.current_velocity = v

    def set_heading_theta(self, h):
        self.current_heading = h

    def set_angular_velocity(self, w):
        self.omega = w


def simulate(worker, ids, initial, ego, seed, shift, block):
    frames = [{k: v for k, v in f.items() if block or k != "outer"} for f in initial]
    policies = {}
    decisions = []
    plan = None
    lines = {
        k: CenterLane(
            np.array([[-150.0, frames[-1][k][1]], [200.0, frames[-1][k][1]]]), width=3.4
        )
        for k in ids
    }
    for t in range(16):
        active = {}
        for k, v in frames[-1].items():
            a = Body()
            a.id = k
            a.config = config
            a.current_position = np.array(v[:2])
            a.current_velocity = np.array(v[3:5])
            a.current_heading = v[2]
            a.height = 1.5
            a.length, a.width = v[5:]
            a.current_speed = np.linalg.norm(a.current_velocity)
            a.speed_km_h = a.current_speed * 3.6
            a.object_track = {"valid": np.ones(21)}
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
        if seed and t % 2 == 0:
            pickle.dump((frames[-5:], t, seed, shift, plan), worker.stdin)
            worker.stdin.flush()
            res = pickle.load(worker.stdout)
            decisions.append(res)
            plan = res["plan"]
        f = {
            k: [v[0] + 0.5 * v[3], v[1] + 0.5 * v[4], *v[2:]]
            for k, v in frames[-1].items()
            if k not in ids
        }
        f["ego"] = ego[shift][t + 1]
        for k in ids:
            a = active[k]
            if k not in policies:
                policies[k] = NexusPolicy(a) if seed else StraightIDM(a, random_seed=0)
            pol = policies[k]
            pol.agent = a
            if seed:
                x, y, h, vx, vy = plan[k][t % 2]
                pol.command = [x, y, vx, vy, h, 2 * (h - a.current_heading)]
            a.trajectory = pol.act()
        for k in ids:
            a = active[k]
            LogPlayController(a).step()
            f[k] = [
                *a.current_position,
                a.current_heading,
                *a.current_velocity,
                a.length,
                a.width,
            ]
            if seed:
                np.testing.assert_allclose(f[k][:5], plan[k][t % 2], atol=1e-6)
        frames.append(f)
    return dict(frames=frames[4:], decisions=decisions)


if __name__ == "__main__":
    dest = D / "traffic_loop"
    dest.mkdir(exist_ok=True)
    n = H
    env = dict(
        os.environ, PYTHONPATH=f"{n}:{n}/scripts/pipeline", OPENBLAS_NUM_THREADS="1"
    )
    with subprocess.Popen(
        [
            str(n.parent / "envs/nexus/bin/python"),
            str(Path(__file__).with_name("traffic_worker.py")),
        ],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as w:
        ids, initial, ego = pickle.load(w.stdout)
        for seed in [0, 203, 204, 217, 221, 239, 245, 254, 260, *range(300, 316)]:
            for block in (0, 1):
                for shift in (0, 1):
                    p = dest / f"{seed}_{block}_{shift}.json"
                    if p.exists():
                        continue
                    d = simulate(w, ids, initial, ego, seed, shift, block)
                    p.write_text(json.dumps(d, default=float))
                    print(p.stem, np.round(d["frames"][-1][ids[0]][:2], 2), flush=True)
        w.stdin.close()
