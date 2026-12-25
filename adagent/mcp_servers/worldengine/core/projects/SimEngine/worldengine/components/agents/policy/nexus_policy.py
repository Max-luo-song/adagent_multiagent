"""Collect all observations before any agent moves; one joint sample per second."""

import json, os, pickle, subprocess, select
from collections import deque
from pathlib import Path
import numpy as np
from worldengine.components.agents.policy.trajectory_policy import TrajectoryPolicy
from worldengine.common.dataclasses import Trajectory


class NexusPolicy(TrajectoryPolicy):
    command = None

    def act(self):
        if self.command is None:
            return super().act()
        x, y, vx, vy, h, w = self.command
        return Trajectory(
            waypoints=np.array([[x, y]]),
            velocities=np.array([[vx, vy]]),
            headings=np.array([h]),
            angular_velocities=np.array([w]),
        )


class JointTraffic:
    def __init__(self, manager):
        joint = os.getenv("NEXUS_JOINT_OPT") == "1"
        direct = joint or os.getenv("NEXUS_DIRECT") == "1"
        self.history = deque(maxlen=5 if direct else 4)
        self.tick = 0
        self.plans = {}
        self.protected = set(filter(None, os.getenv("NEXUS_PROTECT", "").split(",")))
        target = os.getenv("ADAGENT_COLLISION_TARGET_TRACK")
        if target:
            if target not in manager.current_agent_data:
                raise ValueError("unknown protected target " + target)
            self.protected.add(target)
        self.dest = Path(
            os.getenv("NEXUS_LIVE_DIR") or manager.engine.global_config.output_dir
        )
        self.dest.mkdir(parents=True, exist_ok=True)
        h = next(
            p.parent for p in Path(__file__).resolve().parents if p.name == "adagent"
        )
        root = Path(os.environ.get("NEXUS_ROOT", h)).resolve()
        if not (root / "scripts/nexus_multiagent").is_dir():
            raise FileNotFoundError("Set NEXUS_ROOT to the Nexus repository root")
        env = {
            k: v
            for k, v in os.environ.items()
            if k
            in (
                "HOME",
                "PATH",
                "CUDA_VISIBLE_DEVICES",
                "TMPDIR",
                "LANG",
                "LD_LIBRARY_PATH",
            )
        }
        env.update(
            PYTHONPATH=str(root) + ":" + str(root / "scripts/pipeline"),
            PYTHONDONTWRITEBYTECODE="1",
            WANDB_MODE="disabled",
            MPLBACKEND="Agg",
            NEXUS_LATTICE=os.getenv("NEXUS_LATTICE","0"),
            NEXUS_KINEMATIC=os.getenv("NEXUS_KINEMATIC","0"),
        )
        roads = {
            str(k): {key: v[key] for key in ("type", "polygon", "polyline") if key in v}
            for k, v in manager.engine.current_scene["map_features"].items()
        }
        with (self.dest / "nexus.log").open("ab") as log:
            self.proc = subprocess.Popen(
                [
                    os.environ.get("NEXUS_PYTHON", str(root.parent / "envs/nexus/bin/python")),
                    str(
                        root
                        / "scripts/nexus_multiagent"
                        / ("agent_worker.py" if joint else "direct_worker.py" if direct else "rolling_worker.py")
                    ),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                cwd=root,
                env=env,
            )
        self.send((roads, self.protected))

    def send(self, obj):
        pickle.dump(obj, self.proc.stdin, 4)
        self.proc.stdin.flush()

    def update(self, m):
        frame = {}
        for k, a in m.all_agents.items():
            if k != "ego" and m.current_agent_data[k]["type"] != "VEHICLE":
                continue
            frame[k] = list(
                map(
                    float,
                    [
                        *a.current_position[:2],
                        a.current_heading,
                        *a.current_velocity[:2],
                        a.length,
                        a.width,
                    ],
                )
            )
        self.history.append(frame)
        t = self.tick
        active = {
            k
            for k in m.get_dynamic_agents
            if k != "ego" and k in frame and k not in self.protected
        }
        event = dict(
            step=t, active=sorted(active), protected=sorted(self.protected), frame=frame
        )
        start = m.engine.global_config.num_history - 1
        if start < 3:
            raise ValueError("Nexus requires at least 4 history frames")
        if t >= start and (t - start) % 2 == 0:
            self.send((t, list(self.history), active))
            if not select.select([self.proc.stdout], [], [], 180)[0]:
                raise TimeoutError("Nexus worker stalled")
            stamp, self.plans, roles, latency = pickle.load(self.proc.stdout)
            if stamp != t or self.protected.intersection(self.plans):
                raise ValueError("invalid joint response")
            for k in self.protected.intersection(roles):
                roles[k]["role"] = "protected"
            event.update(latency=latency, roles=roles)
            if t == start and not self.plans:
                raise RuntimeError(
                    "No eligible dynamic vehicles for Nexus; active="
                    + str(sorted(active))
                )
        commands = {}
        for k in active:
            a = m.all_agents[k]
            if k in self.plans:
                if not isinstance(a.policy, NexusPolicy):
                    a.policy = NexusPolicy(a)
                commands[k] = self.plans[k][(t - start) % 2]
            if isinstance(a.policy, NexusPolicy):
                a.policy.command = commands.get(k)
        event["commands"] = commands
        with (self.dest / "live.jsonl").open("a") as f:
            print(json.dumps(event), file=f)
        self.tick += 1

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait()
