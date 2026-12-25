"""Native headless WorldEngine, controlled merge test, separate prediction process."""

from traffic_sim import *
from worldengine.engine.engine_utils import initialize_engine, initialize_global_config
from worldengine.manager.base_manager import BaseManager
from omegaconf import OmegaConf

observed = os.getenv("OBSERVED_ONLY") == "1"
cruise_ids = tuple(key for key in os.getenv("TRAFFIC_CRUISE_IDS", "").split(",") if key)


class Scenario(BaseManager):
    PRIORITY = 0


class Road:
    def __init__(self):
        self.lanes = [
            CenterLane(np.array([[-150.0, 3.4 * i], [200.0, 3.4 * i]]), width=3.4)
            for i in range(3)
        ]

    def get_lane(self, k):
        return self.lanes[k]

    def get_closest_lane_index(self, p, return_all=False):
        d = sorted((abs(p[1] - 3.4 * i), i, l) for i, l in enumerate(self.lanes))
        return d if return_all else d[0]


def tracks(fs, replay_ids=("ego", "outer", "cut_in")):
    tracks = {}
    for k, v in fs[0].items():
        # Background tracks are constant speed placeholders only. Their policies take over at reset.
        a = np.array(
            [
                (
                    r[k]
                    if k in replay_ids
                    else [v[0] + 0.5 * j * v[3], v[1], *v[2:]]
                )
                for j, r in enumerate(fs)
            ]
        )
        tracks[k] = dict(
            type="VEHICLE",
            metadata=dict(object_id=k, type="VEHICLE", track_length=len(fs)),
            state=dict(
                position=np.column_stack((a[:, :2], np.zeros(len(a)))),
                heading=a[:, 2],
                velocity=a[:, 3:5],
                length=a[:, 5:6],
                width=a[:, 6:7],
                height=np.full((len(a), 1), 1.5),
                valid=np.ones(len(a), bool),
            ),
        )
    return dict(
        object_track=tracks,
        sample_rate=10,
        log_length=len(fs),
        sdc_id="ego",
        metadata={},
    )


def run(e, manager, w, initial, ego, ids, seed, b, s):
    f0 = {k: v for k, v in initial[-1].items() if b or k != "outer"}
    if not set(cruise_ids).issubset(ids):
        raise ValueError("Cruise IDs must be part of the controlled vehicle set")
    targets = {key: float(f0[key][3]) for key in cruise_ids}
    fixed = [
        dict(
            f0,
            ego=ego[s][j],
            **({"outer": [f0["outer"][0] + 5.5 * j, *f0["outer"][1:]]} if b else {}),
            cut_in=[8 + 2 * j, *f0["cut_in"][1:]],
        )
        for j in range(17)
    ]
    e.scenario_manager.current_scene = tracks(fixed)
    e.reset()
    for k in ids:
        a = e.agents[k]
        if seed:
            a.policy = NexusPolicy(a)
        else:
            a.policy = IDMPolicy(a, random_seed=0)
            line = CenterLane(
                np.array([[-150.0, f0[k][1]], [200.0, f0[k][1]]]), width=3.4
            )
            a.navigation = NS(
                map=NS(road_network={}),
                current_lane=line,
                current_ref_lanes=[line],
                update_localization=lambda: None,
                destroy=lambda: None,
            )

    def read():
        return {
            k: [
                *a.current_position[:2],
                a.current_heading,
                *a.current_velocity[:2],
                a.length,
                a.width,
            ]
            for k, a in e.agents.items()
        }

    fs = [read()]
    plan = None
    decisions = []
    for t in range(16):
        if seed:
            if t % 2 == 0:
                hist = [
                    {k: v for k, v in r.items() if k in f0}
                    for r in (initial[:-1] + fs)[-5:]
                ]
                pickle.dump((hist, t, seed, None if observed else s, plan, None, targets), w.stdin)
                w.stdin.flush()
                z = pickle.load(w.stdout)
                plan = z["plan"]
                decisions.append(z)
            for k in ids:
                x, y, h, vx, vy = plan[k][t % 2]
                e.agents[k].policy.command = [x, y, vx, vy, h, 2 * (h - fs[-1][k][2])]
        e.before_step({})
        e.step()
        e.after_step()
        fs.append(read())
        for k in set(f0) - set(ids):
            np.testing.assert_allclose(fs[-1][k][:5], fixed[t + 1][k][:5], atol=1e-5)
        if seed:
            for k in ids:
                np.testing.assert_allclose(fs[-1][k][:5], plan[k][t % 2], atol=1e-5)
    return dict(frames=fs, decisions=decisions)


if __name__ == "__main__":
    dest = D / (
        "traffic_cruise"
        if cruise_ids
        else "traffic_constant"
        if os.getenv("TRAFFIC_CONSTANT") == "1"
        else "traffic_observed" if observed else "traffic_native"
    )
    dest.mkdir(exist_ok=True)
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
            output_dir=str(dest),
        )
    )
    initialize_global_config(cfg)
    e = initialize_engine(cfg)
    e.register_manager("scenario_manager", Scenario())
    manager = BaseAgentManager()
    e.register_manager("agent_manager", manager)
    mm = Scenario()
    mm.current_map = NS(road_network=Road())
    e.register_manager("map_manager", mm)
    ids = ["2bffa3ebdb7750c9", "dfac1ff27dff582e", "629900ac7e1057e7"]

    def loop(seed, w, initial, ego):
        for b in [0, 1]:
            for s in [0, 1]:
                p = dest / f"{seed}_{b}_{s}.json"
                if p.exists():
                    continue
                d = run(e, manager, w, initial, ego, ids, seed, b, s)
                p.write_text(json.dumps(d, default=float))
                print(p.stem, flush=True)

    data = json.loads((D / "merge_probe/paired/203_1.json").read_text())
    initial = [data[0]["fixed"][0]]
    ego = [
        [r["ego"] for r in a["fixed"]]
        + [[j * 2, 3.4 * s, 0, 4, 0, 5.176, 2.297] for j in range(13, 17)]
        for s, a in enumerate(data)
    ]
    loop(0, None, initial, ego)
    if len(sys.argv) > 1:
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
            for seed in map(int, sys.argv[1:]):
                loop(seed, w, initial, ego)
            w.stdin.close()
