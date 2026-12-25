"""One private pipe per WorldEngine simulation. No future tracks cross it."""

import sys, os, pickle, time

pipe = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)
from infer import N, build, np, Path, json
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from run_repro_demo import model_state_dict
from nuplan_extent.planning.training.preprocessing.features.scene_tensor import (
    SceneTensor,
    encode_scene_tensor,
    decode_scene_tensor,
    FEATURE_MEANS,
    FEATURE_STD,
)


def load():
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(2)
    cfg = OmegaConf.load(
        N / "artifacts/nuplan_evaluation/multicity128_official_v2/config.yaml"
    )
    cfg.model.diffuser.constrain_mode = ["map", "sma"]
    cfg.model.diffuser.constrain_gamma = [1.0, 1.0]
    m = instantiate(cfg.model)
    m.load_state_dict(
        model_state_dict(
            torch.load(
                N.parent / "checkpoints/nuplan.ckpt",
                map_location="cpu",
                weights_only=False,
            )
        ),
        strict=True,
    )
    return m.cuda().eval().requires_grad_(False)


def prepare(history, roads):
    tracks = {}
    for k in history[-1]:
        rows = np.array([f.get(k, [0] * 7) for f in history])
        tracks[k] = dict(
            type="VEHICLE",
            state=dict(
                position=rows[:, :2],
                heading=rows[:, 2],
                velocity=rows[:, 3:5],
                length=rows[:, 5:6],
                width=rows[:, 6:7],
                valid=rows[:, 5] > 0,
            ),
        )
    return dict(sdc_id="ego", object_track=tracks, map_features=roads)


@torch.inference_mode()
def predict(model, scene):
    X, U, M, V, roles, slots, o, R, h = build(scene)
    M[..., :2] = (M[..., :2] - np.array(FEATURE_MEANS)[:2]) / (
        2 * np.array(FEATURE_STD)[:2]
    )
    X = encode_scene_tensor(X).astype("f")
    X[:, 5:] = 0
    X[U == 0] = 0
    sc = SceneTensor(
        **{
            k: torch.from_numpy(v)[None].cuda()
            for k, v in dict(
                tensor=X, validity=U, road_graph=M, road_graph_validity=V
            ).items()
        }
    )
    context = model.global_encoder(sc)
    mask = torch.zeros_like(sc.tensor)
    mask[:, :, :5] = 1
    y, _ = model.diffuser.sample(
        scene_tensor=sc.tensor,
        valid_mask=sc.validity,
        global_context=context,
        z_t=None,
        keep_mask=mask,
        raw_map=model.extract_raw_map(sc),
    )
    return decode_scene_tensor(y)[0].cpu().numpy(), roles, slots, o, R, h


def plan(s, y, R, h):
    p = s["position"][-1].copy()
    v = s["velocity"][-1].copy()
    yaw = s["heading"][-1]
    dv = np.diff(y[5:9, :2], axis=0) @ R.T * 2
    result = []
    for step in range(2):
        goal = dv[: step + 2].mean(0)
        delta = goal - v
        new = v + delta * min(1.0, 1.25 / (np.linalg.norm(delta) + 1e-8))
        p = p + 0.25 * (new + v)
        v = new
        target = np.arctan2(y[5 + step, 3], y[5 + step, 2]) + h
        change = np.clip(np.angle(np.exp(1j * (target - yaw))), -0.3, 0.3)
        yaw = np.angle(np.exp(1j * (yaw + change)))
        result.append([*p, *v, yaw, change * 2])
    if not np.isfinite(result).all() or np.linalg.norm(v) > 30:
        raise ValueError("invalid joint sample")
    return result


def main():
    roads, protected = pickle.load(sys.stdin.buffer)
    model = load()
    eligible = None
    while True:
        try:
            step, history, active = pickle.load(sys.stdin.buffer)
        except EOFError:
            return
        t = time.perf_counter()
        scene = prepare(history, roads)
        y, roles, slots, o, R, h = predict(model, scene)
        if eligible is None:
            eligible = {
                k
                for k in active
                if k in roles
                and roles[k]["role"] == "background"
                and roles[k]["distance"] <= 70
                and k not in protected
            }
        actions = {
            k: plan(scene["object_track"][k]["state"], y[j], R, h)
            for j, k in enumerate(slots)
            if k in eligible and k in active
        }
        pickle.dump((step, actions, roles, time.perf_counter() - t), pipe, 4)
        pipe.flush()


if __name__ == "__main__":
    main()
