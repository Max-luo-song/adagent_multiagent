from scene import *
import numpy as np, os, time, random

sys.path[:0] = [str(N), str(N / "scripts/pipeline")]


def interp(t, y, q):
    return np.column_stack([np.interp(q, t, c) for c in y.T])


def build(a, attack=()):
    T = a["object_track"]
    ego = a["sdc_id"]
    e = T[ego]["state"]
    o = e["position"][3, :2]
    h = e["heading"][3]
    R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
    o = o - 1.461 * R[:, 0]
    roads = []
    for k, v in a["map_features"].items():
        typ = {
            "LANE_SURFACE_STREET": 0,
            "LANE_SURFACE_UNSTRUCTURE": 1,
            "CROSSWALK": 3,
        }.get(v["type"])
        if typ is None:
            continue
        p = (np.asarray(v.get("polyline", v.get("polygon")))[:, :2] - o) @ R
        if len(p) > 1:
            roads.append((np.linalg.norm(p, axis=1).min(), k, typ, p))
    roads.sort(key=lambda x: x[0])
    M = np.zeros((128, 21, 7), np.float32)
    V = np.zeros_like(M)
    for j, (_, k, c, p) in enumerate(roads[:128]):
        M[j, :, :2] = interp(np.arange(len(p)), p, np.linspace(0, len(p) - 1, 21))
        M[j, :, 2 + c] = 1
        M[j, :, -1] = -1
        V[j, :, :6] = 1

    def lane(x):
        return min(
            (np.linalg.norm(p - x, axis=1).min(), str(k))
            for _, k, c, p in roads[:128]
            if c < 2
        )[1]

    el = lane(np.zeros(2))
    roles = {}
    ids = []
    for k, b in T.items():
        s = b["state"]
        valid = s["valid"][:4].astype(bool)
        info = roles[k] = dict(control="log", type=b["type"])
        if k == ego:
            info.update(role="ego", control="VADv2")
            continue
        if k in attack:
            info.update(role="attack")
            continue
        if b["type"] != "VEHICLE":
            info.update(role="other")
            continue
        if not valid[-1]:
            info.update(role="absent")
            continue
        x = (s["position"][3, :2] - o) @ R
        v = (s["velocity"][3] - e["velocity"][3]) @ R
        d = np.linalg.norm(x)
        ids.append((d, k))
        speed = np.linalg.norm(s["velocity"][:4], axis=1)[valid].mean()
        gap = np.linalg.norm(x + v * np.clip(-x @ v / (v @ v + 1e-8), 0, 4))
        l = lane(x)
        info.update(
            distance=float(d),
            speed=float(speed),
            gap=float(gap),
            lane=l,
            ego_lane=el,
            relative_v=v.tolist(),
        )
        info["role"] = (
            "uncertain"
            if not valid.all()
            else (
                "static"
                if speed < 0.6
                else (
                    "key"
                    if d < 10
                    or gap < 8
                    or (l == el and d < 30)
                    or (abs(x[1]) < 2.5 and abs(x[0]) < 25)
                    else "background"
                )
            )
        )
    slots = [ego] + [k for d, k in sorted(ids)[:128]]
    X = np.zeros((129, 21, 8), np.float32)
    U = np.zeros((129, 21), np.float32)
    for j, k in enumerate(slots):
        s = T[k]["state"]
        z = s["heading"][:4] - h
        X[j, 1:5] = np.column_stack(
            (
                (s["position"][:4, :2] - o) @ R,
                np.cos(z),
                np.sin(z),
                s["velocity"][:4] @ R,
                s["length"][:4],
                s["width"][:4],
            )
        )
        if j == 0:
            X[j, 1:5, :2] -= 1.461 * X[j, 1:5, 2:4]
            X[j, 1:5, 4:6] -= (
                1.461
                * np.r_[0, np.diff(np.unwrap(z)) * 2][:, None]
                * np.column_stack((-np.sin(z), np.cos(z)))
            )
        U[j, 1:5] = s["valid"][:4]
        U[j, 5:] = 1
        roles[k]["slot"] = j
    if os.getenv("PAD_HISTORY") == "1":
        keep = (U[:, 1] * U[:, 2]).astype(bool)
        X[keep, 0] = X[keep, 1]
        X[keep, 0, :2] = 2 * X[keep, 1, :2] - X[keep, 2, :2]
        U[keep, 0] = 1
    X[U == 0] = 0
    return X, U, M, V, roles, slots, o, R, h


def main():
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from run_repro_demo import model_state_dict
    from nuplan_extent.planning.training.preprocessing.features.scene_tensor import (
        SceneTensor,
        decode_scene_tensor,
        encode_scene_tensor,
        FEATURE_MEANS,
        FEATURE_STD,
    )
    from nuplan_extent.planning.training.data_augmentation.reset_v import (
        ResetVAugmentor,
    )

    torch.set_num_threads(2)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    d = D / sys.argv[1]
    assert not (d / "B.pkl").exists(), "Use a fresh NEXUS_RUN directory"
    pkg = pickle.loads(Path(d / "A.pkl").read_bytes())
    a = next(iter(pkg.values()))
    X, U, M, V, roles, slots, o, R, h = build(a, os.getenv("ATTACK_IDS", "").split(","))
    (d / "roles.json").write_text(json.dumps(roles, indent=1))
    M[..., :2] = (M[..., :2] - np.array(FEATURE_MEANS)[:2]) / (
        2 * np.array(FEATURE_STD)[:2]
    )
    raw = SceneTensor(
        tensor=encode_scene_tensor(X).astype("f"),
        validity=U,
        road_graph=M,
        road_graph_validity=V,
    )
    velocity_mode = os.getenv("NEXUS_VELOCITY", "raw")
    if velocity_mode not in ("raw", "reset"):
        raise ValueError("Expected raw or reset")
    if velocity_mode == "reset":
        raw = ResetVAugmentor().augment({"scene_tensor": raw}, {})[0]["scene_tensor"]
    raw.tensor[:, 5:] = 0
    raw.tensor[U == 0] = 0
    np.savez(
        d / "input.npz",
        observed=np.column_stack((np.zeros(129), U[:, 1:5])),
        **vars(raw),
        slots=slots,
        o=o,
        R=R
    )
    cfg = OmegaConf.load(
        N / "artifacts/nuplan_evaluation/multicity128_official_v2/config.yaml"
    )
    if os.getenv("CLIP_ONLY") == "1":
        cfg.model.diffuser.constrain_mode = ["clip"]
        cfg.model.diffuser.constrain_gamma = [1.0]
    elif os.getenv("NEXUS_NO_CLIP", "1") == "1":
        cfg.model.diffuser.constrain_mode = ["map", "sma"]
        cfg.model.diffuser.constrain_gamma = [1.0, 1.0]
    (d / "protocol.json").write_text(
        json.dumps(
            dict(
                velocity=velocity_mode,
                constraints=list(cfg.model.diffuser.constrain_mode),
                radius_m=float(os.getenv("NEXUS_RADIUS", "70")),
                limit=int(os.getenv("NEXUS_LIMIT", "128")),
                seed=0,
            ),
            indent=2,
        )
    )
    model = instantiate(cfg.model)
    ck = torch.load(
        N.parent / "checkpoints/nuplan.ckpt", map_location="cpu", weights_only=False
    )
    model.load_state_dict(model_state_dict(ck), strict=True)
    del ck
    model.cuda().eval().requires_grad_(False)
    sc = SceneTensor(
        **{k: torch.from_numpy(v)[None].cuda() for k, v in vars(raw).items()}
    )
    torch.cuda.synchronize()
    t = time.perf_counter()
    for attempt in range(16):
        with torch.inference_mode():
            out = model.forward_validation({"scene_tensor": sc})[
                "behavior_prediction_out"
            ]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        pred = out["behavior_pred"].cpu()
        torch.save(pred, d / "prediction.pt")
        Y = decode_scene_tensor(pred)[0].numpy()
        print(Y.shape, dt, len(slots))
        np.save(d / "decoded.npy", Y)
        (d / "timing.json").write_text(
            json.dumps(
                dict(
                    seconds=dt,
                    attempt=attempt + 1,
                    peak_MB=torch.cuda.max_memory_allocated() / 1e6,
                )
            )
        )
        # A rejected sample must not carry any state changes into the next one.
        if replace(a, d, Y, roles, slots, o, R, h):
            break
        pkg = pickle.loads((d / "A.pkl").read_bytes())
        a = next(iter(pkg.values()))
        _, _, _, _, roles, _, _, _, _ = build(a, os.getenv("ATTACK_IDS", "").split(","))
    else:
        raise ValueError("No eligible joint sample")
    (d / "B.pkl").write_bytes(pickle.dumps(pkg, 4))


def replace(a, d, Y, roles, slots, o, R, h):
    wanted = set(filter(None, os.getenv("NEXUS_IDS", "").split(",")))
    selected = []
    assets = {
        k
        for l in (d / "A.render").read_text().splitlines()
        for t, k, ok, _ in [json.loads(l)]
        if ok and float(t) <= a["base_timestamp"] + 1500001
    }
    for j, k in enumerate(slots):
        r = roles[k]
        if r["role"] != "background" or (wanted and k not in wanted):
            continue
        s = a["object_track"][k]["state"]
        p = Y[j, 4:, :2] @ R.T + o
        yaw = np.unwrap(
            np.r_[s["heading"][3], np.arctan2(Y[j, 5:, 3], Y[j, 5:, 2]) + h]
        )
        if k not in assets:
            r["reject"] = "no dynamic asset"
            continue
        # Anchor predictions at takeover. Discard the discontinuous first offset.
        dv = np.diff(p[1:], axis=0) * 2
        v0 = s["velocity"][3].copy()
        if np.median(np.linalg.norm(dv[:7], axis=1)) < 0.65:
            r["reject"] = "stalled"
            continue
        vel = v0.copy()
        p[0] = s["position"][3, :2]
        for n in range(1, len(p)):
            goal = dv[max(0, n - 3) : min(n + 1, len(dv))].mean(0)
            delta = goal - vel
            new = vel + delta * min(1, 1.25 / (np.linalg.norm(delta) + 1e-8))
            p[n] = p[n - 1] + 0.25 * (vel + new)
            vel = new
        if np.max(np.std(p[:9], axis=0)) < 1.5:
            r["reject"] = "short motion"
            continue
        q = np.arange(len(s["valid"]) - 3) * 0.5
        t = np.arange(17) * 0.5
        xy = interp(t, p, q) + np.maximum(0, q - 8)[:, None] * (p[-1] - p[-2]) * 2
        z = np.interp(q, t, yaw)
        v = np.diff(xy, axis=0) * 2
        omega = np.diff(z) * 2
        r["max_speed"] = float(np.linalg.norm(v[:8], axis=1).max())
        if (
            not np.isfinite(xy).all()
            or not np.isfinite(z).all()
            or r["max_speed"] > 26
            or abs(omega[:8]).max() > 1.2
            or np.linalg.norm(v[0] - s["velocity"][3]) > 6
        ):
            r["reject"] = "kinematics"
            continue
        if not s["valid"][4:12].all():
            r["reject"] = "incomplete playback"
            continue
        if not wanted and r["distance"] > float(os.getenv("NEXUS_RADIUS", "70")):
            r["reject"] = "radius"
            continue
        if not wanted and len(selected) >= int(os.getenv("NEXUS_LIMIT", "128")):
            r["reject"] = "limit"
            continue
        test = s["position"][:, :2].copy()
        test[4:] = xy[1:]
        if np.std(test[s["valid"].astype(bool)], axis=0).max() <= 3:
            r["reject"] = "WE static"
            continue
        idx = np.flatnonzero(s["valid"][4:]) + 4
        s["position"][idx, :2] = xy[idx - 3]
        s["heading"][idx] = np.angle(np.exp(1j * z[idx - 3]))
        s["velocity"][idx] = v[idx - 4]
        r["control"] = "Nexus"
        selected.append(k)
    (d / "roles.json").write_text(json.dumps(roles, indent=1))
    print("selected", selected)
    if wanted and wanted != set(selected):
        return False
    return bool(selected)


def replay(d):
    assert not (d / "B.pkl").exists(), "Use a fresh NEXUS_RUN directory"
    pkg = pickle.loads(Path(d / "A.pkl").read_bytes())
    a = next(iter(pkg.values()))
    _, _, _, _, roles, slots, o, R, h = build(a, os.getenv("ATTACK_IDS", "").split(","))
    assert slots == list(np.load(d / "input.npz")["slots"])
    assert replace(a, d, np.load(d / "decoded.npy"), roles, slots, o, R, h)
    (d / "B.pkl").write_bytes(pickle.dumps(pkg, 4))


if __name__ == "__main__":
    if "--reuse" in sys.argv:
        replay(D / sys.argv[1])
    else:
        main()
