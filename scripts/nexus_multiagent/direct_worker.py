"""Direct Nexus sampling with no trajectory steering for background agents."""

from rolling_worker import *
import random, hashlib


def features(hist, roads):
    a = prepare(hist[-4:], roads)
    X, U, M, V, roles, slots, o, R, h = build(a)
    if len(hist) >= 5:
        for j, k in enumerate(slots):
            if k not in hist[-5]:
                continue
            s = hist[-5][k]
            ang = s[2] - h
            X[j, 0] = [
                *((s[:2] - o) @ R),
                np.cos(ang),
                np.sin(ang),
                *(s[3:5] @ R),
                *s[5:],
            ]
            if k == "ego":
                X[j, 0, :2] -= 1.461 * X[j, 0, 2:4]
            U[j, 0] = 1
    # ID ordering independent of ego movement and distances
    order = (
        [0]
        + sorted(range(1, len(slots)), key=lambda j: slots[j])
        + list(range(len(slots), len(U)))
    )
    keys = [slots[j] for j in order[: len(slots)]]
    return X[order], U[order], M, V, keys, o, R, h, roles


@torch.inference_mode()
def sample(model, hist, seed, i, roads, ids, direct=True, ego_plan=None, axis=None, draws=1, mirror=False):
    X, U, M, V, keys, o, R, h, roles = features(hist, roads)
    if axis is not None:
        # Diagnostic only: use identical world origin and orientation for both branches.
        origin, rotation, heading = axis
        Q = R.T @ rotation
        X[..., :2] = X[..., :2] @ Q + (o - origin) @ rotation
        X[..., 2:4] = X[..., 2:4] @ Q
        X[..., 4:6] = X[..., 4:6] @ Q
        M[..., :2] = M[..., :2] @ Q + (o - origin) @ rotation
        M[V[..., 0] == 0] = 0
        o, R, h = origin, rotation, heading
    ids = [k for k in keys if k in ids]
    if mirror:
        assert draws % 2 == 0 and direct and ego_plan is None
        reflected_map = M.copy()
        reflected_map[...,1] *= -1
        reflected_map[..., :2] = (reflected_map[..., :2] - np.array(FEATURE_MEANS)[:2]) / (2*np.array(FEATURE_STD)[:2])
        reflected = X.copy()
        reflected[...,1:6:2] *= -1
        reflected = encode_scene_tensor(reflected).astype("f")
    M[..., :2] = (M[..., :2] - np.array(FEATURE_MEANS)[:2]) / (
        2 * np.array(FEATURE_STD)[:2]
    )
    mask = np.zeros_like(X)
    mask[:, :5] = 1
    if mirror:
        reflected[mask==0] = 0
        reflected[U==0] = 0
    if ego_plan is not None:
        assert keys[0] == "ego"
        for dt in range(1, 7):
            t = (i - 3 + dt) * 0.5
            v = ego_plan(t)
            angle = v[2] - h
            omega = (
                np.angle(np.exp(1j * (v[2] - ego_plan(t - 0.5)[2]))) * 2
                if t > 0.5
                else 0
            )
            u = np.array([np.cos(angle), np.sin(angle)])
            X[0, 4 + dt] = [
                *((v[:2] - o) @ R - 1.461 * u),
                *u,
                *(v[3:5] @ R - 1.461 * omega * np.array([-u[1], u[0]])),
                *v[5:],
            ]
            mask[0, 4 + dt] = 1
    X = encode_scene_tensor(X).astype("f")
    X[mask == 0] = 0
    X[U == 0] = 0
    assert not X[1:, 5:].any() and not mask[1:, 5:].any()
    fingerprint = hashlib.sha256(
        X.tobytes() + U.tobytes() + M.tobytes() + V.tobytes()
    ).hexdigest()
    sc = SceneTensor(
        **{
            k: torch.from_numpy(v)[None].cuda().repeat(draws, *([1] * v.ndim))
            for k, v in dict(
                tensor=X, validity=U, road_graph=M, road_graph_validity=V
            ).items()
        }
    )
    if mirror:
        sc.tensor[draws//2:] = torch.from_numpy(reflected).cuda()
        sc.road_graph[draws//2:] = torch.from_numpy(reflected_map).cuda()
        fingerprint = hashlib.sha256(fingerprint.encode()+reflected.tobytes()+reflected_map.tobytes()).hexdigest()
    torch.manual_seed(100 * seed + i)
    np.random.seed(100 * seed + i)
    random.seed(100 * seed + i)
    y, _ = model.diffuser.sample(
        scene_tensor=sc.tensor,
        valid_mask=sc.validity,
        global_context=model.global_encoder(sc),
        z_t=None,
        keep_mask=torch.from_numpy(mask)[None].cuda().repeat(draws, 1, 1, 1),
        raw_map=model.extract_raw_map(sc),
    )
    samples = decode_scene_tensor(y).cpu().numpy()
    if mirror:
        samples[draws//2:,...,1:6:2] *= -1
    results = [_decode_prediction(y, keys, ids, direct, R, o, h, hist, i, fingerprint)
               for y in samples]
    return (results[0] if draws == 1 else results), roles


def _decode_prediction(y, keys, ids, direct, R, o, h, hist, i, fingerprint):
    predictions = {}
    for k in ids:
        yy = y[keys.index(k), 5:]
        if direct:
            xy = yy[:, :2] @ R.T + o
        else:
            xy = (yy[1:, :2] - yy[0, :2]) @ R.T + hist[-1][k][:2]
            yy = yy[1:]
        yaw = np.arctan2(yy[:, 3], yy[:, 2]) + h
        vel = yy[:, 4:6] @ R.T
        predictions[k] = np.column_stack((xy, yaw, vel)).tolist()
    return dict(t=i, hash=fingerprint, slots=keys, model=predictions)


def main():
    roads, protected = pickle.load(sys.stdin.buffer)
    model = load()
    model.diffuser.constrain_mode = ["map"]
    model.diffuser.constraint_gamma = [1.0]
    eligible = None
    while True:
        try:
            t, hist, active = pickle.load(sys.stdin.buffer)
        except EOFError:
            return
        start = time.perf_counter()
        result, roles = sample(model, hist, 0, t, roads, active)
        if eligible is None:
            eligible = {
                k
                for k in active
                if k not in protected
                and k in roles
                and roles[k]["role"] == "background"
                and roles[k]["distance"] <= 70
            }
        actions = {}
        for k, seq in result["model"].items():
            if k not in eligible:
                continue
            prev = hist[-1][k][2]
            out = []
            for x, y, yaw, vx, vy in seq[:2]:
                yaw = float(np.angle(np.exp(1j * yaw)))
                out.append(
                    [x, y, vx, vy, yaw, float(2 * np.angle(np.exp(1j * (yaw - prev))))]
                )
                prev = yaw
            if not np.isfinite(out).all():
                raise ValueError("invalid joint sample")
            actions[k] = out
        for j, k in enumerate(result["slots"]):
            roles[k]["slot"] = j
        print(
            json.dumps(
                dict(
                    step=t,
                    hash=result["hash"],
                    history=len(hist),
                    slots=result["slots"],
                )
            ),
            file=sys.stderr,
            flush=True,
        )
        pickle.dump((t, actions, roles, time.perf_counter() - start), pipe, 4)
        pipe.flush()


if __name__ == "__main__":
    main()
