from infer import *
import csv, cv2
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from shapely.prepared import prep


def load(d, g):
    res = json.loads((d / (g + ".json")).read_text())
    assert res["status"] == "success" and res["result"]["reports"][0][0]["succeeded"]
    root = Path(res["result"]["result_dir"]) / "WE_output/openscene_format"
    f = pickle.loads(Path(next((root / "meta_datas").glob("*.pkl"))).read_bytes())
    assert len(f) == 12
    for b in f:
        assert not any(np.any(b[k]) for k in b if k.startswith("gt_fut_bbox"))
    return (
        root,
        f,
        next(
            csv.DictReader(next(root.glob("*averages*.csv")).read_text().splitlines())
        ),
    )


def frames(a, f):
    for b in f:
        m = b["ego2global"]
        o = m[:2, 3] + a["metadata"]["old_origin_in_current_coordinate"][:2]
        h = np.arctan2(m[1, 0], m[0, 0])
        R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
        boxes = {"ego": np.r_[o + 1.461 * R[:, 0], 5.176, 2.297, h]}
        for k, v in zip(b["anns"]["track_tokens"], b["anns"]["gt_boxes"]):
            if k in a["object_track"] and a["object_track"][k]["type"] == "VEHICLE":
                boxes[k] = np.r_[o + v[:2] @ R.T, v[3:5], h + v[-1]]
        yield boxes


def corners(b):
    x, y, l, w, h = b
    c, s = np.cos(h), np.sin(h)
    return np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * [l / 2, w / 2] @ np.array(
        [[c, s], [-s, c]]
    ) + [x, y]


def trace(d, g, ids, a):
    data = [json.loads(l) for l in (d / (g + ".render")).read_text().splitlines()]
    errors = {}
    for k in ids:
        p = np.array([b[:2] for t, i, ok, b in data if i == k and ok])
        assert len(p) == 12, (k, len(p))
        delta = p - a["object_track"][k]["state"]["position"][:12, :2]
        errors[k] = float(np.linalg.norm(delta - delta[0], axis=1).max())
    return errors


def stats(F, ids, road):
    collisions = set()
    outside = []
    ego = set()
    for t, boxes in enumerate(F[4:], 4):
        shapes = {k: Polygon(corners(b)) for k, b in boxes.items()}
        for k in ids + ["ego"]:
            if k != "ego" and not road.covers(Point(boxes[k][:2])):
                outside.append((t, k))
            for j, p in shapes.items():
                if j != k and shapes[k].intersects(p):
                    if "ego" in (j, k):
                        ego.add(k if j == "ego" else j)
                    else:
                        collisions.add(tuple(sorted((k, j))))
    p = np.array([[b[k][:2] for k in ids] for b in F[3:]])
    v = np.diff(p, axis=0) * 2
    acc = np.diff(v, axis=0) * 2
    return dict(
        ego=sorted(ego),
        pairs=sorted(collisions),
        outside=outside,
        means=[
            float(np.linalg.norm(q, axis=-1).mean())
            for q in (v, acc, np.diff(acc, axis=0) * 2)
        ],
    )


def audit(i):
    d = D / str(i)
    roles = json.loads((d / "roles.json").read_text())
    ids = [k for k, r in roles.items() if r["control"] == "Nexus"]
    assert ids
    out = H / "report/nexus_multiagent" / RUN / str(i)
    out.mkdir(exist_ok=True, parents=True)
    result = {"ids": ids}
    runs = {}
    for g in "ABC" if (d / "C.json").exists() else "AB":
        a = next(
            iter(
                pickle.loads(
                    Path(d / ("B.pkl" if g == "B" else "A.pkl")).read_bytes()
                ).values()
            )
        )
        root, f, m = load(d, g)
        F = list(frames(a, f))
        runs[g] = (root, f, F)
        road = prep(
            unary_union(
                [
                    Polygon(v["polygon"]).buffer(0)
                    for v in a["map_features"].values()
                    if "LANE_SURFACE" in v["type"]
                ]
            )
        )
        z = result[g] = dict(csv=m, **stats(F, ids, road))
        all_pairs = set()
        off = []
        for t, boxes in enumerate(F[4:], 4):
            polygons = {k: Polygon(corners(b)) for k, b in boxes.items() if k != "ego"}
            for k, poly in polygons.items():
                if not road.covers(Point(boxes[k][:2])):
                    off.append([t, k])
                for j, q in polygons.items():
                    if j > k and q.intersects(poly):
                        all_pairs.add((k, j))
        z.update(all_pairs=sorted(all_pairs), all_outside=off)
        if g != "C":
            z["render_error"] = trace(d, g, ids, a)
            z["position_error"] = max(
                np.linalg.norm(
                    b[k][:2] - a["object_track"][k]["state"]["position"][t, :2]
                )
                for t, b in enumerate(F)
                for k in ids
            )
        print(g, z)
    diff = np.array(
        [
            [np.linalg.norm(x[k][:2] - y[k][:2]) for k in ids]
            for x, y in zip(runs["A"][2], runs["B"][2])
        ]
    )
    result.update(ADE=diff[4:].mean(), FDE=diff[-1].mean(), history=diff[:4].max())
    cameras = {}
    for cam in ["CAM_F0", "CAM_B0"]:
        cameras[cam] = []
        for t in range(12):
            ims = [
                cv2.imread(str(root / "sensor_blobs" / f[t]["cams"][cam]["data_path"]))
                for root, f, _ in (runs["A"], runs["B"])
            ]
            cameras[cam].append(float(cv2.absdiff(*ims).mean()))
    result["camera_mae"] = cameras
    (d / "metrics.json").write_text(json.dumps(result, indent=2))
    assert result["history"] < 0.01
    for g in "AB":
        assert (
            max(result[g]["render_error"].values()) < 0.02
            and result[g]["position_error"] < 0.05
        )
    video(out, runs, a, roles)


def video(out, runs, a, roles):
    W = 720
    selected = [k for k, r in roles.items() if r["control"] == "Nexus"]
    pts = np.vstack(
        [
            corners(frame[k])
            for g in "AB"
            for frame in runs[g][2]
            for k in selected + ["ego"]
        ]
    )
    center = (pts.max(0) + pts.min(0)) / 2
    scale = min(7, 570 / max(1, np.ptp(pts, axis=0).max()))

    def px(p):
        return np.rint((np.asarray(p) - center) * [scale, -scale] + [360, 360]).astype(
            "i"
        )

    base = np.full((W, W, 3), (32, 22, 16), np.uint8)
    for v in a["map_features"].values():
        if "LANE_SURFACE" in v["type"]:
            cv2.polylines(base, [px(v["polygon"])], True, (65, 54, 46), 1, cv2.LINE_AA)
    colors = dict(
        ego=(245, 216, 63),
        key=(52, 148, 255),
        attack=(56, 54, 250),
        static=(104, 96, 94),
        log=(202, 189, 168),
        Nexus=(120, 235, 72),
    )

    def label(im, txt, x, y, color=(245, 245, 245), size=0.55):
        cv2.putText(im, txt, (x, y), 0, size, color, 1, cv2.LINE_AA)

    streams = {}
    for i in range(12):
        rears = []
        panels = []
        cams = []
        for g in "AB":
            root, f, F = runs[g]
            im = base.copy()
            for k, b in F[i].items():
                r = roles[k]
                target = r["control"] == "Nexus"
                c = colors.get(
                    r["role"], colors["Nexus" if target and g == "B" else "log"]
                )
                if target or k == "ego":
                    cv2.polylines(
                        im,
                        [px([z[k][:2] for z in F[: i + 1]])],
                        False,
                        c,
                        3,
                        cv2.LINE_AA,
                    )
                cv2.fillConvexPoly(im, px(corners(b)), c, cv2.LINE_AA)
                if target:
                    label(im, k[:4], *(px(b[:2]) + [10, 0]), size=0.38)
            title = (
                "A   /   Recorded traffic"
                if g == "A"
                else f"B   /   Nexus replay   ({len(selected)} cars)"
            ) + f"       {i*.5:.1f} s"
            cv2.rectangle(im, (0, 0), (W, 48), (25, 18, 12), -1)
            label(im, title, 22, 32, size=0.8)
            cv2.rectangle(im, (0, W - 45), (W, W), (25, 18, 12), -1)
            for j, k in enumerate(colors):
                label(im, k, 18 + j * 116, W - 17, colors[k])
            panels.append(im)
            cam = cv2.imread(
                str(root / "sensor_blobs" / f[i]["cams"]["CAM_F0"]["data_path"])
            )
            cam = cv2.resize(cam, (720, 405))
            cv2.rectangle(cam, (0, 0), (720, 42), (25, 18, 12), -1)
            label(cam, title, 16, 28, size=0.7)
            cams.append(cam)
            rear = cv2.resize(
                cv2.imread(
                    str(root / "sensor_blobs" / f[i]["cams"]["CAM_B0"]["data_path"])
                ),
                (720, 404),
            )
            cv2.rectangle(rear, (0, 0), (720, 42), (25, 18, 12), -1)
            label(rear, title + "   REAR", 16, 28, size=0.7)
            rears.append(rear)
            if i == 11:
                cv2.imwrite(str(out / (g + ".png")), im)
        for name, img in [
            ("rear", np.hstack(rears)),
            ("bev", np.hstack(panels)),
            ("front", np.hstack(cams)[:404]),
        ]:
            if i == 0:
                streams[name] = cv2.VideoWriter(
                    str(out / (name + ".mp4")),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    2,
                    img.shape[1::-1],
                )
            streams[name].write(img)
            if i == 11:
                cv2.imwrite(str(out / (name + ".jpg")), img)
    for k, s in streams.items():
        s.release()
        cap = cv2.VideoCapture(str(out / (k + ".mp4")))
        assert sum(cap.read()[0] for _ in range(12)) == 12
        cap.release()


if __name__ == "__main__":
    audit(int(sys.argv[1]))
