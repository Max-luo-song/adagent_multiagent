"""Compare native traces in one common coordinate system. Distances are to lane segments."""

from verify_native_joint import run, load, D, H, np, Polygon, corners
import pickle, csv
from audit import cv2
import sys

ver = 8 if "--v8" in sys.argv else 7 if "--v7" in sys.argv else 6
out = H / f"report/nexus_multiagent/livev{ver}"
key = "f2c07282f22455b8"
queue = ["14d8976e18fc56c6", "320fcd2e718456f5"]
scene = next(iter(pickle.load(open(D / f"livev{ver}/chain/scene.pkl", "rb")).values()))
roads = scene["map_features"]
segments = []
for k, r in roads.items():
    if not r["type"].startswith("LANE_SURFACE") or "polyline" not in r:
        continue
    p = np.asarray(r["polyline"])[:, :2]
    for a, b in zip(p, p[1:]):
        if np.linalg.norm(b - a) > 1e-5:
            segments.append((k, a, b))
keys, a, b = zip(*segments)
a = np.array(a)
b = np.array(b)
L = np.linalg.norm(b - a, axis=1)
axis = (b - a) / L[:, None]


def lane(z):
    p = z[:2] - a
    d = np.linalg.norm(p - np.clip((p * axis).sum(1), 0, L)[:, None] * axis, axis=1)
    angle = np.arccos(np.clip(axis @ np.array([np.cos(z[4]), np.sin(z[4])]), -1, 1))
    d[angle > np.pi / 3] = np.inf
    i = np.argmin(d)
    return keys[i], float(d[i]), float(np.degrees(angle[i]))


def frame(f, t):
    i = int(t)
    y = {}
    for k, q in f[i].items():
        v = np.array(q["box"])
        delta = np.array(f[min(i + 1, 15)].get(k, q)["box"]) - v
        delta[4] = np.angle(np.exp(1j * delta[4]))
        y[k] = v + (t - i) * delta
    return y


def gap(y):
    car = Polygon(corners(y[key]))
    return min(car.distance(Polygon(corners(y[l]))) for l in queue if l in y)


def main():
    run("attack", ver)
    new, idm, info = run("control", ver)
    old = load(D / "livev5/chain/nx.json")[1]
    traces = {f"V{ver}": new}
    if ver>=7:
        traces["V6"]=load(D/"livev6/chain/nx.json")[1]
    traces.update(V5=old,IDM=idm)
    with open(out / "trace.csv", "w") as fp:
        w = csv.writer(fp)
        w.writerow(["mode", "time", "id", "lane", "offset_m", "angle_deg", "x", "y"])
        for name, f in traces.items():
            errors = []
            for j in range(3, 16):
                for k in info["ids"]:
                    if k not in f[j]:
                        continue
                    z = f[j][k]["box"]
                    data = lane(z)
                    w.writerow([name, j * 0.5, k, *data, *z[:2]])
                    if j > 3:
                        errors.append(data[1])
            print(name, "ending speed m/s", np.linalg.norm(f[-1][key]["velocity"][:2]))
            box = Polygon(corners(fs_end := f[-1][key]["box"]))
            line = lane(fs_end)[0]
            poly = Polygon(roads[line]["polygon"]).buffer(0)
            print(
                name,
                "end lane",
                line,
                "coverage",
                box.intersection(poly).area / box.area,
            )
            print(
                name,
                "gap",
                min(gap(frame(f, j / 10)) for j in range(30, 151)),
                "last",
                lane(f[-1][key]["box"]),
                "mean offsets",
                np.mean(errors),
                "large offsets",
                sum(x > 1.7 for x in errors),
            )
    movie(traces)


def movie(traces):
    x, y, _, _, h = traces[f"V{ver}"][3]["ego"]["box"]
    R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])

    def xy(z):
        return np.rint((z - [x, y]) @ R * [23, -23] + [-170, 123]).astype(np.int32)

    def label(p, s, x, y, color=(247, 242, 235), size=0.68):
        cv2.putText(p, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, cv2.LINE_AA)

    height=120+290*len(traces)
    writer = cv2.VideoWriter(
        str(out / "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (1480, height)
    )
    assert writer.isOpened()
    backdrop = np.full((283, 1480, 3), (45, 34, 25), np.uint8)
    for r in roads.values():
        if not r["type"].startswith("LANE_SURFACE") or "polyline" not in r:
            continue
        pts = xy(np.asarray(r["polyline"])[:, :2])
        cv2.polylines(backdrop, [pts], False, (102, 94, 83), 1, cv2.LINE_AA)
    green = (119, 226, 78)
    orange = (44, 188, 255)
    cache={}
    for tick in range(260):
        im = np.full((height, 1480, 3), (31, 22, 16), np.uint8)
        label(
            im, "WorldEngine    /    3921f3    /    Same traffic car", 22, 39, size=0.88
        )
        label(im, "f2c072", 920, 39, green)
        label(im, "Queue", 1090, 39, orange)
        label(im, "Lane centers", 1230, 39)
        for i, (name, fs) in enumerate(traces.items()):
            t = min(3 + tick / 18, 9.4 if name == "IDM" else 15)
            f = frame(fs, t)
            panel = im[66 + i * 290 : 349 + i * 290]
            panel[:] = backdrop
            label(
                panel,
                {"V8":"V8   Braking correction","V7":"V7   Low-speed correction","V6":"V6   Lane alignment","V5":"V5   Previous controller","IDM":"IDM   Trajectory navigation"}[name],
                22,
                31,
            )
            if (i,t) not in cache:cache[i,t]=lane(f[key])
            _,offset,angle=cache[i,t]
            label(panel,"Offset %.2f m   Angle %.1f deg"%(offset,angle),420,31,size=.60)
            label(panel, "Queue gap %.2f m" % gap(f), 817, 31)
            label(panel, "%.2f s" % (t * 0.5), 1300, 31)
            for k, z in sorted(f.items(), key=lambda item: item[0] == key):
                if not 70 < xy(z[:2])[1] < 252:
                    continue
                if k == key:
                    path = np.array(
                        [q[k]["box"][:2] for q in fs[3 : int(t) + 1]] + [z[:2]]
                    )
                    cv2.polylines(panel, [xy(path)], False, green, 3, cv2.LINE_AA)
                poly = xy(corners(z))
                cv2.fillConvexPoly(
                    panel,
                    poly,
                    green if k == key else orange if k in queue else (113, 101, 92),
                    cv2.LINE_AA,
                )
                cv2.polylines(panel, [poly], True, (24, 15, 10), 2)
            if name == "IDM" and t >= 9.4:
                label(panel, "Box overlap - paused", 24, 260, orange)
        label(
            im,
            "Offset = distance to nearest aligned centerline    /    2 Hz states, interpolated display    /    native VADv2",
            22,
            height-23,
            size=0.65,
        )
        writer.write(im)
    writer.release()


if __name__ == "__main__":
    main()
