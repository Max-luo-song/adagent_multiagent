"""Compare recorded and native paths in the same initial ego frame."""

from scene import D, H, Path, json, pickle
import numpy as np
import cv2, csv
from audit import corners, Polygon

d = D / "chain"
out = H / "report/nexus_multiagent/lane3921"
out.mkdir(exist_ok=True, parents=True)
raw = pickle.load(open(d / "scene.pkl", "rb"))
token, t = next(iter(raw.items()))
assert token.endswith("3921f38b62d55f1a")
T = t["object_track"]
key = "2bffa3ebdb7750c9"
e = T["ego"]["state"]
o = e["position"][3, :2]
h = e["heading"][3]
R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])


def local(b):
    return np.r_[(np.array(b[:2]) - o) @ R, b[2:4], b[4] - h]


def record(i):
    f = {}
    for k, b in T.items():
        s = b["state"]
        if b["type"] == "VEHICLE" and s["valid"][i]:
            f[k] = local(
                [
                    *s["position"][i, :2],
                    s["length"][i, 0],
                    s["width"][i, 0],
                    s["heading"][i],
                ]
            )
    return f


ref = [record(i) for i in range(16)]
runs = {"Recorded": ref}
scores = {}
for name, path in [
    ("WorldEngine IDM + route", d / "idm.json"),
    ("Nexus (previous)", d / "nx.json"),
    ("Nexus + optimizer + arc", D / "lane3921/chain/nx.json"),
]:
    res = json.loads(path.read_text())["result"]
    r = res["collision_report"]
    fs = [
        {k: local(v["box"]) for k, v in json.loads(l)["actors"].items()}
        for l in Path(r["states_path"]).read_text().splitlines()
    ]
    assert len(fs) == 16
    np.testing.assert_allclose(
        [f[key][:2] for f in fs[:4]], [f[key][:2] for f in ref[:4]], atol=0.001
    )
    if name.startswith("Nexus"):
        events = [
            json.loads(l) for l in (path.parent / "live.jsonl").read_text().splitlines()
        ]
        for i in range(3, 15):
            xy = events[i]["commands"][key][:2]
            np.testing.assert_allclose(
                (np.array(xy) - o) @ R, fs[i + 1][key][:2], atol=0.001
            )
    else:
        assert any(
            "Scoped IDM " in l and key in l
            for l in (Path(res["run_dir"]) / "logs/simulation.log")
            .read_text()
            .splitlines()
        )
    runs[name] = fs
    scores[name] = [
        res["pdm_subscores"]["overall_average"]["score"],
        r["first_collision"],
    ]


def line(fs):
    return np.array([f[key][:2] for f in fs])


with open(out / "metrics.csv", "w") as fp:
    w = csv.writer(fp)
    w.writerow(
        [
            "policy",
            "lateral_change_m",
            "lateral_MAE_m",
            "ADE_m",
            "FDE_m",
            "rear_contact_frames",
            "ego_PDM",
            "ego_contact",
        ]
    )
    for name, fs in runs.items():
        p = line(fs)
        err = p[4:] - line(ref)[4:]
        hits = [
            i
            for i, f in enumerate(fs)
            if i >= 4
            and any(
                Polygon(corners(f[key])).intersection(Polygon(corners(b))).area > 0.01
                for k, b in f.items()
                if k != key and np.linalg.norm(b[:2] - f[key][:2]) < 12
            )
        ]
        row = [
            name,
            *np.round(
                [
                    p[-1, 1] - p[3, 1],
                    abs(err[:, 1]).mean(),
                    np.linalg.norm(err, axis=1).mean(),
                    np.linalg.norm(err[-1]),
                ],
                3,
            ),
            hits,
            *scores.get(name, ["", ""]),
        ]
        w.writerow(row)
        print(row)
np.savetxt(
    out / "paths.csv",
    np.column_stack([np.arange(16) * 0.5] + [line(f) for f in runs.values()]),
    delimiter=",",
    header="time_s,record_x,record_y,idm_x,idm_y,old_x,old_y,arc_x,arc_y",
    comments="",
)
W = 1440
video = cv2.VideoWriter(
    str(out / "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, 932)
)
assert video.isOpened()


def xy(p):
    return np.rint(np.array(p) * [15, -15] + [796, 158]).astype(np.int32)


for tick in range(181):
    z = min(tick / 10, 15)
    a = int(z)
    img = np.full((932, W, 3), (32, 24, 18), np.uint8)

    def label(canvas, msg, pos, col=(243, 239, 228), scale=0.62):
        cv2.putText(
            canvas, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA
        )

    label(
        img,
        "3921f38b62d55f1a     /     Same rear vehicle   2bffa3     /     No scripted attack",
        (22, 32),
        scale=0.76,
    )
    label(img, "t = %.2f s" % (z * 0.5), (1250, 32))
    for n, (name, fs) in enumerate(runs.items()):
        im = img[50 + n * 210 : 258 + n * 210]
        im[:] = (44, 35, 27)
        for y in [-1.75, 1.75, 5.25, 8.75]:
            for x in range(0, W, 48):
                v = xy([0, y])[1]
                cv2.line(im, (x, v), (x + 24, v), (101, 91, 78))
        for k, b in sorted(fs[a].items(), key=lambda kv: kv[0] == key):
            delta = fs[min(15, a + 1)].get(k, b) - b
            delta[4] = np.angle(np.exp(1j * delta[4]))
            q = b + (z - a) * delta
            color = (
                (91, 217, 67)
                if k == key
                else (255, 182, 50) if k == "ego" else (118, 103, 88)
            )
            cv2.fillConvexPoly(im, xy(corners(q)), color, cv2.LINE_AA)
            if k == key:
                lat = q[1] - fs[3][key][1]
                cv2.polylines(
                    im, [xy(np.vstack((line(fs)[: a + 1], q[:2])))], False, color, 2
                )
        if n:
            for pt in xy(line(ref)[: a + 1]):
                cv2.circle(im, pt, 3, (68, 205, 255), -1)
        label(im, name, (18, 22))
        label(im, "offset %+.2f m" % lat if z >= 3 else "history", (1200, 22))
    label(
        img,
        "Green = rear vehicle     /     Blue = ego     /     Gold dots = recorded positions     /     2 Hz states, interpolated display, schematic lanes",
        (18, 919),
        scale=0.58,
    )
    video.write(img)
video.release()
