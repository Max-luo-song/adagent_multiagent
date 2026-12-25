"""Matched native playback. Each column is a different recorded scene."""

from verify_native_joint import *
from audit import cv2

if RUN.startswith("weaveLive"):
    report=H/"report/nexus_multiagent"/RUN
    scenes=[run(case,"weave") for case in ("attack","control")]
else:
    scenes = [run(case) for case in ("attack", "control")]
W = 1600
writer = cv2.VideoWriter(
    str(report / "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, 860)
)
assert writer.isOpened()


def label(img, msg, x, y, col=(248, 239, 224), size=0.62):
    cv2.putText(img, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, col, 2, cv2.LINE_AA)


green = (124, 225, 68)
blue = (249, 178, 58)
red = (86, 84, 246)
yellow = (80, 213, 247)
for tick in range(181):
    img = np.full((860, W, 3), (29, 22, 17), np.uint8)
    label(img, "WorldEngine   /   VADv2   /   Native rollout", 22, 35, size=0.8)
    for i, (msg, c) in enumerate(
        [("Ego", blue), ("Attack", red), ("Test traffic", green), ("Contact", yellow)]
    ):
        label(img, msg, 810 + i * 194, 35, c)
    for col, (n, b, r) in enumerate(scenes):
        left = col * 804
        label(
            img,
            ["442a8d   /   ADAgent attack", "3921f3   /   Separate scene, no attack"][
                col
            ],
            left + 20,
            79,
            size=0.72,
        )
        x, y, _, _, h = n[3]["ego"]["box"]
        rot = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])

        def xy(z):
            return np.rint(
                (np.asarray(z) - [x, y]) @ rot * [10, -10]
                + [300 if not col else 408, 193]
            ).astype(np.int32)

        for i, (fs, mode) in enumerate([(n, "new"), (b, "idm")]):
            panel = img[97 + 355 * i : 447 + 355 * i, left : left + 796]
            panel[:] = (43, 35, 28)
            hit = r[mode]["hit"]
            end = hit["step"] if hit else 15
            z = min(tick / 10, end)
            j = int(z)
            a = fs[j]
            c = fs[min(15, j + 1)]
            for k in sorted(a, key=lambda k: k == "ego"):
                v = np.array(a[k]["box"], float)
                delta = np.array(c.get(k, a[k])["box"]) - v
                delta[4] = np.angle(np.exp(1j * delta[4]))
                p = v + (z - j) * delta
                color = (
                    blue
                    if k == "ego"
                    else (
                        red
                        if k == "synthetic_vehicle_001"
                        else green if k in r["ids"] else (123, 109, 96)
                    )
                )
                if k in r["ids"] or k in ("ego", "synthetic_vehicle_001"):
                    trail = [q[k]["box"][:2] for q in fs[: j + 1] if k in q] + [p[:2]]
                    cv2.polylines(panel, [xy(trail)], False, color, 1, cv2.LINE_AA)
                poly = xy(corners(p))
                cv2.fillConvexPoly(panel, poly, color, cv2.LINE_AA)
                cv2.polylines(panel, [poly], True, (20, 15, 13), 2)
                if hit and z == end and k in ["ego", hit["track_id"]]:
                    cv2.polylines(panel, [poly], True, yellow, 3)
            label(
                panel, ["Nexus + joint planner", "WorldEngine IDM + route"][i], 15, 28
            )
            label(panel, "%.2f s" % (z * 0.5), 675, 28)
            if hit and z == end:
                label(panel, "Ego contact - paused", 15, 326, yellow)
    label(img, "2 Hz native states   /   interpolated display   /   10 m", 20, 838)
    cv2.line(img, (615, 832), (715, 832), (247, 240, 235), 3)
    label(
        img, "History ends at 1.50 s   /   read vertically within each scene", 810, 838
    )
    writer.write(img)
writer.release()
