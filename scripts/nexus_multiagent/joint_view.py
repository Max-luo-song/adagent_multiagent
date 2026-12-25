"""Counterfactual comparison. Each panel has one changed scenario input."""

from joint_check import *
from audit import cv2, corners
import sys

gap, seed = map(int, sys.argv[1:3])
ablate = "--ablate" in sys.argv
panels = [
    ("nx", seed, "open_stay", "A   Ego holds lane"),
    ("nx", seed, "open_shift", "B   Ego merges"),
    ("nx", seed, "occupied_shift", "C   Ego merges + outer car"),
    ("idm", 50, "open_shift", "D   IDM / same as B"),
]
if ablate:
    panels = [
        (m, seed, "open_shift", title)
        for m, title in zip(
            ["raw", "cv", "nx", "idm"],
            ["A   Nexus only", "B   CV + planner", "C   Nexus + planner", "D   IDM"],
        )
    ]
    assert seed == 50
groups = [trial(g, s, m, b) for g, s, m, b in [(gap, s, m, b) for m, s, b, _ in panels]]
ids = groups[0][1]
k = ids[0]
assert all(i == ids for f, i in groups)
for t in range(11):
    a, b, c, d = [fs[t] for fs, _ in groups]
    for f in (a, c, d):
        for j in b:
            if j not in ids + ["ego"]:
                np.testing.assert_allclose(b[j], f[j])
    for f in (c, d):
        np.testing.assert_allclose(b["ego"], f["ego"])
    if not t:
        for f in (a, c, d):
            for j in ids:
                np.testing.assert_allclose(b[j], f[j])
green = (127, 222, 53)
blue = (248, 167, 68)
orange = (36, 176, 252)
red = (76, 78, 240)


def label(im, s, x, y, col=(247, 245, 236), scale=0.65):
    cv2.putText(im, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2, cv2.LINE_AA)


def xy(p):
    return np.rint(np.asarray(p) * [18, -18] + [563, 186]).astype(np.int32)


pauses = []
for fs, _ in groups:
    first = 10
    for tick in range(101):
        j = min(tick // 10, 9)
        f = interpolate(fs[j], fs[j + 1], tick / 10 - j)
        if any(
            l != k and box(f[k]).intersection(box(v)).area > 0.01 for l, v in f.items()
        ):
            first = tick / 10
            break
    pauses.append(first)
print(pauses)
writer = cv2.VideoWriter(
    str(report / ("ablate_raw.mp4" if ablate else "raw.mp4")),
    cv2.VideoWriter_fourcc(*"mp4v"),
    20,
    (1440, 1024),
)
assert writer.isOpened()
for tick in range(241):
    im = np.full((1024, 1440, 3), (31, 23, 17), np.uint8)
    z = np.clip((tick - 20) / 18, 0, 10)
    j = min(9, int(z))
    label(im, "Same cut-in   /   What does the green car do?", 22, 35, scale=0.87)
    label(im, "Ego", 790, 35, blue)
    label(im, "Attack", 880, 35, red)
    label(im, "Rear", 993, 35, green)
    label(im, "Outer", 1092, 35, orange)
    label(im, "%.2f s" % (z * 0.5), 1290, 35)
    for i, (fs, _) in enumerate(groups):
        panel = im[54 + 231 * i : 282 + 231 * i]
        panel[:] = (44, 35, 26)
        for y in [-1.7, 1.7, 5.1, 8.5]:
            v = xy([0, y])[1]
            for x in range(0, 1440, 46):
                cv2.line(panel, (x, v), (x + 23, v), (110, 95, 85), 1)
        u = min(z, pauses[i])
        j = min(9, int(u))
        f = interpolate(fs[j], fs[j + 1], u - j)
        label(panel, panels[i][-1], 18, 23)
        if pauses[i] < 10 and z >= pauses[i]:
            label(panel, "Contact  /  paused %.2f s" % (u * 0.5), 435, 23, red, 0.58)
        elif not ablate:
            label(
                panel,
                "Nexus + joint planner" if i < 3 else "WorldEngine IDM",
                435,
                23,
                (194, 183, 168),
                0.58,
            )
        else:
            label(
                panel,
                [
                    "No planner",
                    "Constant velocity prior",
                    "Joint prediction prior",
                    "Straight reference",
                ][i],
                435,
                23,
                (194, 183, 168),
                0.58,
            )
        label(panel, "Rear   %.1f m/s" % np.linalg.norm(f[k][3:5]), 1125, 23, green)
        for key in [k, "ego"]:
            p = [q[key][:2] for q in fs[: j + 1]] + [f[key][:2]]
            cv2.polylines(
                panel, [xy(p)], False, green if key == k else blue, 3, cv2.LINE_AA
            )
        for l, b in f.items():
            if not -1.65 < b[1] < 8.55:
                continue
            color = {k: green, "ego": blue, "cut_in": red, "zz_outer": orange}.get(
                l, (133, 112, 94)
            )
            poly = xy(corners(b[[0, 1, 5, 6, 2]]))
            cv2.fillConvexPoly(panel, poly, color, cv2.LINE_AA)
            cv2.polylines(panel, [poly], True, (34, 26, 18), 2)
            cv2.line(panel, poly[0], poly[3], (236, 233, 221), 2)
    label(
        im,
        "Controlled scenario  /  scripted ego and attacker  /  gap %d m  /  seed %d  /  5 s plan  /  slow motion"
        % (gap, seed),
        20,
        1009,
        (195, 186, 177),
        0.61,
    )
    writer.write(im)
writer.release()
