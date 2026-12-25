"""Compare matched interventions, with unchanged controller outputs."""

from joint_check import trial, report, branches, interpolate, box, np, csv
from audit import cv2, corners
from collections import Counter

pairs = [
    ("merge", "open_stay", "open_shift"),
    ("outer", "open_shift", "occupied_shift"),
    ("control", "open_stay", "occupied_stay"),
]
scores = list(csv.DictReader(open(report / "scores.csv")))
with (report / "paired_controls.csv").open("w") as fp:
    w = csv.writer(fp)
    w.writerow(
        [
            "mode",
            "gap",
            "change",
            "seed",
            "lane_before",
            "lane_after",
            "rear_max_m",
            "outer_lead_max_m",
            "mid_lead_max_m",
            "rear_speed_max_delta_mps",
        ]
    )
    for m in ("nx", "idm"):
        s = [r for r in scores if r["mode"] == m]
        print(m, len(s), sum(r["hits"] != "[]" for r in s))
        for gap in (18, 22):
            for change, x, y in pairs:
                res = []
                for seed in range(50, 58 if m == "nx" else 51):
                    f, ids = trial(gap, seed, m, x)
                    g, ids2 = trial(gap, seed, m, y)
                    assert ids == ids2
                    k = ids[0]
                    for i, (a, b) in enumerate(zip(f, g)):
                        assert set(b) - set(a) == (
                            set() if change == "merge" else {"zz_outer"}
                        )
                        for l in a:
                            if (
                                l not in ids
                                and (l != "ego" or change != "merge")
                                or i == 0
                            ):
                                np.testing.assert_allclose(a[l], b[l], atol=1e-5)
                    dest = [int(round(t[-1][k][1] / 3.4)) for t in (f, g)]
                    delta = [
                        max(
                            np.linalg.norm(np.subtract(a[l][:2], b[l][:2]))
                            for a, b in zip(f, g)
                        )
                        for l in ids
                    ]
                    dv = max(
                        abs(np.linalg.norm(a[k][3:5]) - np.linalg.norm(b[k][3:5]))
                        for a, b in zip(f, g)
                    )
                    res.append([*dest, *delta, dv])
                    w.writerow([m, gap, change, seed, *res[-1]])
                print(
                    gap,
                    change,
                    np.mean(res, 0).round(2),
                    sum(sum(x > 0.5 for x in r[2:5]) >= 2 for r in res),
                )
groups = [
    trial(18, 50, m, g) for m in ("nx", "idm") for g in ("open_shift", "occupied_shift")
]
for i in range(2):
    f, ids = groups[i]
    g, other = groups[i + 2]
    assert ids == other
    for j, (a, b) in enumerate(zip(f, g)):
        assert a.keys() == b.keys()
        for k in a:
            if not j or k not in ids:
                np.testing.assert_allclose(a[k], b[k], atol=1e-5)
green = (122, 222, 66)
orange = (30, 183, 251)
blue = (249, 166, 62)
red = (85, 81, 245)
white = (248, 241, 232)


def txt(im, t, x, y, color=white, scale=0.67):
    cv2.putText(im, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def xy(p):
    return np.rint(np.array(p) * [16, -16] + [398, 185]).astype(np.int32)


v = cv2.VideoWriter(
    str(report / "paired_raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (1600, 660)
)
assert v.isOpened()
for tick in range(241):
    im = np.full((660, 1600, 3), (33, 24, 17), np.uint8)
    z = np.clip((tick - 20) / 18, 0, 10)
    j = min(int(z), 9)
    txt(im, "Same ego merge  /  18 m gap", 25, 36, scale=0.87)
    for n, (s, col) in enumerate(
        [("Rear car", green), ("Ego", blue), ("Attack", red), ("Outer car", orange)]
    ):
        txt(im, s, 675 + n * 180, 36, col)
    txt(im, "%.2f s" % (z * 0.5), 1460, 36)
    for i, (fs, ids) in enumerate(groups):
        row, col = divmod(i, 2)
        k = ids[0]
        p = im[100 + row * 249 : 340 + row * 249, col * 804 : col * 804 + 796]
        p[:] = (48, 37, 28)
        if row == 0:
            txt(
                im,
                ["Outer lane free", "Outer lane occupied"][col],
                250 + col * 804,
                82,
                scale=0.84,
            )
        for y in (-1.7, 1.7, 5.1, 8.5):
            a = xy([0, y])[1]
            for x in range(0, 796, 42):
                cv2.line(p, (x, a), (x + 22, a), (124, 107, 92), 1)
        f = interpolate(fs[j], fs[j + 1], z - j)
        txt(p, ["Nexus + joint planner", "Straight-road IDM"][row], 18, 29)
        txt(p, "Rear   %.1f m/s" % np.linalg.norm(f[k][3:5]), 548, 29, green)
        for l, c in [(k, green), ("ego", blue)]:
            cv2.polylines(
                p,
                [xy([a[l][:2] for a in fs[: j + 1]] + [f[l][:2]])],
                False,
                c,
                3,
                cv2.LINE_AA,
            )
        for l, b in f.items():
            if not -1.7 < b[1] < 8.5:
                continue
            q = xy(corners(b[[0, 1, 5, 6, 2]]))
            cv2.fillConvexPoly(
                p,
                q,
                {k: green, "ego": blue, "cut_in": red, "zz_outer": orange}.get(
                    l, (112, 97, 83)
                ),
                cv2.LINE_AA,
            )
            cv2.polylines(p, [q], True, (30, 24, 17), 2)
            cv2.line(p, q[0], q[3], white, 2)
    txt(
        im,
        "Controlled comparison   /   scripted ego and attacker   /   seed 50   /   5 s plan   /   slow motion",
        26,
        632,
        scale=0.7,
    )
    v.write(im)
v.release()
