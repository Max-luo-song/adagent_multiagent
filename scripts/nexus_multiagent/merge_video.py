from merge_score import *
from chain_video import label, GREEN, RED, BLUE, DIM
from audit import corners
import cv2


def render(seed, mode):
    data = [
        load(root / f"{seed}_{b}_{s}_{mode}.json") for b, s in [(0, 0), (0, 1), (1, 1)]
    ]
    name = out / f"{mode}_{seed}.mp4"
    w = cv2.VideoWriter(str(name), cv2.VideoWriter_fourcc(*"mp4v"), 20, (1440, 960))
    assert w.isOpened()
    hits = [min(score(f)["hits"].values(), default=9) for f in data]
    purple = (230, 138, 203)
    for n in range(191):
        t = min(8, n / 20)
        im = np.full((960, 1440, 3), (28, 21, 15), np.uint8)
        for x, s, c in [
            (
                22,
                ("NEXUS + OPTIMIZER" if mode == "joint" else "RAW NEXUS")
                + "   /   "
                + str(seed),
                DIM,
            ),
            (460, "Rear", GREEN),
            (625, "Scripted ego", BLUE),
            (875, "Lead", RED),
            (1050, "Outer car", purple),
            (1300, "%.2f s" % t, DIM),
        ]:
            label(im, s, x, 38, c)
        for i, fs in enumerate(data):
            y = 55 + 288 * i
            tile = im[y + 43 : y + 287]
            tile[:] = (44, 36, 31)
            u = 2 * min(t, hits[i])
            j = int(u)
            q = interpolate(fs[j], fs[min(j + 1, 16)], u - j)

            def uv(p):
                return np.rint(
                    np.asarray(p) * [19, -19] + [705 - 19 * q["ego"][0], 188]
                ).astype(np.int32)

            for l in [-1.7, 1.7, 5.1, 8.5]:
                py = uv([0, l])[1]
                for x in range(-50, 1440, 50):
                    x -= int(19 * q["ego"][0]) % 50
                    cv2.line(tile, (x, py), (x + 27, py), (117, 99, 82), 1)
            for k, v in q.items():
                col = {"cut_in": RED, B: GREEN, "ego": BLUE, "outer": purple}.get(
                    k, (115, 104, 98)
                )
                pts = uv([f[k][:2] for f in fs[: j + 1]] + [v[:2]])
                cv2.polylines(tile, [pts], False, col, 2, cv2.LINE_AA)
                p = uv(corners(v[[0, 1, 5, 6, 2]]))
                cv2.fillConvexPoly(tile, p, col, cv2.LINE_AA)
                cv2.polylines(tile, [p], True, (16, 16, 16), 2)
            label(
                im,
                [
                    "A    Ego stays",
                    "B    Ego merges   /   outer lane clear",
                    "C    Ego merges   /   outer lane occupied",
                ][i],
                24,
                y + 29,
            )
            if t >= hits[i]:
                label(im, "Overlap at %.2f s" % hits[i], 620, y + 29, RED)
            label(
                im,
                "Rear   %.1f m/s    y = %.2f m" % (q[B][3], q[B][1]),
                1000,
                y + 29,
                GREEN,
            )
        label(
            im,
            "Matched seed    /    8 s offline prediction    /    rear vehicle has no target lane    /    freeze at first contact",
            22,
            948,
            DIM,
            0.56,
        )
        w.write(im)
        if n == 160:
            cv2.imwrite(str(name.with_suffix(".jpg")), im)
    w.release()
    v = cv2.VideoCapture(str(name))
    assert sum(v.read()[0] for _ in range(191)) == 191
    v.release()


if __name__ == "__main__":
    import sys

    render(int(sys.argv[1]), sys.argv[2])
