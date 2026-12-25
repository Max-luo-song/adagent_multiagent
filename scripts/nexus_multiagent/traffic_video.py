from merge_score import *
from chain_video import label, GREEN, RED, BLUE, DIM
from audit import corners
import cv2


from traffic_eval import out


def render(seed):
    folder = K.parent / "traffic_observed"
    data = [
        load(folder / f"{i}_{b}_{t}.json")["frames"]
        for i, b, t in [(0, 0, 1), (seed, 0, 0), (seed, 0, 1), (seed, 1, 1)]
    ]
    name = out / f"worldengine_{seed}.mp4"
    w = cv2.VideoWriter(str(name), cv2.VideoWriter_fourcc(*"mp4v"), 20, (1440, 1080))
    assert w.isOpened()
    hits = [min(score(f)["hits"].values(), default=9) for f in data]
    purple = (230, 138, 203)
    for n in range(191):
        t = min(8, n / 20)
        im = np.full((1080, 1440, 3), (28, 21, 15), np.uint8)
        for x, s, c in [
            (
                22,
                "WORLDENGINE" + "   /   " + str(seed),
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
            y = 55 + 245 * i
            tile = im[y + 43 : y + 244]
            tile[:] = (44, 36, 31)
            u = 2 * min(t, hits[i])
            j = int(u)
            q = interpolate(fs[j], fs[min(j + 1, 16)], u - j)

            def uv(p):
                return np.rint(
                    np.asarray(p) * [17, -17] + [635 - 17 * q["ego"][0], 157]
                ).astype(np.int32)

            for l in [-1.7, 1.7, 5.1, 8.5]:
                py = uv([0, l])[1]
                for x in range(-50, 1440, 50):
                    x -= int(17 * q["ego"][0]) % 50
                    cv2.line(tile, (x, py), (x + 27, py), (117, 99, 82), 1)
            for k, v in q.items():
                col = {"cut_in": RED, B: GREEN, "ego": BLUE, "outer": purple}.get(
                    k, (115, 104, 98)
                )
                pts = uv([f[k][:2] for f in fs[: j + 1]] + [v[:2]])
                cv2.polylines(tile, [pts], False, col, 2, cv2.LINE_AA)
            for k, v in q.items():
                col = {"cut_in": RED, B: GREEN, "ego": BLUE, "outer": purple}.get(
                    k, (115, 104, 98)
                )
                p = uv(corners(v[[0, 1, 5, 6, 2]]))
                cv2.fillConvexPoly(tile, p, col, cv2.LINE_AA)
                cv2.polylines(tile, [p], True, (16, 16, 16), 2)
            label(
                im,
                [
                    "A    IDM    /    ego merges    /    outer lane clear",
                    "B    Nexus + optimizer    /    ego stays",
                    "C    Nexus + optimizer    /    ego merges   /   outer lane clear",
                    "D    Nexus + optimizer    /    ego merges   /   outer lane occupied",
                ][i],
                24,
                y + 29,
            )
            if t >= hits[i]:
                label(im, "Overlap at %.2f s" % hits[i], 790, y + 29, RED)
            label(
                im,
                "Rear   %.1f m/s    travel %.1f m" % (q[B][3], q[B][0] + 24),
                1000,
                y + 29,
                GREEN,
            )
        label(
            im,
            "Observed states only    /    1 Hz joint replanning    /    no target lane for rear vehicle    /    2 Hz simulation, interpolated display",
            22,
            1063,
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

    render(int(sys.argv[1]))
