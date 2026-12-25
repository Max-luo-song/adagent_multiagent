from brake_eval import *
from chain_video import label, GREEN, RED, BLUE, DIM
from audit import corners
import cv2


def render():
    purple = (235, 135, 204)
    scores = load(OUT / "scores.json")
    panels = []
    for key in ["28_open", "16_open", "16_occupied"]:
        gap, lane = key.split("_")
        d = load(ROOT / f"{gap}_34.json")
        h = scores[key]["cases"][0]["shift"]["hits"]
        panels.append(
            (
                gap,
                lane,
                d["ids"],
                d[lane + "_shift"]["frames"],
                min(h.values(), default=6),
            )
        )
    path = str(OUT / "braking.mp4")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (1440, 900))
    assert w.isOpened()
    for n in range(121):
        t = min(5, n / 20)
        im = np.full((900, 1440, 3), (28, 21, 15), np.uint8)
        for x, s, c in [
            (22, "NEXUS    /    SEED 34", DIM),
            (410, "Rear car", GREEN),
            (625, "Scripted ego", BLUE),
            (875, "Cut-in", RED),
            (1050, "Outer car", purple),
            (1300, "%.2f s" % t, DIM),
        ]:
            label(im, s, x, 38, c)
        for i, (gap, lane, ids, fs, hit) in enumerate(panels):
            y = 55 + 266 * i
            tile = im[y + 43 : y + 265]
            tile[:] = (44, 36, 31)

            def uv(p):
                return np.rint(np.asarray(p) * [18, -18] + [535, 166]).astype(np.int32)

            for l in [-1.7, 1.7, 5.1, 8.5]:
                py = uv([0, l])[1]
                for x in range(0, 1440, 50):
                    cv2.line(tile, (x, py), (x + 27, py), (117, 99, 82), 1)
            tau = min(t, hit)
            q = interpolate_at(fs, tau)
            a, b = ids[:2]
            for k, v in q.items():
                col = {a: RED, b: GREEN, "ego": BLUE, "zz_outer": purple}.get(
                    k, (115, 104, 98)
                )
                p = uv(corners(v[[0, 1, 5, 6, 2]]))
                cv2.fillConvexPoly(tile, p, col, cv2.LINE_AA)
                cv2.polylines(tile, [p], True, (16, 16, 16), 2)
            label(im, gap + " m   /   outer lane " + lane, 24, y + 29)
            if t >= hit:
                label(im, "Rear / ego overlap at %.2f s" % hit, 540, y + 29, RED)
            label(im, "Rear vx   %.1f m/s" % q[b][3], 1100, y + 29, GREEN)
        label(
            im,
            "Same scripted ego    /    no rear goal    /    2 Hz states, interpolated display    /    each panel freezes at first rear overlap",
            22,
            883,
            DIM,
            0.56,
        )
        w.write(im)
    w.release()
    v = cv2.VideoCapture(path)
    assert sum(v.read()[0] for _ in range(121)) == 121
    v.release()
    print(path)


if __name__ == "__main__":
    render()
