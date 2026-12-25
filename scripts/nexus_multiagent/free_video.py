"""Show matched steering interventions, with speed from positional differences."""

from free_eval import *
import cv2
from audit import corners
from chain_video import label, BLUE, GREEN, RED, DIM


def render():
    scores = load(OUT / "scores.json")["cases"]
    video = cv2.VideoWriter(
        str(OUT / "response.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (1440, 960)
    )
    assert video.isOpened()
    count = 0
    for seed in [18, 19]:
        groups = ["idm", "raw" + str(seed), "rawplan" + str(seed)]
        titles = [
            "WorldEngine IDM  |  straight route",
            "Nexus  |  observed history",
            "Nexus  |  history + ego plan",
        ]
        data = [load(ROOT / (name + ".json")) for name in groups]
        for tick in range(201):
            t = min(tick / 20, 8)
            im = np.full((960, 1440, 3), (28, 21, 15), np.uint8)
            label(im, "FREE RESPONSE     /     SEED " + str(seed), 25, 36, scale=0.74)
            label(im, "Cut-in", 595, 36, RED)
            label(im, "Scripted ego", 745, 36, BLUE)
            label(im, "Rear car", 975, 36, GREEN)
            label(im, "%.1f s" % t, 1305, 36)
            for j, (g, d) in enumerate(zip(groups, data)):
                a, b, c, f = d["ids"]
                z = d["shift"]["frames"]
                hit = scores[g]["shift"]["first_hit"]
                frozen = hit is not None and t >= hit
                tau = hit if frozen else t
                idx = int(3 + tau * 2)
                u = 3 + tau * 2 - idx
                q = interpolate(z[idx], z[min(idx + 1, 19)], u)
                y = 51 + 292 * j
                tile = im[y + 40 : y + 292]
                tile[:] = (44, 36, 31)

                def uv(p):
                    return np.rint(np.asarray(p) * [16, -16] + [684, 166]).astype(
                        np.int32
                    )

                for lane in [-5.1, -1.7, 1.7, 5.1, 8.5]:
                    for x in range(0, 1440, 50):
                        py = uv([0, lane])[1]
                        cv2.line(tile, (x, py), (x + 25, py), (106, 95, 82), 1)
                for k, col in [(a, RED), ("ego", BLUE), (b, GREEN)]:
                    cv2.polylines(
                        tile,
                        [uv([v[k][:2] for v in z[3 : idx + 1]] + [q[k][:2]])],
                        False,
                        col,
                        3,
                        cv2.LINE_AA,
                    )
                for k, v in q.items():
                    color = {b: GREEN, a: RED, "ego": BLUE}.get(k, (109, 102, 94))
                    poly = uv(corners(v[[0, 1, 5, 6, 2]]))
                    cv2.fillConvexPoly(tile, poly, color, cv2.LINE_AA)
                    cv2.polylines(tile, [poly], True, (18, 18, 18), 1)
                label(im, titles[j], 24, y + 27)
                if frozen:
                    pair = min(
                        scores[g]["shift"]["hits"], key=scores[g]["shift"]["hits"].get
                    )
                    txt = (
                        "Rear / ego contact"
                        if b in pair and "ego" in pair
                        else "Other contact"
                    )
                    label(im, "%s at %.1f s" % (txt, tau), 530, y + 27, RED)
                speed = np.linalg.norm(np.array(z[idx][b][:2]) - z[idx - 1][b][:2]) * 2
                label(
                    im,
                    "Rear   %.1f m/s   |   lateral %.2f m" % (speed, q[b][1]),
                    974,
                    y + 27,
                    DIM,
                )
            label(
                im,
                "Same ego path in all panels    /    no goal for the rear car    /    2 Hz simulation, interpolated display    /    freeze at first overlap",
                23,
                950,
                DIM,
                0.51,
            )
            video.write(im)
            count += 1
            if tick == 160:
                cv2.imwrite(str(OUT / f"seed{seed}.jpg"), im)
    video.release()
    v = cv2.VideoCapture(str(OUT / "response.mp4"))
    assert sum(v.read()[0] for _ in range(count)) == count
    v.release()
    print(count)


if __name__ == "__main__":
    render()
