"""Reconstruct native BEVs. Cyan dashes show the paired keep-lane ego at the same time."""

from avoid_eval import *
import cv2
from pathlib import Path
from scene import H
from chain_video import label, GREEN, RED, BLUE, DIM

out = H / "report/nexus_multiagent/avoidance_v1"
from scene import RUN

if RUN:
    out = out / RUN
out.mkdir(exist_ok=True, parents=True)


def show(names, stem):
    data = [load(n) for n in names]
    length = len(data[0][0])
    assert all(len(f) == length for f, _ in data)
    movie = out / (stem + "_raw.mp4")
    height = 100 + len(names) * 265
    w = cv2.VideoWriter(
        str(movie), cv2.VideoWriter_fourcc(*"mp4v"), 20, (1440, height + height % 2)
    )
    assert w.isOpened()
    for tick in range(10 * (length - 1) + 21):
        im = np.full((height + height % 2, 1440, 3), (29, 22, 16), np.uint8)
        label(im, "VADv2    /    442a8ddfa0935575", 20, 35)
        for xx, text, c in [
            (500, "Ego", BLUE),
            (670, "Scripted car", RED),
            (930, "Traffic", GREEN),
            (
                1110,
                (
                    "Lead a0161b"
                    if len(set(n.split("/")[0] for n in names)) == 1
                    else "Paired ego path"
                ),
                DIM,
            ),
        ]:
            label(im, text, xx, 35, c)
        for i, (fs, r) in enumerate(data):
            hit = r["first"]
            end = hit["step"] if hit else length - 1
            z = min(tick / 10, end)
            j = int(z)
            u = z - j

            def at(seq, k):
                a = np.array(seq[j][k]["box"])
                d = np.array(seq[min(j + 1, length - 1)].get(k, seq[j][k])["box"]) - a
                d[4] = np.angle(np.exp(1j * d[4]))
                return a + u * d

            y = 50 + 265 * i
            panel = im[y + 39 : y + 261]
            panel[:] = (49, 39, 30)

            def px(p):
                return np.rint(np.array(p)[..., ::-1] * 18 + [310, 145]).astype(
                    np.int32
                )

            for l in [-8.5, -5.1, -1.7, 1.7]:
                yy = px([l, 0])[1]
                for x in range(0, 1440, 40):
                    cv2.line(panel, (x, yy), (x + 20, yy), (99, 86, 68), 1)
            for k, c in [("ego", BLUE), (target, RED)]:
                cv2.polylines(
                    panel,
                    [px([v[k]["box"][:2] for v in fs[: j + 1]] + [at(fs, k)[:2]])],
                    False,
                    c,
                    2,
                )
            for k in sorted(fs[j], key=lambda k: k in (target, "ego")):
                color = (
                    BLUE
                    if k == "ego"
                    else (
                        RED
                        if k == target
                        else GREEN if k in r["ids"] else (122, 106, 96)
                    )
                )
                if k.startswith("a0161b"):
                    color = (64, 205, 255)
                elif k in data[0][1]["ids"] and color == (122, 106, 96):
                    color = GREEN
                p = px(corners(at(fs, k)))
                cv2.fillConvexPoly(panel, p, color, cv2.LINE_AA)
                cv2.polylines(panel, [p], True, (18, 16, 14), 2)
            if i and names[i].split("/")[0] != names[0].split("/")[0]:
                p = px(corners(at(data[0][0], "ego")))
                for a, b in zip(p, np.roll(p, -1, 0)):
                    for l in np.arange(0, 1, 0.25):
                        cv2.line(
                            panel,
                            tuple(np.rint(a + (b - a) * l).astype(int)),
                            tuple(np.rint(a + (b - a) * (l + 0.14)).astype(int)),
                            (250, 250, 185),
                            2,
                        )
            text = names[i].split("/")[0]
            label(
                im,
                text
                + "    /    "
                + {
                    "nx": "Nexus + optimizer",
                    "idm": "IDM",
                    "arc": "Nexus + optimizer + arc",
                }[names[i].split("_")[-1]],
                22,
                y + 27,
            )
            if hit and z >= end:
                label(im, "Ego contact - paused", 595, y + 27, RED)
            label(im, "t = %.2f s" % (z * 0.5), 1210, y + 27)
        label(
            im,
            "Gold: lead vehicle   /   2 Hz native states   /   interpolated display   /   schematic lane guides   /   each panel freezes at first recorded ego contact",
            20,
            height - 12,
            DIM,
            0.52,
        )
        w.write(im)
    w.release()
    cap = cv2.VideoCapture(str(movie))
    assert sum(cap.read()[0] for _ in range(tick + 1)) == tick + 1


if __name__ == "__main__":
    show(sys.argv[2:], sys.argv[1])
