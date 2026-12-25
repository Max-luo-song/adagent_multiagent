"""Compare actual WorldEngine states using a fixed, shared view."""

from scene import *
import cv2, numpy as np
from audit import corners


def read(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def make(root, out):
    groups = sys.argv[1:] or ["log1", "nexus2", "idm1"]
    names = ["Recorded", "Nexus  /  1 Hz", "IDM"]
    logs = [
        read(
            Path(
                json.loads((root / g / "tool06.json").read_text())["result"][
                    "collision_report"
                ]["states_path"]
            )
        )
        for g in groups
    ]
    events = read(root / groups[1] / "live.jsonl")
    target = json.loads((root / groups[1] / "source.json").read_text())["target"]
    ids = events[3]["commands"]

    def uv(p):
        return np.rint(np.array(p) * [3.6, -3.6] + [240, 365]).astype(np.int32)

    def label(im, s, x, y, c=(230, 230, 230), size=0.55):
        cv2.putText(im, s, (x, y), 0, size, c, 1, cv2.LINE_AA)

    out.mkdir(exist_ok=True, parents=True)
    movie = cv2.VideoWriter(
        str(out / "live.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 2, (1440, 720)
    )
    for t in range(16):
        panels = []
        for g, f in enumerate(logs):
            im = np.full((720, 480, 3), (35, 25, 19), np.uint8)
            for x in range(24, 480, 36):
                cv2.line(im, (x, 55), (x, 655), (52, 43, 37))
            for y in range(77, 655, 36):
                cv2.line(im, (0, y), (479, y), (52, 43, 37))
            for k, actor in f[t]["actors"].items():
                c = (
                    (242, 209, 53)
                    if k == "ego"
                    else (
                        (64, 80, 254)
                        if k == target
                        else (109, 226, 64) if k in ids else (139, 131, 125)
                    )
                )
                pos = [
                    z["actors"][k]["box"][:2] for z in f[: t + 1] if k in z["actors"]
                ]
                cv2.polylines(im, [uv(pos)], False, c, 2, cv2.LINE_AA)
                cv2.fillConvexPoly(im, uv(corners(actor["box"])), c, cv2.LINE_AA)
            label(im, names[g], 16, 34, size=0.77)
            label(im, f"{t/2:.1f} s", 390, 34)
            label(im, "Ego", 12, 690, (242, 209, 53))
            label(im, "Tool05", 72, 690, (64, 80, 254))
            label(im, "Matched traffic", 155, 690, (109, 226, 64))
            label(im, "10 m grid", 370, 690)
            panels.append(im)
        img = np.hstack(panels)
        movie.write(img)
        if t == 11:
            cv2.imwrite(str(out / "comparison.jpg"), img)
    movie.release()
    cap = cv2.VideoCapture(str(out / "live.mp4"))
    assert sum(cap.read()[0] for _ in range(16)) == 16
    cap.release()


if __name__ == "__main__":
    make(
        D / "live",
        H / "report/nexus_multiagent/rolling" / (sys.argv[2] if sys.argv[1:] else "."),
    )
