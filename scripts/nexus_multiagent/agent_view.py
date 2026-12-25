"""WorldEngine state playback, shared global view and ego detail."""

from audit import corners
from pathlib import Path
import numpy as np, cv2, json, sys, pickle


def render(report):
    r = json.loads(report.read_text())
    six = json.loads(Path(r["tool06"]).read_text())["result"]
    states = [
        json.loads(line)["actors"]
        for line in Path(six["collision_report"]["states_path"])
        .read_text()
        .splitlines()
    ]
    p = Path(r["tool07"])
    src = (
        json.loads(p.with_name("input.json").read_text())["scenario_pkl"]
        if p.name == "output.json"
        else json.loads(p.with_name("source.json").read_text())["scene"]
    )
    with open(src, "rb") as stream:
        scene = next(iter(pickle.load(stream).values()))
    events = [
        json.loads(line)
        for line in (Path(r["path"]) / "live.jsonl").read_text().splitlines()
    ]
    colors = {
        "ego": (250, 180, 75),
        r["target"]: (80, 85, 255),
        **{k: (139, 230, 83) for k in r["ids"]},
    }
    points = np.array(
        [v["box"][:2] for f in states for k, v in f.items() if k in colors]
    )
    center = (points.min(0) + points.max(0)) / 2
    scale = min(810 / (np.ptp(points[:, 0]) + 18), 605 / (np.ptp(points[:, 1]) + 18))
    dest = str(report.with_suffix(".raw.mp4"))
    w = cv2.VideoWriter(dest, cv2.VideoWriter_fourcc(*"mp4v"), 20, (1600, 810))
    assert w.isOpened()

    def label(x, y, s, c=(235, 235, 233), size=0.65):
        cv2.putText(im, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, c, 1, cv2.LINE_AA)

    for n in range(10 * (len(states) - 1) + 21):
        j = min(n // 10, len(states) - 1)
        u = n / 10 - j if j < len(states) - 1 else 0
        q = {}
        for k, v in states[j].items():
            z = np.array(v["box"], float)
            delta = np.array(states[min(j + 1, len(states) - 1)].get(k, v)["box"]) - z
            delta[4] = np.angle(np.exp(1j * delta[4]))
            q[k] = z + u * delta
        im = np.full((810, 1600, 3), (28, 22, 16), np.uint8)
        label(24, 40, "ADAgent    /    Tool06    /    " + r["scene"].split("-")[-1])
        label(705, 40, "Ego", colors["ego"])
        label(835, 40, "Attack", colors[r["target"]])
        label(990, 40, "Nexus", colors[r["ids"][0]])
        label(1390, 40, "%.2f s" % ((j + u) * 0.5))
        for left, width, origin, zoom in [
            (10, 850, center, scale),
            (870, 720, q["ego"][:2], 15),
        ]:
            panel = im[100:750, left : left + width]
            panel[:] = (43, 35, 27)

            def uv(x):
                return np.rint(
                    (np.asarray(x) - origin) * [zoom, -zoom] + [width / 2, 325]
                ).astype(np.int32)

            for road in scene["map_features"].values():
                if "polyline" not in road or not road["type"].startswith(
                    "LANE_SURFACE"
                ):
                    continue
                cv2.polylines(
                    panel,
                    [uv(np.array(road["polyline"])[:, :2])],
                    False,
                    (87, 75, 61),
                    1,
                    cv2.LINE_AA,
                )
            for k, c in colors.items():
                if k not in q:
                    continue
                pts = [f[k]["box"][:2] for f in states[: j + 1] if k in f] + [q[k][:2]]
                cv2.polylines(panel, [uv(pts)], False, c, 2, cv2.LINE_AA)
            for k, z in sorted(q.items(), key=lambda kv: kv[0] in colors):
                poly = uv(corners(z))
                cv2.fillConvexPoly(
                    panel, poly, colors.get(k, (127, 113, 102)), cv2.LINE_AA
                )
                cv2.polylines(panel, [poly], True, (14, 14, 14), 1)
        label(25, 82, "Scene    /    lane centerlines")
        label(885, 82, "Ego detail")
        label(
            22,
            787,
            "Selected tracks in green    /    "
            + ("history" if j < min(r["steps"]) else "rolling joint prediction")
            + "    /    measured at 2 Hz, interpolated for display",
        )
        label(1290, 787, "PDM   %.3f" % r["pdm"])
        hit = six["collision_report"].get("first_target_collision_time_s")
        if hit is not None and (j + u) * 0.5 >= hit:
            label(
                1120,
                82,
                "First ego / attack contact  %.1f s" % hit,
                colors[r["target"]],
            )
        w.write(im)
        if n == 80:
            cv2.imwrite(str(report.with_suffix(".jpg")), im)
    w.release()
    cap = cv2.VideoCapture(dest)
    assert sum(cap.read()[0] for _ in range(n + 1)) == n + 1


if __name__ == "__main__":
    render(Path(sys.argv[1]))
