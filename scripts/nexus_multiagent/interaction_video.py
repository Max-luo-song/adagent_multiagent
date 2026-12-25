from interaction_eval import *

colors = [(188, 209, 231), (140, 230, 80), (255, 175, 87)]


def label(im, text, x, y, c=(234, 238, 245), s=0.6):
    cv2.putText(im, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, s, c, 1, cv2.LINE_AA)


def clip(rec, pair, runs, a, title):
    keys = [pair["a"], pair["b"]]
    cols = ["ref", "nx", "idm"]
    stop = min(
        [3 + pair["n"]]
        + [
            t
            for g in cols
            for k, t in rec["contacts"][g].items()
            if set(k.split("/")) & set(keys)
        ]
    )
    pts = np.array(
        [[[runs[g][t][k][:2] for k in keys] for t in range(3, stop + 1)] for g in cols]
    )
    h = runs["ref"][3][keys[0]][4]
    R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
    center = pts[0].mean(1)
    scale = min(15, 190 / (3 + np.abs((pts - center[None, :, None]) @ R).max()))
    gap = np.linalg.norm(pts[:, :, 1] - pts[:, :, 0], axis=-1)
    for i, t in enumerate(range(3, stop + 1)):
        im = np.full((720, 1440, 3), (30, 22, 15), np.uint8)
        label(
            im,
            title
            + "     /     "
            + rec["scene"]
            + "     /     "
            + keys[0][:6]
            + "  +  "
            + keys[1][:6],
            24,
            36,
            s=0.72,
        )
        label(im, "+%.1f s" % (i * 0.5), 1285, 36)
        for j, g in enumerate(cols):
            tile = im[66:414, j * 480 : (j + 1) * 480]

            def px(x):
                return np.rint(
                    ((np.asarray(x) - center[i]) @ R) * [scale, -scale] + [240, 165]
                ).astype("i")

            for road in a["map_features"].values():
                if "LANE_SURFACE" in road["type"] and "polygon" in road:
                    cv2.polylines(
                        tile,
                        [px(np.asarray(road["polygon"])[:, :2])],
                        True,
                        (70, 59, 48),
                        1,
                        cv2.LINE_AA,
                    )
            for k, b in runs[g][t].items():
                if k not in keys:
                    cv2.fillConvexPoly(tile, px(corners(b)), (72, 68, 61))
            for q, k in enumerate(keys):
                c = [(250, 211, 66), (45, 173, 255)][q]
                cv2.polylines(tile, [px(pts[j, : i + 1, q])], False, c, 2, cv2.LINE_AA)
                cv2.fillConvexPoly(tile, px(corners(runs[g][t][k])), c, cv2.LINE_AA)
            cv2.rectangle(tile, (0, 0), (479, 347), (82, 67, 57), 1)
            label(tile, ["Recorded", "Nexus", "IDM"][j], 18, 30, colors[j], 0.8)
            label(tile, "%.2f m" % gap[j, i], 342, 30, colors[j], 0.74)
            if any(
                t == s and set(k.split("/")) & set(keys)
                for k, s in rec["contacts"][g].items()
            ):
                label(tile, "CONTACT - STOP", 120, 315, (60, 80, 255), 0.8)
        label(im, "Center distance (m)    /    Time after handover", 28, 452)
        label(im, "Follower", 1110, 452, (250, 211, 66))
        label(im, "Leader", 1260, 452, (45, 173, 255))
        lo = np.floor(gap.min()) - 1
        hi = np.ceil(gap.max()) + 1
        for y in [lo, (lo + hi) / 2, hi]:
            py = int(655 - (y - lo) * 170 / (hi - lo))
            label(im, "%.1f" % y, 28, py + 5)
            cv2.line(im, (100, py), (1340, py), (67, 58, 47))
        for x in range(5):
            label(im, str(x) + "s", 90 + 310 * x, 693)
        for j in range(3):
            xy = np.int32(
                [
                    [100 + 155 * q, 655 - (y - lo) * 170 / (hi - lo)]
                    for q, y in enumerate(gap[j, : i + 1])
                ]
            )
            cv2.polylines(im, [xy], False, colors[j], 3, cv2.LINE_AA)
            cv2.circle(im, xy[-1], 5, colors[j], -1)
        yield im


def main():
    results = read(OUT / "results.json")
    options = [
        (p["idm"]["gap_mae_m"] - p["nx"]["gap_mae_m"], i, p)
        for i, r in enumerate(results)
        for p in r["pairs"]
        if p["kind"] == "follow" and p["n"] == 8
    ]
    options.sort(key=lambda x: x[0])
    movie = cv2.VideoWriter(
        str(OUT / "comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1440, 720)
    )
    count = 0
    for idx, case in enumerate([options[-1], options[len(options) // 2], options[0]]):
        diff, i, p = case
        print(i, p["a"], p["b"], diff)
        z, ids, runs, a = dataset(i)
        frames = list(
            clip(
                results[i],
                p,
                runs,
                a,
                [
                    "Largest Nexus gain",
                    "Median gap error difference",
                    "Largest IDM gain",
                ][idx],
            )
        )
        for j, im in enumerate(frames):
            for _ in range(15 if j == len(frames) - 1 else 6):
                movie.write(im)
                count += 1
        cv2.imwrite(str(OUT / f"case{idx}.jpg"), frames[-1])
    movie.release()
    cap = cv2.VideoCapture(str(OUT / "comparison.mp4"))
    assert sum(cap.read()[0] for _ in range(count)) == count
    cap.release()


if __name__ == "__main__":
    main()
