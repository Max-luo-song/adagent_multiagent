from chain_eval import *
import cv2

RED = (80, 82, 255)
BLUE = (250, 198, 70)
GREEN = (139, 234, 66)
DIM = (170, 159, 146)


def label(im, s, x, y, c=(237, 239, 240), scale=0.62):
    cv2.putText(im, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, c, 1, cv2.LINE_AA)


def render(seed, causal=False):
    z = trigger_data(seed) if causal else paired(seed)
    a, b, c, f = z["ids"]
    metrics = {} if causal else load(OUT / "metrics.json")["trials"][seed]
    tags = ["change", "shield", "guided"]
    labels = ["Nexus alone", "Nexus + speed limit", "Nexus + speed limit + lane goal"]
    name = "chain"
    if causal:
        name = "reaction"
        z = trigger_data(seed)
        metrics = load(OUT / "trigger_metrics.json")[str(seed)]
        tags = ["no_cut", "held", "cut"]
        labels = [
            "No cut-in",
            "Cut-in   /   keep ego in lane",
            "Cut-in   /   ego can evade",
        ]
    scale = 16

    def uv(x):
        return np.rint(np.asarray(x) * [scale, -scale] + [690, 166]).astype("i")

    movie = cv2.VideoWriter(
        str(OUT / (name + ".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 20, (1440, 960)
    )
    for tick in range(201):
        t = min(8, tick / 20)
        im = np.full((960, 1440, 3), (26, 19, 14), np.uint8)
        label(im, "CUT-IN    /    CONTROLLED EGO MANEUVER", 26, 34, scale=0.75)
        label(im, "Cut-in car", 712, 34, RED)
        label(im, "Rule ego" if causal else "Scripted ego", 887, 34, BLUE)
        label(im, "Rear car", 1090, 34, GREEN)
        label(im, f"{t:.1f} s", 1330, 34)
        for j, g in enumerate(tags):
            frames = z[g]["frames"]
            hit = metrics[g]["first_hit"]
            stop = hit is not None and t >= hit
            now = hit if stop else t
            tick2 = 3 + now * 2
            i = int(tick2)
            actors = interpolate(frames[i], frames[min(19, i + 1)], tick2 - i)
            y0 = 54 + 292 * j
            tile = im[y0 + 40 : y0 + 291]
            tile[:] = (47, 40, 34)
            for y in [-5.1, -1.7, 1.7, 5.1, 8.5]:
                for x in range(0, 1440, 53):
                    yp = uv([0, y])[1]
                    cv2.line(tile, (x, yp), (x + 28, yp), (99, 92, 83), 1, cv2.LINE_AA)
            for k, col in [(a, RED), ("ego", BLUE), (b, GREEN)]:
                trail = [fr[k][:2] for fr in frames[3 : i + 1]] + [actors[k][:2]]
                cv2.polylines(tile, [uv(trail)], False, col, 3, cv2.LINE_AA)
            for k, v in actors.items():
                col = {a: RED, "ego": BLUE, b: GREEN}.get(k, (108, 101, 92))
                poly = uv(corners(v[[0, 1, 5, 6, 2]]))
                cv2.fillConvexPoly(tile, poly, col, cv2.LINE_AA)
                cv2.polylines(tile, [poly], True, (28, 24, 19), 1, cv2.LINE_AA)
                if k in [a, b, "ego"]:
                    front = v[:2] + v[5] * 0.28 * np.array([np.cos(v[2]), np.sin(v[2])])
                    cv2.circle(tile, uv(front), 4, (42, 32, 23), -1)
            label(im, labels[j], 26, y0 + 27, scale=0.68)
            if stop:
                label(im, "CONTACT   /   frozen at %.1f s" % hit, 520, y0 + 27, RED)
            elif g in ("guided", "cut") and z[g]["on"] is not None and i >= z[g]["on"]:
                label(im, "Outer lane selected", 550, y0 + 27, GREEN)
            elif g == "cut" and now >= 3:
                label(im, "Ego starts to evade", 550, y0 + 27, BLUE)
            label(
                im,
                "Rear   %.1f m/s    |    lateral %.2f m"
                % (np.linalg.norm(actors[b][3:5]), actors[b][1]),
                970,
                y0 + 27,
                DIM,
            )
        label(
            im,
            "Scene 3921f38b62d55f1a    /    paired seed %d    /    2 Hz states, interpolated display    /    schematic lanes"
            % seed,
            25,
            951,
            DIM,
            0.53,
        )
        movie.write(im)
        if tick == 160:
            cv2.imwrite(str(OUT / (name + ".jpg")), im)
    movie.release()
    cap = cv2.VideoCapture(str(OUT / (name + ".mp4")))
    assert sum(cap.read()[0] for i in range(201)) == 201
    cap.release()


if __name__ == "__main__":
    render(0)
    render(8, True)
