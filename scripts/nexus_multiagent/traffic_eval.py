from merge_score import score, load, K, H, B, json, np
import os

root = K.parent / "traffic_loop"
out = H / "report/nexus_multiagent/traffic_loop" / os.getenv("NEXUS_RUN", "")
out.mkdir(exist_ok=True, parents=True)


def row(p):
    seed, b, s = map(int, p.stem.split("_"))
    a = load(p)
    fs = a["frames"]
    ds = a["decisions"]
    assert len(fs) == 17 and len(ds) == (8 if seed else 0)
    baseline = load(root / f"0_{b}_{s}.json")["frames"]
    assert fs[0] == baseline[0]
    for i, f in enumerate(fs):
        for k in ("ego", "cut_in", "outer"):
            assert (k in f) == (k in baseline[i])
            if k in f:
                np.testing.assert_allclose(f[k], baseline[i][k], rtol=0, atol=1e-8)
        if seed and i:
            for k, v in ds[(i - 1) // 2]["plan"].items():
                np.testing.assert_allclose(v[(i - 1) % 2], f[k][:5], atol=1e-6)
    q = score(fs)
    z = np.array([f[B] for f in fs])
    v = np.diff(z[:, :2], axis=0) * 2
    accel = np.diff(np.vstack(([11, 0], v)), axis=0) * 2
    return dict(
        seed=seed,
        b=b,
        s=s,
        **q,
        progress=z[-1, 0] - z[0, 0],
        peak_brake=-accel[:, 0].min(),
        jerk=np.linalg.norm(np.diff(accel, axis=0) * 2, axis=1).mean(),
        latency=np.mean([x["elapsed"] for x in ds]) if ds else None,
        neg=int((z[:, 3] < 0).sum()),
    )


def main():
    r = [row(p) for p in sorted(root.glob("*_*_*.json")) if p.stat().st_size]
    (out / "results.json").write_text(json.dumps(r, indent=2))
    for lo, hi in [(0, 1), (200, 300), (300, 316)]:
        for b in (0, 1):
            for s in (0, 1):
                x = [
                    a for a in r if lo <= a["seed"] < hi and (a["b"], a["s"]) == (b, s)
                ]
                if x:
                    print(
                        lo,
                        b,
                        s,
                        len(x),
                        sum(bool(a["hits"]) for a in x),
                        [a["seed"] for a in x if a["stable"]],
                        np.round(
                            [
                                np.mean([a[k] for a in x])
                                for k in ("progress", "peak_brake", "jerk", "neg")
                            ],
                            2,
                        ),
                    )


if __name__ == "__main__":
    main()
