from merge_score import *


def check():
    rows = load(out / "results.json")
    index = {(x["mode"], x["seed"], x["blocked"], x["shift"]): x for x in rows}
    assert len(index) == 768
    for i in range(200, 264):
        for b in range(2):
            a, c = load(root / f"paired/{i}_{b}.json")
            assert (
                a["slots"] == c["slots"]
                and a["fixed"][0] == c["fixed"][0]
                and a["hash"] != c["hash"]
            )
            for s, r in enumerate([a, c]):
                raw = load(root / f"{i}_{b}_{s}_raw.json")
                joint = load(root / f"{i}_{b}_{s}_joint.json")
                assert len(raw) == len(joint) == 17
                for k, v in r["model"].items():
                    np.testing.assert_allclose(
                        local_array(np.array(v)), [f[k][:5] for f in raw[1:]]
                    )
                for x, y in zip(raw, joint):
                    assert set(x) == set(y)
                    for k in set(x) - set(r["model"]):
                        assert x[k] == y[k]
    for m in ["raw", "joint", "constant"]:
        for b in range(2):
            pairs = [(index[m, i, b, 0], index[m, i, b, 1]) for i in range(200, 264)]
            eligible = [
                y
                for x, y in pairs
                if x["lane"] == 1 and not x["hits"] and x["min_vx"] >= 0 and y["stable"]
            ]
            print(
                m,
                b,
                "paired",
                len(eligible),
                "outside",
                [x["seed"] for x in eligible if x["lane"] == 2],
                "inside",
                [x["seed"] for x in eligible if x["lane"] == 0],
            )
    for s, b in [(0, 0), (1, 0), (1, 1)]:
        r = score(load(root / f"203_{b}_{s}_joint.json"))
        assert not r["hits"] and r["lane"] == 1 - s and r["stable"] == bool(s)
    print("PASS")


if __name__ == "__main__":
    check()
