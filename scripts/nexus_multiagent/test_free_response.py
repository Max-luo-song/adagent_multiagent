"""Regression checks from recorded simulations. No GPU or network needed."""

from free_eval import ROOT, OUT, load, np, Path, json
import pickle, unittest


def lines(p):
    return [
        json.loads(l) for l in Path(p).read_text().splitlines() if l.startswith("{")
    ]


class TestResponse(unittest.TestCase):
    def test_pairs(self):
        scene = next(
            iter(pickle.loads((ROOT.parent / "chain/scene.pkl").read_bytes()).values())
        )
        ego = scene["object_track"]["ego"]["state"]
        h = ego["heading"][3]
        o = ego["position"][3, :2]
        R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
        ref = load(ROOT / "idm.json")
        for tag in ["nx", "plan", "raw", "rawplan", "axis", "axisplan"]:
            for i in range(18, 34):
                d = load(ROOT / f"{tag}{i}.json")
                self.assertEqual(d["ids"], ref["ids"])
                for pair in zip(d["stay"]["plans"], d["shift"]["plans"]):
                    p, q = pair
                    self.assertEqual(p["slots"], q["slots"])
                    if p["t"] <= 9 and "plan" not in tag:
                        self.assertEqual(p, q)
                for g in ["stay", "shift"]:
                    f = d[g]["frames"]
                    self.assertEqual(len(f), 20)
                    self.assertEqual(len(d[g]["plans"]), 8)
                    for k in ["ego", d["ids"][0]]:
                        np.testing.assert_allclose(
                            [r[k] for r in f],
                            [r[k] for r in ref[g]["frames"]],
                            atol=1e-6,
                            rtol=0,
                        )
                    for k in d["ids"][1:]:
                        v = np.array(
                            [
                                point
                                for plan in d[g]["plans"]
                                for point in plan["model"][k][:2]
                            ]
                        )
                        pos = np.array([r[k][:5] for r in f[4:]])
                        self.assertTrue(np.isfinite(v).all())
                        np.testing.assert_allclose(
                            pos[:, :2], (v[:, :2] - o) @ R, atol=1e-5, rtol=0
                        )
                        np.testing.assert_allclose(
                            pos[:, 3:], v[:, 3:] @ R, atol=1e-5, rtol=0
                        )

    def test_native(self):
        info = load(OUT / "native.json")
        run = Path(info["run"])
        live = lines(run / "live.jsonl")
        fs = lines(load(run / "nx.json")["result"]["collision_report"]["states_path"])
        self.assertEqual(
            [r["history"] for r in lines(run / "nexus.log") if "history" in r],
            [4, 5, 5, 5, 5, 5],
        )
        n = 0
        for t, r in enumerate(live):
            self.assertFalse(set(r["commands"]) & set(r["protected"] + ["ego"]))
            for k, v in r["commands"].items():
                if k in fs[t + 1]["actors"]:
                    np.testing.assert_allclose(
                        v[:2], fs[t + 1]["actors"][k]["box"][:2], atol=1e-4, rtol=0
                    )
                    n += 1
        self.assertEqual(n, info["verified"])


if __name__ == "__main__":
    unittest.main()
