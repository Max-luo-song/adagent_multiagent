from audit import *
import unittest, copy


class TestAdapter(unittest.TestCase):
    def test_interpolate(self):
        np.testing.assert_allclose(
            interp([0, 1], np.array([[0, 2], [4, 6]]), [0.5]), [[2, 4]]
        )
        self.assertLess(abs(np.diff(np.unwrap([3.14, -3.14]))[0]), 0.01)

    def test_history(self):
        for i in "01":
            d = D / i
            a = next(iter(pickle.loads(Path(d / "A.pkl").read_bytes()).values()))
            times = [
                v["timestamp"]
                for v in a["metadata"]["openscene_data_infos_dict"].values()
            ]
            np.testing.assert_allclose(np.diff(times[:12]) / 1e6, 0.5, atol=0.01)
            original = build(a)
            X, U, M, V, roles, ids, o, R, h = original
            self.assertLessEqual(len(ids), 129)
            self.assertEqual(len(ids), len(set(ids)))
            np.testing.assert_allclose(R.T @ R, np.eye(2), atol=1e-7)
            np.testing.assert_allclose(X[0, 4, :2], 0, atol=1e-5)
            saved = np.load(d / "input.npz")
            self.assertEqual(list(saved["slots"]), ids)
            np.testing.assert_array_equal(saved["validity"], U)
            self.assertFalse(saved["tensor"][:, 5:].any())
            self.assertFalse(U[:, 0].any())
            self.assertFalse(V[:, :, -1].any())
            self.assertTrue(V.any())
            for b in a["object_track"].values():
                for v in b["state"].values():
                    v[4:] = 0
            changed = build(a)
            for x, y in zip(original[:4], changed[:4]):
                np.testing.assert_array_equal(x, y)
            self.assertEqual(roles, changed[4])
            self.assertEqual(build(a, [ids[1]])[4][ids[1]]["role"], "attack")

    def test_coverage(self):
        for i in "01":
            d = D / i
            if not (d / "protocol.json").exists():
                self.skipTest("Legacy run without velocity metadata")
            cfg = json.loads((d / "protocol.json").read_text())
            a = next(iter(pickle.loads((d / "A.pkl").read_bytes()).values()))
            X, U, _, _, _, slots, *_ = build(a)
            roles = json.loads((d / "roles.json").read_text())
            ids = {k for k, z in roles.items() if z["control"] == "Nexus"}
            if cfg["velocity"] == "raw":
                saved = np.load(d / "input.npz")
                np.testing.assert_allclose(
                    saved["tensor"][:, 1:5, 4:6] * 4, X[:, 1:5, 4:6], atol=1e-5
                )
            self.assertTrue(ids)
            self.assertEqual(
                ids,
                {
                    k
                    for k, z in roles.items()
                    if z["role"] == "background" and "reject" not in z and k in slots
                },
            )
            for g in "ABC":
                data = [
                    json.loads(l)
                    for l in (d / (g + ".render")).read_text().splitlines()
                ]
                for k in ids:
                    self.assertEqual(
                        len({t for t, j, ok, _ in data if j == k and ok}), 12
                    )

    def test_replay(self):
        for i in "01":
            d = D / i
            a, b = [
                next(iter(pickle.loads(Path(d / (g + ".pkl")).read_bytes()).values()))
                for g in "AB"
            ]
            X, U, M, V, roles, ids, o, R, h = build(a)
            import tempfile

            with tempfile.TemporaryDirectory(dir=D) as work:
                p = Path(work)
                (p / "A.render").symlink_to(d / "A.render")
                replica = copy.deepcopy(a)
                self.assertTrue(
                    replace(replica, p, np.load(d / "decoded.npy"), roles, ids, o, R, h)
                )
            for k, v in a["object_track"].items():
                for field, x in v["state"].items():
                    y = b["object_track"][k]["state"][field]
                    np.testing.assert_array_equal(
                        replica["object_track"][k]["state"][field], y
                    )
                    np.testing.assert_array_equal(x[:4], y[:4])
                    if roles[k]["control"] != "Nexus" or field not in (
                        "position",
                        "heading",
                        "velocity",
                    ):
                        np.testing.assert_array_equal(x, y)
                    elif field == "position":
                        self.assertEqual(roles[k]["role"], "background")
                        self.assertGreater(np.linalg.norm(y[4:12] - x[4:12]), 0.01)
                        self.assertTrue(np.isfinite(y).all())
                        self.assertLess(
                            np.max(np.linalg.norm(np.diff(y[3:12], axis=0), axis=1)), 13
                        )
            runs = {g: list(frames(a, load(d, g)[1])) for g in "ABC"}
            for g in "BC":
                for t, (x, y) in enumerate(zip(runs["A"], runs[g])):
                    self.assertEqual(set(x), set(y))
                    for k in x:
                        if t < 4 or roles[k]["control"] == "log":
                            np.testing.assert_allclose(x[k][:4], y[k][:4], atol=1e-5)
                            self.assertLess(
                                abs(np.angle(np.exp(1j * (x[k][-1] - y[k][-1])))), 1e-5
                            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
