import unittest
import numpy as np
from native_joint import Planner, risk
from agent_worker import bounded_step, index_roads


class NativeTest(unittest.TestCase):
    def setUp(self):
        roads = {
            i: dict(
                type="LANE_SURFACE_STREET", polyline=np.array([[-20.0, y], [60.0, y]])
            )
            for i, y in enumerate([0.0, 3.4, 6.8])
        }
        self.p = Planner(roads, index_roads(roads))
        self.frame = {
            "ego": [5, 0, 0, 1, 0, 5, 2],
            "a": [-12, 3.4, 0, 7, 0, 5, 2],
            "b": [18, 3.4, 0, 1, 0, 5, 2],
        }
        self.raw = {
            k: [[v[0] + v[3] * 0.5 * i, v[1], 0, v[3], 0] for i in range(1, 17)]
            for k, v in self.frame.items()
            if k != "ego"
        }

    def test_lifecycle(self):
        for keys in [("a", "b"), ("a",), ()]:
            a, b = self.p.plan(self.frame, {k: self.raw[k] for k in keys}, bounded_step)
            self.assertEqual(set(a), set(keys))
            for k in keys:
                self.assertEqual(np.shape(a[k]), (2, 6))
                self.assertEqual(np.shape(b[k]), (10, 7))
                self.assertGreater(a[k][0][0], self.frame[k][0])

    def test_goals(self):
        np.testing.assert_allclose(
            sorted(self.p.goals(self.frame["a"], np.eye(2))), [-3.4, 0, 3.4]
        )
        self.assertEqual(self.p.goals(self.frame["a"], -np.eye(2)), [0.0])

    def test_reject_ego(self):
        with self.assertRaises(AssertionError):
            self.p.plan(self.frame, {"ego": []}, bounded_step)

    def test_boxes(self):
        p = np.tile(np.array([0.0, 0, 0, 0, 0, 5, 2]), (10, 1))
        q = p.copy()
        q[:, 1] = 3.4
        self.assertEqual(risk(p, q), 0)
        q[:, 2] = np.pi / 2
        self.assertGreater(risk(p, q), 0)

    def test_prior(self):
        self.frame.pop("b")
        self.frame["ego"][0] = 60
        x = self.raw["a"]

        def end(y):
            self.p.previous = {}
            return self.p.plan(self.frame, {"a": [[z[0], y] for z in x]}, bounded_step)[
                1
            ]["a"][-1][1]

        self.assertGreater(end(6.8) - end(3.4), 2.5)


if __name__ == "__main__":
    unittest.main()
