import unittest
import numpy as np
from lane_settle import SettlingPlanner
from agent_worker import bounded_step, index_roads


class TestSettle(unittest.TestCase):
    def setUp(self):
        self.roads = {
            i: dict(type="LANE_SURFACE_STREET", polyline=np.array([[-10, y], [80, y]]))
            for i, y in enumerate([0.0, 3.4, 6.8])
        }
        self.p = SettlingPlanner(self.roads, index_roads(self.roads))
        self.v = [0.0, 0.5, 0.12, 6.0, 0.75, 4.5, 2.0]
        self.ref = [[3 * i, 3.4] for i in range(1, 11)]

    def test_alignment(self):
        paths, c = self.p.options("a", self.v, self.ref)
        self.assertTrue(np.isfinite(c).all())
        self.assertTrue(
            any(abs(p[-1, 1] - 3.4) < 1e-5 and abs(p[-1, 2]) < 1e-5 for p in paths)
        )

    def test_opposing(self):
        self.assertEqual(self.p.anchors(self.v, -np.eye(2), 10), [])

    def test_stationary(self):
        v = [0, 0, 0, 0, 0, 4.5, 2.0]
        act, _ = self.p.plan({"a": v}, {"a": [[0, 0]] * 10}, bounded_step)
        np.testing.assert_allclose(act["a"], 0)

    def test_no_map(self):
        p = SettlingPlanner({}, None)
        a, _ = p.plan({"a": self.v}, {"a": self.ref}, bounded_step)
        self.assertTrue(np.isfinite(a["a"]).all())

    def test_short_stop(self):
        v = [0.0, 0.5, 0.2, 3.0, 0.6, 4.5, 2.0]
        base, _ = self.p.options("a", v, self.ref)
        self.p.short_stop = True
        p, c = self.p.options("a", v, self.ref)
        self.assertGreater(len(p), len(base))
        self.assertTrue(
            any(
                abs(z[-1, 2]) < 0.001 and np.linalg.norm(z[-1, 3:5]) < 0.01
                for z in p[len(base) :]
            )
        )

    def test_fast_unchanged(self):
        paths, c = self.p.options("a", self.v, self.ref)
        self.p.short_stop = True
        q, d = self.p.options("a", self.v, self.ref)
        np.testing.assert_array_equal(paths, q)
        np.testing.assert_array_equal(c, d)

    def test_braking_only(self):
        self.p.short_stop=self.p.braking_only=True
        self.assertFalse(self.p.use_short_stop("a",2.8))
        self.p.last_speed={"a":2.8,"b":5.4}
        self.assertFalse(self.p.use_short_stop("a",2.8))
        self.assertFalse(self.p.use_short_stop("b",4.1))
        self.assertTrue(self.p.use_short_stop("b",3.7))

    def test_rotation(self):
        p, c = self.p.options("a", self.v, self.ref)
        r = np.array([[0, 1], [-1, 0]])
        roads = {
            k: dict(type=b["type"], polyline=b["polyline"] @ r)
            for k, b in self.roads.items()
        }
        q = SettlingPlanner(roads, index_roads(roads))
        v = self.v
        z = [*(v[:2] @ r), v[2] + np.pi / 2, *(v[3:5] @ r), *v[5:]]
        rot, cr = q.options("a", z, np.asarray(self.ref) @ r)
        np.testing.assert_allclose(np.min(c), np.min(cr), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
