import unittest
import numpy as np
from agent_worker import optimize, index_roads


class TestJoint(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(optimize({}, {}, {}, None), ({}, {}))
        self.assertIsNone(index_roads({}))

    def test_rotation(self):
        frames = {
            "ego": [0.0, -20.0, 0.0, 1.0, 0.0, 5.0, 2.0],
            "a": [0.0, 0.0, 0.0, 6.0, 0.0, 5.0, 2.0],
            "b": [45.0, 10.0, np.pi, -5.0, 0.0, 4.0, 2.0],
        }

        def run(k):
            Q = np.array([[np.cos(k), -np.sin(k)], [np.sin(k), np.cos(k)]])
            f = {
                j: [*(Q @ v[:2]), v[2] + k, *(Q @ v[3:5]), *v[5:]]
                for j, v in frames.items()
            }
            m = {
                j: [
                    [*(np.array(v[:2]) + t * np.array(v[3:5]) * 0.5), *v[2:5]]
                    for t in range(1, 17)
                ]
                for j, v in f.items()
                if j != "ego"
            }
            cmds, plan = optimize(f, m, {}, None)
            self.assertEqual(set(cmds), {"a", "b"})
            for j in cmds:
                np.testing.assert_allclose(
                    np.array(cmds[j])[:, :2], np.array(m[j])[:2, :2], atol=1e-5
                )
            return cmds

        run(0.0)
        run(1.4)

    def test_crossing(self):
        f = {
            "a": [-11.0, 0.0, 0.0, 6.0, 0.0, 4.6, 2.0],
            "b": [0.0, -12.0, np.pi / 2, 0.0, 6.0, 4.6, 2.0],
        }
        m = {
            j: [
                [*(np.array(v[:2]) + t * np.array(v[3:5]) * 0.5), *v[2:5]]
                for t in range(1, 17)
            ]
            for j, v in f.items()
        }
        cmds, plan = optimize(f, m, {}, None)
        self.assertGreater(np.linalg.norm(np.subtract(plan["a"][3], plan["b"][3])), 1.0)
        for j in cmds:
            self.assertTrue(np.isfinite(cmds[j]).all())
            self.assertLessEqual(
                np.linalg.norm(np.subtract(cmds[j][0][2:4], f[j][3:5])), 1.75001
            )


class ArcTest(unittest.TestCase):
    def test_stationary_sideways(self):
        from agent_worker import bounded_step

        for w in ([0.0, 4.0], [-3.0, 0.0]):
            dp, v, h, t = bounded_step(0, np.zeros(2), np.array(w))
            np.testing.assert_allclose([*dp, *v, h, t], 0)

    def test_forward_rotation(self):
        from agent_worker import bounded_step

        for h in (0.0, 1.0, 3.14, -1.7):
            axis = np.array([np.cos(h), np.sin(h)])
            dp, v, yaw, turn = bounded_step(
                h, axis * 0.5, axis * 0.5 + np.array([-axis[1], axis[0]]) * 2
            )
            self.assertLessEqual(abs(turn), 0.040001)
            np.testing.assert_allclose(
                v, 0.5 * np.array([np.cos(yaw), np.sin(yaw)]), atol=1e-8
            )
            self.assertGreater(np.dot(dp, axis), 0)

    def test_forward_braking(self):
        from agent_worker import bounded_step

        dp, v, h, t = bounded_step(0, np.array([4, 0]), np.array([-2, 0]))
        np.testing.assert_allclose([*dp, *v, h, t], [1.5625, 0, 2.25, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
