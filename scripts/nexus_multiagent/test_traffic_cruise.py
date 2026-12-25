"""Exercise the straight-road follower before running the native engine."""

import unittest

import numpy as np

from traffic_cruise import apply_cruise, cruise_plan


PURPLE = [0, 6.8, 0, 10, 0, 4.6, 2.0]
GREEN = [9, 3.4, 0, 4, 0, 5.0, 2.1]


def situation(green_path):
    initial = {"purple": PURPLE, "green": GREEN}
    forecast = {
        "purple": np.array([[5 * j, *PURPLE[1:5]] for j in range(17)]),
        "green": np.array(green_path),
    }
    return initial, forecast


class TrafficCruiseTest(unittest.TestCase):
    def test_clear_lane_stays_at_cruise(self):
        initial, forecast = situation([[9 + 2 * j, 3.4, 0, 4, 0] for j in range(17)])
        commands, leaders = cruise_plan(initial, forecast, "purple", 10)
        np.testing.assert_allclose(np.array(commands)[:, 3], 10)
        self.assertEqual(commands[-1][0], 80)
        self.assertEqual(leaders, [None] * 16)

    def test_green_enters_path_and_purple_brakes(self):
        green_path = [[9 + 2 * j, min(6.8, 3.4 + j), 0, 4, 0] for j in range(17)]
        initial, forecast = situation(green_path)
        commands, leaders = cruise_plan(initial, forecast, "purple", 10)
        self.assertEqual(commands[0][3], 10)
        self.assertIn("green", leaders[:3])
        self.assertLess(commands[2][3], 10)
        self.assertGreaterEqual(min(np.diff([10] + [p[3] for p in commands])), -1.75)

    def test_conflict_rejects_cruise_override(self):
        initial, forecast = situation([[1.0, 6.8, 0, 0, 0] for j in range(17)])
        points = {k: x[1:].tolist() for k, x in forecast.items()}
        fixed = [initial] + [{} for j in range(16)]
        original = points["purple"]
        audit = apply_cruise(points, fixed, {"purple": 10})
        self.assertFalse(audit["purple"]["applied"])
        self.assertIs(points["purple"], original)

    def test_nonsteady_follower_is_not_overridden(self):
        initial, forecast = situation([[9 + 2 * j, 3.4, 0, 4, 0] for j in range(17)])
        initial["purple"] = [*PURPLE[:4], 1.0, *PURPLE[5:]]
        self.assertIsNone(cruise_plan(initial, forecast, "purple", 10)[0])


if __name__ == "__main__":
    unittest.main()
