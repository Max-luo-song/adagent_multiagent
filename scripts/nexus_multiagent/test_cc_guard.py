import unittest

from cc_bank import car, setup
from cc_guard import speed_command, supervise


class GuardTest(unittest.TestCase):
    def test_remote_crossing_does_not_stop_whole_queue(self):
        _, _, ego = setup("block", 0, 1)
        frame = {"front": car(-12, 0, 7), "rear": car(-32, 0, 7), "ego": ego(5)}
        self.assertEqual(speed_command("front", frame, 7, 7)[1], "ego")
        self.assertEqual(speed_command("rear", frame, 7, 7)[1], "cruise")
        frame["front"][3] = 2
        self.assertEqual(speed_command("rear", frame, 7, 7)[1], "front")

    def test_parallel_and_behind_do_not_slow_free_vehicle(self):
        frame = {"a": car(0, 0, 8), "b": car(7, 3.6, 1), "c": car(-8, 0, 1)}
        action, why = speed_command("a", frame, 8, 8)
        self.assertEqual(why, "cruise")
        self.assertEqual(action[2], 8)

    def test_opposite_direction_follows_own_lane(self):
        initial, _, _ = setup("opposing", 0, 1)
        initial["third"][3] = -1.0
        action, why = speed_command("fourth", initial, 7, 7)
        self.assertEqual(why, "third")
        self.assertGreater(action[2], -7.0)
        self.assertLess(action[0], initial["fourth"][0])

    def test_stopped_cross_traffic_and_clearance(self):
        _, _, ego = setup("block", 0, 1)
        frame = {"a": car(-12, 0, 7), "ego": ego(5)}
        action, why = speed_command("a", frame, 7, 7)
        self.assertEqual(why, "ego")
        self.assertEqual(action[2], 5.0)
        frame["ego"][1] = 8.0
        self.assertEqual(speed_command("a", frame, 7, 7)[1], "cruise")

    def test_model_contributes_to_free_speed(self):
        frame = {"a": car(0, 0, 7)}
        slow, _ = speed_command("a", frame, 5, 7)
        fast, _ = speed_command("a", frame, 9, 7)
        self.assertGreater(fast[2], slow[2])

    def test_no_reverse_on_stop(self):
        initial = {"a": car(-5.0, 0, 0.2)}
        frame = dict(initial, ego=car(0.0, 0.0, 0.0))
        commands, _ = supervise(frame, {"a": [[0.0, 0.0, 4.0]] * 2}, initial)
        self.assertEqual([s[2] for s in commands["a"]], [0.0, 0.0])
