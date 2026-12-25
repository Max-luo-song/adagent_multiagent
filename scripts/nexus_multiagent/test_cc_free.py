import unittest
import numpy as np
from cc_free import candidate
from cc_bank import NAMES, car, setup


def integrate(heading, velocity, proposed):
    return .5*proposed, proposed, np.arctan2(*proposed[::-1]), 0.


class FreeJointTest(unittest.TestCase):
    def test_model_yaw_turns_even_with_axial_velocity(self):
        initial,lines,ego=setup("parallel",4,1)
        pred={"model":{k:[[0,0,.12,6.,0.]]*6 for k in NAMES}}
        _,actions=candidate(dict(initial,ego=ego(0)),pred,lines,integrate,True)
        for k in NAMES:
            self.assertAlmostEqual(actions[k][0][4],.12)
            self.assertAlmostEqual(np.linalg.norm(actions[k][0][2:4]),6.)

    def test_lateral_motion_and_speed_are_preserved(self):
        initial, lines, ego = setup("parallel", 4, 1)
        frame = dict(initial, ego=ego(0))
        pred = {"model": {k: [[0,0,0,5.,.5]]*6 for k in NAMES}}
        cost, actions = candidate(frame,pred,lines,integrate)
        self.assertTrue(np.isfinite(cost))
        for k in NAMES:
            self.assertAlmostEqual(actions[k][1][1],initial[k][1]+.5)
            self.assertEqual(actions[k][1][2:4],[5.,.5])

    def test_joint_score_penalizes_overlap(self):
        initial, lines, ego = setup("pulse", 4, 1)
        frame = dict(initial,ego=ego(0))
        pred = {"model": {k: [[0,0,0,7.,0.]]*6 for k in NAMES}}
        safe,_ = candidate(frame,pred,lines,integrate)
        frame["rear"] = frame["lead"]
        conflict,_ = candidate(frame,pred,lines,integrate)
        self.assertGreater(conflict,safe)

    def test_model_candidates_are_not_rewritten(self):
        import copy
        initial, lines, ego = setup("block", 3, 1)
        pred = {"model": {k: [[0,0,0,4.,1.]]*6 for k in NAMES}}
        original = copy.deepcopy(pred)
        candidate(dict(initial,ego=ego(0)),pred,lines,integrate)
        self.assertEqual(pred,original)
