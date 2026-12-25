import unittest
import numpy as np
from cc_weave import TITLES,LAYOUTS,NAMES,setup,history
from cc_weave_plan import plan,trajectories,extrapolate
from cc_weave_report import changes


class WeaveTest(unittest.TestCase):
    def test_native_rotation_and_variable_count(self):
        from weave_native import Weave
        roads={"a":dict(type="LANE_SURFACE_STREET",polyline=[[1.,-20.],[1.,80.]])}
        planner=Weave(roads,None)
        v=[1.,0.,np.pi/2,0.,6.,4.5,2.]
        f={"car":v,"ego":[42.,0.,0.,0.,0.,5.,2.]}
        draws=[dict(model={"car":[v]*8})]*4
        actions,paths,winner=planner.choose([f]*5,draws,{"car"})
        self.assertEqual(set(actions),{"car"})
        self.assertEqual(winner,0)
        self.assertAlmostEqual(actions["car"][0][0],1.)
        self.assertGreater(paths["car"][-1][1],20.)
        self.assertFalse(planner.choose([f]*5,draws,set())[0])

    def test_lateral_projection_does_not_change_model(self):
        from cc_weave_plan import lateral_uncertainty
        t=np.arange(1,9)*.5
        red=np.array([0.,1.,0.,8.,2.])
        path=extrapolate(red,None,t)
        shorter=lateral_uncertainty(path,red,t)
        self.assertLess(shorter[0,-1,1],2.)
        self.assertEqual(path[0,-1,1],9.)
        np.testing.assert_allclose(shorter[:,:,0],path[:,:,0])

    def test_braking_projection_stops_without_reversing(self):
        path=extrapolate(np.array([0.,0.,0.,4.,0.]),[0.,0.,0.,6.,0.],np.arange(1,9)*.5)
        np.testing.assert_allclose(path[0,1:,0],2.)

    def test_paired_history(self):
        for k in TITLES:
            for layout in range(len(LAYOUTS)):
                a,roads,ego=setup(k,layout,0)
                b,lines,event=setup(k,layout,1)
                self.assertEqual(roads,lines)
                self.assertEqual(history(a,ego),history(b,event))
                self.assertEqual(ego(.5),event(.5))
                self.assertNotEqual(ego(2),event(2))

    def test_brief_crossing_does_not_count(self):
        a,_,ego=setup("brake",0,1)
        fs=history(a,ego)
        for f in fs[-2:]: f["lead"][1]=3.6
        self.assertFalse(changes(fs))
        fs[-3]["lead"][1]=3.6
        self.assertEqual(list(changes(fs)),["lead"])

    def test_choices_are_symmetric(self):
        s=[0.,0.,0.,10.,0.,4.7,1.9]
        tr,c=trajectories(s,[s]*8)
        self.assertLess(tr[1,-1,1],-3)
        self.assertGreater(tr[3,-1,1],3)
        self.assertAlmostEqual(c[1],c[3])
        self.assertAlmostEqual(tr[2,-1,1],0.)

    def test_no_forced_lane_change(self):
        a,_,ego=setup("brake",0,0)
        draw=dict(model={k:[a[k]]*8 for k in NAMES})
        entry,paths=plan(dict(a,ego=ego(0)),[draw]*4,None)
        for k in NAMES:
            np.testing.assert_allclose(paths[k][:,1],a[k][1])
        self.assertEqual(len(entry["actions"]),4)

    def test_speed_proposals_follow_model(self):
        a,_,_=setup("merge",1,0)
        v=a["lead"]
        slower=v.copy()
        slower[3]-=1.
        p,_=trajectories(v,[v]*8)
        q,_=trajectories(v,[slower]*8)
        self.assertGreater(p[0,0,3],q[0,0,3])
