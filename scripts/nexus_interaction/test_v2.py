import unittest
import numpy as np
from mine import intervals
from evaluate import interpolate
from verify_events import verify
from candidates import build, SCALE, BIAS


class Geometry(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((2,17,8))
        self.x[:,:,6:]=[4,2]
        self.x[:, :, 0]=np.arange(17)*2-np.array([[10],[18]])
        self.x[:,:,2]=1
        self.ok=np.ones((2,17),bool)
        self.e=dict(kind='merge',point=[0,0],routes=[['L1','L3'],['L2','L3']])

    def score(self):
        return verify(self.e,interpolate(self.x),self.ok)

    def test_grazing(self):
        self.x[0,:,1]=2
        self.assertEqual(self.score()['status'],'edge_contact')

    def test_parallel(self):
        self.x[0,:,1]=1.45
        self.x[1,:,1]=-1.45
        self.assertEqual(self.score()['status'],'parallel')

    def test_cutin(self):
        self.e['kind']='cutin'
        self.assertEqual(self.score()['status'],'no_convergence')
        self.x[1,:,1]=np.clip(-self.x[1,:,0]*.6,0,3)
        self.assertEqual(self.score()['status'],'supported')

    def test_wrong_angle(self):
        self.e['kind']='cross'
        self.assertEqual(self.score()['status'],'angle')

    def test_cross(self):
        self.e['kind']='cross'
        self.x[1]=self.x[1][:,[1,0,3,2,5,4,6,7]]
        self.assertEqual(self.score()['status'],'supported')
        self.x=self.x[::-1]
        self.assertEqual(self.score()['label'],'B_FIRST')

    def test_recovery(self):
        paths=[[1,1,None,None,None,[[-30,0],[30,0]]],
               [2,2,None,None,None,[[0,-30],[0,30]]]]
        self.x[1]=self.x[1][:,[1,0,3,2,5,4,6,7]]
        self.x[1,:,5]=2
        self.x[0,:,0]=-15
        h=(self.x[:,:5]-BIAS)/SCALE
        m=dict(ids=['ego','b'],paths=paths)
        self.assertFalse(build(h,m))
        self.assertTrue(build(h,m,refine=True)[0]['slow'])

    def test_exit(self):
        self.assertFalse(intervals(70,0,5))
        self.assertTrue(all(0<a<b<=8 for _,a,b in intervals(15,3,4)))
        self.assertTrue(intervals(15,3,4))


if __name__=='__main__':
    unittest.main()
