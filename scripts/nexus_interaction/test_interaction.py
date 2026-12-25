import unittest
import numpy as np
from candidates import build,window,proposals
from evaluate import interpolate,label,overlap
from shapely.geometry import LineString


class Cases(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((2,17,8))
        self.x[:,:,6:]=[4,2]
        self.x[0,:,0]=np.arange(17)*2-10
        self.x[1,:,1]=np.arange(17)*2-18
        self.x[0,:,2]=self.x[1,:,3]=1
        self.ok=np.ones((2,17),bool)

    def result(self):
        return label(interpolate(self.x),self.ok,[0,0])

    def test_swap(self):
        self.assertEqual(self.result()['label'],'A_FIRST')
        self.x=self.x[::-1]
        self.assertEqual(self.result()['label'],'B_FIRST')

    def test_tie_collision(self):
        self.x[1,:,1]+=8
        self.assertEqual(self.result()['reason'],'tie')
        self.assertTrue(overlap(*interpolate(self.x)).any())

    def test_wait(self):
        self.x[1,:,1]=-10
        self.assertEqual(self.result()['label'],'UNKNOWN')

    def test_missing(self):
        self.ok[1,6]=False
        self.assertIn('missing',self.result()['reason'])

    def test_truncated(self):
        self.x[1,:,1]-=14
        self.assertEqual(self.result()['label'],'UNKNOWN')

    def test_bypass(self):
        self.x[1,:,0]=8
        self.assertEqual(self.result()['label'],'INDEPENDENT')

    def test_shared_lane(self):
        a=LineString([(-5,1),(0,0),(90,0)])
        b=LineString([(-5,-1),(0,0),(90,0)])
        rows=list(proposals((['a','c'],a),(['b','c'],b),{'c':LineString([(0,0),(90,0)])}))
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0][0],'merge')

    def test_slots(self):
        h=np.zeros((2,5,8))
        h[0,:,0]=h[1,:,1]=-15/104
        h[0,:,2]=h[1,:,3]=h[0,:,4]=h[1,:,5]=1
        m=dict(ids=['b','a'],paths=[[1,1,None,None,None,[[-20,0],[20,0]]],
                                   [2,2,None,None,None,[[0,-20],[0,20]]]])
        h=np.concatenate([np.zeros((1,5,8)),h])
        m['ids'].insert(0,'ego')
        a=build(h,m)[0]
        b=build(h[[0,2,1]],dict(m,ids=['ego','a','b']))[0]
        self.assertEqual(a.pop('pair'),b.pop('pair')[::-1])
        self.assertEqual(a,b)

    def test_window(self):
        self.assertEqual(window(4,0),[2,8])
        self.assertLess(window(5,10)[1],1)


if __name__=='__main__':
    unittest.main()
