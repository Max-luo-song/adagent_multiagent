import unittest
import numpy as np
import torch
from shapely.geometry import LineString
from candidates import SCALE,BIAS
from routes_v3 import propose,witnesses
from sampler_v3 import hook,channel_clip,centered


class Constraints(unittest.TestCase):
    def setUp(self):
        self.x=torch.zeros(1,2,21,8)
        self.x[...,0]=torch.arange(21)*.04
        self.x[...,4]=2.08
        self.x[...,6]=.23
        self.h=self.x.clone()
        self.h[:,:,5:]=0
        self.keep=torch.zeros_like(self.x,dtype=torch.bool)
        self.keep[:,:,:5]=True

    def test_straight(self):
        self.assertTrue(torch.allclose(centered(self.x,self.h),self.x))
        self.assertTrue(torch.allclose(channel_clip(self.x,self.h),self.x))

    def test_vector_cap(self):
        self.x[:,:,6,4:6]=10
        y=channel_clip(self.x,self.h)
        self.assertAlmostEqual(float(y[0,0,6,4:6].norm()*4),35,places=4)
        self.assertEqual(y[0,0,6,4],y[0,0,6,5])

    def test_history_and_future(self):
        for mode in ('center','channel','combined'):
            f=hook(mode)
            a=f(self.x,None,None,dict(scene_tensor=self.h,keep_mask=self.keep))
            self.h[:,:,5:]=torch.randn_like(self.h[:,:,5:])
            b=f(self.x,None,None,dict(scene_tensor=self.h,keep_mask=self.keep))
            self.assertTrue(torch.equal(a,b))
            self.assertTrue(torch.equal(a[:,:,:5],self.h[:,:,:5]))

    def test_symmetric(self):
        self.x[:,:,8,1]=1
        y=centered(self.x,self.h)
        self.assertEqual(y[0,0,7:10,1].tolist(),[.25,.5,.25])


class Directed(unittest.TestCase):
    def setUp(self):
        m=dict(ids=['ego','x'],paths=[
            [1,1,None,None,None,[[-90,0],[90,0]]],
            [2,2,None,None,None,[[0,-90],[0,90]]]])
        self.m=m
        x=np.zeros((2,5,8))
        x[:,:,6:]=[4,2]
        x[0,:,2]=x[1,:,3]=1
        x[0,:,4]=x[1,:,5]=6
        x[0,:,0]=np.arange(5)*3-37-1.461
        x[1,:,1]=np.arange(5)*3-37
        self.h=(x-BIAS)/SCALE

    def test_bidirectional(self):
        edges=propose(self.h,self.m)
        self.assertEqual(len(edges),1)
        a,b=witnesses(self.h,edges[0])
        self.assertTrue(a and b)
        self.assertLess(a['profiles'][0]['exit'],a['profiles'][1]['enter'])
        self.assertLess(b['profiles'][1]['exit'],b['profiles'][0]['enter'])

    def test_not_enough_room(self):
        e=propose(self.h,self.m)[0]
        e['lines'][0]=LineString([(-25,0),(0,0)])
        self.assertFalse(any(witnesses(self.h,e)))

    def test_parallel(self):
        self.m['paths'][1][-1]=[[-90,3],[90,3]]
        self.assertFalse(propose(self.h,self.m))

    def test_no_future(self):
        with self.assertRaises(AssertionError):
            propose(np.zeros((2,21,8)),self.m)


if __name__=='__main__':
    unittest.main()
