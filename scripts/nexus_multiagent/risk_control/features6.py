"""Candidate descriptors depend on the observed scene and proposed guidance only."""
import numpy as np
from lab6 import IDS


def trajectory(draw):
    return np.array([draw['model'][k][:8] for k in IDS])


def anchor(d):
    return np.stack([d[:,:,0],d[:,:,3]],axis=2)


def command(raw,plan,branch):
    natural=anchor(raw)
    dest=natural.copy()
    for j,k in enumerate(plan['ids']):
        if (branch=='one' and j) or (branch=='two' and not j):continue
        dest[IDS.index(k)]=np.array(plan['targets'][j])[10::10][:,[0,3]]
    return dest


def descriptor(frame,raw,goal):
    # All four vehicle slots are canonical. Ego-relative gaps in the coasting frame.
    gap=np.array([frame[k][0] for k in IDS])
    speed=raw[:,:,3]
    return np.concatenate([gap/15,(speed.ravel()-10)/4,
                           (goal[:,:,1]-speed).ravel()/3,
                           (goal[:,:,0]-raw[:,:,0]).ravel()/8]).astype('f')
