"""A reactive ego against replayed agents, without look-ahead access to their states."""
import numpy as np
from experiment import T,DT,clearance,MARGIN

DELAYS = (0.,.5,1.)
ACC = np.array([0.,-.5,.5,-1.,1.,-1.5,-2.,-3.,-4.])
H = np.arange(1,61)*DT
SIDES = np.array([0.,-3.6,3.6])


def decide(state,observed,commit,elapsed,prior):
    # Project observed velocities over three seconds. A stops lateral motion
    # at the centerline when its current movement points into the center lane.
    x,_,_,v = state
    others = np.repeat(observed[:,None,:],len(H),axis=1)
    others[:,:,0] += observed[:,3,None]*H
    vy = observed[0,3]*np.tan(observed[0,2])
    others[0,:,1] = np.maximum(0.,observed[0,1]+vy*H)
    others[0,others[0,:,1]==0.,2] = 0.
    side = np.repeat(SIDES if commit==0 else [commit],len(ACC))
    acc = np.tile(ACC,len(side)//len(ACC))
    speeds = np.maximum(0,v+acc[:,None]*H)
    dist = np.cumsum((np.column_stack([np.full(len(side),v),speeds[:,:-1]])+speeds)*DT/2,axis=1)
    u = np.minimum((H+elapsed)/3.5,1.)
    y = side[:,None]*u**3*(10-15*u+6*u*u)
    dy = side[:,None]*30*u*u*(1-u)**2/3.5
    paths = np.stack([x+dist,y,np.arctan2(dy,speeds),speeds],axis=-1)
    margins = clearance(paths[:,None],others[None]).min(axis=1)
    cost = abs(acc)+.12*abs(acc-prior)+.32*(side!=0)+.08*abs(speeds[:,-1]-10.)
    acceptable = margins>=MARGIN
    # If all candidates fail, select maximum forecast clearance.
    idx = np.argmin(np.where(acceptable,cost,np.inf)) if acceptable.any() else np.argmax(margins-.001*cost)
    return paths[idx,:10],float(side[idx]),float(acc[idx]),bool(acceptable.any())


def rollout(traffic,delay):
    ego = np.zeros((len(T),4))
    ego[0,3]=10.
    side = elapsed = prior = 0.
    actions = []
    for i in range(0,80,10):
        # A starts its lateral motion at t=0. First observable cue arrives at 0.5 s.
        if T[i] < .5+delay:
            ego[i+1:i+11,0] = T[i+1:i+11]*10.
            ego[i+1:i+11,3] = 10.
            actions.append([0.,0.,None])
            continue
        p,side,prior,ok = decide(ego[i],traffic[:,i],side,elapsed,prior)
        ego[i+1:i+11] = p
        if side:
            elapsed+=.5
        actions.append([side,prior,ok])
    gaps = clearance(traffic,ego)
    return dict(ego=ego.tolist(),actions=actions,gap=float(gaps.min()),closest='ABCDF'[gaps.argmin()],
                peak=max(-a[1] for a in actions),side=side,
                effort=sum(abs(a[1])*.5 for a in actions))
