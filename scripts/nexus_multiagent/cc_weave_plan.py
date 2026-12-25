"""Three-lane joint trajectory search. No actor-specific costs or maneuver assignments."""
import numpy as np
import os
from cc_bank import NAMES

# Each draw offers the same speed perturbations and lateral goals to every actor.
OPTIONS=[(a,y) for a in [0.,-1.6,-3.3,1.] for y in [None,-3.6,0.,3.6]]
ROBUST=os.getenv("CC_ROBUST")=="1"
PROGRESS=ROBUST or os.getenv("CC_PROGRESS")=="1" or os.getenv("CC_BRAKING")=="1"


def trajectories(s,pred,lanes=None):
    opts=OPTIONS if lanes is None else [(a,y) for a in (0.,-1.6,-3.3,1.) for y in [None,*lanes]]
    t=np.arange(1,9)*.5
    speed=np.hypot(*s[3:5])
    model=np.asarray(pred)[:8]
    goal=np.hypot(model[:,3],model[:,4])
    bias=np.array([o[0] for o in opts])[:,None]
    v=np.maximum(0.,goal+bias*np.minimum(t,2.5))
    if PROGRESS or lanes is not None:
        v[-(len(opts)//4):]=speed
    for j in range(8):
        prior=speed if j==0 else v[:,j-1]
        v[:,j]=np.clip(v[:,j],np.maximum(0,prior-1.75),prior+1.25)
    target=np.array([s[1] if y is None else y for _,y in opts])[:,None]
    duration=np.clip(2.1+.27*abs(target-s[1])-.38*np.abs(s[4]),1.8,4.)
    u=np.minimum(t/duration,1.)
    vy=(target-s[1])*6*u*(1-u)/duration+s[4]*(1-4*u+3*u*u)
    raw=np.array([y is None for _,y in opts])
    vy[raw]=v[raw]*np.sin(model[:,2])
    h=np.arcsin(np.clip(vy/np.maximum(.1,v),-.36,.36))
    for j in range(8):
        prior=s[2] if j==0 else h[:,j-1]
        limit=np.minimum(.16,.07*v[:,j])
        h[:,j]=np.clip(h[:,j],prior-limit,prior+limit)
    vx=v*np.cos(h)
    vy=v*np.sin(h)
    def integrate(x0,vel0,vel):
        return x0+np.cumsum(.25*(vel+np.column_stack([np.full(len(vel),vel0),vel[:,:-1]])),axis=1)
    x=integrate(s[0],s[3],vx)
    y=integrate(s[1],s[4],vy)
    tr=np.stack([x,y,h,vx,vy],axis=-1)
    cost=np.mean(.42*(v-goal)**2+.52*(vy-model[:,4])**2-.32*v,axis=1)
    if PROGRESS or lanes is not None:
        cost=np.mean(.11*(v-goal)**2+.35*(vy-model[:,4])**2-.93*v
                     +.15*(v-speed)**2,axis=1)
    cost+=.55*np.mean(np.diff(np.column_stack([np.full(len(v),s[4]),vy]),axis=1)**2,axis=1)
    if lanes is not None:
        return tr,cost+.12*np.mean(y*y,axis=1)
    cost+=2.5*np.sin(y[:,-1]*np.pi/3.6)**2+3*vy[:,-1]**2
    cost+=80*np.maximum(0.,np.abs(y)+2.35*np.abs(np.sin(h))-4.4).max(axis=1)**2
    return tr,cost


def risk(a,b):
    d=np.abs(a[:,None,:,:2]-b[None,:,:,:2])
    width=2.25+1.55*(np.abs(np.sin(a[:,None,:,2]))+np.abs(np.sin(b[None,:,:,2])))
    gap=np.hypot(np.maximum(0.,d[...,0]-3.1)/2.45,d[...,1]/width)
    close=np.maximum(0.,1.13-gap)
    buffer=np.maximum(0.,1.-np.hypot(d[...,0]/11.,d[...,1]/2.8))
    return (180*close**2+8*buffer**2).sum(axis=2)


def extrapolate(red,last,t):
    path=np.tile(red,(1,len(t),1))
    path[0,:,:2]+=t[:,None]*red[3:5]
    if last is not None:
        decel=max(0.,2*(last[3]-red[3]))
        if decel>0:
            duration=np.minimum(t,red[3]/decel)
            path[0,:,0]-=decel*duration*(t-duration/2)
    return path


def lateral_uncertainty(obstacle,red,t):
    stopped=obstacle.copy()
    stopped[0,:,1]=red[1]+red[4]*.45*(1-np.exp(-t/.45))
    return stopped


def plan(frame,draws,previous,last=None):
    red=np.array(frame["ego"][:5])
    t=np.arange(1,9)*.5
    obstacle=extrapolate(red,last,t)
    pool=[]
    for pred in draws:
        paths=[]
        costs=[]
        for k in NAMES:
            a,c=trajectories(frame[k],pred["model"][k])
            c+=risk(a,obstacle)[:,0]
            if ROBUST:
                c+=.12*np.mean((a[:,:,1]-frame[k][1])**2,axis=1)
                c+=.65*risk(a,lateral_uncertainty(obstacle,red,t))[:,0]
            if previous is not None:
                c+=1.2*np.mean((a[:,:5,1]-previous[k][2:7,1])**2,axis=1)
            paths.append(a)
            costs.append(c)
        score=np.zeros([len(OPTIONS)]*4)
        for i in range(4):
            shape=[1]*4
            shape[i]=-1
            score+=costs[i].reshape(shape)
            for j in range(i):
                pair=shape.copy()
                pair[j]=len(OPTIONS)
                score+=risk(paths[j],paths[i]).reshape(pair)
        idx=np.unravel_index(score.argmin(),score.shape)
        pool.append((score[idx],list(map(int,idx)),{k:paths[i][idx[i]] for i,k in enumerate(NAMES)}))
    winner=int(np.argmin([p[0] for p in pool]))
    _,indices,chosen=pool[winner]
    actions={}
    for k,tr in chosen.items():
        turns=np.diff([frame[k][2],*tr[:2,2]])*2
        actions[k]=[[x,y,vx,vy,h,w] for (x,y,h,vx,vy),w in zip(tr[:2],turns)]
    return dict(prediction=draws[winner],draws=draws,winner=winner,costs=[p[0] for p in pool],
                options=indices,actions=actions),chosen
