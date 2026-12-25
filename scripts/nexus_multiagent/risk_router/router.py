"""Score matched single/dual references by a small ensemble of ego forecasts."""
from itertools import combinations,product
import numpy as np
from experiment import DT,T,clearance,MARGIN
from selection import A,IDS,COARSE,KEEP,project,valid,WEIGHTS
from rolling import decide


def profiles(frame,k,raw,timed):
    bank=[project(frame,k,raw,w) for w in (0.,*WEIGHTS)]
    if timed:
        # Reallocate the middle proposal to a short, early speed adjustment.
        # Same magnitude cap (3 m/s) and acceleration/jerk bounds as the old bank.
        pulse=np.clip((3.5-T)/1.5,0,1)*np.minimum(3.,3*T)
        goal=np.interp(T,np.arange(9)*.5,np.r_[10.,np.linalg.norm(np.array(raw)[:8,3:5],axis=1)])
        x,y,_,v=frame[k][:4]
        a=0.
        p=bank[2]
        for j in range(1,len(T)):
            target=goal[j]+(-1 if frame[k][0]>0 else 1)*pulse[j]
            a=np.clip(np.clip((target-v)/.5,a-3*DT,a+3*DT),-3.5,2.5)
            x+=v*DT+.5*a*DT**2
            v+=a*DT
            p[j]=[x,y,0.,v]
    return bank


def proxy(cars):
    # Surrogate first decisions only, never the evaluation rollout or its score.
    out=[]
    for tick in (18,22):
        _,side,a,ok=decide([10*T[tick],0.,0.,10.],np.vstack([A[tick],cars[:,tick]]),0.,0.,0.)
        out.append((int(np.sign(side)),a,ok))
    return out


def choose(frame,draw,timed):
    paths=np.array([profiles(frame,k,draw['model'][k],timed) for k in IDS])
    free=clearance(paths[:,:,None],COARSE[None,None])>=MARGIN
    def get(changes):
        ix=tuple(changes.get(i,0) for i in range(4))
        cars=paths[np.arange(4),ix]
        m=KEEP[0]&free[np.arange(4),ix].all(0)
        if valid(cars) and m.any():
            return m,proxy(cars)
    base=get({})
    if base is None: return None
    singles={}
    for i,w in product(range(4),range(1,4)):
        s=get({i:w})
        if s and not (s[0]&~base[0]).any() and s[0].sum()<base[0].sum():
            singles[i,w]=s
    best=None
    for left,right in combinations(singles,2):
        (i,u),(j,v)=left,right
        if i==j: continue
        a,b=singles[left],singles[right]
        both=get({i:u,j:v})
        if not both or both[0].sum()>=min(a[0].sum(),b[0].sum()):continue
        # Prioritize a feasible change of decision that neither single induces.
        unique=change=extra=fail=0
        for r,p,q,h in zip(base[1],a[1],b[1],both[1]):
            unique+=int(h[0] not in (r[0],p[0],q[0]))
            change+=int(h[0]!=r[0])
            extra+=max(0.,abs(h[1])-abs(r[1]))
            fail+=int(not h[2])
        cost=(fail,-unique,-change,-extra,int(both[0].sum()),u+v,max(u,v),i,j)
        if best is None or cost<best[0]:
            order=sorted((left,right),key=lambda z:(singles[z][0].sum(),z[1],z[0]))
            best=cost,dict(ids=[IDS[k] for k,w in order],indices=[w for k,w in order],
                           targets=[paths[k,w].tolist() for k,w in order],
                           score=list(cost),proxies=[x[1] for x in (base,a,b,both)])
    return None if best is None else best[1]
