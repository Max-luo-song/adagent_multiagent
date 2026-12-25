"""Paired cut-in and bypass scenarios on three synthetic lanes."""
import json
import sys
import os
import numpy as np
from cc_bank import ROOT, NAMES, history, car

ROBUST=os.getenv("CC_ROBUST")=="1"
BRAKING=ROBUST or os.getenv("CC_BRAKING")=="1"
OFFSET=int(os.getenv("CC_OFFSET","0"))
DEST=ROOT.with_name("cc_weave_v5c" if BRAKING else "cc_weave_v5b" if os.getenv("CC_PROGRESS")=="1" else "cc_weave_v5")
if ROBUST:
    DEST=ROOT.with_name(f"cc_weave_v6_{OFFSET}")
TITLES=dict(brake="前车急减速，邻道有车",merge="慢车突然切入中间车道",
            cross="红车连续跨过两条车道",feint="红车压线后撤回",park="外侧慢车靠边停车")
LAYOUTS=[(19,16,14,10),(24,13,17,11),(16,19,11,9),(22,20,20,10)]
LANES=[-3.6,0.,3.6]


def smooth(x):
    u=min(1.,max(0.,x))
    return u*u*(3-2*u),6*u*(1-u)


def setup(kind,layout,event):
    gap,tail,offset,speed=LAYOUTS[layout]
    y=-3.6 if kind=="park" else 0.
    side=3.6 if layout%2==0 else -3.6
    if kind=="park": side=0.
    positions=[(0.,y,speed),(-tail,y,speed),(-offset,side,speed+.6),
               (-offset-17.,side,speed+.6)]
    initial=dict(zip(NAMES,[car(*xyz) for xyz in positions]))
    roads=[[[-150.,a],[200.,a]] for a in LANES]
    def ego(t):
        u=max(0.,t-.5) if event else 0.
        if kind in ("brake","park"):
            decel=3.4
            v0=speed if kind=="brake" else speed-2
            stop=min(v0/decel,u)
            return car(gap+v0*t-decel*stop*(u-stop/2),y,v0-decel*stop)
        v=speed-4.
        duration,span=(4.4,7.2) if kind=="cross" else (2.6,3.6)
        if kind=="feint": duration,span=2.,2.45
        z,d=smooth(u/duration)
        if kind=="feint":
            a,b=smooth(u/duration-1.)
            z-=a
            d-=b
        sign=1 if side>0 else -1
        vy=-sign*span*d/duration
        return [gap+v*t,side-sign*span*z,np.arctan2(vy,v),v,vy,4.7,1.9]
    return initial,roads,ego


def run(case,model=None):
    kind,layout,event=case
    initial,lines,ego=setup(*case)
    frames=history(initial,ego)
    seed=231+layout+OFFSET
    if model is None:
        from cc_bank_run import idm
        logs=idm(initial,ego,frames)
    else:
        from agent_worker import sample
        from cc_weave_plan import plan
        logs=[]
        roads={str(i):dict(type="LANE_SURFACE_STREET",polyline=np.linspace(*line,101))
               for i,line in enumerate(lines)}
        previous=None
        for tick in range(0,16,2):
            draws,_=sample(model,frames[-5:],seed,tick+4,roads,initial,draws=4,mirror=True)
            entry,previous=plan(frames[-1],draws,previous,frames[-2]["ego"] if BRAKING else None)
            logs.append(entry)
            for j in range(2):
                f={"ego":ego((tick+j+1)*.5)}
                for k in NAMES:
                    x,y,vx,vy,h,_=entry["actions"][k][j]
                    f[k]=[x,y,h,vx,vy,4.7,1.9]
                frames.append(f)
    return dict(kind=kind,layout=layout,event=event,policy="idm" if model is None else "nexus",
                seed=seed,dt=.5,centerlines=lines,history=frames[:5],frames=frames[4:],decisions=logs)


if __name__=="__main__":
    policy=sys.argv[1]
    assert policy in ("idm","nexus")
    DEST.mkdir(exist_ok=True)
    model=None
    if policy=="nexus":
        from agent_worker import load
        model=load()
        model.diffuser.constrain_mode=["map"]
        model.diffuser.constraint_gamma=[1.]
    for layout in range(len(LAYOUTS)):
        for kind in TITLES:
            if ROBUST and OFFSET and (kind,layout) not in {("feint",0),("brake",1),("merge",0),("park",1),("cross",0)}:
                continue
            for event in (0,1):
                name=f"{kind}_{layout}_{event}_{policy}.json"
                path=DEST/name
                if path.exists(): continue
                d=run((kind,layout,event),model)
                tmp=path.with_suffix(".tmp")
                tmp.write_text(json.dumps(d,default=float))
                tmp.replace(path)
                print(name,flush=True)
