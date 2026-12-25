"""Build a history-only shortlist. Ground truth is read separately by verify_events."""
from pathlib import Path
import json
import numpy as np
from maps import D
from candidates import build,decode

def intervals(distance,speed,length):
    # Constant acceleration witnesses, never reverse. Time to clear whole conflict zone.
    a=np.arange(-3,2.01,.25)
    t=np.arange(0,8.001,.05)
    v=speed+a[:,None]*t
    d=np.cumsum(np.maximum(0,v[:,:-1]+.025*a[:,None])*.05,axis=1)
    enter=d>=distance-length/2-1.6
    leave=d>=distance+length/2+1.6
    valid=leave.any(1)&(v.max(1)<=max(20,speed)+1e-4)&(distance-length/2>1.6)
    return [(float(a[i]),round(.05*(enter[i].argmax()+1),2),
             round(.05*(leave[i].argmax()+1),2)) for i in np.flatnonzero(valid)]


def feasibility(h,e):
    x=decode(h)[e['pair'],-1]
    profiles=[]
    for z in x:
        v=max(0,z[4:6]@z[2:4])
        profiles.append(intervals(np.linalg.norm(z[:2]-e['point']),v,z[6]))
    witnesses=[]
    for i in (0,1):
        pairs=[(a,b) for a in profiles[i] for b in profiles[1-i] if a[2]+.4<=b[1]]
        witnesses.append(min(pairs,key=lambda p:abs(p[0][0])+abs(p[1][0])) if pairs else None)
    return witnesses


def run():
    samples=json.loads((D/'manifest.json').read_text())['samples']
    events=[]
    for s in samples:
        u=s['uid']
        meta=json.loads((D/f'map_{u:03d}.json').read_text())
        with np.load(D/f'{u:03d}.npz') as f:
            h=f['history']
        edges=build(h,meta,refine=True)
        for e in edges:
            witness=feasibility(h,e)
            e.update(uid=u,split=s['split'],eid=len(events),witness=witness,dual=all(witness))
            events.append(e)
        if u%64==0:
            print(D,u,len(events))
    if D.name=='v1':
        old=json.loads((D/'edges.json').read_text())
        base=[e for e in events if not e['slow']]
        assert len(old)==len(base)
        assert all(all(a[k]==b[k] for k in a if k!='eid') for a,b in zip(old,base))
    (D/'refined_edges.json').write_text(json.dumps(events,allow_nan=False))
    print('candidates',len(events))

if __name__=='__main__':
    run()
