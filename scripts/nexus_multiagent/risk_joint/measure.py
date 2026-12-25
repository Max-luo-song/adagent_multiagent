"""Separate candidate loss, non-additivity and realized ego responses."""
import json
import numpy as np
from collections import Counter
from rank import bank,load,OUT,MODES,IDS,scene
from selection import natural,mask,valid,A
from publish import library
from feedback import SUBSET
from rolling import rollout,clearance,MARGIN

D=np.array([abs(x[1]) for x in library()])


def score(cars):
    if not valid(cars):
        return None
    safe=mask(cars,1)
    if not safe.any(): return None
    ego=rollout(np.concatenate([A[None],cars]),.5)
    return dict(n=int(safe.sum()),d=float(D[safe].min()),side=ego['side'],gap=ego['gap'],
                peak=ego['peak'],plan=ego['ego'])


def effects(rows):
    usable=[r for r in rows if all(r)]
    n=np.array([[s['n'] for s in r] for r in usable])
    d=np.array([[s['d'] for s in r] for r in usable])
    return dict(usable=len(usable),means=n.mean(0).tolist(),
                beats=int((n[:,3]<n[:,1:3].min(1)).sum()),
                count_delta=dict(Counter(str(x) for x in np.sign(n[:,1]+n[:,2]-n[:,0]-n[:,3]))),
                accel_delta=int((d[:,3]-d[:,1]-d[:,2]+d[:,0]>1e-5).sum()),
                changed=[sum(r[j]['side']!=r[0]['side'] for r in usable) for j in range(4)])


def offline():
    ranks=load('rank')
    raw=bank()
    pred=load('pred')
    result=[]
    for i,rank in enumerate(ranks):
        j,n=divmod(i,4)
        frame=scene(raw[j]['layout'])[0][-1]
        base=natural(frame,raw[j]['draws'][n])
        assert pred[j]['base'][n]==raw[j]['draws'][n]
        reference=[]
        actual=[]
        for m,mode in enumerate(MODES):
            cars=base.copy()
            for b,k in enumerate(rank['ids']):
                if m & (1<<b):
                    cars[IDS.index(k)]=rank['targets'][b]
            reference.append(score(cars))
            actual.append(score(natural(frame,pred[j][mode][n])))
        result.append(dict(id=i,ref=reference,actual=actual))
    assert len(result)==144
    stats={name:effects([r[name] for r in result]) for name in ('ref','actual')}
    stats['subset']=effects([result[i]['actual'] for i in SUBSET])
    print(stats)
    (OUT/'offline.json').write_text(json.dumps(result,allow_nan=False))
    (OUT/'effects.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    offline()
