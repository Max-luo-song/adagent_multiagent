"""One common joint reference, with two matched single interventions."""
import json
from itertools import combinations,product
import numpy as np
from selection import IDS,scene,project,valid,COARSE,KEEP,WEIGHTS,MARGIN,clearance
from scenes import ROOT,OUT as SOURCE

OUT=ROOT/'artifacts/nexus_multiagent/risk_joint_v4'
REPORT=ROOT/'report/nexus_multiagent/risk_joint_v4'
MODES=('base','one','two','both')


def load(key):
    return json.loads((OUT/(key+'.json')).read_text())


def bank():
    return json.loads((SOURCE/'bank.json').read_text())


def select(frame,draw):
    paths=np.stack([[project(frame,k,draw['model'][k],w) for w in (0.,*WEIGHTS)] for k in IDS])
    free=clearance(paths[:,:,None],COARSE[None,None])>=MARGIN
    def feasible(pair):
        indices=tuple(pair.get(i,0) for i in range(4))
        cars=paths[np.arange(4),indices]
        m=KEEP[0]&free[np.arange(4),indices].all(0)
        if m.any() and valid(cars):
            return m
    base=feasible({})
    assert base is not None
    single={}
    for i,w in product(range(4),range(1,4)):
        m=feasible({i:w})
        if m is not None and not (m & ~base).any() and m.sum()<base.sum():
            single[i,w]=m
    results=[]
    for (i,u),(j,v) in combinations(single,2):
        if i==j: continue
        m=feasible({i:u,j:v})
        if m is None or m.sum()>=min(single[i,u].sum(),single[j,v].sum()): continue
        assert np.array_equal(m,single[i,u]&single[j,v])
        order=sorted([(i,u),(j,v)],key=lambda z:(single[z].sum(),z[1],z[0]))
        results.append(((int(m.sum()),u+v,max(u,v),order),order))
    if not results:
        return None
    score,order=min(results)
    return dict(ids=[IDS[i] for i,w in order],weights=[WEIGHTS[w-1] for i,w in order],
                counts=[int(base.sum()),*[int(single[z].sum()) for z in order],score[0]],
                targets=[paths[i,w].tolist() for i,w in order])


if __name__=='__main__':
    from collections import Counter
    ranks=[select(scene(r['layout'])[0][-1],d) for r in bank() for d in r['draws']]
    print(len(ranks),Counter(''.join(r['ids']) if r else '-' for r in ranks))
    (OUT/'rank.json').write_text(json.dumps(ranks,allow_nan=False))
