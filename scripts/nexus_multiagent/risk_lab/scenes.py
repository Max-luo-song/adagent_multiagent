"""Six vehicles, local straight-road simulation. No external service calls."""
import json
import numpy as np
from sample_bank import ROOT
from sample_pair import history

OUT = ROOT/'artifacts/nexus_multiagent/risk_lab_v3/dense'
REPORT = ROOT/'report/nexus_multiagent/risk_lab_v3'
IDS = 'BCDF'
# B right rear, C left rear, D right front, F left rear follower.
LAYOUTS = [(6,6,14),(9,6,18),(12,7,13),(8,5,20),(16,9,10),(6,12,12),
           (10,6,16),(8,7,12),(12,5,21),(7,8,15),(9,10,10),(14,6,12)]
SEEDS = [831,931,1031]


def scene(layout):
    b,c,d = LAYOUTS[layout]
    frames,_ = history(b,c)
    roads = {f'{y}_{x}':dict(type='LANE_SURFACE_STREET',
             polyline=np.linspace([x,y],[min(x+20,200),y],21))
             for y in (-3.6,0.,3.6) for x in range(-150,200,20)}
    for f in frames:
        x = f['ego'][0]
        f['D'] = [x+d,-3.6,0.,10.,0.,4.7,1.9]
        f['F'] = [x-c-19,3.6,0.,10.,0.,4.7,1.9]
    return frames,roads


def load_model():
    from direct_worker import load
    m = load()
    m.diffuser.constrain_mode = ['map']
    m.diffuser.constraint_gamma = [1.]
    return m


if __name__=='__main__':
    from direct_worker import sample
    model = load_model()
    OUT.mkdir(exist_ok=True,parents=True)
    rows = []
    for layout in range(len(LAYOUTS)):
        frames,roads = scene(layout)
        for seed in SEEDS:
            draws,_ = sample(model,frames,seed,4,roads,list(IDS),draws=4)
            assert all(set(d['model'])==set(IDS) for d in draws)
            rows.append(dict(layout=layout,seed=seed,draws=draws))
            print(layout,seed,draws[0]['slots'],flush=True)
    (OUT/'bank.json').write_text(json.dumps(rows,allow_nan=False))
