"""One inference per gap/seed, shared across all counterfactuals."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'artifacts/nexus_multiagent/risk_single_v1'


def inputs(gap):
    hist = [{k: [x+t*v, y, 0., v, 0., 4.7, 1.9]
             for k, x, y, v in [('ego',0,0,10), ('A',15,3.6,6), ('B',-gap,-3.6,10)]}
            for t in np.arange(-2., .1, .5)]
    roads = {str(i): dict(type='LANE_SURFACE_STREET',
                          polyline=np.linspace([-150.,y],[200.,y],101))
             for i,y in enumerate([-3.6,0.,3.6])}
    return hist,roads


if __name__ == '__main__':
    from direct_worker import load, sample
    OUT.mkdir(parents=True, exist_ok=True)
    model = load()
    model.diffuser.constrain_mode = ['map']
    model.diffuser.constraint_gamma = [1.]
    bank = []
    for gap in (5, 7, 9, 11, 13, 16, 20):
        hist, roads = inputs(gap)
        for seed in (231,331,431):
            pred,_ = sample(model,hist,seed,4,roads,['B'],draws=4)
            bank.append(dict(gap=gap,seed=seed,history=hist,draws=pred))
            print(gap,seed,pred[0]['slots'],flush=True)
    (OUT/'bank.json').write_text(json.dumps(bank,allow_nan=False))
