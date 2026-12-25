"""Paired four-vehicle scenes. All model inputs end at t=0."""
import json
import sys
from sample_bank import inputs, ROOT

OUT = ROOT/'artifacts/nexus_multiagent/risk_pair_v2'
GAPS = (6, 9, 12, 16)
SEEDS = (231, 331, 431)


def history(b, c):
    frames, roads = inputs(b)
    for f in frames:
        f['C'] = [f['ego'][0]-c, 3.6, 0., 10., 0., 4.7, 1.9]
    return frames, roads


if __name__ == '__main__':
    from direct_worker import load, sample
    OUT.mkdir(parents=True, exist_ok=True)
    model = load()
    model.diffuser.constrain_mode = ['map']
    model.diffuser.constraint_gamma = [1.]
    bank = []
    holdout = '--holdout' in sys.argv
    for b in ((6,8,10) if holdout else GAPS):
        for c in ((5,6,7) if holdout else GAPS):
            frames, roads = history(b,c)
            for seed in ((531,631,731) if holdout else SEEDS):
                draws,_ = sample(model,frames,seed,4,roads,['B','C'],draws=4)
                bank.append(dict(b=b,c=c,seed=seed,history=frames,draws=draws))
                print(b,c,seed,draws[0]['slots'],flush=True)
    (OUT/('holdout.json' if holdout else 'bank.json')).write_text(json.dumps(bank,allow_nan=False))
