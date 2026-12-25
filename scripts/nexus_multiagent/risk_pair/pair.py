"""Stress-test fixed Nexus joint draws against a discrete ego response set."""
import json
from collections import Counter
import numpy as np
from experiment import T, DT, BIAS, MARGIN, lane, clearance, background
from sample_pair import OUT, GAPS, SEEDS, history

LEVELS = (0., *BIAS)
PROFILES = ('base', 'B', 'C', 'BC')


def actions(duration=3.5, step=.25):
    labels, paths, decels = [], [], []
    for k,y in [('M',0.),('R',-3.6),('L',3.6)]:
        for d in np.arange(0, (4 if k=='M' else 2)+.001, step):
            v = np.maximum(0.,10-d*T)
            x = 10*T if d==0 else (100-v*v)/(2*d)
            paths.append(lane(x,v,0.,y,duration))
            labels.append(f'{k}{d:g}')
            decels.append(d)
    return np.stack(paths), np.array(labels), np.array(decels)


def attack(event=True):
    return lane(15+6*T,np.full_like(T,6.),3.6,0. if event else 3.6,3.)


def candidates(gap,raw,side):
    bank = np.stack([background(gap,raw,w) for w in LEVELS])
    bank[:,:,1] = side*3.6
    assert np.isfinite(bank).all()
    acc = np.diff(bank[:,:,3],axis=1)/DT
    assert acc.min()>=-3.50001 and acc.max()<=2.50001
    assert np.abs(np.diff(acc,axis=1)/DT).max()<=3.00001
    return bank


def evaluate(a,b,c,grid):
    p,labels,decel = grid
    # B and C never enter the same lane. Check both against A and straight ego.
    valid = [((clearance(x,a)>=MARGIN)&(clearance(x,p[0])>=MARGIN)
              &(x[:,:,3].min(axis=1)>=0)) for x in (b,c)]
    common = clearance(p,a)>=MARGIN
    free = [(clearance(x[:,None],p)>=MARGIN) for x in (b,c)]
    results = {}
    for i,j in np.ndindex(len(b),len(c)):
        mask = common & free[0][i] & free[1][j]
        if valid[0][i] and valid[1][j] and mask.any():
            results[i,j] = dict(d=float(decel[mask].min()),safe=labels[mask].tolist())
    return results


def interaction(four):
    a,b,c,bc = [x['d'] for x in four]
    return round(bc-b-c+a,4)


def choose(scores):
    # Only accept nested responses and keep all four matched ablations feasible.
    base = set(scores[0,0]['safe'])
    choices = []
    for i,j in scores:
        if (i,0) not in scores or (0,j) not in scores:
            continue
        b,c,bc = [set(scores[k]['safe']) for k in [(i,0),(0,j),(i,j)]]
        if not (bc <= b <= base and bc <= c <= base):
            continue
        choices.append(((-scores[i,j]['d'],len(bc),i+j,max(i,j),i,j),(i,j)))
    return min(choices)[1]


def solve(row,n,draw,grids):
    b,c = [candidates(row[k.lower()],draw['model'][k],s) for k,s in [('B',-1),('C',1)]]
    a = attack()
    scores = evaluate(a,b,c,grids[0])
    record = dict(b=row['b'],c=row['c'],seed=row['seed'],draw=n)
    if (0,0) not in scores:
        return dict(**record,excluded=True)
    i,j = choose(scores)
    idx = [(0,0),(i,0),(0,j),(i,j)]
    four = [scores[k] for k in idx]
    best_single = max(s['d'] for k,s in scores.items() if 0 in k)
    # Hold the selected pair fixed during sensitivity tests.
    checks = {}
    for label,aa,grid in [('dense',a,grids[1]),('fast',a,grids[2]),
                          ('slow',a,grids[3]),('no_cut',attack(False),grids[0])]:
        alt = evaluate(aa,b[[0,i]],c[[0,j]],grid)
        checks[label] = ([alt[k]['d'] for k in [(0,0),(1,0),(0,1),(1,1)]]
                         if len(alt)==4 else None)
    return dict(**record,excluded=False,levels=[LEVELS[i],LEVELS[j]],four=four,
                interaction=interaction(four),best_single=best_single,checks=checks,
                paths=[x.tolist() for x in (b[0],b[i],c[0],c[j])])


def positive(v):
    return v is not None and v[3]-v[2]-v[1]+v[0] > 1e-6


if __name__ == '__main__':
    bank = json.loads((OUT/'bank.json').read_text())
    assert len(bank)==len(GAPS)**2*len(SEEDS)
    grids = [actions(),actions(step=.1),actions(3.1,.1),actions(3.9,.1)]
    cases = []
    for row in bank:
        assert row['history']==history(row['b'],row['c'])[0]
        assert len(row['draws'])==4 and len({x['hash'] for x in row['draws']})==1
        cases.extend(solve(row,n,d,grids) for n,d in enumerate(row['draws']))
    (OUT/'cases.json').write_text(json.dumps(cases,allow_nan=False))
    valid = [x for x in cases if not x['excluded']]
    gain = [x for x in valid if x['interaction']>0]
    print(len(cases),len(valid),Counter(x['interaction'] for x in valid))
    print('best single beaten',sum(x['four'][3]['d']>x['best_single'] for x in valid))
    for k in ('dense','fast','slow','no_cut'):
        print(k,Counter('invalid' if x['checks'][k] is None else positive(x['checks'][k]) for x in gain))
