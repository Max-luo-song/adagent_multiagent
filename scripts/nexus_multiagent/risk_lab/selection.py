"""Choose one actor by marginal loss of discrete escape options."""
import json
import numpy as np
from scenes import IDS,OUT,scene,LAYOUTS
from pair import attack,actions,clearance,MARGIN,background
from publish import library

A = attack()
COARSE = actions()[0]
FINE = np.stack([item[-1] for item in library()])
KEEP = [clearance(p,A)>=MARGIN for p in (COARSE,FINE)]
WEIGHTS = (.5,1.,1.5)


def project(frame,k,raw,w=0.):
    x,y = frame[k][:2]
    p = background(-x,raw,-w if x>0 else w)
    p[:,1] = y
    return p


def natural(frame,draw):
    return np.stack([project(frame,k,draw['model'][k]) for k in IDS])


def valid(cars):
    if not np.isfinite(cars).all() or cars[:,:,3].min()<0:
        return False
    i,j = np.triu_indices(len(cars),1)
    return bool((clearance(cars[i],cars[j])>=MARGIN).all() and
                (clearance(cars,A)>=MARGIN).all() and
                (clearance(cars,COARSE[0])>=MARGIN).all())


def mask(cars,index):
    return KEEP[index] & (clearance((COARSE,FINE)[index][None],cars[:,None])>=MARGIN).all(0)


def select(row,n):
    frame = scene(row['layout'])[0][-1]
    draw = row['draws'][n]
    cars = natural(frame,draw)
    info = dict(layout=row['layout'],seed=row['seed'],draw=n,valid=valid(cars))
    if not info['valid']:
        return info
    base = mask(cars,0)
    base2 = mask(cars,1)
    assert base.any() and base2.any()
    choices = []
    for i,k in enumerate(IDS):
        best = dict(k=k,w=0.,gain=0,fine=0)
        for w in WEIGHTS:
            changed = cars.copy()
            changed[i] = project(frame,k,draw['model'][k],w)
            if not valid(changed):
                continue
            m = mask(changed,0)
            gain = int(base.sum()-m.sum())
            if not m.any() or (m & ~base).any() or gain<=best['gain']:
                continue
            best = dict(k=k,w=w,gain=gain,fine=int(base2.sum()-mask(changed,1).sum()))
        choices.append(best)
    chosen = max(choices,key=lambda x:(x['gain'],-x['w']))
    closest = min(choices,key=lambda x:abs(frame[x['k']][0]))
    return dict(**info,choices=choices,pick=chosen,nearest=closest,
                count=int(base2.sum()),coarse=int(base.sum()))


if __name__=='__main__':
    bank=json.loads((OUT/'bank.json').read_text())
    rows=[select(r,n) for r in bank for n in range(4)]
    (OUT/'selection.json').write_text(json.dumps(rows,allow_nan=False))
    from collections import Counter
    valid_rows=[r for r in rows if r['valid']]
    print(len(rows),len(valid_rows),Counter(x['pick']['k'] if x['pick']['w'] else '-' for x in valid_rows))
    for key in ('pick','nearest'):
        print(key,np.mean([r[key]['fine'] for r in valid_rows]))
