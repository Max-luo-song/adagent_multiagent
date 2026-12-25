"""Report per-layout counts, paired wins and independent policy sensitivity."""
import numpy as np
from collections import Counter
from benchmark import *


def passed(r,k,p):
    return bool(r[k]['valid'] and r[k]['count'] and r[k][p]['gap']>=MARGIN and not r[k]['no_a'])


def changed(r,k,p):
    return int(passed(r,'base',p) and passed(r,k,p) and r['base'][p]['side']!=r[k][p]['side'])


def compare(scores):
    output={}
    for p in POLICIES:
        output[p]={}
        for k in MODES[1:]:
            diff=np.array([changed(r,k,p)-changed(r,'old',p) for r in scores])
            clean=np.array([changed(r,k,p) for r in scores])
            unique=sum(all(passed(r,g,p) for g in ('base','one','two','cal')) and
                       r['cal'][p]['side'] not in {r[g][p]['side'] for g in ('base','one','two')} for r in scores)
            output[p][k]=dict(wins=int((diff>0).sum()),losses=int((diff<0).sum()),
                by_layout=clean.reshape(len(TEST),-1).sum(1).tolist(),
                by_seed=clean.reshape(len(TEST),len(SEEDS),4).sum((0,2)).tolist(),cal_unique=unique)
    return output


def feedback(feeds,raw,res):
    rows=[]
    for group in feeds:
        assert not group.get('skipped')
        for z,i in enumerate(group['indices']):
            sample=dict(layout=raw[i]['layout'],index=i*4)
            for k in ('base','old','timed','cal'):
                branch=group[k][z]
                bg,ego=np.array(branch['bg']),np.array(branch['ego'])
                assert np.isfinite(bg).all() and np.isfinite(ego).all()
                baseline=natural(held_scene(raw[i]['layout'])[0][-1],res[i]['preds'][k][0])
                assert np.allclose(bg[:,:21],baseline[:,:21])
                assert np.allclose(np.diff(bg[:,:,0]),DT*.5*(bg[:,1:,3]+bg[:,:-1,3]))
                a=np.diff(bg[:,:,3])/DT
                assert a.min()>=-3.50001 and a.max()<=2.50001 and np.abs(np.diff(a)/DT).max()<=3.00001
                m=observe(bg,ego,branch['actions'])
                m['valid']=valid(bg)
                sample[k]=m
            rows.append(sample)
    assert len(rows)==len(TEST)
    for k in ('base','old','timed','cal'):
        print(k,'rolling',len(rows),sum(r[k]['side']!=r['base']['side'] for r in rows),
              sum(r[k]['side']!=r['base']['side'] and min(r[k]['gap'],r['base']['gap'])>=MARGIN and r[k]['valid'] and r['base']['valid'] for r in rows),
              sum(r[k]['gap']<0 for r in rows),sum(not r[k]['valid'] for r in rows))
    return rows


if __name__=='__main__':
    raw,res,s=read('held'),read('results'),read('scores')
    from scenes import LAYOUTS, SEEDS as original_seeds
    assert not set(TEST)&set(LAYOUTS) and not set(SEEDS)&set(original_seeds)
    assert [(x['layout'],x['seed']) for x in raw]==[(i,j) for i in range(len(TEST)) for j in SEEDS]
    assert len(s)==96
    stats=compare(s)
    for p in POLICIES:
        print(p,stats[p]['cal'])
    save('audit',stats)
    save('closed',feedback(read('feedback'),raw,res))
