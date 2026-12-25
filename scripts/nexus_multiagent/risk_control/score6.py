"""Independent scorecard for the locked test split. Keep every sample in denominators."""
from collections import Counter
import numpy as np
from lab6 import *
from infer6 import BRANCHES
from selection import natural,valid,mask,A
from benchmark import response,observe,POLICIES
from experiment import MARGIN,DT


def measure(frame,draw,total):
    cars=natural(frame,draw)
    assert np.isfinite(cars).all()
    a=np.diff(cars[:,:,3])/DT
    assert a.max()<=2.50001 and a.min()>=-3.50001 and np.abs(np.diff(a)/DT).max()<=3.00001
    traffic=np.concatenate([A[None],cars])
    count=int(mask(cars,1).sum())
    metrics=dict(n=count,valid=bool(valid(cars) and count),risk=0. if total is None else 1-count/total)
    paths=dict(bg=cars[:,:,0].round(4).tolist())
    for p in POLICIES:
        ego,acts=response(traffic,p)
        metrics[p]=observe(cars,ego,acts)
        paths[p]=ego.round(4).tolist()
    return metrics,paths


def group(i,raw,records):
    frame=setup(raw['layout'])[0][-1]
    rows=[]
    for j,d in enumerate(raw['base']):
        natural_score,path=measure(frame,d,None)
        assert natural_score['n']>0
        rows.append(dict(layout=raw['layout'],seed=raw['seed'],draw=j,
                         base=dict(score=natural_score,paths=path),runs={s:{} for s in BRANCHES}))
    for rec in records:
        assert len(rec['draws'])==4 and len(rec['choices'])==4
        for j,(draw,opt) in enumerate(zip(rec['draws'],rec['choices'])):
            assert draw['hash']==raw['base'][j]['hash']
            m,paths=measure(frame,draw,rows[j]['base']['score']['n'])
            rows[j]['runs'][rec['branch']][str(rec['r'])]=dict(score=m,paths=paths,choice=opt)
    return rows


def entry(r,b,l):
    return r['base'] if l==0 else r['runs'][b][str(l)]


def analyse(rows,branch,level):
    items=[entry(r,branch,level) for r in rows]
    risk=np.array([v['score']['risk'] for v in items])
    err=abs(risk-SCALE*level)
    valid=np.array([v['score']['valid'] for v in items])
    poses=np.array([v['paths']['bg'] for v in items]).reshape(-1,4,4,81)
    i,j=np.triu_indices(4,1)
    spread=abs(poses[:,i]-poses[:,j]).mean(axis=(1,2,3))
    result=dict(mean=float(risk.mean()),mae=float(err.mean()),within=int((err<=.05).sum()),
                invalid=int((~valid).sum()),spread=float(spread.mean()))
    for p in POLICIES:
        moves=np.array([v['score'][p]['side'] for v in items])
        gaps=np.array([v['score'][p]['gap'] for v in items])
        good=(gaps>=MARGIN)&valid&(err<=.05)
        base=[r['base']['score'][p] for r in rows]
        same_scene=moves.reshape(-1,4)
        result[p]=dict(left=int((moves>0).sum()),right=int((moves<0).sum()),stay=int((moves==0).sum()),
                       changed=int((moves!=np.array([x['side'] for x in base])).sum()),
                       contact=int((gaps<0).sum()),low=int((gaps<MARGIN).sum()),usable=int(good.sum()),
                       multi=sum(len(set(x))>1 for x in same_scene),
                       usable_multi=sum(len(set(x[g]))>1 for x,g in zip(same_scene,good.reshape(-1,4))),
                       disagree=float((same_scene[:,i]!=same_scene[:,j]).mean()))
    return result


def summarize(rows):
    summary={}
    for b in BRANCHES:
        scores=np.array([[entry(r,b,l)['score']['risk'] for l in LEVELS] for r in rows])
        delta=np.diff(scores,axis=1)
        per_level=[analyse(rows,b,l) for l in LEVELS]
        summary[b]=dict(levels=per_level,nondecreasing=int((delta>=-1e-9).all(axis=1).sum()),
                        strict=int((delta>1e-9).all(axis=1).sum()),
                        mae=float(np.abs(scores[:,1:]-SCALE*np.array(LEVELS[1:])).mean()),
                        layout_mae=np.abs(scores[:,1:]-SCALE*np.array(LEVELS[1:])).reshape(12,8,4).mean((1,2)).tolist())
    return summary


def evaluate():
    raw=read('natural')
    assert [(r['layout'],r['seed']) for r in raw]==[(i,s) for i in range(len(NEW)) for s in SEEDS]
    rows=[]
    for i,r in enumerate(raw):
        grid=read('grid_'+str(i))
        assert sorted((g['r'],g['branch']) for g in grid)==sorted((l,b) for l in LEVELS[1:] for b in BRANCHES)
        rows+=group(i,r,grid)
    save('evaluated',rows)
    stats=summarize(rows)
    save('metrics',stats)
    for b,m in stats.items():
        print(b,'mae',round(m['mae'],4),'nondecreasing',m['nondecreasing'],'strict',m['strict'])
        for s in m['levels']:
            print(round(s['mean'],3),round(s['mae'],3),s['within'],s['default'])
    extra=group(0,raw[0],read('custom_0_0.63_0'))
    print('off-grid',[(b,analyse(extra,b,.63)['mean']) for b in BRANCHES])
    save('custom_eval',extra)


if __name__=='__main__':evaluate()
