"""Paired comparisons with log-cluster resampling. All groups are exploratory."""
from collections import defaultdict,Counter
import json
import numpy as np
from maps import D


def load(n):
    return json.loads((D/(n+'.json')).read_text())


def run():
    m=load('manifest')['samples']
    edges=load('edges')
    gt=load('labels')
    a,b=load('scores'),load('map/scores')
    assert len(a)==len(b)==8*len(edges)
    groups=defaultdict(lambda:np.zeros(6))
    cases=[]
    for e,g in zip(edges,gt):
        i=e['eid']
        log=m[e['uid']]['log_name']
        def measures(scores):
            rows=[r for r in scores if r['eid']==i]
            assert [r['seed'] for r in rows]==list(range(8))
            hit=[r['seed'] for r in rows if r['reason']=='ordered' and r['clean']]
            return np.array([len(hit),sum(r['collision'] for r in rows),
                sum(r['third'] for r in rows),sum(r['reason']=='ordered' for r in rows),
                int(bool(hit))]),hit
        x,_=measures(a)
        y,seeds=measures(b)
        groups[log]+=np.r_[y-x,1]
        cases.append(dict(eid=i,uid=e['uid'],kind=e['kind'],gt=g['label'],
                          map_clean_seeds=seeds,map_pair_collisions=int(y[1])))
    values=np.stack(list(groups.values()))
    rng=np.random.default_rng(125)
    s=values[rng.integers(len(values),size=(5000,len(values)))].sum(1)
    ci=np.percentile(s[:,:5]/s[:,5:]/[8,8,8,8,1]*100,[2.5,97.5],axis=0)
    print(len(values),ci.round(2))
    print('missing',sum('missing' in g['reason'] for g in gt))
    print('events by class',Counter(x['kind'] for x in cases if x['map_clean_seeds']))
    (D/'cases.json').write_text(json.dumps(cases,indent=2))
    (D/'bootstrap.json').write_text(json.dumps(dict(logs=len(values),metrics=[
        'clean_order','pair_collision','third_collision','ordered','clean_coverage_k8'],
        interval_pp=ci.tolist())))




def reference_quality():
    """Check observed target motion. Mask missing third-party boxes, never impute them."""
    from evaluate import data,interpolate,quality,cKDTree
    rows=[]
    for e,g in zip(load('edges'),load('labels')):
        if g['reason']!='ordered':
            continue
        x,ok,m=data(e['uid'])
        ids=e['pair']
        if not ok[ids].all():
            continue
        tree=cKDTree(np.vstack([p[-1] for p in m['paths'] if p[1] or p[2]]))
        dense=interpolate(x)
        visible=np.repeat(ok[:,:-1]&ok[:,1:],10,axis=1)
        visible=np.column_stack((visible,ok[:,-1]))
        visible[:,::10]=ok
        dense[~visible,:2]=1e5
        rows.append(dict(eid=e['eid'],**quality(dense,ids,tree)))
    print('logged',len(rows),sum(r['clean'] for r in rows),sum(r['accel']>8 for r in rows))
    (D/'reference_quality.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    run()
    reference_quality()
