"""Verify paired results and compare late vs intermediate clean-estimate guidance."""
import json
import numpy as np
from evaluate import read,scene,OUT,MODES,natural,mask,valid,IDS,DELAYS,A,MARGIN
from experiment import clearance,DT

if __name__=='__main__':
    cases=read('rollouts')
    assert len(cases)==144
    for case in cases:
        for m in MODES:
            g=case['runs'][m]
            cars=np.array(g['traffic'])
            assert valid(cars) and not g['fallback']
            assert np.max(np.abs(np.diff(cars[:,:,3],axis=1)/DT))<=3.50001
            assert np.max(np.abs(np.diff(cars[:,:,3],2,axis=1)/DT**2))<=3.00001
            traffic=np.concatenate([A[None],cars])
            for d,r in zip(DELAYS,g['response']):
                e=np.array(r['ego'])
                assert np.isfinite(e).all() and e[:,3].min()>=0
                assert np.isclose(clearance(traffic,e).min(),r['gap'])
                assert len(r['actions'])==8 and sum(x[2] is None for x in r['actions'])==1+int(d*2)
    ab=read('ablation')
    bank=read('bank')
    full=read('guided')
    stats={}
    for mode in ['early','last','full']:
        metrics=[]
        for i,row in enumerate(bank):
            if row['seed']!=831:
                continue
            g=full[3*i+2] if mode=='full' else next(z for z in ab if z['batch']==i and z['mode']==mode)
            assert len(g['trace'])=={'early':20,'last':1,'full':21}[mode]
            frame=scene(row['layout'])[0][-1]
            for n,draw in enumerate(g['draws']):
                c=cases[i*4+n]
                assert draw['hash']==row['draws'][n]['hash']
                cars=natural(frame,draw)
                assert valid(cars)
                k=c['pick']['k']
                goal=np.array(c['runs']['post']['traffic'])[IDS.index(k),10::10,3]
                err=np.abs(np.array(draw['model'][k])[:8,3]-goal).mean()
                other=np.delete(np.abs(cars[:,:,0]-np.array(c['runs']['base']['traffic'])[:,:,0]),IDS.index(k),axis=0)
                metrics.append([c['count']-int(mask(cars,1).sum()),err,other.mean()])
        assert len(metrics)==48
        stats[mode]=np.mean(metrics,axis=0).tolist()
    print(stats)
    (OUT/'audit.json').write_text(json.dumps(stats,indent=2))
