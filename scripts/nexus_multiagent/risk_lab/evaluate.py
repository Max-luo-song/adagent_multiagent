"""Matched offline and reactive evaluation of projected Nexus trajectories."""
from collections import Counter
import json
import numpy as np
from selection import A,OUT,IDS,scene,mask,project,natural,valid,LAYOUTS
from rolling import rollout, DELAYS, MARGIN

MODES = ('base','post','weak','strong')


def read(name):
    return json.loads((OUT/(name+'.json')).read_text())


def summarize(cases):
    stats = {}
    for mode in MODES:
        groups = [c['runs'][mode] for c in cases]
        gain = [c['count']-r['count'] for c,r in zip(cases,groups)]
        stats[mode] = dict(mean_gain=float(np.mean(gain)),wins=sum(x>0 for x in gain),
                           losses=sum(x<0 for x in gain),fallback=sum(r['fallback'] for r in groups),
                           target_mae=float(np.mean([g['target_mae'] for g in groups])),
                           spill=float(np.mean([g['spill'] for g in groups])),delays=[])
        for j in range(len(DELAYS)):
            rr = [g['response'][j] for g in groups]
            baseline = [c['runs']['base']['response'][j] for c in cases]
            stats[mode]['delays'].append(dict(
                brake=float(np.mean([r['peak'] for r in rr])),
                effort=float(np.mean([r['effort'] for r in rr])),
                lane=sum(r['side']!=0 for r in rr),
                unsafe=sum(r['gap']<MARGIN for r in rr),
                overlap=sum(r['gap']<0 for r in rr),
                changes=sum(r['actions']!=b['actions'] for r,b in zip(rr,baseline)),
                more=sum(r['peak']>b['peak'] for r,b in zip(rr,baseline)),
                less=sum(r['peak']<b['peak'] for r,b in zip(rr,baseline))))
    return stats


def score(row,n,sel,variants):
    frame = scene(row['layout'])[0][-1]
    raw = row['draws'][n]
    base = natural(frame,raw)
    pick = sel['pick']
    k = pick['k']
    idx = IDS.index(k)
    post = base.copy()
    post[idx] = project(frame,k,raw['model'][k],pick['w'])
    assert valid(base) and valid(post)
    reference = post[idx,10::10,3]
    result = dict(layout=row['layout'],seed=row['seed'],draw=n,pick=pick,count=sel['count'],runs={})
    for mode,cars,draw in [('base',base,raw),('post',post,raw)]+[
            (name,natural(frame,d),d) for name,d in zip(('weak','strong'),variants)]:
        fallback = not valid(cars) or not mask(cars,0).any()
        diff = np.abs(cars[:,:,0]-base[:,:,0])
        spill = np.delete(diff,idx,axis=0).mean()
        mae = np.abs(np.array(draw['model'][k])[:8,3]-reference).mean()
        if fallback:
            cars = base
        count = int(mask(cars,1).sum())
        assert count>0
        traffic = np.concatenate([A[None],cars])
        responses = [rollout(traffic,d) for d in DELAYS]
        result['runs'][mode] = dict(count=count,fallback=fallback,
            target_mae=float(mae),spill=float(spill),traffic=cars.tolist(),response=responses)
    assert result['count']==result['runs']['base']['count']
    assert result['count']-result['runs']['post']['count']==pick['fine']
    return result


if __name__=='__main__':
    bank,sel,guided = map(read,('bank','selection','guided'))
    assert len(bank)==36 and len(sel)==144 and len(guided)==108
    cases = []
    for i,row in enumerate(bank):
        zero,weak,strong=guided[3*i:3*i+3]
        assert [g['strength'] for g in (zero,weak,strong)]==[0.,.25,.7]
        assert all(g['batch']==i and g['calls']==32 for g in (zero,weak,strong))
        assert zero['error']<1.e-4 and min(weak['trace'])>0 and min(strong['trace'])>0
        for n in range(4):
            s = sel[4*i+n]
            if not s['valid']:
                continue
            assert (s['layout'],s['seed'],s['draw'])==(row['layout'],row['seed'],n)
            cases.append(score(row,n,s,[weak['draws'][n],strong['draws'][n]]))
    valid_sel = [s for s in sel if s['valid']]
    stats = summarize(cases)
    stats['selector'] = {k:float(np.mean([s['choices'][i]['fine'] for s in valid_sel])) for i,k in enumerate(IDS)}
    stats['selector']['random'] = float(np.mean(list(stats['selector'].values())))
    for k in ('pick','nearest'):
        stats['selector'][k] = float(np.mean([s[k]['fine'] for s in valid_sel]))
    stats['picks'] = dict(Counter(s['pick']['k'] for s in valid_sel))
    stats['zero_max'] = max(g['error'] for g in guided[::3])
    (OUT/'rollouts.json').write_text(json.dumps(cases,allow_nan=False))
    (OUT/'metrics.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    print(stats['selector'],stats['picks'])
