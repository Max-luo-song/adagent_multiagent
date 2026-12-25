"""Paired two-factor analysis, always on the unchanged original cohort."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import evaluate as ev
from maps import D
from verify_events import verify

V=D.parent/'v2'
MODES=['default','map_sma','map_clip','map']
METRICS=['orders','clean','pair','third','hard','strict_clean','hit8','dual8','strict_hit8']
CONTRASTS={'remove_sma_with_clip':[-1,0,1,0],'remove_sma_without_clip':[0,-1,0,1],
           'remove_clip_with_sma':[-1,1,0,0],'remove_clip_without_sma':[0,0,-1,1],
           'interaction':[1,-1,-1,1]}


def read(name):
    return json.loads((D/name).read_text())


def main():
    samples=read('manifest.json')['samples']
    original=read('edges.json')
    refined=[e for e in read('refined_edges.json') if not e['slow']]
    assert len(refined)==len(original)==216
    gt=read('labels.json')
    strict=read('refined_labels.json')
    by=defaultdict(list)
    for e,b in zip(original,refined):
        assert all(e[k]==b[k] for k in e if k!='eid')
        by[e['uid']].append(e)
    records=[]
    travel=defaultdict(list)
    for mode in MODES:
        ev.DEST=D if mode=='default' else D/mode
        ev.batch.cache_clear()
        assert json.loads((ev.DEST/'replay.json').read_text())['max_abs']<1e-5
        scores={(r['eid'],r['seed']):r for r in json.loads((ev.DEST/'scores.json').read_text())}
        assert len(scores)==1728
        for uid,edges in by.items():
            x,ok,_=ev.data(uid)
            ys=ev.predicted(uid,x)
            log=samples[uid]['log_name']
            ids=(np.linalg.norm(x[:,0,4:6],axis=-1)>6)&ok.all(1)
            if ids.any():
                def length(y):
                    return np.linalg.norm(np.diff(y[:,ids,:,:2],axis=2),axis=-1).sum(-1).mean(0)
                if mode=='default':
                    travel[uid].append(length(x[None]))
                travel[uid].append(length(ys))
            for e in edges:
                idx=e['eid']
                labels=set()
                rows=[scores[idx,k] for k in range(8)]
                clean=[]
                for r,y in zip(rows,ys):
                    r['strong']=False
                    if r['reason']=='ordered':
                        if r['clean']:
                            labels.add(r['label'])
                        g=verify(e,ev.interpolate(y[e['pair']]),np.ones((2,17),bool))
                        r['strong']=g['status']=='supported'
                        if r['clean'] and r['strong']:
                            clean.append(r['seed'])
                nums=[sum(int(f(r)) for r in rows) for f in [
                    lambda r:r['reason']=='ordered',lambda r:r['reason']=='ordered' and r['clean'],
                    lambda r:r['collision'],lambda r:r['third'],lambda r:r['accel']>8,
                    lambda r:r['clean'] and r['strong']]]
                records.append(dict(mode=mode,log=log,eid=idx,kind=e['kind'],split=e['split'],
                    clean_seeds=clean,vector=nums+[int(bool(labels)),int(len(labels)==2),int(bool(clean))],
                    match=sum(r['label']==gt[idx]['label'] and r['reason']=='ordered' for r in rows),
                    match_clean=int(gt[idx]['label'] in labels),
                    strict_match=int(any(rows[k]['label']==gt[idx]['label'] for k in clean)
                        and strict[refined[idx]['eid']]['status']=='supported')))
        print(mode,'ready')
    lengths=np.concatenate([np.stack(values) for values in travel.values()],axis=1)
    assert lengths.shape==(5,220)
    summary=dict(travel=lengths.mean(1).round(3).tolist(),modes={},effects={})
    logs=sorted({r['log'] for r in records})
    totals=np.zeros((len(logs),4,len(METRICS)))
    counts=np.zeros(len(logs))
    for r in records:
        i=logs.index(r['log'])
        totals[i,MODES.index(r['mode'])]+=r['vector']
        counts[i]+=r['mode']=='default'
    for mode in MODES:
        summary['modes'][mode]={}
        for split in ('all','test','cross','merge','cutin'):
            rows=[r for r in records if r['mode']==mode and split in ('all',r['split'],r['kind'])]
            sums=np.sum([r['vector'] for r in rows],axis=0).tolist()
            summary['modes'][mode][split]=dict(zip(METRICS,sums),n=len(rows),
                match8=sum(bool(r['match']) for r in rows),match8_clean=sum(r['match_clean'] for r in rows),
                strict_match8=sum(r['strict_match'] for r in rows))
    resample=np.random.default_rng(125).integers(len(logs),size=(5000,len(logs)))
    units=np.array([8]*6+[1]*3)
    for name,weights in CONTRASTS.items():
        diff=np.einsum('ijk,j->ik',totals,weights)
        boot=diff[resample].sum(1)/counts[resample].sum(1)[:,None]/units*100
        ci=np.percentile(boot,[2.5,97.5],axis=0)
        points=diff.sum(0)/counts.sum()/units*100
        summary['effects'][name]=dict(zip(METRICS,np.column_stack([points,*ci]).round(2).tolist()))
    (V/'factorial.json').write_text(json.dumps(summary,indent=2))
    (V/'paired.json').write_text(json.dumps(records))


if __name__=='__main__':
    main()
