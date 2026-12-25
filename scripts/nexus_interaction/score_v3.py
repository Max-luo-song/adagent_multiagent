"""Paired evaluation on the original event cohort. Only read completed batch files."""
from collections import defaultdict
import json
import time
import sys
import numpy as np
from scipy.spatial import cKDTree
from evaluate import D,decode,data,quality,interpolate
from verify_events import verify

T=D.parent/'v3'
MODES=['default','map','channel','center','combined']


def folder(mode):
    return D if mode=='default' else D/'map' if mode=='map' else T/mode


def measure(edges,track,hist,tree,seed,mode):
    dense=interpolate(track)
    for e in edges:
        ids=e['pair']
        g=verify(e,dense[ids],np.ones((2,17),bool))
        q=quality(dense,ids,tree)
        y=track[ids]
        prev=hist[ids,-2:-1,:2]
        xy=np.concatenate((prev,y[:,:,:2]),axis=1)
        a=np.linalg.norm(np.diff(xy,n=2,axis=1)*4,axis=-1).max(0)
        # Frame velocities are measured at the rear axle for ego.
        raw=y[:,:,:2].copy()
        if 0 in ids:
            raw[ids.index(0)]-=1.461*y[ids.index(0),:,2:4]
        residual=np.linalg.norm(2*np.diff(raw,axis=1)-.5*(y[:,1:,4:6]+y[:,:-1,4:6]),axis=-1)
        good=g['reason']=='ordered' and q['clean']
        yield dict(uid=e['uid'],eid=e['eid'],seed=seed,mode=mode,split=e['split'],**g,**q,
                   jump=bool(a[0]>8),first=bool(a[1]>8),later=bool(max(a[2:])>8),
                   hard=bool(max(a[1:])>8),residual=float(residual.mean()),
                   good=good,full=bool(good and a[0]<=8),supported=bool(good and g['status']=='supported'))


def batch(start,by):
    preds={k:np.load(folder(k)/f'pred_{start:03d}.npy',mmap_mode='r') for k in MODES}
    rows=[]
    distances=[]
    for uid in range(start,start+8):
        if not by[uid]:
            continue
        x,ok,m=data(uid)
        hist=decode(np.load(D/f'{uid:03d}.npz')['history'])
        tree=cKDTree(np.vstack([p[-1] for p in m['paths'] if p[1] or p[2]]))
        fast=(np.linalg.norm(x[:,0,4:6],axis=-1)>6)&ok.all(1)
        for mode,p in preds.items():
            ys=decode(p[uid%8,:,:len(x)])
            for seed,y in enumerate(ys):
                track=np.concatenate((x[:,:1],y),axis=1)
                rows.extend(measure(by[uid],track,hist,tree,seed,mode))
                d=np.linalg.norm(np.diff(track[fast,:,:2],axis=1),axis=-1).sum(1)
                err=np.linalg.norm(track[:,1:,:2]-x[:,1:,:2],axis=-1)
                distances.append(dict(uid=uid,mode=mode,seed=seed,d=d.tolist(),
                                      ade=float(err[ok[:,1:]].mean())))
    return dict(rows=rows,motion=distances)


def summarize(starts):
    scores=[]
    motion=[]
    for j in starts:
        block=json.loads((T/f'score_{j:03d}.json').read_text())
        scores.extend(block['rows'])
        motion.extend(block['motion'])
    assert len(scores)==len(MODES)*216*8
    labels=json.loads((D/'labels.json').read_text())
    samples=json.loads((D/'manifest.json').read_text())['samples']
    summary={}
    metrics=['jump','first','later','hard','collision','third','good','full','supported','residual']
    paired=defaultdict(lambda:np.zeros((len(MODES),len(metrics)+1)))
    for mode in MODES:
        rows=[r for r in scores if r['mode']==mode]
        travel=[d for m in motion if m['mode']==mode for d in m['d']]
        assert len(travel)==220*8
        summary[mode]=dict(travel=round(float(np.mean(travel)),3),
            ade=round(float(np.mean([m['ade'] for m in motion if m['mode']==mode])),3))
        for split in ('all','test'):
            subset=[r for r in rows if split=='all' or r['split']==split]
            hit=lambda r:r['good'] and labels[r['eid']]['label']==r['label']
            summary[mode][split]=dict(n=len(subset),orders=sum(r['reason']=='ordered' for r in subset),
                **{k:sum(r[k] for r in subset) for k in metrics[:-1]},
                residual=round(float(np.mean([r['residual'] for r in subset])),4),
                matches=len({r['eid'] for r in subset if hit(r)}),
                both=sum(len({r['label'] for r in subset if r['eid']==i and r['good']})==2 for i in range(216)))
        for r in rows:
            log=samples[r['uid']]['log_name']
            paired[log][MODES.index(mode)]+=np.array([r[k] for k in metrics]+[1])
    for k in ['default','map']:
        previous=json.loads((T.parent/'v2/factorial.json').read_text())['modes'][k]['all']
        now=summary[k]['all']
        assert [now[f] for f in ('good','third','collision','hard')]==[previous[f] for f in ('clean','third','pair','hard')]
    totals=np.stack(list(paired.values()))
    rep=np.random.default_rng(125).integers(len(totals),size=(5000,len(totals)))
    summary['effects']={}
    for a,b in [('combined','map'),('channel','map'),('center','map'),('combined','center')]:
        delta=totals[:,MODES.index(a),:-1]-totals[:,MODES.index(b),:-1]
        n=totals[:,0,-1]
        ci=np.percentile(delta[rep].sum(1)/n[rep].sum(1)[:,None],[2.5,97.5],axis=0)
        summary['effects'][a+'-'+b]=dict(zip(metrics,np.column_stack([delta.sum(0)/n.sum(),*ci]).round(5).tolist()))
    (T/'summary.json').write_text(json.dumps(summary,indent=2))
    print('done',len(scores))


if __name__=='__main__':
    by=defaultdict(list)
    for e in json.loads((D/'edges.json').read_text()):
        by[e['uid']].append(e)
    starts=sorted({u//8*8 for u in by})
    for j in starts:
        out=T/f'score_{j:03d}.json'
        if out.exists():
            continue
        if '--watch' in sys.argv:
            for k in range(300):
                if all((folder(mode)/f'pred_{j:03d}.npy').exists() for mode in MODES):
                    break
                time.sleep(2)
        out.write_text(json.dumps(batch(j,by),allow_nan=False))
        print('scored',j)
    summarize(starts)
