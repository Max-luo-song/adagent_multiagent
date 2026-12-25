"""Package the diagnostic, including a self-contained browser replay."""
import os
import json
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import evaluate as ev
from evaluate import D,ORDERS,data,predicted,interpolate

REPORT=Path(os.environ.get('IG_REPORT','report/nexus_interaction/baseline_v1'))
HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((D/(name+'.json')).read_text())


def support(edge,row,xy):
    if row['label'] not in ORDERS:
        return False
    # Additional post-hoc test of central passage and local heading agreement.
    dense=interpolate(xy)
    vectors=[]
    for track,interval in zip(dense,row['times']):
        part=track[round(interval[0]*20):round(interval[1]*20)]
        dist=np.linalg.norm(part[:,:2]-edge['point'],axis=1)
        if min(dist)>1.6:
            return False
        vectors.append(part[np.argmin(dist),2:4])
    dot=vectors[0]@vectors[1]
    return bool(abs(dot)<.9 if edge['kind']=='cross' else dot>.85)


def stats(edges,gt,rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['eid']].append(r)
    counts={}
    for title,subset in [
        ('all',edges),('test',[e for e in edges if e['split']=='test']),
        ('both',[e for e in edges if e['group']=='both']),
        ('ordered',[e for e in edges if gt[e['eid']]['label'] in ORDERS]),
        ('central',[e for e in edges if gt[e['eid']]['support']]),
        *[(k,[e for e in edges if e['kind']==k]) for k in ('cross','merge','cutin')]]:
        ids=[e['eid'] for e in subset]
        samples=[r for i in ids for r in groups[i]]
        assert len(samples)==8*len(ids)
        def cover(i,strict=False):
            return {r['label'] for r in groups[i] if r['label'] in ORDERS and (not strict or r['clean'])}
        counts[title]=dict(events=len(ids),scenes=len({e['uid'] for e in subset}),
            requests=len(samples),labels=Counter(r['label'] for r in samples),
            pair_collision=sum(r['collision'] for r in samples),
            third=sum(r['third'] for r in samples),hard=sum(r['accel']>8 for r in samples),
            far=sum(r['centerline']>4 for r in samples),
            k1=sum(groups[i][0]['label'] in ORDERS for i in ids),
            k8=sum(bool(cover(i)) for i in ids),both=sum(len(cover(i))==2 for i in ids),
            k8_clean=sum(bool(cover(i,True)) for i in ids),both_clean=sum(len(cover(i,True))==2 for i in ids),
            ordered_clean=sum(r['clean'] and r['label'] in ORDERS for r in samples),
            supported=sum(r['support'] for r in samples),
            supported_clean=sum(r['support'] and r['clean'] for r in samples),
            matched=sum(r['label'] in ORDERS and r['label']==gt[r['eid']]['label'] for r in samples),
            matched8=sum(gt[i]['label'] in cover(i) for i in ids),
            matched8_clean=sum(gt[i]['label'] in cover(i,True) for i in ids))
    return counts


def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    edges=read('edges')
    gt=read('labels')
    samples=read('manifest')['samples']
    methods=[read('scores'),read('map/scores')]
    assert len(edges)==len(gt) and all(e['eid']==i==gt[i]['eid'] for i,e in enumerate(edges))
    lookup=[{(r['eid'],r['seed']):r for r in rows} for rows in methods]
    cards=[]
    speeds=[]
    cache={}
    for e in edges:
        i,u,ids=e['eid'],e['uid'],e['pair']
        if u not in cache:
            x,ok,m=data(u)
            ys=[]
            for ev.DEST in (D,D/'map'):
                ev.batch.cache_clear()
                ys.append(predicted(u,x))
            cache[u]=(x,ok,m,ys)
            speed=np.linalg.norm(x[:,0,4:6],axis=-1)
            for j in np.flatnonzero((speed>6)&ok.all(1)):
                def travel(v):
                    return float(np.linalg.norm(np.diff(v[...,:2],axis=-2),axis=-1).sum(-1).mean())
                speeds.append([travel(x[j])]+[travel(y[:,j]) for y in ys])
        x,ok,m,ys=cache[u]
        g=gt[i]
        g['support']=support(e,g,x[ids])
        card=dict(e,city=samples[u]['city'],token=samples[u]['token'],gt=g,
                  size=x[ids,0,6:].round(2).tolist(),runs=[])
        def tracks(v,valid):
            return [[[*np.round(frame[:2]-e['point'],2),round(float(np.arctan2(frame[3],frame[2])),3)]
                     if flag else None for frame,flag in zip(path,flags)] for path,flags in zip(v,valid)]
        card['truth']=tracks(x[ids],ok[ids])
        card['lanes']=[]
        for _,lane,conn,src,dst,line in m['paths']:
            if not (lane or conn):
                continue
            z=np.array(line)-e['point']
            if np.min(np.linalg.norm(z,axis=1))<60:
                key=f'L{lane}' if lane else f'C{conn}'
                card['lanes'].append([key,z[::max(1,len(z)//80)].round(1).tolist()])
        for k,y in enumerate(ys):
            runs=[]
            for seed,v in enumerate(y):
                r=lookup[k][i,seed]
                r['support']=support(e,r,v[ids])
                runs.append(dict(r,tracks=tracks(v[ids],np.ones((2,17),bool))))
            card['runs'].append(runs)
        cards.append(card)
    val=[r for r in gt if 'sensitivity' in r]
    out=dict(speed_n=len(speeds),travel=np.mean(speeds,axis=0).round(2).tolist(),
             sensitivity=[sum(r['label']!=r['sensitivity'][i] for r in val) for i in range(4)],
             supported=[i for i,r in enumerate(gt) if r['support']],
             gt=Counter(r['label'] for r in gt),default=stats(edges,gt,methods[0]),map=stats(edges,gt,methods[1]))
    (D/'summary.json').write_text(json.dumps(out,indent=2))
    (D/'reviewed_labels.json').write_text(json.dumps(gt))
    template=(HERE/'viewer.html').read_text()
    (REPORT/'index.html').write_text(template.replace('/*DATA*/',json.dumps(cards,separators=(',',':'),allow_nan=False)))
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
