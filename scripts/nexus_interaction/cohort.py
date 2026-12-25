"""Integrity checks, review bundle and supervised subset on fresh nuPlan windows."""
from collections import Counter
import json
import os
import numpy as np
from pathlib import Path
from maps import D
from candidates import decode

REPORT=Path(os.environ.get('IG_REPORT','report/nexus_interaction/ablation_v2'))


def read(name):
    return json.loads((D/(name+'.json')).read_text())


def audit():
    samples=read('manifest')['samples']
    earlier=read('../v1/manifest')['samples']
    assert not set(s['trip'] for s in samples)&set(s['trip'] for s in earlier)
    assert len({s['token'] for s in samples})==len(samples)
    assert len({(s['split'],s['trip']) for s in samples})==len({s['trip'] for s in samples})
    seen={}
    for s in samples:
        a,b=s['frame_times'][0],s['frame_times'][-1]
        for lo,hi in seen.get(s['trip'],[]):
            assert lo>b or hi<a
        seen.setdefault(s['trip'],[]).append((a,b))
        with np.load(D/f"{s['uid']:03d}.npz") as f:
            assert f['ok'][:,:5].all()
            assert np.array_equal(f['truth'][:,:5,:4],f['history'][:,:,:4])
            assert np.isfinite(f['truth'][f['ok']]).all()
    edges=read('refined_edges')
    labels=read('refined_labels')
    cross=read('refined_recall')
    assert len(edges)==len(labels)
    assert all(i==e['eid']==g['eid'] for i,(e,g) in enumerate(zip(edges,labels)))
    summary={}
    for split in ('dev','holdout','all'):
        rows=[(e,g) for e,g in zip(edges,labels) if split in ('all',e['split'])]
        accepted=[e for e,g in rows if g['status']=='supported']
        logs=[s for s in samples if split in ('all',s['split'])]
        checks=[c for c in cross if split in ('all',c['split'])]
        summary[split]=dict(trips=len(set(s['trip'] for s in logs)),windows=len(logs),
          candidates=len(rows),original=sum(not e['slow'] for e,g in rows),
          slow_supported=sum(e['slow'] for e in accepted),
          observed=sum(g['reason']=='ordered' for e,g in rows),
          accepted=len(accepted),scenes=len(set(e['uid'] for e in accepted)),
          trip_support=len(set(samples[e['uid']]['trip'] for e in accepted)),
          dual=sum(e['dual'] for e in accepted),types=Counter(e['kind'] for e in accepted),
          reasons=Counter(g['status'] for e,g in rows),
          audit=len(checks),old_hit=sum(c['original'] for c in checks),new_hit=sum(c['hit'] for c in checks))
    (D/'cohort.json').write_text(json.dumps(summary,indent=2))
    semantic={x['eid']:x for x in read('semantic')}
    cards=[]
    for e,g in zip(edges,labels):
        if g['reason']!='ordered':
            continue
        u=e['uid']
        m=read(f'map_{u:03d}')
        with np.load(D/f'{u:03d}.npz') as f:
            x=decode(f['truth'])[e['pair']]
            ok=f['ok'][e['pair']]
        tracks=[]
        p=np.array(e['point'])
        for z,v in zip(x,ok):
            tracks.append([list((a[:2]-p).round(2))+[round(float(np.arctan2(a[3],a[2])),3)] if b else None
                           for a,b in zip(z,v)])
        lanes=[]
        for _,lane,conn,src,dst,line in m['paths']:
            pts=np.array(line)-p
            if np.min(np.linalg.norm(pts,axis=1))<40:
                lanes.append(pts[::max(1,len(pts)//48)].round(1).tolist())
        cards.append(dict(e,semantic=semantic.get(e["eid"],{}).get("semantic","unverified"),**{k:v for k,v in g.items() if k!='eid'},tracks=tracks,
                     lanes=lanes,sizes=x[:,4,6:].round(2).tolist(),city=samples[u]['city']))
    for split in ('dev','holdout'):
        export=[dict(eid=e['eid'],scene=e['uid'],token=samples[e['uid']]['token'],pair=e['pair'],
                     tracks=e['ids'],kind=semantic[e['eid']]['semantic'],target=g['label'],dual=e['dual'])
                for e,g in zip(edges,labels) if e['split']==split and g['status']=='supported']
        (D/f'{split}_supported.json').write_text(json.dumps(export,indent=2))
    (D/'cards.json').write_text(json.dumps(cards,allow_nan=False,separators=(',',':')))
    print(summary)


def publish():
    REPORT.mkdir(exist_ok=True,parents=True)
    src=Path(__file__).with_name('review.html').read_text()
    (REPORT/'index.html').write_text(src.replace('/*CASES*/',(D/'cards.json').read_text())
        .replace('/*STATS*/',(D/'factorial.json').read_text()))


if __name__=='__main__':
    import sys
    if '--publish' in sys.argv:
        publish()
    else:
        audit()
