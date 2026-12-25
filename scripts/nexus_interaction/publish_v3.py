"""One-file interactive review. Raw logs and hypothetical feasibility checks are distinguished."""
import os
import json
from pathlib import Path
import numpy as np
from candidates import decode
from maps import D

REPORT=Path(os.environ.get('IG_REPORT','report/nexus_interaction/parallel_v3'))
V1=D.parent/'v1'


def tracks(x,ok,p):
    return [[[*np.round(z[:2]-p,2),round(float(np.arctan2(z[3],z[2])),3)] if v else None
             for z,v in zip(path,seen)] for path,seen in zip(x,ok)]


def background(meta,p):
    paths=[]
    for _,lane,conn,_,_,xy in meta['paths']:
        line=np.array(xy)-p
        if (lane or conn) and np.linalg.norm(line,axis=-1).min()<48:
            paths.append(line[::max(1,len(line)//42)].round(1).tolist())
    return paths


def merged():
    windows=D/'windows'
    out=[]
    for r in json.loads((D/'replay_cases.json').read_text()):
        u=r['uid']
        p=np.array(r['point'])
        ids=r['pair']
        m=json.loads((windows/f'map_{u:03d}.json').read_text())
        with np.load(windows/f'{u:03d}.npz') as f:
            x=decode(f['truth'])[ids,4:]
            ok=f['ok'][ids,4:]
        logged=tracks(x,ok,p)
        for plan in r['plans']:
            if plan:
                plan['xy']=(np.array(plan['xy'])-p).round(2).tolist()
        out.append(dict(r,logged=logged,size=x[:,0,6:].round(2).tolist(),lanes=background(m,p)))
    return out


def samples():
    methods=['default','map','channel','center','combined']
    edges=json.loads((V1/'edges.json').read_text())
    runs={}
    for start in json.loads((D/'sampler.json').read_text())['starts']:
        for row in json.loads((D/f'score_{start:03d}.json').read_text())['rows']:
            runs[row['eid'],row['seed'],row['mode']]=row
    cards=[]
    batch=-1
    for e in edges:
        uid=e['uid']
        ids=e['pair']
        p=np.array(e['point'])
        if uid//8!=batch:
            batch=uid//8
            paths=[V1,V1/'map',D/'channel',D/'center',D/'combined']
            draws=[np.load(path/f'pred_{batch*8:03d}.npy',mmap_mode='r') for path in paths]
        with np.load(V1/f'{uid:03d}.npz') as f:
            x=decode(f['truth'])[ids,4:]
            ok=f['ok'][ids,4:]
        meta=json.loads((V1/f'map_{uid:03d}.json').read_text())
        allruns=[]
        for mode,pred in zip(methods,draws):
            ys=decode(pred[uid%8])[:,ids]
            view=[]
            for k,y in enumerate(ys):
                z=np.concatenate((x[:,:1],y),axis=1)
                row=runs[e['eid'],k,mode]
                flags=[i for i in ('collision','third','jump','first','later') if row[i]]
                if row['centerline']>4:
                    flags.append('far')
                view.append(dict(xy=tracks(z,np.ones((2,17),bool),p),flags=flags,label=row['label'],good=row['good']))
            allruns.append(view)
        cards.append(dict(eid=e['eid'],uid=uid,kind=e['kind'],split=e['split'],logged=tracks(x,ok,p),
                       size=x[:,0,6:].round(2).tolist(),lanes=background(meta,p),runs=allruns))
    return cards


if __name__=='__main__':
    REPORT.mkdir(exist_ok=True,parents=True)
    template=Path(__file__).with_name('review_v3.html').read_text()
    raw=dict(metrics=json.loads((D/'summary.json').read_text()),events=merged(),samples=samples())
    page=template.replace('/*DATA*/',json.dumps(raw,separators=(',',':'),allow_nan=False))
    (REPORT/'index.html').write_text(page)
    print('exported',len(raw['events']),len(raw['samples']))
