"""Re-anchor retrospective events. Model-facing proposals are exported separately."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import maps
from expand import raw
from candidates import decode,build
from evaluate import interpolate
from verify_events import verify
from routes_v3 import propose,witnesses

ROOT=maps.D
DEST=ROOT/'windows'


def local(meta,point):
    x,y,h=meta['origin']
    return (np.array(point)-[x,y])@np.array([[np.cos(h),-np.sin(h)],[np.sin(h),np.cos(h)]])


def window(s,frames,t,uid):
    seq=frames[t-4:t+17]
    if len(seq)!=21 or max(abs(stamp-seq[4][1]-500000*(k-4)) for k,(_,stamp) in enumerate(seq))>50000:
        return None
    name=f'{uid:03d}'
    path=DEST/f'{name}.npz'
    mp=DEST/f'map_{name}.json'
    if mp.exists():
        m=json.loads(mp.read_text())
        assert m['token']==seq[4][0].hex()
        with np.load(path) as f:
            arr=dict(f)
    else:
        ids,arr=raw(maps.connect(s['database']),seq)
        np.savez(path,**arr)
        ss=dict(s,uid=uid,token=seq[4][0].hex(),timestamp_us=seq[4][1])
        m=maps.extract(ss)
        assert ids==m['ids']
        m.update(token=ss['token'],stamp=ss['timestamp_us'])
        mp.write_text(json.dumps(m))
    return m,arr


def inspect(s,hit,t,uid,frames):
    obs=window(s,frames,t,uid)
    if obs is None:
        return dict(uid=uid,status='timestamps')
    meta,arr=obs
    h=arr['history']
    # Serialize all proposals before matching against retrospective observations.
    pool=propose(h,meta)
    dest=DEST/f'candidates_{uid:03d}.json'
    dest.write_text(json.dumps([{k:v for k,v in e.items() if k!='lines'} for e in pool]))
    out=dict(uid=uid,token=meta['token'],stamp=meta['stamp'],t=t,count=len(pool))
    if not all(n in meta['ids'] for n in hit['ids']):
        return dict(out,status='not_visible')
    ids=[meta['ids'].index(n) for n in hit['ids']]
    p=local(meta,hit['world'])
    dense=interpolate(decode(arr['truth'][:,4:])[ids])
    ok=arr['ok'][ids,4:]
    truth=verify(dict(kind='cross',point=p),dense,ok)
    out.update(oracle=truth,truth_point=p.tolist(),pair=ids)
    def match(e):
        return e['kind']=='cross' and e['pair']==ids and np.linalg.norm(p-e['point'])<5
    out['previous']=any(match(e) for e in build(h,meta,refine=True))
    # Conditional on a pair, use the top ranked matching candidate. Report top-1 separately.
    selected=next(((j,e) for j,e in enumerate(pool) if match(e)),None)
    if not selected:
        return dict(out,status='miss')
    rank,e=selected
    obs=verify(e,dense,ok)
    out.update(rank=rank,first_pair=not any(a['pair']==ids for a in pool[:rank]),
               observation=obs,point=e['point'],routes=e['routes'])
    if truth['status']!='supported' or obs['status']!='supported' or obs['label']!=truth['label']:
        return dict(out,status='unverified')
    plans=witnesses(h,e)
    return dict(out,status='accepted',plans=plans,dual=all(plans))


def run():
    assert ROOT.name!='v1'
    maps.D=DEST
    DEST.mkdir(exist_ok=True,parents=True)
    index=sorted((ROOT/'scan').glob('*.json'))
    assert len(index)==78
    results=[]
    for l,path in enumerate(index):
        s=json.loads(path.read_text())
        if not s['events']:
            continue
        frames=maps.connect(s['database']).execute('select token,timestamp from lidar_pc order by timestamp').fetchall()[::10]
        for hit in s['events']:
            eid=len(results)
            trials=[]
            for j,t in enumerate(hit['anchors']):
                trial=inspect(s,hit,t,eid*10+j,frames)
                trials.append(trial)
            results.append(dict(eid=eid,split=s['split'],city=s['city'],trip=s['trip'],log=s['log_name'],
                                ids=hit['ids'],trials=trials))
        print(l,len(results),Counter(a['status'] for r in results for a in r['trials']))
    (ROOT/'reverse.json').write_text(json.dumps(results,allow_nan=False))
    print('events',len(results))

if __name__=='__main__':
    run()
