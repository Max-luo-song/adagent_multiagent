"""Retrospective re-anchoring study. Never include these windows in holdout metrics."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import maps
from expand import raw,connect
from candidates import build,decode
from evaluate import interpolate
from verify_events import verify
from mine import feasibility

ROOT=maps.D
DEST=ROOT/'shifted'


def read(name):
    return json.loads((ROOT/(name+'.json')).read_text())


def world(meta,point):
    x,y,h=meta['origin']
    return [x,y]+np.array([[np.cos(h),-np.sin(h)],[np.sin(h),np.cos(h)]])@point


def main():
    DEST.mkdir(exist_ok=True)
    maps.D=DEST
    samples=read('manifest')['samples']
    edges=read('refined_edges')
    chosen=[edges[g['eid']] for g in read('refined_labels') if g['status']=='supported']
    results=[]
    for u in sorted(set(e['uid'] for e in chosen)):
        s=samples[u]
        db=connect(s['database'])
        frames=db.execute("select token,timestamp from lidar_pc order by timestamp").fetchall()
        index=next(i for i,f in enumerate(frames) if f[0].hex()==s['token'])
        old=read(f'map_{u:03d}')
        for j in (1,2,3,4):
            start=index-20*j
            if start<40:
                continue
            seq=frames[start-40:start+161:10]
            if max(abs(t-seq[4][1]-(k-4)*500000) for k,(_,t) in enumerate(seq))>50000:
                continue
            uid=u*10+j
            ss=dict(s,uid=uid,token=seq[4][0].hex(),timestamp_us=seq[4][1])
            ids,arr=raw(db,seq)
            np.savez(DEST/f'{uid:03d}.npz',**arr)
            m=maps.extract(ss)
            assert m['ids']==ids
            (DEST/f'map_{uid:03d}.json').write_text(json.dumps(dict(m,token=ss['token'])))
            cand=build(arr['history'],m,refine=True)
            dense=interpolate(decode(arr['truth'][:,4:]))
            for e in chosen:
                if e['uid']!=u:
                    continue
                eligible=[a for a in cand if a['ids']==e['ids'] and a['kind']==e['kind']
                          and np.linalg.norm(world(old,e['point'])-world(m,a['point']))<4]
                row=dict(uid=uid,parent=e['eid'],shift=j,split=s['split'],status='not_proposed')
                if eligible:
                    a=eligible[0]
                    g=verify(a,dense[a['pair']],arr['ok'][a['pair'],4:])
                    witnesses=feasibility(arr['history'],a)
                    row.update(candidate=a,observation=g,status=g['status'],dual=all(witnesses),witness=witnesses)
                results.append(row)
    (DEST/'results.json').write_text(json.dumps(results,indent=2))
    print(Counter((r['status'],r.get('dual')) for r in results))
    print(sorted(set(r['parent'] for r in results if r['status']=='supported' and r['dual'])))


if __name__=='__main__':
    main()
