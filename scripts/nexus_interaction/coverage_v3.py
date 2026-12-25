"""Compare proposal recall with the v2 audit without ever passing targets to propose()."""
from collections import defaultdict
import json
import numpy as np
from routes_v3 import propose
from maps import D

def audit(root):
    samples=json.loads((root/'manifest.json').read_text())['samples']
    checks=defaultdict(list)
    for a in json.loads((root/'refined_recall.json').read_text()):
        checks[a['uid']].append(a)
    base=defaultdict(list)
    for e in json.loads((root/'refined_edges.json').read_text()):
        if e['kind']=='cross':
            base[e['uid']].append(e)
    counts=[]
    rows=[]
    for sample in samples:
        u=sample['uid']
        hist=np.load(root/f'{u:03d}.npz')['history']
        m=json.loads((root/f'map_{u:03d}.json').read_text())
        events=propose(hist,m)
        counts.append(dict(uid=u,split=sample['split'],old=len(base[u]),new=len(events)))
        for a in checks[u]:
            pairs=[(i,e) for i,e in enumerate(events) if set(e['pair'])==set(a['pair'])]
            near=[(j,i,e) for j,(i,e) in enumerate(pairs) if np.linalg.norm(np.subtract(e['point'],a['point']))<5]
            info={}
            if near:
                j,i,e=near[0]
                info=dict(rank=i+1,pair_rank=j+1,point_new=e['point'])
            rows.append(dict(a,new=bool(near),**info))
        if u%100==0:
            print(root,u)
    print(root,'counts',sum(c['old'] for c in counts),sum(c['new'] for c in counts))
    print('proxy',len(rows),sum(a['hit'] for a in rows),sum(a['new'] for a in rows),
          sum(a.get('pair_rank')==1 for a in rows))
    (D/('coverage_'+root.name+'.json')).write_text(json.dumps(dict(counts=counts,checks=rows)))

if __name__=='__main__':
    for name in ('v2','v1'):
        audit(D.parent/name)
