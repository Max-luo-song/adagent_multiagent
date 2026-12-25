"""Label logged futures and score paired predictions on the exact same regions."""
import json
import os
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from candidates import D,decode,deduplicate

DEST=D/os.environ.get('IG_MODE','')
STEP=.05
ORDERS=('A_FIRST','B_FIRST')


def interpolate(x):
    # x: vehicles x 17 x 8, from present onward. Use measured dimensions throughout.
    t=np.arange(161)/10
    i=np.minimum(15,t.astype(int))
    dense=x[:,i]+(x[:,i+1]-x[:,i])*(t-i)[None,:,None]
    dense[...,2:4]/=np.maximum(np.linalg.norm(dense[...,2:4],axis=-1,keepdims=True),1e-8)
    dense[...,6:]=x[:,:1,6:]
    return dense


def axes(x):
    u=x[...,2:4]
    return np.stack((u,np.stack((-u[...,1],u[...,0]),-1)),axis=-2)


def overlap(a,b):
    diff=b[...,:2]-a[...,:2]
    aa,bb=axes(a),axes(b)
    def separated(ax,other,first,second):
        extent=(np.abs(ax@np.swapaxes(other,-2,-1))*second[...,None,6:]).sum(-1)
        return (2*np.abs((ax*diff[...,None,:]).sum(-1))>first[...,6:]+extent).any(-1)
    return ~(separated(aa,bb,a,b)|separated(bb,aa,b,a))


def label(dense,valid,point,radius=1.6,tol=.3):
    local=(axes(dense)*(point-dense[...,:2])[...,None,:]).sum(-1)
    dist=np.linalg.norm(np.maximum(0,abs(local)-dense[...,6:]/2),axis=-1)
    hit=dist<=radius
    times=[]
    status=[]
    for k in range(2):
        stop=np.flatnonzero(~valid[k])
        end=10*int(stop[0]-1)+1 if len(stop) else 161
        h=np.flatnonzero(hit[k,:max(0,end)])
        times.append([round(h[0]*STEP,2),round((h[-1]+1)*STEP,2)] if len(h) else None)
        if len(h) and (h[0]==0 or np.any(np.diff(h)>1)):
            status.append('ambiguous')
        elif len(h) and h[-1]+1<end:
            status.append('pass')
        elif end<161:
            status.append('missing')
        elif not len(h) and np.linalg.norm(dense[k,-1,:2]-dense[k,0,:2])>8 and dist[k,-1]>min(dist[k])+4:
            status.append('bypass')
        else:
            status.append('unfinished')
    order='UNKNOWN'
    reason='/'.join(status)
    if status==['pass','pass']:
        delta=round(times[1][0]-times[0][0],2)
        if abs(delta)>tol:
            order=ORDERS[int(delta<0)]
            reason='ordered'
        else:
            reason='tie'
    elif 'bypass' in status and set(status)<= {'bypass','pass'}:
        order='INDEPENDENT'
    return dict(label=order,reason=reason,times=times,
                simultaneous=bool(np.any(hit.all(0))) if status==['pass','pass'] else None)


def quality(dense,ids,tree):
    a,b=dense[ids]
    pair=bool(overlap(a,b).any())
    other=False
    remaining=np.delete(dense,ids,axis=0)
    for target in (a,b):
        nearby=remaining[(np.linalg.norm(remaining[...,:2]-target[:,:2],axis=-1)<12).any(1)]
        if len(nearby) and overlap(target,nearby).any():
            other=True
    xy=dense[ids,::10,:2]
    far=float(tree.query(xy.reshape(-1,2))[0].max())
    accel=float(np.linalg.norm(np.diff(xy,n=2,axis=1)*4,axis=-1).max())
    return dict(collision=pair,third=other,centerline=round(far,3),accel=round(accel,3),
                clean=not pair and not other and far<=4 and accel<=8)


@lru_cache(1)
def batch(start):
    return np.load(DEST/f'pred_{start:03d}.npy',mmap_mode='r')


def data(uid):
    src=np.load(D/f'{uid:03d}.npz')
    x=decode(src['truth'][:,4:])
    ok=src['ok'][:,4:].astype(bool)
    m=json.loads((D/f'map_{uid:03d}.json').read_text())
    return x,ok,m


def predicted(uid,x):
    pred=batch(uid//8*8)[uid%8,:,:len(x)]
    return np.concatenate([np.repeat(x[None,:,:1],len(pred),axis=0),decode(pred)],axis=2)


def recall(uid,x,ok,edges):
    # Separate proxy: observed, non-parallel centerline crossings away from the start.
    paths={i:LineString(deduplicate(v[:,:2].tolist())) for i,v in enumerate(x) if ok[i].all()
           and np.linalg.norm(v[-1,:2]-v[0,:2])>8}
    rows=[]
    for i,a in paths.items():
        for j,b in paths.items():
            if i>=j or not a.crosses(b):
                continue
            p=a.intersection(b)
            if p.geom_type!='Point' or min(a.project(p),b.project(p))<6:
                continue
            from candidates import tangent
            if abs(tangent(a,a.project(p))@tangent(b,b.project(p)))>.85:
                continue
            hit=any(set(e['pair'])=={i,j} and e['kind']=='cross'
                    and np.linalg.norm(np.array(e['point'])-[p.x,p.y])<5 for e in edges)
            rows.append(dict(uid=uid,pair=[i,j],point=[p.x,p.y],hit=hit))
    return rows


def run(gt_only=False):
    byscene=defaultdict(list)
    for e in json.loads((D/'edges.json').read_text()):
        byscene[e['uid']].append(e)
    labels=[]
    misses=[]
    results=[]
    for uid in range(384):
        x,ok,m=data(uid)
        edges=byscene[uid]
        misses.extend(recall(uid,x,ok,edges))
        if not edges:
            continue
        dense=interpolate(x)
        for e in edges:
            ids=e['pair']
            g=label(dense[ids],ok[ids],e['point'])
            if e['split']=='val':
                g['sensitivity']=[label(dense[ids],ok[ids],e['point'],r,t)['label']
                                  for r,t in [(1.2,.3),(2,.3),(1.6,.15),(1.6,.5)]]
            labels.append(dict(eid=e['eid'],**g))
        if gt_only:
            continue
        tree=cKDTree(np.vstack([p[-1] for p in m['paths'] if p[1] or p[2]]))
        for seed,y in enumerate(predicted(uid,x)):
            dense=interpolate(y)
            for e in edges:
                ids=e['pair']
                g=label(dense[ids],np.ones((2,17),bool),e['point'])
                q=quality(dense,ids,tree)
                results.append(dict(eid=e['eid'],seed=seed,**g,**q))
    for name,rows in [('labels',labels),('cross_audit',misses),('scores',results)]:
        if rows:
            (DEST/(name+'.json')).write_text(json.dumps(rows))
    print('truth',Counter(g['label'] for g in labels),'recall',sum(a['hit'] for a in misses),len(misses))
    print('pred',Counter(g['label'] for g in results))


if __name__=='__main__':
    import sys
    run('--gt-only' in sys.argv)
