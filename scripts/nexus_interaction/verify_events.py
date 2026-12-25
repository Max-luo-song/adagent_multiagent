"""Retrospective geometry and independent trajectory-crossing audit."""
import json
from collections import Counter,defaultdict
import numpy as np
from shapely.geometry import LineString
from evaluate import D,data,recall,interpolate,label,overlap


def verify(e,dense,ok):
    p=np.array(e['point'])
    g=label(dense,ok,p)
    if g['reason']!='ordered':
        return dict(g,status='undetermined' if g['label']=='UNKNOWN' else 'bypass')
    times=[]
    for z,(a,b) in zip(dense,g['times']):
        lo,hi=round(a*20),round(b*20)
        t=lo+np.linalg.norm(z[lo:hi,:2]-p,axis=-1).argmin()
        times.append(int(t))
    state=dense[[0,1],times]
    error=np.linalg.norm(state[:,:2]-p,axis=-1)
    align=state[0,2:4]@state[1,2:4]
    g.update(center_error=error.round(3).tolist(),cosine=round(float(align),3))
    through=max(round(b*20) for _,b in g['times'])
    def reject(reason):
        return dict(g,status=reason)
    if max(error)>1.6:
        return reject('edge_contact')
    if ok[:,:int(np.ceil(through/10))+1].all() and overlap(*dense[:,:through+1]).any():
        return reject('overlap')
    if e['kind']=='cross':
        if abs(align)>.9:
            return reject('angle')
        lines=[LineString(z[round(a*20):round(b*20)+1,:2]) for z,(a,b) in zip(dense,g['times'])]
        if not lines[0].crosses(lines[1]):
            return reject('no_crossing')
    else:
        if align<.85:
            return reject('angle')
        # Compare lateral separation at matching spatial stations, not at the same time.
        u=state[:,2:4].mean(0)
        u/=np.linalg.norm(u)
        n=np.array([-u[1],u[0]])
        tracks=[]
        for k,z in enumerate(dense):
            bad=np.flatnonzero(~ok[k])
            stop=161 if not len(bad) else 10*(bad[0]-1)+1
            xy=z[:stop,:2]-p
            tracks.append((xy@u,xy@n))
        def gap(station):
            ys=[]
            for s,y in tracks:
                idx=np.flatnonzero((s[:-1]<=station)&(s[1:]>station))
                if len(idx)!=1:
                    return None
                j=idx[0]
                ys.append(y[j]+(y[j+1]-y[j])*(station-s[j])/(s[j+1]-s[j]))
            return round(float(abs(ys[1]-ys[0])),3)
        before,at,after=[gap(s) for s in (-5,0,4)]
        g.update(gap_before=before,gap_at=at,gap_after=after)
        if at is None or after is None:
            return reject('short_track')
        if max(at,after)>1.6:
            return reject('parallel')
        if e['kind']=='cutin' and (before is None or before<2 or before-after<1):
            return reject('no_convergence')
        if e['kind']=='merge' and e['routes'][0][0]==e['routes'][1][0]:
            return reject('shared_origin')
    return dict(g,status='supported')


def run():
    samples=json.loads((D/'manifest.json').read_text())['samples']
    by=defaultdict(list)
    for e in json.loads((D/'refined_edges.json').read_text()):
        by[e['uid']].append(e)
    result=[]
    audits=[]
    for s in samples:
        u=s['uid']
        x,ok,_=data(u)
        edges=by[u]
        for a in recall(u,x,ok,edges):
            old=any(not e['slow'] and e['kind']=='cross' and set(e['pair'])==set(a['pair'])
                    and np.linalg.norm(np.subtract(e['point'],a['point']))<5 for e in edges)
            audits.append(dict(a,original=old,split=s['split']))
        if edges:
            dense=interpolate(x)
            for e in edges:
                g=verify(e,dense[e['pair']],ok[e['pair']])
                result.append(dict(eid=e['eid'],**g))
    (D/'refined_labels.json').write_text(json.dumps(result,allow_nan=False))
    (D/'refined_recall.json').write_text(json.dumps(audits))
    for split in ['all']+sorted(set(s['split'] for s in samples)):
        pairs=[(e,result[e['eid']]) for edges in by.values() for e in edges
               if split in ('all',e['split'])]
        check=[a for a in audits if split in ('all',a['split'])]
        print(split,len(pairs),Counter(g['status'] for e,g in pairs),Counter((e['kind'],e['dual']) for e,g in pairs if g['status']=='supported'))
        print('cross',len(check),sum(a['original'] for a in check),sum(a['hit'] for a in check))

if __name__=='__main__':
    run()
