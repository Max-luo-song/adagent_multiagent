"""Only current and past observations are accepted by the candidate builder."""
import json
from collections import defaultdict
from itertools import combinations, product
import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import substring
from maps import D

SCALE=np.array([104,104,1,1,4,4,5,1.6])
BIAS=np.array([0,0,0,0,0,0,4.5,2])


def decode(x):
    a=x*SCALE+BIAS
    # nuPlan ego positions refer to the rear axle.
    a[...,0,:,:2]+=1.461*a[...,0,:,2:4]
    return a


def tangent(line,t):
    delta=np.array(line.interpolate(t+.4).coords[0])-line.interpolate(max(0,t-.4)).coords[0]
    return delta/max(1e-8,np.linalg.norm(delta))


def deduplicate(coords):
    return [a for i,a in enumerate(coords) if i==0 or a!=coords[i-1]]


def topology(paths):
    lines={}
    outgoing=defaultdict(list)
    for fid,lane,conn,src,dst,xy in paths:
        if not (lane or conn):
            continue
        key=f'L{lane}' if lane else f'C{conn}'
        xy=deduplicate(xy)
        if len(xy)<2:
            continue
        line=LineString(xy)
        if line.length<.2:
            continue
        lines[key]=line
        if conn:
            outgoing[f'L{src}'].append(key)
            outgoing[key].append(f'L{dst}')
    return lines,outgoing


def routes(x,lines,outgoing):
    p=Point(x[:2])
    match=[]
    for (key,line),d in zip(lines.items(),shapely.distance(list(lines.values()),p)):
        if d>2.25:
            continue
        t=line.project(p)
        align=tangent(line,t)@x[2:4]
        if align>.78:
            match.append((d+4*(1-align),key,t))
    if not match:
        return []
    _,key,t=min(match)
    result=[]
    def extend(keys,coords,length):
        choices=[k for k in sorted(outgoing[keys[-1]]) if k in lines and k not in keys
                 and np.linalg.norm(np.subtract(coords[-1],lines[k].coords[0]))<2]
        if length>=90 or len(keys)>=6 or not choices:
            if length>4:
                result.append((keys,LineString(deduplicate(coords))))
            return
        for k in choices:
            extend(keys+[k],coords+list(lines[k].coords),length+lines[k].length)
    extend([key],list(substring(lines[key],t,lines[key].length).coords),lines[key].length-t)
    return result[:8]


def window(d,v):
    # Reachability heuristic for the front bumper, +2 / -3 m/s^2, 20 m/s soft speed ceiling.
    cap=max(20,v)
    t=(cap-v)/2
    earliest=(np.sqrt(v*v+4*d)-v)/2
    if earliest>t:
        earliest=t+(d-v*t-t*t)/cap
    latest=8 if v*v<6*d else min(8,(v-np.sqrt(max(0,v*v-6*d)))/3)
    return [round(float(earliest),3),round(float(latest),3)]


def proposals(a,b,lines):
    (ka,la),(kb,lb)=a,b
    if ka[0]==kb[0]:
        return
    shared=next((k for k in ka if k in kb),None)
    if shared and shared not in (ka[0],kb[0]):
        yield 'merge',Point(lines[shared].coords[0])
    inter=la.intersection(lb)
    for p in getattr(inter,'geoms',[inter]):
        if p.is_empty or p.geom_type!='Point':
            continue
        if abs(tangent(la,la.project(p))@tangent(lb,lb.project(p)))<.85:
            yield 'cross',p


def cutin(x,y,route):
    # Potential entry into the other vehicle's lane, based on observed lateral drift.
    line=route[1]
    p=Point(x[:2])
    t=line.project(p)
    u=tangent(line,t)
    offset=np.array(line.interpolate(t).coords[0])-x[:2]
    lat=np.array([-u[1],u[0]])
    gap=offset@lat
    drift=x[4:6]@lat
    if 2.1<abs(gap)<5 and u@x[2:4]>.89 and gap*drift>0 and abs(drift)>.35 and abs(offset@u)<16:
        r=(x[:2]-y[:2])@u+(x[4:6]@u)*min(4,abs(gap/drift))
        if 5<r<line.length:
            yield 'cutin',line.interpolate(r)


def build(history,meta,expanded=False,refine=False):
    assert history.shape[1]==5
    now=decode(history)[:,-1]
    lines,out=topology(meta['paths'])
    speed=np.maximum(0,(now[:,4:6]*now[:,2:4]).sum(-1))
    ids=meta['ids']
    paths={i:routes(x,lines,out) for i,x in enumerate(now)
           if ids[i] and np.linalg.norm(x[:2])<75 and (expanded or refine or speed[i]>.25)}
    events=[]
    for i,j in combinations(sorted(paths,key=lambda k:ids[k]),2):
        x,y=now[i],now[j]
        if np.linalg.norm(x[:2]-y[:2])>95:
            continue
        slow=min(speed[i],speed[j])<=.25
        if slow and max(speed[i],speed[j])<.4:
            continue
        if refine and slow and (max(np.linalg.norm(x[:2]),np.linalg.norm(y[:2]))>50 or
                abs(x[2:4]@y[2:4])>.9):
            continue
        best={}
        for a,b in product(paths[i],paths[j]):
            edits=[] if slow else [*cutin(x,y,b),*cutin(y,x,a)]
            for kind,p in [*proposals(a,b,lines),*edits]:
                if slow and kind!='cross':
                    continue
                ds=[l.project(p) for l in [a[1],b[1]]]
                if kind=='cutin':
                    ds=[Point(z[:2]).distance(p) for z in [x,y]]
                dist=np.array(ds)-now[[i,j],6]/2-1.6
                if min(dist)<.5 or max(ds)>85:
                    continue
                windows=[window(d,v) for d,v in zip(dist,speed[[i,j]])]
                if max(w[0] for w in windows)>7.5:
                    continue
                eta=dist/np.maximum(speed[[i,j]],2)
                if refine and slow and max(ds)>32:
                    continue
                if (expanded or (refine and slow)) and kind=='cross':
                    eta=2*dist/(speed[[i,j]]+np.sqrt(speed[[i,j]]**2+2*dist))
                if max(eta)>11 or abs(eta[0]-eta[1])>6:
                    continue
                ab,ba=[windows[r][0]+.6<windows[1-r][1] for r in (0,1)]
                group='both' if ab and ba else 'one' if ab or ba else 'unclear'
                score=abs(eta[0]-eta[1])+.2*max(eta)
                key=(kind,round(p.x/5),round(p.y/5)) if expanded and kind=='cross' else kind
                if key not in best or score<best[key][0]:
                    best[key]=(score,dict(pair=[i,j],ids=[ids[i],ids[j]],kind=kind,
                        point=[p.x,p.y],routes=[a[0],b[0]],windows=windows,group=group,
                        reason='observed lateral drift' if kind=='cutin' else 'directed paths '+kind))
        for score,edge in best.values():
            if refine:
                edge.update(slow=bool(slow),distance_score=float(score))
            events.append(edge)
    if refine:
        active=[e for e in events if not e['slow']]
        stopped=sorted((e for e in events if e['slow']),key=lambda e:e['distance_score'])
        return active+stopped[:6]
    return events


if __name__=='__main__':
    from collections import Counter
    import sys
    expanded="--expanded" in sys.argv
    samples=json.loads((D/'manifest.json').read_text())['samples']
    events=[]
    for s in samples:
        u=s['uid']
        meta=json.loads((D/f'map_{u:03d}.json').read_text())
        h=np.load(D/f'{u:03d}.npz')['history']
        edges=build(h,meta,expanded)
        for e in edges:
            e.update(uid=u,split=s['split'],eid=len(events))
            events.append(e)
        if u%32==0:
            print(u,Counter(e['kind'] for e in events))
    (D/('expanded.json' if expanded else 'edges.json')).write_text(json.dumps(events))
    print(len(events),len(set(e['uid'] for e in events)))
