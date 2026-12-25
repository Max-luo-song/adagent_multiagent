"""Predict intersection locations from multiple directed lane hypotheses, history only."""
import numpy as np
import shapely
from shapely.geometry import LineString,Point
from shapely.ops import substring
from candidates import decode,tangent,deduplicate,topology,window
from itertools import combinations,product
from evaluate import overlap


def branches(state,lines,out):
    p=Point(state[:2])
    candidates=[]
    for (key,line),d in zip(lines.items(),shapely.distance(list(lines.values()),p)):
        if d>2.5:
            continue
        t=line.project(p)
        align=tangent(line,t)@state[2:4]
        if align>.72 and line.length-t>.1:
            candidates.append((float(d+4*(1-align)),key,t))
    paths=[]
    def extend(keys,coords,length,cost):
        nxt=[i for i in sorted(out[keys[-1]]) if i in lines and i not in keys
             and np.linalg.norm(np.subtract(coords[-1],lines[i].coords[0]))<1.5]
        if length>75 or len(keys)>=5 or not nxt:
            if length>5:
                paths.append((cost,keys,LineString(deduplicate(coords))))
            return
        for i in nxt:
            extend(keys+[i],coords+list(lines[i].coords),length+lines[i].length,cost)
    for score,key,t in sorted(candidates)[:3]:
        line=lines[key]
        extend([key],list(substring(line,t,line.length).coords),line.length-t,score)
    return paths[:18]


def propose(h,meta):
    assert h.shape[1]==5
    x=decode(h)[:,-1]
    lines,out=topology(meta['paths'])
    speed=np.maximum(0,(x[:,2:4]*x[:,4:6]).sum(1))
    ids=meta['ids']
    paths={i:branches(z,lines,out) for i,z in enumerate(x) if ids[i] and np.linalg.norm(z[:2])<80}
    events=[]
    for i,j in combinations(sorted(paths,key=lambda i:ids[i]),2):
        if np.linalg.norm(x[i,:2]-x[j,:2])>90:
            continue
        proposals=[]
        for a,b in product(paths[i],paths[j]):
            ca,ka,la=a
            cb,kb,lb=b
            if ka[0]==kb[0] or not la.intersects(lb):
                continue
            g=la.intersection(lb)
            for p in getattr(g,'geoms',[g]):
                if p.is_empty or p.geom_type!='Point':
                    continue
                sa,sb=la.project(p),lb.project(p)
                if min(sa,sb)<4 or max(sa,sb)>80 or min(la.length-sa,lb.length-sb)<3:
                    continue
                if abs(tangent(la,sa)@tangent(lb,sb))>.87:
                    continue
                distances=np.array([sa,sb])
                front=distances-x[[i,j],6]/2-1.6
                speeds=speed[[i,j]]
                if min(front)<.2 or max(window(d,v)[0] for d,v in zip(front,speeds))>7.5:
                    continue
                eta=2*distances/(speeds+np.sqrt(speeds**2+2*distances))
                score=ca+cb+.25*abs(eta[0]-eta[1])+.15*max(eta)
                proposals.append(dict(ids=[ids[i],ids[j]],pair=[i,j],point=[p.x,p.y],kind='cross',
                    routes=[ka,kb],distances=[sa,sb],score=float(score),lines=[la,lb]))
        keep=[]
        for e in sorted(proposals,key=lambda e:e['score']):
            if all(np.linalg.norm(np.subtract(e['point'],k['point']))>2 for k in keep):
                keep.append(e)
            if len(keep)==3:
                break
        events.extend(keep)
    return sorted(events,key=lambda e:e['score'])


def profiles(line,state,dist):
    """Roll constant acceleration along a directed centerline, smoothly remove map offset."""
    v=max(0,state[2:4]@state[4:6])
    t=np.arange(161)*.05
    out=[]
    for a in sorted(np.arange(-3,2.01,.25),key=abs):
        speed=v+a*t
        if speed.min()<0 or speed.max()>max(20,v)+.01:
            continue
        s=v*t+.5*a*t*t
        gap=state[6]/2+1.6
        if s[-1]<dist+gap or s[-1]>line.length or dist<=gap:
            continue
        xy=shapely.get_coordinates(shapely.line_interpolate_point(line,s))
        xy+=(state[:2]-xy[0])*np.maximum(0,1-s[:,None]/max(4,min(12,dist)))
        u=np.gradient(xy,axis=0)
        u/=np.maximum(1e-9,np.linalg.norm(u,axis=1,keepdims=True))
        z=np.tile(state,(len(t),1))
        z[:,:4]=np.column_stack((xy,u))
        z[:,4:6]=u*speed[:,None]
        if state[2:4]@u[0]<.94:
            continue
        # Reject tight turns requiring large lateral acceleration at the sampled speed.
        acc=np.linalg.norm(np.diff(z[:,4:6],axis=0),axis=1)/.05
        if np.max(np.convolve(acc,np.ones(10)/10,mode='valid'))>5:
            continue
        out.append((dict(a=float(a),enter=float(t[np.argmax(s>=dist-gap)]),
                         exit=float(t[np.argmax(s>=dist+gap)])),z))
    return out


def witnesses(h,e):
    states=decode(h)[e['pair'],-1]
    pool=[profiles(l,z,d) for l,z,d in zip(e['lines'],states,e['distances'])]
    result=[None,None]
    for (a,x),(b,y) in sorted(product(*pool),key=lambda pair:sum(abs(p[0]['a']) for p in pair)):
        i=0 if a['exit']+.4<=b['enter'] else 1 if b['exit']+.4<=a['enter'] else None
        if i is None or result[i] or overlap(x,y).any():
            continue
        result[i]=dict(profiles=[a,b],xy=np.stack([x[::5,:2],y[::5,:2]]).round(2).tolist())
        if all(result):
            break
    return result
