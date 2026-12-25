"""Offline event discovery on previously unused log segments. Never used for inference."""
import json
from collections import defaultdict,Counter
import numpy as np
import shapely
from maps import connect,D

def logs():
    previous=json.loads((D.parent/'v2/manifest.json').read_text())['samples']
    by={s['trip']:s for s in previous}
    inv=json.loads((D.parents[1]/'nuplan_evaluation/validation_inventory.json').read_text())['records']
    def bounds(s):
        return tuple(map(int,s['log_name'].split('_')[-2:]))
    for trip,s in sorted(by.items()):
        l,h=bounds(s)
        pool=[r for r in inv if r['trip']==trip and (bounds(r)[1]<=l or bounds(r)[0]>=h)]
        if pool:
            yield dict(max(pool,key=lambda r:bounds(r)[1]-bounds(r)[0]),split=s['split'],map_name=s['map_name'])


def scan(s):
    db=connect(s['database'])
    frames=db.execute("select token,timestamp from lidar_pc order by timestamp").fetchall()[::10][:481]
    tracks=defaultdict(dict)
    for t,(token,_) in enumerate(frames):
        x,y,w,i,j,k=db.execute("""select x,y,qw,qx,qy,qz from ego_pose e
          join lidar_pc p on e.token=p.ego_pose_token where p.token=?""",(token,)).fetchone()
        h=np.arctan2(2*(w*k+i*j),1-2*(j*j+k*k))
        tracks['ego'][t]=(x+1.461*np.cos(h),y+1.461*np.sin(h))
        for n,a,b in db.execute("""select hex(b.track_token),b.x,b.y from lidar_box b
          join track tr on tr.token=b.track_token join category c on c.token=tr.category_token
          where b.lidar_pc_token=? and c.name='vehicle'""",(token,)):
            tracks[n][t]=(a,b)
    # Index individual half-second movements to find actual crossings between distinct tracks.
    segments=[]
    for n,track in tracks.items():
        for t,(x,y) in track.items():
            if t+1 in track:
                a,b=track[t+1]
                if .45**2<(a-x)**2+(b-y)**2<14**2:
                    segments.append((n,t,[(x,y),(a,b)]))
    if not segments:
        return [],len(frames)
    xy=np.array([r[2] for r in segments])
    lines=shapely.linestrings(xy)
    pairs=shapely.STRtree(lines).query(lines,predicate='crosses').T
    hits=[]
    for i,j in pairs:
        if i>=j:
            continue
        a,t,_=segments[i]
        b,u,_=segments[j]
        if a==b or not 2<=abs(t-u)<=10:
            continue
        v=xy[[i,j],1]-xy[[i,j],0]
        v/=np.linalg.norm(v,axis=1,keepdims=True)
        if abs(v[0]@v[1])>.85:
            continue
        p=lines[i].intersection(lines[j])
        if p.geom_type!='Point':
            continue
        first,last=sorted((t,u))
        possible=[]
        for lead in (7,6,8,5,4,3):
            anchor=first-lead
            if anchor<4 or anchor+16>=len(frames) or last+2>anchor+16:
                continue
            if not all(k in tracks[n] for n in (a,b) for k in range(anchor-4,last+3)):
                continue
            possible.append(anchor)
        if possible:
            hits.append(dict(ids=sorted([a,b]),times=[t,u],world=[p.x,p.y],anchors=possible))
    hits.sort(key=lambda r:(abs(r['times'][0]-r['times'][1]),min(r['times'])))
    seen=set()
    out=[]
    for r in hits:
        key=tuple(r['ids'])
        if key in seen:
            continue
        out.append(r)
        seen.add(key)
    return out,len(frames)


if __name__=='__main__':
    root=D/'scan'
    root.mkdir(parents=True,exist_ok=True)
    for k,s in enumerate(logs()):
        path=root/(s['log_name']+'.json')
        if not path.exists():
            hits,n=scan(s)
            path.write_text(json.dumps(dict(s,events=hits,frames=n)))
        print(k,s['city'],len(json.loads(path.read_text())['events']))
