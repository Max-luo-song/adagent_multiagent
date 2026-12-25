"""Sample nonoverlapping nuPlan windows from trips absent from the first diagnostic."""
import json
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from maps import connect,extract,D
from candidates import SCALE,BIAS

def inventory():
    used={r['trip'] for r in json.loads((D.parent/'v1/manifest.json').read_text())['samples']}
    trips=defaultdict(list)
    for r in json.loads(Path('artifacts/nuplan_evaluation/validation_inventory.json').read_text())['records']:
        if r['trip'] not in used:
            trips[r['trip']].append(r)
    counts=Counter()
    for trip,rows in sorted(trips.items()):
        # Longest segment per trip by the dataset's segment timestamps.
        def duration(r):
            a,b=map(int,r['log_name'].split('_')[-2:])
            return b-a
        row=max(rows,key=duration)
        split=['dev','holdout'][counts[row['city']]%2]
        counts[row['city']]+=1
        yield dict(row,split=split,map_name='us-nv-las-vegas-strip' if row['city']=='las_vegas' else row['city'])


def anchors(db):
    frames=db.execute("select token,timestamp from lidar_pc order by timestamp").fetchall()
    index={token:i for i,(token,_) in enumerate(frames)}
    tagged=defaultdict(list)
    for token,tag in db.execute("select lidar_pc_token,type from scenario_tag"):
        if any(t in tag for t in ['intersection','changing_lane','merge','cut_in','turn']):
            tagged[index[token]].append(tag)
    pool=[]
    for i in range(50,len(frames)-170,10):
        tags=sorted(set(tagged[i+dt][k] for dt in range(20,81,10) for k in range(len(tagged.get(i+dt,[])))))
        weight=sum(4 if any(t in z for t in ('changing_lane','merge','cut_in','turn')) else 1 for z in tags)
        pool.append((-weight,i,tags))
    chosen=[]
    for _,i,tags in sorted(pool):
        if all(abs(frames[i][1]-t)>10500000 for t in chosen):
            times=[frames[i+d][1] for d in range(-40,161,10)]
            if max(abs(t-times[4]-500000*(k-4)) for k,t in enumerate(times))>50000:
                continue
            chosen.append(frames[i][1])
            yield frames[i-40:i+161:10],tags
            if len(chosen)>=8:
                break


def raw(db,frames):
    tracks=defaultdict(dict)
    for t,(token,stamp) in enumerate(frames):
        x,y,w,i,j,k,vx,vy=db.execute("""select x,y,qw,qx,qy,qz,vx,vy from ego_pose e
        join lidar_pc p on e.token=p.ego_pose_token where p.token=?""",(token,)).fetchone()
        h=np.arctan2(2*(w*k+i*j),1-2*(j*j+k*k))
        tracks['ego'][t]=[x,y,h,vx,vy,5.176,2.297]
        if t==4:
            origin=np.array([x,y])
            theta=h
        rows=db.execute("""select hex(b.track_token),b.x,b.y,b.yaw,b.vx,b.vy,b.length,b.width
         from lidar_box b join track tr on tr.token=b.track_token join category c on c.token=tr.category_token
         where b.lidar_pc_token=? and c.name='vehicle'""",(token,))
        for name,*values in rows:
            tracks[name][t]=values
    R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    def distance(name):
        return np.linalg.norm(tracks[name][4][:2]-origin)
    names=sorted([n for n,a in tracks.items() if all(t in a for t in range(5)) and distance(n)<100],
                 key=lambda n:(n!='ego',distance(n),n))[:64]
    x=np.zeros((len(names),21,8))
    ok=np.zeros((len(names),21),bool)
    for i,n in enumerate(names):
        for t,(a,b,h,vx,vy,l,w) in tracks[n].items():
            x[i,t]=[*(([a,b]-origin)@R),np.cos(h-theta),np.sin(h-theta),*([vx,vy]@R),l,w]
            ok[i,t]=True
    x=(x-BIAS)/SCALE
    hist=x[:,:5].copy()
    hist[:,1:,4:6]=np.diff(hist[:,:,:2],axis=1)*52
    assert np.isfinite(hist).all()
    return names,dict(history=hist,truth=x,ok=ok)


def main():
    assert D.name!='v1'
    D.mkdir(exist_ok=True,parents=True)
    rows=[]
    for log in inventory():
        db=connect(log['database'])
        for frames,tags in anchors(db):
            uid=len(rows)
            s=dict(log,uid=uid,token=frames[4][0].hex(),timestamp_us=frames[4][1],
                   frame_times=[t for _,t in frames],tags=tags)
            path=D/f'{uid:03d}.npz'
            meta=D/f'map_{uid:03d}.json'
            if not meta.exists():
                ids,arr=raw(db,frames)
                np.savez(path,**arr)
                m=extract(s)
                assert m['ids']==ids
                meta.write_text(json.dumps(dict(m,token=s['token'])))
            else:
                assert json.loads(meta.read_text())['token']==s['token']
            rows.append(s)
        print(len(rows),log['city'],log['trip'])
    (D/'manifest.json').write_text(json.dumps(dict(samples=rows),indent=2))

if __name__=='__main__':
    main()
