"""Supplementary two-car feasibility search with braking, waiting and restart."""
import json
from collections import Counter
import numpy as np
import shapely
from maps import D
from candidates import decode
from evaluate import overlap,label,interpolate
from routes_v3 import propose

def schedules(v):
    t=np.arange(161)*.05
    # acceleration, change time, subsequent acceleration, cruise cap
    pars=[(a,8.,0.,20.) for a in np.arange(-3,2.01,.25)]
    pars.extend((a,d,b,cap) for a in (-3.,-2.,-1.,0.,1.,2.)
                for d in (1.,1.5,2.,2.5,3.,3.5,4.,4.5,5.)
                for b in (0.,1.,2.) for cap in (6.,12.))
    p=np.asarray(pars)
    change=p[:,1,None]
    cap=np.maximum(p[:,3,None],v)
    sp=np.clip(v+p[:,0,None]*np.minimum(t,change),0,cap)
    sp=np.clip(sp+p[:,2,None]*np.maximum(0,t-change),0,cap)
    d=np.zeros_like(sp)
    d[:,1:]=np.cumsum(.025*(sp[:,1:]+sp[:,:-1]),axis=1)
    return p,sp,d


def plans(line,state,dist):
    v=max(0,state[4:6]@state[2:4])
    p,sp,d=schedules(v)
    gap=state[6]/2+1.6
    if dist<=gap:
        return []
    keep=(d[:,-1]>dist+gap)&(d[:,-1]<=line.length)
    if not keep.any():
        return []
    d,sp,p=d[keep],sp[keep],p[keep]
    _,index=np.unique(d.round(4),axis=0,return_index=True)
    d,sp,p=d[index],sp[index],p[index]
    xy=shapely.get_coordinates(shapely.line_interpolate_point(line,d.ravel())).reshape(*d.shape,2)
    xy+=(state[:2]-xy[0,0])*np.maximum(0,1-d[:,:,None]/max(4,min(12,dist)))
    # Use local spatial tangents even when stopped.
    grid=np.arange(0,line.length+.2,.2).clip(max=line.length)
    base=shapely.get_coordinates(shapely.line_interpolate_point(line,grid))
    base+=(state[:2]-base[0])*np.maximum(0,1-grid[:,None]/max(4,min(12,dist)))
    u=np.gradient(base,axis=0)
    u/=np.maximum(1e-9,np.linalg.norm(u,axis=-1,keepdims=True))
    if state[2:4]@u[0]<.94:
        return []
    head=u[np.rint(d/.2).astype(int)]
    vel=head*sp[:,:,None]
    acc=np.linalg.norm(np.diff(vel,axis=1),axis=-1)/.05
    good=np.max(np.lib.stride_tricks.sliding_window_view(acc,10,axis=1).mean(-1),axis=1)<=5
    z=np.broadcast_to(state,(*d.shape,8)).copy()
    z[:,:,:2],z[:,:,2:4],z[:,:,4:6]=xy,head,vel
    z[:,0,2:4]=state[2:4]
    result=[]
    for i in np.flatnonzero(good):
        start=int(np.argmax(d[i]>=dist-gap))
        end=int(np.argmax(d[i]>=dist+gap))
        cost=float(np.mean(acc[i]**2)+.05*np.max(acc[i]))
        result.append((cost,start,end,p[i],z[i]))
    return result


def search(h,e):
    states=decode(h)[e['pair'],-1]
    pools=[plans(l,z,d) for l,z,d in zip(e['lines'],states,e['distances'])]
    answer=[]
    for i in (0,1):
        options=sorted((a[0]+b[0],j,k) for j,a in enumerate(pools[i]) for k,b in enumerate(pools[1-i])
                       if a[2]+8<=b[1])
        chosen=None
        for _,j,k in options:
            pair=[pools[i][j],pools[1-i][k]][::1-2*i]
            tracks=np.stack([r[-1] for r in pair])
            if overlap(*tracks).any():
                continue
            g=label(tracks,np.ones((2,17),bool),e['point'])
            times=g['times']
            if g['reason']!='ordered' or times[i][1]+.4>times[1-i][0]+1e-6:
                continue
            chosen=dict(schedules=[r[3].tolist() for r in pair],times=times,
                        xy=tracks[:,::5,:2].round(3).tolist(),
                        heading=np.arctan2(tracks[:,::5,3],tracks[:,::5,2]).round(4).tolist(),
                        replay=tracks)
            break
        answer.append(chosen)
    return answer


def main():
    out=[]
    for event in json.loads((D/'reverse.json').read_text()):
        for r in event['trials']:
            if r['status']!='accepted':
                continue
            u=r['uid']
            h=np.load(D/f'windows/{u:03d}.npz')['history']
            m=json.loads((D/f'windows/map_{u:03d}.json').read_text())
            subset=dict(m,ids=[n if n in event['ids'] else None for n in m['ids']])
            choices=propose(h,subset)
            e=next(a for a in choices if a['routes']==r['routes'] and a['point']==r['point'])
            answers=search(h,e)
            with np.load(D/f'windows/{u:03d}.npz') as src:
                other=np.delete(interpolate(decode(src['truth'][:,4:])),r['pair'],axis=0)
                valid=np.delete(src['ok'][:,4:],r['pair'],axis=0).astype(bool)
            visible=np.repeat(valid[:,1:]&valid[:,:-1],10,axis=1)
            visible=np.column_stack((visible,valid[:,-1]))
            visible[:,::10]=valid
            for ans in answers:
                if ans:
                    tracks=ans.pop('replay')
                    ans['third']=bool(any((overlap(z,other)&visible).any() for z in tracks))
                    xy=tracks[:,::10,:2]
                    ans['peak']=float(np.linalg.norm(np.diff(xy,n=2,axis=1)*4,axis=-1).max())
            out.append(dict(eid=event['eid'],uid=u,split=event['split'],dual=all(answers),plans=answers))
        print(event['eid'],len(out),sum(r['dual'] for r in out))
    (D/'yield.json').write_text(json.dumps(out,allow_nan=False))
    print(Counter(r['split'] for r in out if r['dual']))

if __name__=='__main__':
    main()
