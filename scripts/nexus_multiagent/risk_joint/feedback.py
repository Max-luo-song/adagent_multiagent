"""One Hz Nexus replan, two Hz ego. Only past/executed observations enter features."""
import json,random
import numpy as np
from rank import OUT,IDS,MODES,scene,bank,load
from joint import Joint
from scenes import load_model
from selection import natural,A
from rolling import decide,DT,clearance,MARGIN

# Two prespecified draws per layout. Keep batch positions aligned across conditions.
SUBSET=[12*i+j for i in range(12) for j in (0,5)]


def infer(model,frames,roads,plans,mode,step,seed):
    from direct_worker import (torch,features,encode_scene_tensor,decode_scene_tensor,
                               FEATURE_STD,SceneTensor)
    meta=[]
    arrays=[]
    for hist in frames:
        x,u,m,v,keys,o,r,h,_=features(hist[-5:],roads)
        assert len(keys)==6 and np.allclose(r@r.T,np.eye(2))
        meta.append((keys,o,r))
        m[...,:2]/=2*np.asarray(FEATURE_STD[:2])
        x=encode_scene_tensor(x).astype('f')
        x[:,5:]=0
        x[u==0]=0
        arrays.append((x,u,m,v))
    with torch.inference_mode():
        sc=SceneTensor(**{k:torch.from_numpy(np.stack(v)).cuda() for k,v in zip(
            ('tensor','validity','road_graph','road_graph_validity'),zip(*arrays))})
        mask=torch.zeros_like(sc.tensor)
        mask[:,:,:5]=1
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        hook=Joint(mode,plans,meta,step)
        model.diffuser.anchor_refiner=hook
        try:
            y,_=model.diffuser.sample(scene_tensor=sc.tensor,valid_mask=sc.validity,
                 global_context=model.global_encoder(sc),z_t=None,keep_mask=mask,raw_map=model.extract_raw_map(sc))
        finally:
            model.diffuser.anchor_refiner=None
        assert hook.calls==32 and len(hook.trace)==21*len(hook.indices)
        vel=decode_scene_tensor(y)[:,:,5:7,4:6].cpu().numpy()
    return np.stack([np.linalg.norm(z[[keys.index(k) for k in IDS]]@r.T,axis=-1)
                     for z,(keys,o,r) in zip(vel,meta)])


def frame_at(t,cars,ego):
    states=np.concatenate([ego[None],A[None],cars])[:,t]
    return {k:[x,y,h,v,v*np.tan(h),4.7,1.9] for k,(x,y,h,v) in zip(['ego','A',*IDS],states)}


def advance(bg,t,goal):
    # Continue acceleration across replan boundaries; no instantaneous speed reset.
    init=bg[:,t,3].copy()
    acc=(init-bg[:,t-1,3])/DT
    for j in range(1,21):
        x,y,_,v=bg[:,t+j-1].T
        frac=(j-1)%10*.1+.1
        target=(init if j<=10 else goal[:,0])*(1-frac)+goal[:,int(j>10)]*frac
        acc=np.clip(np.clip((target-v)/.5,acc-3*DT,acc+3*DT),-3.5,2.5)
        next_v=np.maximum(0.,v+acc*DT)
        bg[:,t+j]=np.stack([x+(v+next_v)*DT/2,y,np.zeros(4),next_v],axis=1)


def run(model,rows,plans,mode,seed,roads):
    n=len(rows)
    cars=np.stack([natural(scene(r['layout'])[0][-1],r['draw']) for r in rows])
    cars[:,:,21:]=np.nan
    ego=np.zeros((n,81,4))
    ego[:,:21,0]=np.arange(21)*.5
    ego[:,:21,3]=10.
    hist=[scene(r['layout'])[0] for r in rows]
    states=[[0.,0.,0.] for _ in rows]
    logs=[[] for _ in rows]
    for t in (20,40,60):
        for h,b,e in zip(hist,cars,ego):
            h.extend([frame_at(i,b,e) for i in (t-10,t)])
        targets=infer(model,hist,roads,plans,mode,t,seed+t)
        probe=None
        if t==40 and mode=='both':
            # Paired diagnostic only: replace ego since first response with constant speed.
            alt=[[dict(f) for f in h] for h in hist]
            for h in alt:
                for j in (3,4):
                    h[4+j]['ego']=[5.*j,0.,0.,10.,0.,4.7,1.9]
            probe=infer(model,alt,roads,plans,mode,t,seed+t)
        for i,(b,e) in enumerate(zip(cars,ego)):
            advance(b,t,targets[i])
            decisions=[]
            side,elapsed,last=states[i]
            for j in (t,t+10):
                observed=np.vstack([A[j],b[:,j]])
                p,side,last,ok=decide(e[j],observed,side,elapsed,last)
                e[j+1:j+11]=p
                if side: elapsed+=.5
                decisions.append([side,last,ok])
            states[i]=[side,elapsed,last]
            logs[i].append(dict(t=t,decisions=decisions,targets=targets[i].tolist(),
                         probe=None if probe is None else probe[i].tolist()))
    return [dict(bg=b.tolist(),ego=e.tolist(),log=l) for b,e,l in zip(cars,ego,logs)]


if __name__=='__main__':
    model=load_model()
    ranks=load('rank')
    pred=load('pred')
    raw=bank()
    roads=scene(0)[1]
    for g in range(0,len(SUBSET),4):
        ids=SUBSET[g:g+4]
        plans=[ranks[i] for i in ids]
        output={'ids':ids}
        for mode in MODES:
            rows=[dict(layout=raw[i//4]['layout'],draw=pred[i//4][mode][i%4]) for i in ids]
            output[mode]=run(model,rows,plans,mode,90500+100*g,roads)
            print(g,mode,flush=True)
        (OUT/f'feedback_{g}.json').write_text(json.dumps(output,allow_nan=False))
