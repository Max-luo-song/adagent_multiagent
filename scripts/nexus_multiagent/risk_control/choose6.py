"""Risk-conditioned plan search without future simulator labels."""
from functools import lru_cache
import numpy as np
from lab6 import SCALE,OUT,IDS
from features6 import trajectory,anchor,command,descriptor


@lru_cache(None)
def weights():
    return dict(np.load(OUT/'critic.npz'))


def predict(x):
    w=weights()
    z=(x-w['mean'])/w['std']
    for j in ('0','2','4'):
        z=z@w[j+'.weight'].T+w[j+'.bias']
        if j!='4':z=z/(1+np.exp(-np.clip(z,-60,60)))
    return z


def alternatives(frame,d,plans,r):
    if not np.isfinite(r) or not 0<=r<=1:raise ValueError('risk must be in [0, 1]')
    raw=trajectory(d)
    base=anchor(raw)
    options=[]
    desc=[]
    seen=set()
    for mode,plan in plans.items():
        if plan is None:continue
        dest=command(raw,plan,'both')
        i,j=[IDS.index(k) for k in plan['ids']]
        for a,b in [(1,1),(1,0),(0,1),(1,.5),(.5,1)]:
            for level in (1.,.25,.5,.75,1.25,1.5,2.,3.,4.):
                w=np.minimum(1.,np.array([a,b])*level*r)
                sig=(mode,*w)
                if sig in seen:continue
                seen.add(sig)
                target=base.copy()
                for slot,f in zip((i,j),w):
                    target[slot]+=f*(dest[slot]-base[slot])
                desc.append(descriptor(frame,raw,target))
                options.append(dict(mode=mode,ids=plan['ids'],strength=w.tolist()))
    if not options:raise ValueError('no feasible reference')
    estimates=predict(np.stack(desc))
    logits=estimates[:,1:4]
    probs=np.exp(logits-logits.max(1,keepdims=True))
    probs/=probs.sum(1,keepdims=True)
    bad=1/(1+np.exp(-np.clip(estimates[:,4],-50,50)))
    # The absolute risk estimate has a natural zero reference.
    reduction=estimates[:,0]-predict(descriptor(frame,raw,base)[None])[0,0]
    penalty=np.abs(reduction-SCALE*r)+.018*bad
    for i,opt in enumerate(options):
        opt.update(pred=float(reduction[i]),bad=float(bad[i]),prob=probs[i].tolist(),cost=float(penalty[i]))
    return options


def choose_group(frame,draws,plans,r):
    pools=[alternatives(frame,d,p,r) for d,p in zip(draws,plans)]
    manual=[pool[0] for pool in pools]
    assert all(o['mode']=='cal' and o['strength']==[r,r] for o in manual)
    learned=[min(pool,key=lambda o:o['cost']) for pool in pools]
    # Joint batch assignment via beam search. Trade at most .05 extra predicted error
    # per draw for different response modes and distinct actor interventions.
    beam=[(0.,[])]
    for pool,best in zip(pools,learned):
        viable=[o for o in pool if abs(o['pred']-SCALE*r)<=abs(best['pred']-SCALE*r)+.05 and
                o['bad']<=max(.5,best['bad']+.1)]
        # Keep the most accurate representative of each role/response pattern.
        unique={}
        for o in sorted(viable,key=lambda o:o['cost']):
            identity=tuple(sorted(k for k,w in zip(o['ids'],o['strength']) if w))
            key=(identity,int(np.argmax(o['prob'])),o['mode'])
            unique.setdefault(key,o)
        children=[]
        for loss,prev in beam:
            for o in unique.values():
                v=np.array(o['prob'])
                def vector(opt):
                    return np.array([dict(zip(opt['ids'],opt['strength'])).get(k,0.) for k in IDS])
                distances=[np.linalg.norm(vector(o)-vector(u)) for u in prev]
                repeated=sum(v@np.array(u['prob']) for u in prev)
                children.append((loss+o['cost']+.045*repeated+.012*sum(np.exp(-4*np.array(distances))),prev+[o]))
        beam=sorted(children,key=lambda x:x[0])[:20]
    return dict(manual=manual,learned=learned,diverse=beam[0][1])
