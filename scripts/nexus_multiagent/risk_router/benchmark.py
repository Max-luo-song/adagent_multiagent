"""Evaluate all branches before filtering; retain rejected examples for audit."""
import numpy as np
from dataset import read,save,TEST,SEEDS,held_scene,OUT
from guided import MODES
from selection import A,natural,valid,mask,MARGIN,IDS
from experiment import T,DT,clearance
from rolling import rollout

POLICIES=('default','alternate')


def alternate(traffic):
    """Independent trajectory lattice, different costs, horizon and lane change duration."""
    ego=np.zeros((81,4))
    ego[:21,0]=10*T[:21]
    ego[:21,3]=10.
    side=elapsed=last=0.
    actions=[]
    h=T[1:51]
    for t in range(20,80,10):
        o=traffic[:,t]
        pred=np.repeat(o[:,None],len(h),axis=1)
        pred[:,:,0]+=o[:,3,None]*h
        pred[0,:,1]=np.maximum(0.,o[0,1]+h*o[0,3]*np.tan(o[0,2]))
        pred[0,pred[0,:,1]==0.,2]=0.
        lanes=[side] if side else [0.,3.6,-3.6]
        acc=np.tile([0.,-.6,.6,-1.2,1.2,-1.8,-2.4,-3.,-4.],len(lanes))
        lat=np.repeat(lanes,9)
        x,_,_,v=ego[t]
        vel=np.maximum(0.,v+acc[:,None]*h)
        dx=np.cumsum((np.column_stack([np.full(len(vel),v),vel[:,:-1]])+vel)*DT/2,axis=1)
        u=np.minimum(1.,(h+elapsed)/3.1)
        y=lat[:,None]*u**3*(10-15*u+6*u*u)
        vy=lat[:,None]*30*u*u*(1-u)**2/3.1
        cand=np.stack([x+dx,y,np.arctan2(vy,vel),vel],axis=-1)
        gaps=clearance(cand[:,None],pred).min(axis=1)
        cost=.4*acc**2+.25*abs(acc-last)+.2*abs(vel[:,-1]-10)+.55*(lat!=0)
        cost+=.45*np.maximum(0,1.5-gaps)**2+100*np.maximum(0,.5-gaps)
        idx=cost.argmin()
        last=float(acc[idx])
        side=float(lat[idx])
        if side:elapsed+=.5
        ego[t+1:t+11]=cand[idx,:10]
        actions.append([side,last])
    return ego,actions


def response(traffic,policy):
    if policy=='default':
        d=rollout(traffic,.5)
        return np.asarray(d['ego']),d['actions']
    return alternate(traffic)


def observe(bg,ego,actions):
    gaps=clearance(np.concatenate([A[None],bg]),ego)
    # A navigable trajectory alone does not establish safe execution by this policy.
    return dict(side=float(actions[-1][0]),gap=float(gaps.min()),who='ABCDF'[gaps.argmin()],
                peak=float(max(-x[1] for x in actions)),support=float(gaps[1:].min()))


def analyze(sample):
    return dict(valid=valid(sample),count=int(mask(sample,1).sum()))


def run(rows,results):
    logs=[]
    for b,(raw,out) in enumerate(zip(rows,results)):
        f=held_scene(raw['layout'])[0][-1]
        for n in range(4):
            rec=dict(layout=raw['layout'],seed=raw['seed'],draw=n)
            for mode in MODES:
                d=out['preds'][mode][n]
                assert d['hash']==raw['base'][n]['hash']
                plan=out['plans'].get('cal' if mode in ('one','two') else mode,[None]*4)[n]
                bg=natural(f,d)
                r=analyze(bg)
                r['ids']=plan['ids'] if plan else []
                if mode=='one':r['ids']=r['ids'][:1]
                if mode=='two':r['ids']=r['ids'][1:]
                if plan:
                    target=out['plans']['timed' if mode in ('cal','one','two') else mode][n]
                    r['mae']=float(np.mean([np.abs(bg[IDS.index(k),1:,3]-np.array(target['targets'][j])[1:,3]).mean()
                                for j,k in enumerate(plan['ids']) if k in r['ids']]))
                traffic=np.concatenate([A[None],bg])
                for policy in POLICIES:
                    ego,acts=response(traffic,policy)
                    r[policy]=observe(bg,ego,acts)
                # Diagnostic for confounding by background-only interactions.
                no_a=traffic.copy()
                no_a[0,:,0]+=1000
                neg,acts=response(no_a,'default')
                r['no_a']=float(acts[-1][0])
                r['pass']=bool(r['valid'] and r['count']>0 and r['default']['gap']>=MARGIN and r['no_a']==0.)
                rec[mode]=r
            logs.append(rec)
    return logs


def metrics(rows,mode,policy):
    def clean(m):
        return m['valid'] and m['count'] and m[policy]['gap']>=MARGIN
    changed=[r[mode][policy]['side']!=r['base'][policy]['side'] for r in rows]
    safe=[bool(clean(r['base']) and clean(r[mode]) and not r[mode]['no_a']) for r in rows]
    return dict(n=len(rows),changed=sum(changed),paired_clean=sum(safe),
                clean_change=sum(a and b for a,b in zip(safe,changed)),
                contact=sum(r[mode][policy]['gap']<0 for r in rows),
                low=sum(r[mode][policy]['gap']<MARGIN for r in rows),
                invalid=sum(not r[mode]['valid'] or not r[mode]['count'] for r in rows),
                accepted=sum(r[mode]['pass'] for r in rows),
                accepted_contact=sum(r[mode]['pass'] and r[mode][policy]['gap']<0 for r in rows),
                no_a=sum(r[mode]['no_a']!=0 for r in rows),
                count=float(np.mean([r[mode]['count'] for r in rows])),
                mae=float(np.mean([r[mode].get('mae',0.) for r in rows])))


if __name__=='__main__':
    rows,results=read('held'),read('results')
    assert len(rows)==len(results)==len(TEST)*len(SEEDS)
    logs=run(rows,results)
    save('scores',logs)
    full={p:{m:metrics(logs,m,p) for m in MODES} for p in POLICIES}
    save('summary',full)
    for p in POLICIES:
        for m in MODES:print(p,m,full[p][m])
