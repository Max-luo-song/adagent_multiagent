"""Model-in-the-loop comparison. Calibrate target speed for the fixed downstream filter."""
import copy
import numpy as np
from dataset import read,save,held_scene,IDS,OUT
from router import choose
from selection import natural,A
from feedback import infer,advance,frame_at,decide

MODES=('base','old','ranked','timed','cal','one','two')


def compensate(plan):
    # Invert the unsaturated first order tracking law dv/dt=(command-v)/0.5.
    # Bound the correction, including when the jerk limiter is active.
    out=copy.deepcopy(plan)
    for path in out['targets']:
        p=np.asarray(path)
        target=p[:,3]+np.clip(.5*np.gradient(p[:,3],.05),-1.75,1.25)
        for j,v in enumerate(target):
            path[j][3]=float(np.clip(v,0.,15.))
    return out


def rank_batch(row,frame):
    ref=[choose(frame,d,False) for d in row['base']]
    timed=[choose(frame,d,True) for d in row['base']]
    return dict(old=row['rank'],ranked=ref,timed=timed,
                cal=[compensate(x) if x else None for x in timed])


def experiment(model,draw,rows):
    outputs=[]
    for i,row in enumerate(rows):
        hist,roads=held_scene(row['layout'])
        plans=rank_batch(row,hist[-1])
        preds={k:row[k] for k in ('base','old')}
        for mode in MODES[2:]:
            role=mode if mode in ('one','two') else 'both'
            selected=plans[mode if mode in plans else 'cal']
            if not any(selected):
                preds[mode]=row['base']
                continue
            fallback=next(x for x in selected if x)
            proposals=draw(model,hist,roads,row['seed'],[p or fallback for p in selected],role)
            assert all(a['hash']==b['hash'] for a,b in zip(row['base'],proposals))
            preds[mode]=[a if p else b for a,b,p in zip(proposals,row['base'],selected)]
        outputs.append(dict(plans=plans,preds=preds))
        print('guided',i,flush=True)
        if (i+1)%4==0: save('results',outputs)
    return outputs


def rolling(model,raw,outputs):
    # First draw at seed 1231 for all 12 layouts. Equal noise by step and batch position.
    rows=[]
    for first in range(0,len(raw),8):
        ids=list(range(first,first+8,2))
        assert all(raw[i]['seed']==1231 for i in ids)
        roads=held_scene(0)[1]
        out=dict(indices=ids)
        for mode in ('base','old','timed','cal'):
            hist=[held_scene(raw[i]['layout'])[0] for i in ids]
            plans=[outputs[i]['plans']['old' if mode=='base' else mode][0] for i in ids]
            # If there is no accepted pair, run this batch without guidance and label it.
            if not all(plans):
                out.setdefault('skipped',[]).append(mode)
            bg=np.stack([natural(h[-1],outputs[i]['preds'][mode][0]) for h,i in zip(hist,ids)])
            bg[:,:,21:]=np.nan
            ego=np.zeros((4,81,4));ego[:,:21,0]=np.arange(21)*.5;ego[:,:21,3]=10.
            state=[[0.,0.,0.] for _ in ids]
            records=[[] for _ in ids]
            for t in (20,40,60):
                for h,b,e in zip(hist,bg,ego):
                    h.extend(frame_at(j,b,e) for j in (t-10,t))
                goals=infer(model,hist,roads,plans,'base' if mode=='base' or not all(plans) else 'both',t,100000+100*first+t)
                for z,(b,e) in enumerate(zip(bg,ego)):
                    advance(b,t,goals[z])
                    side,elapsed,last=state[z]
                    for j in (t,t+10):
                        p,side,last,ok=decide(e[j],np.vstack([A[j],b[:,j]]),side,elapsed,last)
                        e[j+1:j+11]=p
                        if side:elapsed+=.5
                        records[z].append([side,last,ok])
                    state[z]=[side,elapsed,last]
            out[mode]=[dict(bg=b.tolist(),ego=e.tolist(),actions=q) for b,e,q in zip(bg,ego,records)]
            print('rolling',first,mode,flush=True)
        rows.append(out)
        save('feedback',rows)


def run(model,draw):
    raw=read('held')
    results=experiment(model,draw,raw)
    rolling(model,raw,results)


if __name__=='__main__':
    from generate import draw,load_model
    run(load_model(),draw)
