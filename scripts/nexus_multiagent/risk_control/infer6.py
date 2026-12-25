"""Continuous control of the two clean-anchor slots. Zero weight leaves the slot untouched."""
import numpy as np
from lab6 import *
from choose6 import choose_group
from features6 import trajectory,anchor,command
from guided import compensate
from router import choose
from rank import select
from joint import Joint

BRANCHES=('manual','learned','diverse')


def proposals(frame,d):
    timed=choose(frame,d,True)
    if not timed:raise ValueError('no feasible pair')
    return dict(cal=compensate(timed),timed=timed,old=select(frame,d))


def prepare(d,p,opt):
    ref=p[opt['mode']]
    initial=anchor(trajectory(d))
    dest=command(trajectory(d),ref,'both')
    targets=[]
    for k,a in zip(opt['ids'],opt['strength']):
        j=IDS.index(k)
        path=np.zeros((81,4))
        path[10::10,0]=initial[j,:,0]+a*(dest[j,:,0]-initial[j,:,0])
        path[10::10,3]=initial[j,:,1]+a*(dest[j,:,1]-initial[j,:,1])
        targets.append(path)
    return dict(ids=opt['ids'],targets=targets)


def guided_batch(model,row,plans,options):
    frames,roads=setup(row['layout'])
    base=row['base']
    if not any(any(o['strength']) for o in options):return base
    from direct_worker import sample,features
    guide=[prepare(d,p,o) for d,p,o in zip(base,plans,options)]
    meta=features(frames,roads)[4:7]
    hook=Joint('both',guide,[meta]*4)
    # Remove inactive (draw, vehicle) pairs instead of guiding them to their own prediction.
    active=[]
    for j,index in enumerate(hook.indices):
        use=[i for i,o in enumerate(options) if o['strength'][j]>0]
        if use:active.append(tuple(t[use] for t in index))
    hook.indices=active
    model.diffuser.anchor_refiner=hook
    try:
        pred,_=sample(model,frames,row['seed'],4,roads,list(IDS),draws=4)
    finally:
        model.diffuser.anchor_refiner=None
    assert hook.calls==32 and len(hook.trace)==21*len(active)
    assert all(a['hash']==b['hash'] for a,b in zip(base,pred))
    return pred


def run(model,rows,levels=LEVELS[1:],prefix='grid'):
    for i,row in enumerate(rows):
        frames,_=setup(row['layout'])
        plans=[proposals(frames[-1],d) for d in row['base']]
        records=[]
        for r in levels:
            choices=choose_group(frames[-1],row['base'],plans,r)
            cache={}
            for name,options in choices.items():
                key=str(options)
                if key not in cache:
                    cache[key]=guided_batch(model,row,plans,options)
                records.append(dict(r=r,branch=name,choices=options,draws=cache[key]))
        save(f'{prefix}_{i}',records)
        print('generated',i,flush=True)
    if prefix=="grid":
        run(model,rows[:1],[.63],"custom_0_0.63")


if __name__=='__main__':
    import argparse
    from scenes import load_model
    parser=argparse.ArgumentParser()
    parser.add_argument('--risk',type=float,required=True)
    parser.add_argument('--batch',type=int,default=0)
    args=parser.parse_args()
    if not 0<=args.risk<=1 or not 0<=args.batch<24:parser.error('risk 0..1, batch 0..23')
    run(load_model(),[read('natural')[args.batch]],[args.risk],f'custom_{args.batch}_{args.risk}')
