import sys
from dataset import *
from scenes import load_model
from direct_worker import sample,features
from joint import Joint
from rank import select


def draw(model,frames,roads,seed,plans=None,mode='both'):
    if plans is not None:
        meta=features(frames,roads)[4:7]
        hook=Joint(mode,plans,[meta]*4)
        model.diffuser.anchor_refiner=hook
    try:
        pred,_=sample(model,frames,seed,4,roads,list(IDS),draws=4)
    finally:
        model.diffuser.anchor_refiner=None
    if plans is not None:
        assert hook.calls==32 and len(hook.trace)==21*len(hook.indices)
    return pred


def main():
    model=load_model()
    OUT.mkdir(exist_ok=True,parents=True)
    results=[]
    for i in range(len(TEST)):
        frames,roads=held_scene(i)
        for seed in SEEDS:
            pred=draw(model,frames,roads,seed)
            old=[select(frames[-1],d) for d in pred]
            # Keep null selections as a natural fallback in scoring.
            ref=next((x for x in old if x),None)
            guided=draw(model,frames,roads,seed,[x or ref for x in old]) if ref else pred
            results.append(dict(layout=i,seed=seed,base=pred,rank=old,
                                old=[v if p else b for v,b,p in zip(guided,pred,old)]))
            print(i,seed,flush=True)
    save('held',results)
    if '--follow' in sys.argv:
        from guided import run
        run(model,draw)


if __name__=='__main__':
    main()
