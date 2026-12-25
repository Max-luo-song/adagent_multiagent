"""Matched-noise multi-actor denoising in road-aligned coordinates."""
import json
import numpy as np
from rank import load,bank,OUT,MODES,scene,IDS
from scenes import load_model


class Joint:
    def __init__(self,mode,plans,features,start=0):
        import torch
        self.calls=0
        self.trace=[]
        self.indices=[]
        for i in {'one':[0],'two':[1],'both':[0,1],'base':[]}[mode]:
            slots=[]
            targets=[]
            for r,(keys,origin,R) in zip(plans,features):
                slots.append(keys.index(r['ids'][i]))
                p=np.array(r['targets'][i])[start+10::10]
                # Encode the world-space longitudinal goal in each ego frame.
                targets.append(np.stack([p[:,0]-origin[0],p[:,3]],axis=-1))
            tensor=lambda v:torch.as_tensor(np.asarray(v),device='cuda')
            self.indices.append((torch.arange(len(slots),device='cuda'),tensor(slots),
                                 tensor(targets).float(),tensor([f[2][0] for f in features]).float()))
        self.n=(80-start)//10

    def __call__(self,x,coef,var,ctx):
        self.calls+=1
        weight=.7*min(1.,max(0.,(self.calls/32-.35)/.65))
        if not self.indices or not weight: return x
        y=x.clone()
        for batch,slots,goal,axis in self.indices:
            idx=(batch,slots,slice(5,5+self.n))
            active=ctx['valid_mask'][idx].bool() & ~ctx['keep_mask'][idx+(0,)]
            for j,(offset,scale) in enumerate([(0,104.),(4,4.)]):
                key=idx+(slice(offset,offset+2),)
                value=x[key]
                unit=axis[:,None,:]
                delta=goal[:,:,j]/scale-(value*unit).sum(-1)
                y[key]=value+(weight*delta*active)[:,:,None]*unit
            self.trace.append(delta.abs().mean())
        return y


if __name__=='__main__':
    from direct_worker import sample,features
    model=load_model()
    ranks=load('rank')
    results=[]
    for i,row in enumerate(bank()):
        hist,roads=scene(row['layout'])
        meta=features(hist,roads)[4:7]
        runs={'base':row['draws']}
        for mode in MODES[1:]:
            hook=Joint(mode,ranks[i*4:i*4+4],[meta]*4)
            model.diffuser.anchor_refiner=hook
            try:
                pred,_=sample(model,hist,row['seed'],4,roads,list(IDS),draws=4)
            finally:
                model.diffuser.anchor_refiner=None
            assert all(x['hash']==d['hash'] for x,d in zip(pred,row['draws']))
            assert hook.calls==32 and len(hook.trace)==21*len(hook.indices)
            runs[mode]=pred
        results.append(runs)
        print(i,row['layout'],row['seed'],flush=True)
    (OUT/'pred.json').write_text(json.dumps(results,allow_nan=False))
