"""Inference-only clean estimate guidance, keyed by draw and vehicle slot."""
import json
import sys
import numpy as np
from scenes import OUT,IDS,scene,load_model
from selection import project


class Anchor:
    def __init__(self,plans,slots,steps,strength):
        import torch
        self.step = 0
        self.steps = steps
        self.strength = strength
        self.batch = torch.arange(len(plans),device='cuda')
        self.indices = torch.tensor([slots.index(k) for k,p in plans],device='cuda')
        self.goal = torch.tensor(np.stack([p for k,p in plans]),device='cuda',dtype=torch.float32)
        self.trace = []

    def __call__(self,x,coef,variance,context):
        self.step += 1
        # Project the selected x0 estimate towards the risk-ranked reference.
        # This is one gradient step for a squared tracking loss in normalized units.
        gain = self.strength*min(1.,max(0.,(self.step/self.steps-.35)/.65))
        if getattr(self,'ablation','full')=='last' and self.step!=self.steps:
            return x
        if getattr(self,'ablation','full')=='early' and self.step==self.steps:
            return x
        if not gain:
            return x
        result = x.clone()
        idx = (self.batch,self.indices,slice(5,13))
        for channel,target in [(0,0),(4,1)]:
            key = idx+(channel,)
            update = gain*(self.goal[:,:,target]-x[key])
            active = context['valid_mask'][idx].bool() & ~context['keep_mask'][key]
            result[key] = x[key]+update*active
        self.trace.append((result[idx+(4,)]-x[idx+(4,)]).abs().mean()*4)
        return result


if __name__=='__main__':
    from direct_worker import sample,features,FEATURE_STD
    assert tuple(FEATURE_STD[i] for i in (0,4))==(52.,2.)
    model = load_model()
    bank = json.loads((OUT/'bank.json').read_text())
    choices = json.loads((OUT/'selection.json').read_text())
    ablate = '--ablate' in sys.argv
    results = []
    for i,row in enumerate(bank):
        if ablate and row['seed']!=831:
            continue
        frames,roads = scene(row['layout'])
        _,_,_,_,slots,origin,R,_,_ = features(frames,roads)
        assert np.allclose(R,np.eye(2))
        plans = []
        for n,draw in enumerate(row['draws']):
            sel = choices[4*i+n]['pick']
            k = sel['k']
            assert draw['slots']==slots and k in IDS and sel['w']>0
            path = project(frames[-1],k,draw['model'][k],sel['w'])[10::10]
            plans.append((k,np.stack([(path[:,0]-origin[0])/104.,path[:,3]/4.],axis=-1)))
        modes = [('early',.7),('last',.7)] if ablate else [('full',w) for w in (0.,.25,.7)]
        for mode,strength in modes:
            hook = Anchor(plans,slots,model.diffuser.steps,strength)
            hook.ablation = mode
            model.diffuser.anchor_refiner = hook
            try:
                pred,_ = sample(model,frames,row['seed'],4,roads,list(IDS),draws=4)
            finally:
                model.diffuser.anchor_refiner = None
            assert all(x['hash']==y['hash'] for x,y in zip(pred,row['draws']))
            error = max(np.max(np.abs(np.array(d['model'][k])-raw['model'][k]))
                        for d,raw in zip(pred,row['draws']) for k in IDS)
            if not strength:
                assert error<1.e-4,error
            else:
                assert hook.trace and error>0
            results.append(dict(batch=i,mode=mode,strength=strength,calls=hook.step,
                                trace=[float(t) for t in hook.trace],error=float(error),draws=pred))
            print(i,strength,hook.step,error,flush=True)
    (OUT/('ablation.json' if ablate else 'guided.json')).write_text(json.dumps(results,allow_nan=False))
