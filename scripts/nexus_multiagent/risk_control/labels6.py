"""Offline distillation examples from archived V5 draws. Split by layout before augmentation."""
import numpy as np
from dataset import held_scene,read as prior
from lab6 import OUT,TRAIN,VALID
from features6 import trajectory,command,descriptor,anchor,IDS
from selection import natural,mask,valid,A
from rolling import rollout,MARGIN


def build():
    x=[];y=[];groups=[];mix=[]
    for r,out in zip(prior('held'),prior('results')):
        frame=held_scene(r['layout'])[0][-1]
        for i,d in enumerate(r['base']):
            raw=trajectory(d)
            ref=natural(frame,d)
            total=mask(ref,1).sum()
            for branch in ('base','old','ranked','timed','cal','one','two'):
                plan=out['plans']['cal' if branch in ('one','two','base') else branch][i]
                target=anchor(raw) if branch=='base' else command(raw,plan,branch)
                end=trajectory(out['preds'][branch][i])
                for w in ([1.] if branch=='base' else [.2,.4,.6,.8,1.]):
                    # Interpolated branches are training approximations, not independent samples.
                    interp=raw+(end-raw)*w
                    bg=natural(frame,dict(model=dict(zip(IDS,interp))))
                    response=rollout(np.concatenate([A[None],bg]),.5)
                    x.append(descriptor(frame,raw,anchor(raw)+w*(target-anchor(raw))))
                    y.append([1.-mask(bg,1).sum()/total,np.sign(response['side'])+1,
                              int(not valid(bg) or response['gap']<MARGIN)])
                    mix.append(w)
                    groups.append(r['layout'])
        print('labels',r['layout'],r['seed'],flush=True)
    np.savez_compressed(OUT/'labels.npz',x=np.array(x),y=np.array(y,dtype='f'),
                        layout=np.array(groups),mix=np.array(mix))


if __name__=='__main__':
    build()
