"""Identify where positional second differences exceed the diagnostic limit."""
import json
import numpy as np
from evaluate import D
from collections import defaultdict

def run():
    groups=defaultdict(list)
    for e in json.loads((D/'edges.json').read_text()):
        groups[e['uid']].append(e['pair'])
    result={}
    for mode in ['default','map_sma','map_clip','map']:
        folder=D if mode=='default' else D/mode
        rows=[]
        for u,ids in groups.items():
            p=np.load(folder/f'pred_{u//8*8:03d}.npy',mmap_mode='r')[u%8][:,ids,:,:4]
            h=np.load(D/f'{u:03d}.npz')['history'][ids,-1,:4]
            z=np.concatenate((np.broadcast_to(h,(8,*h.shape))[...,None,:],p),axis=-2).astype(float)
            xy=z[...,:2]*104+z[...,2:4]*1.461*(np.array(ids)==0)[None,:,:,None,None]
            rows.append(np.linalg.norm(np.diff(xy,n=2,axis=-2)*4,axis=-1).max(axis=2).reshape(-1,15))
        a=np.vstack(rows)>8
        result[mode]=dict(ever=int(a.any(1).sum()),first=int(a[:,0].sum()),
                          later=int(a[:,1:].any(1).sum()),only_first=int((a[:,0]&~a[:,1:].any(1)).sum()),
                          by_time=a.sum(0).tolist())
        assert result[mode]['ever']==json.loads((D.parent/'v2/factorial.json').read_text())['modes'][mode]['all']['hard']
    (D.parent/'v2/boundary.json').write_text(json.dumps(result,indent=2))
    print(result)

if __name__=='__main__':
    run()
