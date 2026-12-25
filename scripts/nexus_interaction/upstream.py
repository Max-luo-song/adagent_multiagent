"""Post-hoc semantic screen. Keep corridor passage separate from a merge."""
import json
import numpy as np
from candidates import D,decode
from collections import Counter


def classify(root,uid,e,g):
    if g['status']!='supported':
        return dict(semantic='unverified')
    if e['kind']!='merge':
        return dict(semantic=e['kind'])
    with np.load(root/f'{uid:03d}.npz') as f:
        paths=decode(f['truth'])[e['pair']]
        mask=f['ok'][e['pair']].astype(bool)
    p=e['point']
    tracks=[]
    for z,v,t in zip(paths,mask,g['times']):
        end=4+int(np.ceil(t[1]*2))
        line=z[:end+1][v[:end+1]]
        tracks.append(line)
    u=np.mean([line[np.argmin(np.linalg.norm(line[:,:2]-p,axis=-1)),2:4] for line in tracks],axis=0)
    u/=np.linalg.norm(u)
    n=np.array([-u[1],u[0]])
    gaps=[]
    for station in (-5,-10,-15,-20,-25):
        ys=[]
        for line in tracks:
            s=(line[:,:2]-p)@u
            y=(line[:,:2]-p)@n
            ids=np.flatnonzero((s[:-1]<=station)&(s[1:]>station))
            if len(ids)!=1:
                break
            j=ids[0]
            ys.append(y[j]+(y[j+1]-y[j])*(station-s[j])/(s[j+1]-s[j]))
        gaps.append(round(float(abs(ys[0]-ys[1])),3) if len(ys)==2 else None)
    wide=[x is not None and x>=2 and x-g['gap_after']>=1 for x in gaps]
    semantic='merge' if any(a and b for a,b in zip(wide,wide[1:])) else 'shared'
    return dict(semantic=semantic,upstream=gaps)


def main():
    def read(s):
        return json.loads((D/(s+'.json')).read_text())
    events=[]
    for e,g in zip(read('refined_edges'),read('refined_labels')):
        if g['status']=='supported':
            events.append(dict(eid=e['eid'],uid=e['uid'],split=e['split'],label=g['label'],
                          **classify(D,e['uid'],e,g)))
    print(Counter((r['split'],r['semantic']) for r in events))
    (D/'semantic.json').write_text(json.dumps(events,indent=2))
    if (D/'shifted/results.json').exists():
        selected=[]
        for r in read('shifted/results'):
            if r['status']=='supported':
                selected.append(dict(parent=r['parent'],uid=r['uid'],dual=r['dual'],
                    **classify(D/'shifted',r['uid'],r['candidate'],r['observation'])))
        print(selected)
        (D/'shifted/semantic.json').write_text(json.dumps(selected,indent=2))

if __name__=='__main__':
    main()
