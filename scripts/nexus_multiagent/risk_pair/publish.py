"""Independently rescore on a signed acceleration grid; publish offline review."""
from pathlib import Path
import json
import numpy as np
from pair import OUT, T, MARGIN, clearance, attack, actions, lane
from sample_bank import ROOT

DEST = ROOT/'report/nexus_multiagent/risk_pair_v2'


def library():
    data = []
    for t in (3.1,3.5,3.9):
        paths,labels,d = actions(t,.1)
        for p,key,w in zip(paths,labels,d):
            if key[0]!='M' or t==3.5:
                data.append((key[0], -w,t,p))
        for w in np.arange(1,21)/10:
            for k,y in [('L',3.6),('R',-3.6)]:
                data.append((k,w,t,lane(10*T+w*T*T/2,10+w*T,0.,y,t)))
    data.sort(key=lambda z:(abs(z[1]),z[0]!='M',abs(z[2]-3.5),z[0]))
    return data


if __name__=='__main__':
    records = json.loads((OUT/'verified.json').read_text())
    lib = library()
    paths = np.stack([z[-1] for z in lib])
    common = clearance(paths,attack())>=MARGIN
    display = []
    for i,row in enumerate(records):
        if row['excluded']:
            continue
        cars = np.array(row['paths'])
        free = clearance(paths[None],cars[:,None])>=MARGIN
        responses = []
        for j,k in [(0,2),(1,2),(0,3),(1,3)]:
            ok = np.flatnonzero(common & free[j] & free[k])
            responses.append(dict(best=int(ok[0]),count=len(ok),choices=[
                next((int(u) for u in ok if lib[u][0]==s and lib[u][1]==w and lib[u][2]==3.5),-1)
                for s,w in [('L',0),('R',0),('M',-1)]]))
        minimum = [abs(lib[r['best']][1]) for r in responses]
        delta = round(minimum[3]-minimum[2]-minimum[1]+minimum[0],3)
        display.append(dict(id=i,group=int(i>=192),b=row['b'],c=row['c'],seed=row['seed'],draw=row['draw'],
                            levels=row['levels'],responses=responses,delta=delta,minimum=minimum,
                            cars=cars[:,:,0].round(4).tolist(),original=row['interaction']))
    for group in (0,1):
        rows = [x for x in display if x['group']==group]
        gains = [x for x in rows if x['delta']>0]
        print(len(lib),group,len(gains),sum(x['delta']<0 for x in rows),
              sorted(set(x['delta'] for x in gains)),sum(x['original']>0 for x in gains))
    print(display[1]['responses'],display[1]['minimum'])
    (OUT/'expanded.json').write_text(json.dumps(display))
    data = dict(rows=display,attack=attack().round(5).tolist(),
                lib=[[k,w,t,p.round(5).tolist()] for k,w,t,p in lib])
    template = Path(__file__).with_name('pair.html')
    if template.exists():
        DEST.mkdir(exist_ok=True,parents=True)
        (DEST/'index.html').write_text(template.read_text().replace('__DATA__',json.dumps(data,separators=(',',':'))))
