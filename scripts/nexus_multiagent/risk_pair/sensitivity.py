"""Re-evaluate near-zero acceleration with fixed paths, varying box buffer."""
import json
import numpy as np
from pair import OUT, lane,T,clearance,attack

weights = sorted(np.arange(-1.,1.001,.02).round(2),key=abs)
paths = np.stack([lane(10*T+w*T*T/2,10+w*T,0.,y,t) for w in weights
                  for y in (0.,3.6,-3.6) for t in (3.1,3.5,3.9)])
fixed = clearance(paths,attack())
rows = json.loads((OUT/'verified.json').read_text())
res = []
for i,row in enumerate(rows):
    if row['excluded'] or row['interaction']<=0:
        continue
    cars = np.array(row['paths'])
    gaps = clearance(paths[None],cars[:,None])
    for margin in (.15,.35,.55):
        valid = np.min(clearance(cars,attack()))>=margin
        vals = []
        for j,k in [(0,2),(1,2),(0,3),(1,3)]:
            mask = np.minimum(np.minimum(gaps[j],gaps[k]),fixed)>=margin
            vals.append(abs(weights[np.flatnonzero(mask)[0]//9]) if mask.any() else None)
        delta = None if not valid or None in vals else round(vals[3]-vals[2]-vals[1]+vals[0],3)
        res.append(dict(id=i,margin=margin,values=vals,delta=delta))
for g in (0,1):
    for m in (.15,.35,.55):
        rows = [r for r in res if r['margin']==m and int(r['id']>=192)==g]
        print(g,m,len(rows),sum(r['delta'] is None for r in rows),sum((r['delta'] or 0)>0 for r in rows))
print([r for r in res if r['id']==6])
(OUT/'sensitivity.json').write_text(json.dumps(res))
