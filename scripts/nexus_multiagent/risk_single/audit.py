"""Sensitivity checks on frozen choices. No search on the denser grid."""
import json
import numpy as np
from experiment import OUT, T, MARGIN, lane, clearance, PROBES

cases = json.loads((OUT/'cases.json').read_text())
pairs = cases[::2]
right = np.stack([lane(10*T-d*T*T/2,10-d*T,0.,-3.6,3.5)
                  for d in np.linspace(0.,2.,21)])


def count(case,mode,a):
    return int((np.minimum(clearance(right,np.array(a)),
                           clearance(right,np.array(case[mode]['b'])))>=MARGIN).sum())


def change(case,a):
    return count(case,'base',a)-count(case,'chosen',a)


def overlap(c):
    return any(clearance(PROBES[k],np.array(c['chosen']['b']))<0 for k in c['removed'])


gains = [c for c in pairs if c['removed']]
rows = []
for c,no in zip(pairs,cases[1::2]):
    rows.append(dict(gap=c['gap'],seed=c['seed'],draw=c['draw'],
                     base=count(c,'base',c['a']),chosen=count(c,'chosen',c['a']),
                     delta=change(c,c['a']),forced_no_cut_delta=change(c,no['a'])))
stats = dict(positive=sum(r['delta']>0 for r in rows),
             negative=sum(r['delta']<0 for r in rows),
             closed=sum(r['base']>0 and r['chosen']==0 for r in rows),
             extra_due_to_cut=sum(r['delta']>r['forced_no_cut_delta'] for r in rows),
             overlap=sum(overlap(c) for c in gains),
             faster_than_start=sum(c['chosen']['b'][-1][3]>10 for c in gains),
             fixed=[sum(bool(c['trials'][i]['safe']) and c['trials'][i]['valid'] and
                        set(c['trials'][i]['safe']) < set(c['base']['safe'])
                        for c in pairs) for i in (1,2,3)])
print(stats,rows[17])
(OUT/'audit.json').write_text(json.dumps(dict(stats=stats,rows=rows),indent=2))
