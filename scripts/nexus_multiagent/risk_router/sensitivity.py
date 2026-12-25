"""Frozen executions: vary reporting buffers, not the planner's own thresholds."""
from dataset import read,save
from collections import Counter

def summary(scores,p,k,m):
    def ok(x):
        return x['valid'] and x['count']>0 and x[p]['gap']>=m and x['no_a']==0
    clean=[r for r in scores if ok(r['base']) and ok(r[k])]
    changes=[r for r in clean if r[k][p]['side']!=r['base'][p]['side']]
    return [len(clean),len(changes)]

if __name__=='__main__':
    scores=read('scores')
    audit={}
    for p in ('default','alternate'):
        audit[p]={}
        for m in (0.,.15,.30,.34,.35,.36,.40,.45,.50):
            audit[p][str(m)]={k:summary(scores,p,k,m) for k in ('old','ranked','timed','cal')}
            print(p,m,audit[p][str(m)]['old'],audit[p][str(m)]['cal'])
    save('sensitivity',audit)
    # An offline catalogue, not a new online policy. Keep distinct responses per seed/draw.
    groups={}
    for r in scores:
        for k in ('old','ranked','timed','cal','one','two'):
            s=r[k]
            if not s['pass'] or s['alternate']['gap']<.35:
                continue
            key=tuple(r[x] for x in ('layout','seed','draw'))+(s['default']['side'],s['alternate']['side'])
            if key not in groups or s['count']>groups[key]['available']:
                groups[key]=dict(layout=r['layout']+1,seed=r['seed'],draw=r['draw']+1,
                                 mode=k,side=list(key[-2:]),available=s['count'],
                                 natural_ok=bool(r['base']['pass'] and r['base']['alternate']['gap']>=.35))
    catalog=list(groups.values())
    print('catalog',len(catalog),Counter(tuple(x['side']) for x in catalog),sum(x['natural_ok'] for x in catalog))
    save('catalog',catalog)
