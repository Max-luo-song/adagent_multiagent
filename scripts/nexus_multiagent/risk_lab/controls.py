"""Response-level comparison of all four single-car interventions."""
import json
import numpy as np
from evaluate import read, IDS, OUT, A, natural, project, scene, rollout, DELAYS, valid


def compare(left_first=False):
    import rolling
    rolling.SIDES = np.array([0.,3.6,-3.6] if left_first else [0.,-3.6,3.6])
    bank = read('bank')
    rows = []
    for i,s in enumerate(read('selection')):
        if not s['valid']:
            continue
        frame=scene(s['layout'])[0][-1]
        draw=bank[i//4]['draws'][i%4]
        base=natural(frame,draw)
        configs={'base':base}
        for j,p in enumerate(s['choices']):
            cars=base.copy()
            k=p['k']
            cars[j]=project(frame,k,draw['model'][k],p['w'])
            assert valid(cars)
            configs[k]=cars
        for delay in DELAYS:
            rr={name:rollout(np.concatenate([A[None],cars]),delay) for name,cars in configs.items()}
            # A future-state edit must leave the first eligible decision unchanged.
            if i==0:
                traffic=np.concatenate([A[None],base])
                start=int((.5+delay)*20)
                traffic[:,start+1:,0]+=30.
                replay=rollout(traffic,delay)
                assert rr['base']['actions'][:start//10+1]==replay['actions'][:start//10+1]
            entry=dict(index=i,delay=delay)
            for name in (*IDS,'pick','nearest'):
                r=rr[s[name]['k'] if name in ('pick','nearest') else name]
                entry[name]=[int(r['actions']!=rr['base']['actions']),int(r['side']!=rr['base']['side']),
                             r['peak']-rr['base']['peak'],int(r['gap']<.35)]
            rows.append(entry)
    (OUT/('left_first.json' if left_first else 'controls.json')).write_text(json.dumps(rows))
    for d in DELAYS:
        print(d,{k:np.sum([e[k] for e in rows if e['delay']==d],axis=0).tolist()
                  for k in (*IDS,'pick','nearest')})


if __name__=='__main__':
    compare()
    compare(True)
