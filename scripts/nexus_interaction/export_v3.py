"""Portable supervised pair samples. Targets stay separate from history-only features."""
import json
import numpy as np
from maps import D
from routes_v3 import propose


def run():
    index=[]
    cases=json.loads((D/'replay_cases.json').read_text())
    for case in cases:
        if not case['clear']:
            continue
        uid=case['uid']
        root=D/'windows'
        m=json.loads((root/f'map_{uid:03d}.json').read_text())
        with np.load(root/f'{uid:03d}.npz') as f:
            h=f['history']
            assert h.shape[1]==5
        edges=[{k:v for k,v in e.items() if k!='lines'} for e in propose(h,m)]
        assert edges==json.loads((root/f'candidates_{uid:03d}.json').read_text())
        choice=edges[case['rank']-1]
        assert choice['point']==case['point'] and choice['pair']==case['pair']
        assert all(not p['third'] and p['peak']<=8 for p in case['plans'])
        for i,plan in enumerate(case['plans']):
            assert plan['times'][i][1]+.4<=plan['times'][1-i][0]+1e-6
        path=D/'verified_pairs'/case['split']/f"{case['eid']:03d}"
        path.mkdir(parents=True,exist_ok=True)
        np.save(path/'history.npy',h)
        (path/'context.json').write_text(json.dumps(dict(ids=m['ids'],paths=m['paths'],candidates=edges)))
        (path/'target.json').write_text(json.dumps(dict(pair=case['pair'],label=case['label'],
           candidate_index=case['rank']-1,times=case['order_times'],token=m['token'])))
        index.append(dict(eid=case['eid'],split=case['split'],uid=uid,trip=case['trip'],
                          folder=str(path.relative_to(D/'verified_pairs'))))
    assert len(set(e['trip'] for e in index))==len(set((e['trip'],e['split']) for e in index))
    (D/'verified_pairs/index.json').write_text(json.dumps(index,indent=2))
    print('verified',len(index))

if __name__=='__main__':
    run()
