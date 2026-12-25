"""Deduplicate by vehicle pair per log. Keep all offline selector details out of inputs."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from maps import D
from candidates import decode


def collect():
    events=json.loads((D/'reverse.json').read_text())
    root=D/'windows'
    selected=[]
    records=[]
    for r in events:
        trials=r['trials']
        valid=[a for a in trials if a['status']=='accepted']
        feasible=[a for a in valid if a['dual']]
        # Sampling order is fixed in scan_v3. Only training curation uses outcome checks.
        best=next(iter(feasible or valid),None)
        records.append(dict(eid=r['eid'],split=r['split'],log=r['log'],
            proposed=any('rank' in a for a in trials),previous=any(a.get('previous') for a in trials),
            oracle=any(a.get('oracle',{}).get('status')=='supported' for a in trials),
            accepted=bool(valid),dual=bool(feasible),first=any(a['first_pair'] for a in valid),
            top10=any(a['rank']<10 for a in valid),both_top=any(a['rank']<10 and a['first_pair'] for a in feasible)))
        if best is None:
            continue
        s=best
        uid=s['uid']
        meta=json.loads((root/f'map_{uid:03d}.json').read_text())
        assert [meta['ids'][k] for k in s['pair']]==r['ids']
        with np.load(root/f'{uid:03d}.npz') as f:
            x=decode(f['truth'])[s['pair']]
            ok=f['ok'][s['pair']]
            h=f['history']
            assert h.shape[1]==5 and np.isfinite(h).all()
        candidates=json.loads((root/f'candidates_{uid:03d}.json').read_text())
        assert candidates[s['rank']]['point']==s['point']
        name=r['split']+f"/{r['eid']:03d}"
        dest=D/'pairs'/name
        dest.mkdir(exist_ok=True,parents=True)
        np.save(dest/'history.npy',h)
        (dest/'context.json').write_text(json.dumps(dict(ids=meta['ids'],paths=meta['paths'],candidates=candidates)))
        (dest/'supervision.json').write_text(json.dumps(dict(event=r['eid'],log=r['log'],
            target_pair=s['pair'],target_index=s['rank'],label=s['observation']['label'],
            times=s['observation']['times'],dual=s['dual'],token=s['token']),indent=2))
        selected.append(dict(eid=r['eid'],uid=uid,pair=s['pair'],log=r['log'],trip=r['trip'],
            city=r['city'],split=r['split'],targets=r['ids'],label=s['observation']['label'],
            order_times=s['observation']['times'],dual=s['dual'],first=s['first_pair'],rank=s['rank']+1,
            point=s['point'],count=s['count'],plans=s['plans'],stamp=s['stamp']))
    assert len({(r['log'],tuple(r['targets'])) for r in selected})==len(selected)
    assert len({(r['trip'],r['split']) for r in selected})==len({r['trip'] for r in selected})
    summary={}
    for split in ('all','dev','holdout'):
        rows=[r for r in records if split in ('all',r['split'])]
        subset=[r for r in selected if split in ('all',r['split'])]
        summary[split]=dict(pairs=len(rows),logs=len({s['log'] for s in rows}),
            selected_logs=len({s['log'] for s in subset}),dual_logs=len({s['log'] for s in subset if s['dual']}),
            labels=Counter(s['label'] for s in subset),unique_times=len(set(s['stamp'] for s in subset)),
            **{key:sum(r[key] for r in rows) for key in ['proposed','previous','oracle','accepted','dual','first','top10','both_top']})
    (D/'selection.json').write_text(json.dumps(selected,indent=2))
    (D/'mining.json').write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=='__main__':
    collect()
