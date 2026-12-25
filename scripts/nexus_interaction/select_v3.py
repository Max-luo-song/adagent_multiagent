"""Select at most one re-anchored window for each event. Keep replay separate from ground truth."""
import json
from collections import Counter
import numpy as np
from maps import D


def run():
    trials=json.loads((D/'reverse.json').read_text())
    paths=json.loads((D/'yield.json').read_text())
    accepted=json.loads((D/'selection.json').read_text())
    assert len(paths)==sum(r['status']=='accepted' for e in trials for r in e['trials'])
    for x in paths:
        x['clear']=bool(x['dual'] and all(not p['third'] and p['peak']<=8 for p in x['plans']))
    records=[]
    for base in accepted:
        eid=base['eid']
        matches=[x for x in paths if x['eid']==eid]
        chosen=max(matches,key=lambda x:(x['clear'],x['dual']))
        event=trials[eid]
        row=next(r for r in event['trials'] if r['uid']==chosen['uid'])
        assert event['eid']==eid and row['status']=='accepted'
        root=D/'windows'
        u=row['uid']
        m=json.loads((root/f'map_{u:03d}.json').read_text())
        assert [m['ids'][i] for i in row['pair']]==event['ids']
        assert m['token']==row['token']
        records.append(dict(eid=eid,uid=u,log=event['log'],city=event['city'],trip=event['trip'],
               pair=row['pair'],targets=event['ids'],split=event['split'],point=row['point'],
               rank=row['rank']+1,count=row['count'],plans=chosen['plans'],clear=chosen['clear'],
               dual=chosen['dual'],stamp=row['stamp'],first=row['first_pair'],
               label=row['observation']['label'],order_times=row['observation']['times']))
    summary={}
    for part in ('all','dev','holdout'):
        sub=[q for q in records if part in ('all',q['split'])]
        summary[part]=dict(n=len(sub),dual=sum(q['dual'] for q in sub),clear=sum(q['clear'] for q in sub),
          clear_trips=len(set(q['trip'] for q in sub if q['clear'])),
          labels=Counter(q['label'] for q in sub if q['clear']),
          clear_ids=[q['eid'] for q in sub if q['clear']])
    print(summary)
    (D/'replay_cases.json').write_text(json.dumps(records,allow_nan=False))
    (D/'feasibility.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    run()
