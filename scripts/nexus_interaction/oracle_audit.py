"""Use logged path intersections strictly for error attribution, never as model inputs."""
from collections import Counter
import json
from evaluate import D,interpolate,data
from verify_events import verify


def run():
    rows=json.loads((D/'refined_recall.json').read_text())
    labels=[]
    for a in rows:
        x,ok,m=data(a['uid'])
        e=dict(a,kind='cross')
        g=verify(e,interpolate(x[a['pair']]),ok[a['pair']])
        labels.append(dict(a,**g,source='future_crossing_audit_only'))
    print(Counter((r['hit'],r['status']) for r in labels))
    (D/'oracle_audit.json').write_text(json.dumps(labels,indent=2))

if __name__=='__main__':
    run()
