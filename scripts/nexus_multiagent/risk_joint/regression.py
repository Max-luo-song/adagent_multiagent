"""Cross-check single-actor integration against the frozen v3 results."""
import json
from collections import Counter
import numpy as np
from rank import load,SOURCE,OUT,IDS,MODES,bank

if __name__=='__main__':
    selection=json.loads((SOURCE/'selection.json').read_text())
    historic=json.loads((SOURCE/'guided.json').read_text())
    plans=load('rank')
    pred=load('pred')
    raw=bank()
    errors=[]
    for i,p in enumerate(plans):
        j,n=divmod(i,4)
        x=selection[i]['pick']
        assert (p['ids'][0],p['weights'][0])==(x['k'],x['w'])
        prev=historic[3*j+2]['draws'][n]
        assert all(raw[j]['draws'][n]['hash']==pred[j][m][n]['hash'] for m in MODES)
        diff=[np.abs(np.array(prev['model'][k])-pred[j]['one'][n]['model'][k]) for k in IDS]
        errors.append(np.max(diff))
    print('single-agent max difference',max(errors))
    # Verify that two-target guidance was actually applied to each selected actor.
    stats={}
    for m in MODES:
        mae=[]
        for i,p in enumerate(plans):
            predicted=pred[i//4][m][i%4]['model']
            mae.append([abs(np.array(predicted[k])[:8,3]-np.array(p['targets'][b])[10::10,3]).mean()
                        for b,k in enumerate(p['ids'])])
        stats[m]=np.mean(mae,axis=0).tolist()
    assert all(stats['both'][i]<stats['base'][i] for i in (0,1))
    print('target speed MAE',stats)
    (OUT/'regression.json').write_text(json.dumps(dict(max_abs=float(max(errors)),mae=stats),indent=2))
