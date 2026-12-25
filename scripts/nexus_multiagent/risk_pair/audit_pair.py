"""Frozen interventions tested against a larger ego response library."""
import json
import numpy as np
from pair import OUT,actions,attack,clearance,T,MARGIN,positive,history,solve,lane


def extra_paths():
    paths = []
    for accel in (.25,.5,.75,1.,1.5,2.):
        for duration in (3.1,3.5,3.9):
            for y in (-3.6,3.6):
                paths.append(lane(10*T+accel*T*T/2,10+accel*T,0.,y,duration))
    return np.stack(paths)


def audit(rows):
    acc = extra_paths()
    result = []
    for x in rows:
        if x['excluded']:
            continue
        base,b,c,bc = x['four']
        assert 'M2' in bc['safe']
        assert set(bc['safe'])==set(b['safe']) & set(c['safe'])
        assert x['paths'][0][0]==x['paths'][1][0] and x['paths'][2][0]==x['paths'][3][0]
        assert all(clearance(np.array(x['paths'][i]),np.array(x['paths'][j]))>=MARGIN
                   for i in (0,1) for j in (2,3))
        a = attack()
        free = np.logical_and.reduce([clearance(acc,p)>=MARGIN for p in
                                      (a,np.array(x['paths'][1]),np.array(x['paths'][3]))])
        x['accelerating'] = int(free.sum())
        x['beats'] = bc['d']>x['best_single']
        x['stable'] = all(positive(x['checks'][k]) for k in ('dense','fast','slow'))
        result.append(x)
    gains = [x for x in result if x['interaction']>0]
    return dict(total=len(rows),valid=len(result),positive=len(gains),
                negative=sum(x['interaction']<0 for x in result),
                beats=sum(x['beats'] for x in result),
                fewer=sum(len(x['four'][3]['safe'])<len(x['four'][0]['safe']) for x in result),
                stable=sum(x['stable'] for x in gains),
                survives_acceleration=sum(x['accelerating']==0 for x in gains),
                invalid_control=sum(x['checks']['no_cut'] is None for x in gains),
                by_c={g:[sum(x['c']==g for x in gains),sum(x['c']==g for x in rows)]
                      for g in sorted({x['c'] for x in rows})},
                by_seed={s:sum(x['seed']==s for x in gains) for s in sorted({x['seed'] for x in rows})})


if __name__=='__main__':
    first = json.loads((OUT/'cases.json').read_text())
    bank = json.loads((OUT/'holdout.json').read_text())
    assert len(first)==192 and len(bank)==27
    grids = [actions(),actions(step=.1),actions(3.1,.1),actions(3.9,.1)]
    second = []
    for row in bank:
        assert row['history']==history(row['b'],row['c'])[0]
        assert row['seed'] in (531,631,731)
        assert len(row['draws'])==4 and len({d['hash'] for d in row['draws']})==1
        second.extend(solve(row,n,d,grids) for n,d in enumerate(row['draws']))
    stats = [audit(r) for r in [first,second]]
    print(stats)
    (OUT/'stats.json').write_text(json.dumps(stats,indent=2))
    (OUT/'verified.json').write_text(json.dumps(first+second,allow_nan=False))
