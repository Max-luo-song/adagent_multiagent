import json
from pathlib import Path
import numpy as np
from experiment import OUT, PROBES, T, DT, MARGIN, P, clearance, run
from sample_bank import ROOT, inputs

DEST = ROOT/'report/nexus_multiagent/risk_single_v1'


def validate(bank,cases):
    assert len(bank)==21 and len(cases)==168
    assert cases == run(bank)
    for row in bank:
        assert row['history']==inputs(row['gap'])[0]
        assert len(row['draws'])==4 and len({d['hash'] for d in row['draws']})==1
    for yes,no in zip(cases[::2],cases[1::2]):
        assert yes['event'] and not no['event']
        assert yes['base']['b']==no['base']['b'] and no['base']==no['chosen']
        assert no['reason']=='no_trigger' and yes['reason']!='no_trigger'
        assert yes['base']['b'][0]==yes['chosen']['b'][0]
        if yes['removed']:
            assert set(yes['chosen']['safe']) < set(yes['base']['safe'])
            assert yes['chosen']['safe'] and all(k.startswith('R') for k in yes['removed'])
            assert yes['chosen']['valid']
        else:
            assert yes['chosen']==yes['base']
        for case in (yes,no):
            a = np.array(case['a'])
            for name in ('base','chosen'):
                o = case[name]
                b = np.array(o['b'])
                assert np.all(np.isfinite(b)) and np.all(b[:,1]==-3.6)
                acc = np.diff(b[:,3])/DT
                assert acc.min()>=-3.50001 and acc.max()<=2.50001
                assert np.abs(np.diff(acc)/DT).max()<=3.00001
                assert clearance(a,b)>=MARGIN and clearance(b,P[0])>=MARGIN
                free = (clearance(P,a)>=MARGIN)&(clearance(P,b)>=MARGIN)
                assert list(np.array(list(PROBES))[free])==o['safe']
                assert 'M2' in o['safe']
    # Known geometry, saturated and out-of-range controls.
    from experiment import evaluate
    raw = [[0,0,0,10,0]]*8
    assert evaluate(9,raw,True)['removed']==['R0']
    assert not evaluate(5,raw,True)['removed']
    assert not evaluate(45,raw,True)['removed']


def pack(c):
    result = {k:c[k] for k in ('gap','seed','draw','reason','event','removed')}
    for name in ('base','chosen'):
        o = c[name]
        result[name] = dict(safe=o['safe'],bias=o['bias'],b=np.round(o['b'],5).tolist())
    return result


if __name__=='__main__':
    cases = json.loads((OUT/'cases.json').read_text())
    validate(json.loads((OUT/'bank.json').read_text()),cases)
    triggered = cases[::2]
    gains = [c for c in triggered if c['removed']]
    summary = dict(enhanced=len(gains),total=len(triggered),
                   right_closed=sum(not any(k.startswith('R') for k in c['chosen']['safe']) for c in gains),
                   lost=sum(len(c['removed']) for c in gains),
                   by_gap={g:sum(c['gap']==g for c in gains) for g in sorted({c['gap'] for c in triggered})},
                   by_seed={s:sum(c['seed']==s for c in gains) for s in (231,331,431)})
    print(summary)
    example = next((c for c in gains if (c['gap'],c['seed'],c['draw'])==(7,331,1)),
                   (gains or triggered)[0])
    print({k:example[k] for k in ['gap','seed','draw','removed']})
    for o in ('base','chosen'):
        print(o,example[o]['safe'],example[o]['bias'],example[o]['b'][-1])
    data = dict(summary=summary,example=cases.index(example),cases=list(map(pack,cases)),
                probes={k:v.round(5).tolist() for k,v in PROBES.items()},
                attack=cases[0]['a'],control=cases[1]['a'])
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    template = Path(__file__).with_name('viewer.html').read_text()
    DEST.mkdir(exist_ok=True,parents=True)
    (DEST/'index.html').write_text(template.replace('__DATA__',json.dumps(data,separators=(',',':'))))
