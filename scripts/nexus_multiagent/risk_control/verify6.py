"""Checks on risk bounds, zero path, export fidelity and per-sample quality."""
from score6 import *
from infer6 import proposals,guided_batch
from choose6 import choose_group

if __name__=='__main__':
    raw=read('natural')[0]
    frame=setup(0)[0][-1]
    plans=[proposals(frame,d) for d in raw['base']]
    for v in (-.01,1.01,float('nan')):
        try:choose_group(frame,raw['base'],plans,v)
        except ValueError:continue
        raise AssertionError('invalid request accepted')
    for opt in choose_group(frame,raw['base'],plans,0.).values():
        assert guided_batch(None,raw,plans,opt)==raw['base']
    data=read('evaluated')
    assert len(data)==96
    assert not set(TRAIN)&set(VALID)
    assert len(set(NEW))==12
    m=read('metrics')
    assert summarize(data)==m
    rows=[]
    for i,r in enumerate(data):
        for b in BRANCHES:
            for l in LEVELS[1:]:
                item=entry(r,b,l)
                s=item['score']
                assert abs(s['risk']-(1-s['n']/r['base']['score']['n']))<1e-9
                assert np.isfinite(s['risk'])
                reasons=[]
                if not s['valid']: reasons.append('background')
                if abs(s['risk']-SCALE*l)>.05: reasons.append('calibration')
                for p in POLICIES:
                    if s[p]['gap']<MARGIN: reasons.append(p+'_'+s[p]['who'])
                rows.append(dict(index=i,level=l,branch=b,issues=reasons))
    save('screening',rows)
    for b in BRANCHES:
        print(b,'passed both planners',sum(not x['issues'] and x['branch']==b for x in rows))
    print('Input, zero, split, scoring, screening OK')
