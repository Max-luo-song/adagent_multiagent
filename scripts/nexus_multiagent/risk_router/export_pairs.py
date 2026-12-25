"""Export separate review lists without dropping failed branches from metrics."""
from audit import *


def main():
    scores=read('scores')
    out=[]
    for i,row in enumerate(scores):
        for m in ('old','ranked','timed','cal'):
            r=row[m]
            reasons=[]
            for k in ['base',m]:
                v=row[k]
                if not v['valid'] or not v['count']: reasons.append(k+'_geometry')
                if v['no_a']!=0: reasons.append(k+'_no_event_response')
                for p in POLICIES:
                    if v[p]['gap']<MARGIN: reasons.append(k+'_'+p+'_clearance_'+v[p]['who'])
            hits=[p for p in POLICIES if changed(row,m,p)]
            out.append(dict(index=i,variant=m,background=r['ids'],layout=row['layout']+1,
                            seed=row['seed'],draw=row['draw']+1,changed=hits,issues=reasons))
    save('triage',out)
    for m in ('old','ranked','timed','cal'):
        ok=[e for e in out if e['variant']==m and not e['issues']]
        print(m,'paired valid under both',len(ok),'both changed',sum(len(x['changed'])==2 for x in ok),
              'either changed',sum(bool(x['changed']) for x in ok))
    # Group-level sign check: leave all draws of the same layout together.
    for p in POLICIES:
        for k in ['ranked','timed','cal']:
            v=np.array([changed(r,k,p)-changed(r,'old',p) for r in scores]).reshape(len(TEST),-1).sum(axis=1)
            print(p,k,'layouts +/-/=',int(sum(v>0)),int(sum(v<0)),int(sum(v==0)))


if __name__=='__main__':
    main()
