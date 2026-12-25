"""Check matched histories, feedback and trajectory feasibility. Build a portable replay."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from rank import OUT,REPORT,bank,load,MODES,IDS,scene
from selection import A,natural
from feedback import SUBSET,DT,MARGIN,clearance


def assess(bg,ego,steps):
    traffic=np.concatenate([A[None],bg])
    distances=clearance(traffic,ego)
    pair=clearance(traffic[np.triu_indices(5,1)[0]],traffic[np.triu_indices(5,1)[1]])
    assert np.isfinite(traffic).all() and np.isfinite(ego).all()
    assert np.allclose(np.diff(bg[:,:,0]),(bg[:,:-1,3]+bg[:,1:,3])*DT/2)
    a=np.diff(bg[:,:,3])/DT
    return dict(side=steps[-1]['decisions'][-1][0],gap=float(distances.min()),
                closest='ABCDF'[distances.argmin()],bg_gap=float(pair.min()),
                peak=max(-d[1] for step in steps for d in step['decisions']),
                failed=sum(not d[2] for step in steps for d in step['decisions']),
                accel=float(abs(a).max()),jerk=float(abs(np.diff(a)/DT).max()))


def pack(bg,ego,r):
    return dict(bg=bg[:,:,0].round(4).tolist(),ego=ego.round(5).tolist(),
                gap=r['gap'],peak=r['peak'],side=r['side'])


def main():
    offline=load('offline')
    ranks=load('rank')
    pred=load('pred')
    raw=bank()
    pages=[]
    checks=[]
    for g in range(0,len(SUBSET),4):
        chunk=load(f'feedback_{g}')
        assert chunk['ids']==SUBSET[g:g+4]
        for j,i in enumerate(chunk['ids']):
            ix,d=divmod(i,4)
            r=raw[ix]
            frame=scene(r['layout'])[0][-1]
            page=dict(id=i,layout=r['layout'],seed=r['seed'],draw=d,ids=ranks[i]['ids'],runs=[])
            check=dict(id=i,metrics=[])
            for z,m in enumerate(MODES):
                run=chunk[m][j]
                fixed=natural(frame,pred[ix][m][d])
                q=offline[i]['actual'][z]
                assert q is not None
                bg=np.array(run['bg'])
                ego=np.array(run['ego'])
                assert np.allclose(bg[:,:21],fixed[:,:21])
                assert np.allclose(ego[:31],q['plan'][:31])
                a=assess(bg,ego,run['log'])
                if m=='both':
                    step=run['log'][1]
                    check['probe']=abs(np.array(step['targets'])-step['probe']).mean(axis=1).tolist()
                    check['ego_moved']=bool(not np.allclose(ego[[30,40],:2],[[15,0],[20,0]]))
                a['fixed_side']=q['side']
                a['fixed_gap']=q['gap']
                check['metrics'].append(a)
                page['runs'].append(dict(count=q['n'],fixed=pack(fixed,np.array(q['plan']),q),
                                         rolling=pack(bg,ego,a)))
            pages.append(page)
            checks.append(check)
    print('feedback probes',sum(x['ego_moved'] for x in checks),
          sum(max(x['probe'])>1e-4 for x in checks),np.mean([x['probe'] for x in checks],axis=0))
    for z,m in enumerate(MODES):
        a=[x['metrics'][z] for x in checks]
        print(m,'lane, changed vs base, changed vs replay, below margin, overlap, background margin failures, average peak',
              sum(v['side']!=0 for v in a),sum(v['side']!=x['metrics'][0]['side'] for v,x in zip(a,checks)),
              sum(v['side']!=v['fixed_side'] for v in a),sum(v['gap']<MARGIN for v in a),
              sum(v['gap']<0 for v in a),sum(v['bg_gap']<MARGIN for v in a),np.mean([v['peak'] for v in a]))
    print('max accel jerk',*[max(v[key] for c in checks for v in c['metrics']) for key in ('accel','jerk')])
    print('joint differs from all three', [c['id'] for c in checks if c['metrics'][3]['side'] not in [v['side'] for v in c['metrics'][:3]]])
    print('only joint changes lane when three baselines agree',[c['id'] for c in checks if len(set(v['side'] for v in c['metrics'][:3]))==1 and c['metrics'][3]['side']!=c['metrics'][0]['side']])
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2))
    doc=Path(__file__).with_name('viewer.html').read_text()
    REPORT.mkdir(exist_ok=True,parents=True)
    (REPORT/'index.html').write_text(doc.replace('__DATA__',json.dumps(dict(rows=pages,a=A.round(5).tolist()),separators=(',',':'))))


if __name__=='__main__':
    main()
