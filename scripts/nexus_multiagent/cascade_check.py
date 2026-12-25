"""B and C response timing, B-only intervention, oriented footprint contacts."""
from scene import D,H,json
import numpy as np
from shapely.geometry import Polygon
import csv,itertools
import os
rear=int(os.getenv('CASCADE_REAR','14'))
folder='cascade_v8' if rear==14 else f'cascade_v8_{rear}'
root=D/folder
out=H/'report/nexus_multiagent'/folder
arms=['base','brake','hold','transfer']
def traj(d,g,k):
    return np.array([f[k] for f in d[g]['frames'][3:]],float)
def interp(x,t):
    j=min(int(t*2),len(x)-2)
    delta=x[j+1]-x[j]
    delta[2]=np.angle(np.exp(1j*delta[2]))
    return x[j]+(2*t-j)*delta
def corners(v):
    c,s=np.cos(v[2]),np.sin(v[2])
    return np.array([[1,1],[1,-1],[-1,-1],[-1,1]])*(v[5:7]/2)@np.array([[c,s],[-s,c]])+v[:2]
def measure(d):
    def diff(k,g,h):
        return traj(d,g,k)-traj(d,h,k)
    def onset(x):
        return next((i*.5 for i,m in enumerate(x) if np.linalg.norm(m[:2])>.5),None)
    for g in arms:
        for k in ('ego','B','C'):
            z=traj(d,g,k)
            assert z.shape==(13,7) and np.isfinite(z).all()
            np.testing.assert_allclose(z[0],traj(d,'base',k)[0])
        if d['seed']!='idm':
            logs=d[g]['logs']
            assert len(logs)==6
            for j,row in enumerate(logs):
                assert row['tick']==3+j*2
                assert set(row['actions'])==({'B','C'} if g in arms[:2] else {'C'})
                assert set(row['pred']['model'])=={'B','C'}
                assert row['pred']['slots']==d['base']['logs'][j]['pred']['slots']
    for g in ['hold','transfer']:np.testing.assert_allclose(diff('ego',g,'base'),0)
    for g,h in [('hold','base'),('transfer','brake')]:
        np.testing.assert_allclose(diff('B',g,h),0)
    b=diff('B','brake','base')
    c=diff('C','brake','base')
    relay=diff('C','transfer','hold')
    tb,tc,tr=map(onset,[b,c,relay])
    min_gap=100
    hits=[]
    for g in arms:
        paths=[traj(d,g,k) for k in ('ego','B','C')]
        for i in range(121):
            polys=[Polygon(corners(interp(z,i*.05))) for z in paths]
            for j,k in itertools.combinations(range(3),2):
                min_gap=min(min_gap,polys[j].distance(polys[k]))
                if polys[j].intersection(polys[k]).area>.01:
                    hits.append((g,i/20,j,k))
            if hits and hits[-1][0]==g:break
    ok=not hits and None not in (tb,tc,tr) and tb<tc and tb<tr
    r=dict(seed=d['seed'],gap=d['gap'],offset=d['offset'],B_sec=tb,C_sec=tc,replay_sec=tr,pass_chain=ok,min_gap=round(min_gap,3),contacts=hits)
    for name,x in [('B',b),('C',c),('replay',relay)]:
        for col,v in [('xy',np.linalg.norm(x[:,:2],axis=1)),('lat',abs(x[:,1])),('vx',abs(x[:,3]))]:
            r[name+'_'+col]=round(float(v.max()),3)
    r['C_longitudinal_end']=round(float(c[-1,0]),3)
    r['replay_longitudinal_end']=round(float(relay[-1,0]),3)
    r['same_direction']=bool(c[-1,:2]@relay[-1,:2]>0)
    r['final_y']=[round(traj(d,'brake',k)[-1,1],2) for k in ['B','C']]
    return r
if __name__=='__main__':
    out.mkdir(parents=True,exist_ok=True)
    rec=[]
    for f in sorted(root.glob('*_*.json')):
        d=json.loads(f.read_text())
        r=measure(d)
        rec.append(r)
        print(f.stem,r['pass_chain'],r['B_sec'],r['C_sec'],r['replay_sec'],r['min_gap'],r['B_lat'],r['C_lat'],r['replay_lat'],r['final_y'],flush=True)
    assert len(rec)==15
    with open(out/'single_gap.csv','w') as fp:
        w=csv.DictWriter(fp,fieldnames=rec[0]);w.writeheader();w.writerows(rec)
