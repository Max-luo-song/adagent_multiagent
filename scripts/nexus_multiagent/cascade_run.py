"""V8 closed-loop policy bench on 3921 map. The lead is the controlled ego."""
from agent_worker import load, sample, bounded_step, index_roads
from lane_settle import SettlingPlanner
from scene import D, pickle, json, sys
import numpy as np
import os
rear=int(os.getenv('CASCADE_REAR','14'))
folder='cascade_v8' if rear==14 else f'cascade_v8_{rear}'
root=D/folder
root.mkdir(exist_ok=True)
a=next(iter(pickle.load(open(D/'chain/scene.pkl','rb')).values()))
roads=a['map_features']
e=a['object_track']['ego']['state']
o=e['position'][3,:2]
h=e['heading'][3]
R=np.array([[np.cos(h),-np.sin(h)],[np.sin(h),np.cos(h)]])
def world(x,y,v):
    return [*(o+np.array([x,y])@R.T),h,*(np.array([v,0])@R.T),4.8,1.95]
def local(v):
    return [*((np.array(v[:2])-o)@R),float(v[2]-h),*(np.array(v[3:5])@R),*v[5:]]
def run(seed,gap,offset,brake,replay=None):
    p=SettlingPlanner(roads,tree)
    p.short_stop=p.braking_only=True
    speed=9.
    def lead(t):
        u=min(t,3.) if brake else t
        return world(12+speed*u-(1.5*max(u,0)**2 if brake else 0),3.4,speed-(3*max(u,0) if brake else 0))
    f=[dict(ego=lead(t),B=world(12-gap+speed*t,3.4,speed),C=world(12-gap-rear+speed*t,3.4+offset,speed)) for t in np.arange(-1.5,.1,.5)]
    logs=[]
    for tick in range(3,15,2):
        pred,_=sample(m,f[-5:],seed,tick,roads,['B','C'])
        assert set(pred['model'])=={'B','C'}
        target={k:v for k,v in pred['model'].items() if replay is None or k!='B'}
        actions,paths=p.plan(f[-1],target,bounded_step)
        logs.append(dict(tick=tick,pred=pred,actions=actions,paths=paths))
        for j in (0,1):
            q={'ego':lead((tick+j-2)*.5)}
            if replay is not None:q['B']=replay[tick+j+1]['B']
            for k,w in actions.items():
                x,y,vx,vy,theta,_=w[j]
                q[k]=[x,y,theta,vx,vy,4.8,1.95]
            f.append(q)
    return f,dict(frames=[{k:local(v) for k,v in q.items()} for q in f],logs=logs)
if __name__=='__main__':
    tree=index_roads(roads)
    m=load()
    m.diffuser.constrain_mode=['map']
    m.diffuser.constraint_gamma=[1.]
    for seed in range(int(sys.argv[1]),int(sys.argv[2])):
        for gap,offset in [(16,0),(20,0),(16,3.4)]:
            dest=root/f'{seed}_{gap}_{offset}.json'
            if dest.exists():continue
            base,s=run(seed,gap,offset,False)
            brake,b=run(seed,gap,offset,True)
            _,hold=run(seed,gap,offset,False,base)
            _,transfer=run(seed,gap,offset,False,brake)
            assert s['logs'][0]['actions']==b['logs'][0]['actions']
            assert hold['logs'][0]['actions']==transfer['logs'][0]['actions']
            data=dict(seed=seed,gap=gap,offset=offset,base=s,brake=b,hold=hold,transfer=transfer)
            tmp=dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(data,default=float))
            tmp.replace(dest)
            print(dest.name,flush=True)
