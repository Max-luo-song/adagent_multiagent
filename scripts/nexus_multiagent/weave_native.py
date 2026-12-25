"""V6 adaptation to observed map lanes, arbitrary headings and actor sizes."""
import numpy as np
from native_joint import Planner
from joint_geometry import risk
from cc_weave_plan import trajectories

T=np.arange(1,9)*.5


def rotation(h):
    return np.array([[np.cos(h),-np.sin(h)],[np.sin(h),np.cos(h)]])


def forecast(s,last):
    r=rotation(s[2])
    v=np.array(s[3:5])
    a=np.tile(np.asarray(s,float),(8,1))
    a[:,:2]+=T[:,None]*v
    if last is not None:
        decel=max(0.,2*(np.linalg.norm(last[3:5])-np.linalg.norm(v)))
        if decel>0.:
            u=np.minimum(T,np.linalg.norm(v)/decel)
            a[:,:2]-=(decel*u*(T-u/2))[:,None]*v/max(1.e-6,np.linalg.norm(v))
    b=a.copy()
    b[:,:2]-=(T-.45*(1-np.exp(-T/.45)))[:,None]*(v@r[:,1])*r[:,1]
    return a,b


class Weave(Planner):
    def candidates(self,k,s,raw):
        r=rotation(s[2])
        local=[0.,0.,0.,*(s[3:5]@r),*s[5:]]
        model=np.array(raw,float)
        model[:,2]-=s[2]
        model[:,3:5]=model[:,3:5]@r
        lanes=self.goals(s,r)
        p,c=trajectories(local,model,lanes)
        p[:,:,:2]=p[:,:,:2]@r.T+s[:2]
        p[:,:,2]+=s[2]
        p[:,:,3:5]=p[:,:,3:5]@r.T
        if self.lines is not None:
            dist,idx=self.lines.query(p[:,:,:2])
            directions=np.stack([np.cos(p[:,:,2]),np.sin(p[:,:,2])],axis=-1)
            align=(self.dirs[idx]*directions).sum(-1)
            c+=np.mean(18*np.maximum(0,dist-1.45)**2+6*np.maximum(0,.88-align)**2,axis=1)
            c+=.7*dist[:,-1]**2
        if k in self.previous:
            c+=.3*np.mean(np.sum((p[:,:5,:2]-self.previous[k][2:7,:2])**2,axis=2),axis=1)
        return np.concatenate([p,np.broadcast_to(s[5:7],(*p.shape[:2],2))],axis=2),c

    def choose(self,hist,draws,keys):
        keys=sorted(keys)
        frame=hist[-1]
        others=[forecast(v,hist[-2].get(k)) for k,v in frame.items() if k not in keys]
        pool=[]
        for draw in draws:
            paths=[]
            beam=[(0.,())]
            for i,k in enumerate(keys):
                p,c=self.candidates(k,frame[k],draw["model"][k])
                for a,b in others:
                    if np.min(np.linalg.norm(p[:,:,:2]-a[:,:2],axis=2))<16:
                        c+=risk(p,a)+.65*risk(p,b)
                pairs=[risk(q[:,None],p[None]) for q in paths]
                paths.append(p)
                children=[]
                for score,path in beam:
                    value=score+c
                    for j,m in enumerate(path):
                        value=value+pairs[j][m]
                    children.extend((float(v),path+(n,)) for n,v in enumerate(value))
                beam=sorted(children)[:64]
            score,choice=beam[0]
            pool.append((score,{k:paths[i][choice[i]] for i,k in enumerate(keys)}))
        self.scores=[x[0] for x in pool]
        assert np.isfinite(self.scores).all()
        winner=int(np.argmin(self.scores))
        self.previous=pool[winner][1]
        actions={}
        for k,p in self.previous.items():
            turns=2*np.diff([frame[k][2],*p[:2,2]])
            actions[k]=[[x,y,vx,vy,h,w] for (x,y,h,vx,vy,*_),w in zip(p,turns)]
        return actions,{k:p.tolist() for k,p in self.previous.items()},winner
