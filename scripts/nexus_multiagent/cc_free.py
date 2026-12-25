"""Receding-horizon selection of complete joint Nexus draws, without scripted maneuvers."""
import json
import os
import numpy as np
from cc_bank import CASES, NAMES, ROOT, history, setup

USE_YAW = os.environ.get("CC_MODEL_YAW") == "1"
MIRROR = os.environ.get("CC_MIRROR") == "1"
DEST = ROOT.with_name("cc_free_mirror_v4" if MIRROR else "cc_free_yaw_v4" if USE_YAW else "cc_free_v4")


def candidate(frame, pred, lines, step, use_yaw=False):
    """Integrate model velocities. Score whole draws over three seconds."""
    trajectories = []
    commands = {}
    for key in NAMES:
        s = frame[key]
        xy, heading, velocity = np.array(s[:2]), s[2], np.array(s[3:5])
        path = [s[:5]]
        commands[key] = []
        for point in pred["model"][key][:6]:
            target = np.asarray(point[3:5])
            if use_yaw:
                target = np.linalg.norm(target)*np.array([np.cos(point[2]),np.sin(point[2])])
            delta, velocity, heading, turn = step(heading, velocity, target)
            xy = xy + delta
            path.append([*xy, heading, *velocity])
            if len(commands[key]) < 2:
                commands[key].append([*xy, *velocity, heading, 2*turn])
        trajectories.append(path)
    # Only extrapolate from the currently observed state of the scripted actor.
    x, y, angle, vx, vy = frame["ego"][:5]
    trajectories.append([[x+t*vx, y+t*vy, angle, vx, vy] for t in np.arange(7)*.5])
    z = np.asarray(trajectories)
    smooth = np.mean(np.diff(z[:-1,:,3:5], axis=1)**2)
    forward = np.stack([np.cos(z[:,:,2]),np.sin(z[:,:,2])], axis=-1)
    discs = z[:,:,None,:2] + forward[:,:,None,:] * np.array([-1.4,0.,1.4])[None,None,:,None]
    dense = np.concatenate([discs[:,1:], .5*(discs[:,1:]+discs[:,:-1])], axis=1)
    i,j = np.triu_indices(len(z),1)
    distances = np.linalg.norm(dense[i,:,:,None]-dense[j,:,None,:],axis=-1)
    risk = np.square(np.maximum(0.,2.55-distances.min(axis=(2,3)))).sum()
    a,b = np.asarray(lines,dtype=float).transpose(1,0,2)
    tangent = (b-a)/np.linalg.norm(b-a,axis=1,keepdims=True)
    normal = tangent[:,::-1]*[1.,-1.]
    lateral = abs(((dense[:-1,:,:,None,:]-a)*normal).sum(axis=-1)).min(axis=-1)
    edge = np.square(np.maximum(0., lateral-.9)).sum()
    return float(smooth + 4*risk + edge), commands


def run(model, case, sample, step):
    kind, layout, flag = case
    initial, lines, ego = setup(*case)
    frames = history(initial,ego)
    roads = {str(i):dict(type="LANE_SURFACE_STREET",polyline=np.linspace(*line,81))
             for i,line in enumerate(lines)}
    logs = []
    for tick in range(0,16,2):
        draws, _ = sample(model,frames[-5:],91+layout,tick+4,roads,initial,draws=4,mirror=MIRROR)
        options = [candidate(frames[-1], d, lines, step, USE_YAW) for d in draws]
        costs = [item[0] for item in options]
        assert np.isfinite(costs).all()
        winner = int(np.argmin(costs))
        actions = options[winner][1]
        logs.append(dict(prediction=draws[winner],actions=actions,draws=draws,costs=costs,winner=winner))
        for j in range(2):
            frame = {"ego":ego((tick+j+1)*.5)}
            for key in NAMES:
                x,y,vx,vy,h,_ = actions[key][j]
                frame[key] = [x,y,h,vx,vy,*initial[key][5:]]
            frames.append(frame)
    return dict(kind=kind,layout=layout,event=flag,policy="nexus",seed=91+layout,dt=.5,
                mirrored=MIRROR,model_yaw=USE_YAW,centerlines=lines,history=frames[:5],frames=frames[4:],decisions=logs)


if __name__ == "__main__":
    from agent_worker import sample, load, bounded_step
    DEST.mkdir(exist_ok=True)
    model = load()
    model.diffuser.constrain_mode = ["map"]
    model.diffuser.constraint_gamma = [1.]
    for case in sorted(CASES,key=lambda c:c[0]=="block") if MIRROR else CASES:
        path = DEST / ("%s_%d_%d_nexus.json" % case)
        if path.exists():
            continue
        result = run(model,case,sample,bounded_step)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,default=float))
        tmp.replace(path)
        print(path.name,flush=True)
