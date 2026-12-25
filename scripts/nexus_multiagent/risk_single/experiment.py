"""Standalone paired stress test on a three-lane straight road. SI units."""
import json
from collections import Counter
import numpy as np
from sample_bank import OUT

DT = .05
T = np.arange(81)*DT
BIAS = (.5, 1., 1.5)
MARGIN = .35


def lane(x, speed, start, end, duration):
    u = np.minimum(T/duration, 1.)
    y = start + (end-start)*u**3*(10-15*u+6*u*u)
    vy = (end-start)*30*u**2*(1-u)**2/duration
    return np.column_stack((x, y, np.arctan2(vy, speed), speed))


def probes():
    paths = {}
    for side, offset in [('M',0),('L',3.6),('R',-3.6)]:
        for d in range(5 if side=='M' else 3):
            v = np.maximum(0.,10-d*T)
            x = 10*T if not d else (100-v*v)/(2*d)
            paths[side+str(d)] = lane(x,v,0.,offset,3.5)
    return paths


def clearance(a,b):
    """Minimum separating-axis gap over time for 4.7 x 1.9 m boxes."""
    dx,dy = a[...,0]-b[...,0], a[...,1]-b[...,1]
    angle = a[...,2]-b[...,2]
    c,s = np.abs(np.cos(angle)), np.abs(np.sin(angle))
    def gap(h):
        u,v = np.cos(h),np.sin(h)
        return np.maximum(abs(dx*u+dy*v)-2.35*(1+c)-.95*s,
                          abs(dy*u-dx*v)-.95*(1+c)-2.35*s)
    return np.maximum(gap(a[...,2]),gap(b[...,2])).min(axis=-1)


def background(gap,raw,bias):
    # Track one sampled speed curve with finite acceleration and jerk.
    speed = np.linalg.norm(np.asarray(raw)[:8,3:5],axis=1)
    target = np.interp(T,np.arange(9)*.5,np.r_[10.,speed])
    v,x,a = 10.,-float(gap),0.
    rows = [[x,-3.6,0.,v]]
    for t,w in zip(T[1:],target[1:]):
        error = (w+bias*min(t,2.)-v)/.5
        a = np.clip(np.clip(error,a-3*DT,a+3*DT),-3.5,2.5)
        x += v*DT+.5*a*DT**2
        v += a*DT
        rows.append([x,-3.6,0.,v])
    return np.array(rows)


PROBES = probes()
P = np.stack(list(PROBES.values()))


def evaluate(gap,raw,event):
    a = lane(15+6*T,np.full_like(T,6.),3.6,0. if event else 3.6,3.)
    a_gap = clearance(P,a)
    options = []
    for bias in (0.,*BIAS):
        b = background(gap,raw,bias)
        b_gap = clearance(P,b)
        safe = [k for k,g in zip(PROBES,np.minimum(a_gap,b_gap)) if g >= MARGIN]
        valid = bool(np.isfinite(b).all() and b[:,3].min()>=0 and
                     clearance(a,b)>=MARGIN and b_gap[0]>=MARGIN)
        options.append(dict(bias=bias,safe=safe,valid=valid,b=b.tolist()))
    base = options[0]
    chosen = base
    reason = 'no_trigger'
    if a_gap[0] < MARGIN:
        reason = 'invalid_base' if not base['valid'] else 'no_gain'
        if base['valid']:
            gains = [o for o in options[1:] if o['valid'] and o['safe']
                     and set(o['safe']) < set(base['safe'])]
            if gains:
                chosen = min(gains,key=lambda o:(len(o['safe']),o['bias']))
                reason = 'enhanced'
    return dict(event=event,reason=reason,a=a.tolist(),base=base,chosen=chosen,
                trials=[{k:v for k,v in o.items() if k!='b'} for o in options],
                removed=sorted(set(base['safe'])-set(chosen['safe'])))


def run(bank):
    cases = []
    for row in bank:
        for i,draw in enumerate(row['draws']):
            for event in (True,False):
                cases.append(dict(gap=row['gap'],seed=row['seed'],draw=i,
                                  **evaluate(row['gap'],draw['model']['B'],event)))
    return cases


if __name__ == '__main__':
    cases = run(json.loads((OUT/'bank.json').read_text()))
    (OUT/'cases.json').write_text(json.dumps(cases,allow_nan=False))
    print(Counter(c['reason'] for c in cases))
    for g in sorted(set(c['gap'] for c in cases)):
        print(g,Counter(tuple(c['removed']) for c in cases if c['event'] and c['gap']==g))
