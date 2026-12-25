"""Frozen splits and shared input schema for the independent lab."""
import json
from scenes import ROOT,scene,IDS,LAYOUTS
from dataset import TEST
OUT=ROOT/'artifacts/nexus_multiagent/risk_control_v6'
REPORT=ROOT/'report/nexus_multiagent/risk_control_v6'
TRAIN=tuple(range(9))
VALID=(9,10,11)
NEW=[(6,7,13),(7,9,14),(8,6,12),(9,11,12),(10,7,15),(11,8,14),
     (12,6,15),(13,7,17),(8,10,13),(7,10,19),(14,8,17),(10,9,18)]
SEEDS=(1531,1631)
assert not set(NEW)&(set(TEST)|set(LAYOUTS))
LEVELS=(0.,.25,.5,.75,1.)
SCALE=.40  # desired fractional reduction of the 287-probe feasible set at r=1


def setup(i):
    frames,roads=scene(0)
    b,c,d=NEW[i]
    for f in frames:
        for k,x in zip(IDS,[-b,-c,d,-c-19]):
            f[k][0]=f['ego'][0]+x
    return frames,roads


def save(k,data):
    OUT.mkdir(exist_ok=True,parents=True)
    p=OUT/(k+'.json')
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False))
    tmp.replace(p)


def read(k):
    return json.loads((OUT/(k+'.json')).read_text())
