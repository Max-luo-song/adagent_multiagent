"""Prospective holdout, with the original six vehicle roles and map."""
import json
from pathlib import Path
from scenes import ROOT,scene,IDS

OUT=ROOT/'artifacts/nexus_multiagent/risk_router_v5'
REPORT=ROOT/'report/nexus_multiagent/risk_router_v5'
# Disjoint from V3/V4. Do not alter after viewing scores.
TEST=[(6,8,11),(7,7,17),(8,9,14),(9,8,12),(10,10,11),(11,6,17),
      (12,8,16),(13,9,12),(8,11,16),(7,12,19),(14,10,14),(10,5,19)]
SEEDS=(1231,1331)


def held_scene(i):
    frames,roads=scene(0)
    b,c,d=TEST[i]
    for f in frames:
        for k,x in zip(IDS,[-b,-c,d,-c-19]):
            f[k][0]=f['ego'][0]+x
    return frames,roads


def save(name,data):
    p=OUT/(name+'.json')
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False))
    tmp.replace(p)


def read(name):
    return json.loads((OUT/(name+'.json')).read_text())
