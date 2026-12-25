"""Offline comparison of actual samples only. No interpolation between risk levels."""
from pathlib import Path
import json
import numpy as np
from score6 import *


def pack(row):
    def result(x):
        m=x['score']
        choice=x.get('choice',{})
        ids=[k for k,a in zip(choice.get('ids',[]),choice.get('strength',[])) if a>0]
        return dict(risk=round(m['risk']*100,2),n=m['n'],ids=ids,valid=m['valid'],
                    bg=np.round(x['paths']['bg'],3).tolist(),**{
                    p:dict(ego=np.round(x['paths'][p],3).tolist(),gap=m[p]['gap'],
                           side=m[p]['side'],peak=m[p]['peak']) for p in POLICIES})
    return dict(layout=row['layout'],seed=row['seed'],draw=row['draw'],
                base=result(row['base']),runs=[[result(entry(row,b,l)) for b in BRANCHES] for l in LEVELS[1:]])


if __name__=='__main__':
    rows=read('evaluated')
    data=dict(rows=list(map(pack,rows)),summary=list(read('metrics').values()),a=A.round(4).tolist())
    REPORT.mkdir(parents=True,exist_ok=True)
    html=Path(__file__).with_name('view.html').read_text()
    (REPORT/'index.html').write_text(html.replace('__DATA__',json.dumps(data,separators=(',',':'))))
