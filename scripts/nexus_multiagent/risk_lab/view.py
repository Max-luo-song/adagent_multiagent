from pathlib import Path
import json
import numpy as np
from evaluate import MODES,read,A,DELAYS,OUT,LAYOUTS
from scenes import REPORT

if __name__=='__main__':
    data=[]
    for c in read('rollouts'):
        row={k:c[k] for k in ('layout','seed','draw','pick','count')}
        row['runs']=[]
        for name in MODES:
            r=c['runs'][name]
            paths=np.array(r['traffic'])
            entry=dict(count=r['count'],fallback=r['fallback'],x=paths[:,:,0].round(4).tolist(),ego=[])
            for response in r['response']:
                entry['ego'].append(dict(path=np.array(response['ego']).round(5).tolist(),
                    peak=response['peak'],gap=response['gap'],side=response['side'],closest=response['closest']))
            row['runs'].append(entry)
        data.append(row)
    result=dict(rows=data,a=A.round(5).tolist(),layouts=LAYOUTS)
    REPORT.mkdir(exist_ok=True,parents=True)
    html=Path(__file__).with_name('lab.html').read_text()
    (REPORT/'index.html').write_text(html.replace('__DATA__',json.dumps(result,separators=(',',':'))))
