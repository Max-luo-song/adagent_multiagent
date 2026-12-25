import json
from pathlib import Path
from dataset import REPORT
from benchmark import *

DISPLAY=('base','old','ranked','timed','cal','one','two')
if __name__=='__main__':
    raw,res,stats=read('held'),read('results'),read('scores')
    fb={i*4:{m:g[m][z] for m in ('base','old','timed','cal')}
        for g in read('feedback') for z,i in enumerate(g['indices'])}
    rows=[]
    for i,r in enumerate(stats):
        b,n=divmod(i,4)
        row=dict(layout=r['layout'],seed=r['seed'],draw=n,runs={})
        frame=held_scene(r['layout'])[0][-1]
        for k in DISPLAY:
            cars=natural(frame,res[b]['preds'][k][n])
            traffic=np.concatenate([A[None],cars])
            item=dict(ids=r[k]['ids'],count=r[k]['count'],bg=cars[:,:,0].round(4).tolist())
            for p in POLICIES:
                ego,acts=response(traffic,p)
                item[p]=dict(**r[k][p],ego=ego.round(4).tolist())
            if i in fb and k in fb[i]:
                g=fb[i][k]
                ego=np.array(g['ego'])
                bg=np.array(g['bg'])
                item['rolling']=dict(**observe(bg,ego,g['actions']),ego=ego.round(4).tolist(),
                                     bg=bg[:,:,0].round(4).tolist())
            row['runs'][k]=item
        rows.append(row)
    page=Path(__file__).with_name('view.html').read_text()
    REPORT.mkdir(parents=True,exist_ok=True)
    data=dict(rows=rows,a=A.round(5).tolist(),summary=read('summary'))
    (REPORT/'index.html').write_text(page.replace('__DATA__',json.dumps(data,separators=(',',':'))))
