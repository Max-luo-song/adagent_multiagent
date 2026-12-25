"""Run the exploratory proposal audit and make blinded reference contact sheets."""
import json
from collections import Counter,defaultdict
import numpy as np
from PIL import Image,ImageDraw
from evaluate import D, data, recall, label, interpolate


def audit():
    expanded=defaultdict(list)
    for e in json.loads((D/'expanded.json').read_text()):
        expanded[e['uid']].append(e)
    extra=[]
    check=[]
    for uid in range(384):
        edges=expanded[uid]
        x,ok,m=data(uid)
        dense=interpolate(x)
        check.extend(recall(uid,x,ok,edges))
        for e in edges:
            ids=e['pair']
            extra.append(dict(eid=e['eid'],**label(dense[ids],ok[ids],e['point'])))
    print(len(extra),Counter(g['label'] for g in extra),sum(a['hit'] for a in check))
    (D/'expanded_labels.json').write_text(json.dumps(extra))
    (D/'expanded_cross.json').write_text(json.dumps(check))


def sheets():
    events=json.loads((D/'edges.json').read_text())
    gt=json.loads((D/'labels.json').read_text())
    rng=np.random.default_rng(125)
    chosen=[g['eid'] for g in gt if g['reason']=='ordered']
    for name,count in [('INDEPENDENT',12),('UNKNOWN',20)]:
        ids=[g['eid'] for g in gt if g['label']==name]
        chosen.extend(rng.choice(ids,count,replace=False).tolist())
    rng.shuffle(chosen)
    (D/'review.json').write_text(json.dumps(chosen))
    for page in range(2):
        image=Image.new('RGB',(1050,1080),'white')
        draw=ImageDraw.Draw(image)
        for n,idx in enumerate(chosen[page*30:page*30+30]):
            e=events[idx]
            x,ok,m=data(e['uid'])
            ox=210*(n%5)
            oy=180*(n//5)
            draw.rectangle((ox,oy,ox+209,oy+179),outline='#dddddd')
            draw.text((ox+4,oy+3),f"{idx} {e['kind']}",fill='#172548')
            draw.ellipse((ox+97,oy+64,ox+113,oy+80),fill='#ffd665')
            for k,i in enumerate(e['pair']):
                color=['#0063b0','#dc4224'][k]
                pos=x[i,:,:2]-e['point']
                for t,(a,b) in enumerate(pos):
                    if not ok[i,t]:
                        break
                    px,py=ox+105+5*a,oy+72-5*b
                    if ox+5<px<ox+204 and oy+17<py<oy+132:
                        draw.ellipse((px-2,py-2,px+2,py+2),fill=color)
                        if t%4==0:
                            draw.text((px,py),str(t//2),fill=color)
                # Independent occupancy estimate at original samples using point-to-box distance.
                h=x[i,:,2:4]
                lateral=np.stack([-h[:,1],h[:,0]],axis=1)
                d=np.stack([(pos*h).sum(1),(pos*lateral).sum(1)],axis=1)
                gap=np.linalg.norm(np.maximum(abs(d)-x[i,0,6:]/2,0),axis=1)
                row=oy+142+16*k
                draw.text((ox+5,row),'AB'[k],fill=color)
                for t,g in enumerate(gap):
                    col=ox+18+t*11
                    draw.rectangle((col,row,col+9,row+10),fill=('#555555' if not ok[i,t] else color if g<=1.6 else '#d0d9e3' if g<=4 else '#f0f2f4'))
        image.save(D/f'check_{page}.png')


if __name__=='__main__':
    sheets()
    audit()
