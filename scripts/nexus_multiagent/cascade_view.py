from cascade_check import *
import sys
import cv2
colors={'ego':(74,86,255),'B':(130,223,56),'C':(247,182,61)}
def read(name):return json.loads((root/(name+'.json')).read_text())
def groups(d):
    ref=read(f"idm_{d['gap']}_{d['offset']}")
    return [(d,'base','base'),(d,'brake','base'),(d,'transfer','hold'),(ref,'brake','base')]
def html(default):
    cases={}
    for p in sorted(root.glob('[0-9]*_*.json')):
        d=read(p.stem)
        cases[p.stem]=dict(stats=measure(d),groups=[[[traj(doc,a,k).round(5).tolist() for k in colors] for a in [g,h]] for doc,g,h in groups(d)])
    if rear==14:
        extra=root.with_name('cascade_v8_22')
        for p in sorted(extra.glob('[0-9]*_*.json')):
            d=json.loads(p.read_text())
            ref=json.loads((extra/f"idm_{d['gap']}_{d['offset']}.json").read_text())
            pairs=groups(d)[:3]+[(ref,'brake','base')]
            cases['long_'+p.stem]=dict(stats=measure(d),groups=[[[traj(doc,a,k).round(5).tolist() for k in colors] for a in [g,h]] for doc,g,h in pairs])
    page=(__import__('pathlib').Path(__file__).with_name('cascade_page.html')).read_text()
    (out/'index.html').write_text(page.replace('DATA_HERE',json.dumps(cases)).replace('DEFAULT_HERE',default).replace('REAR_HERE',str(rear)))
def video(name):
    d=read(name)
    gs=groups(d)
    video=cv2.VideoWriter(str(out/'raw.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),20,(1560,1040))
    assert video.isOpened()
    def xy(z):return np.rint(np.array(z)*[14,-14]+[508,167]).astype(np.int32)
    def text(im,s,x,y,c=(240,235,226),scale=.62):
        cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,c,2,cv2.LINE_AA)
    for tick in range(301):
        t=min(6,max(0,(tick-20)/40))
        img=np.full((1040,1560,3),(32,24,16),np.uint8)
        text(img,'V8   /   Three-car response',22,38,scale=.94)
        for i,k in enumerate(colors):text(img,['A   Lead','B   Middle','C   Rear'][i],580+i*225,37,colors[k],.75)
        text(img,'%.2f s'%t,1400,37,scale=.81)
        for i,(doc,g,h) in enumerate(gs):
            p=img[61+i*229:284+i*229]
            p[:]=(46,36,26)
            text(p,['1   V8   /   A cruises','2   V8   /   A brakes','3   V8   /   A cruises, replay B from row 2','4   Straight-road IDM   /   A brakes'][i],20,28)
            speed=interp(traj(doc,g,'C'),t)[3]
            text(p,'C   %.1f m/s'%speed,750,28,colors['C'])
            for y in (-1.7,1.7,5.1,8.5):
                v=xy([0,y])[1]
                for x in range(0,1560,54):cv2.line(p,(x,v),(x+25,v),(115,103,86),1)
            for j,k in enumerate(colors):
                z=traj(doc,g,k)
                b=interp(z,t)
                q=interp(traj(doc,h,k),t)
                if i and j:
                    text(p,'%s delta  %.2f m'%(k,np.linalg.norm(b[:2]-q[:2])),900+j*210-160,28,colors[k])
                    ghost=xy(corners(q))
                    for a,l in enumerate(ghost):
                        for u in range(0,10,2):
                            other=ghost[(a+1)%4]
                            cv2.line(p,np.rint(l+(other-l)*u/10).astype(int),np.rint(l+(other-l)*(u+1)/10).astype(int),colors[k],1)
                path=np.vstack([z[:int(t*2)+1,:2],b[:2]])
                cv2.polylines(p,[xy(path)],False,colors[k],3,cv2.LINE_AA)
                poly=xy(corners(b))
                cv2.fillConvexPoly(p,poly,colors[k],cv2.LINE_AA)
                cv2.polylines(p,[poly],True,(26,21,18),2)
                text(p,'ABC'[j],*tuple(xy(b[:2])+[-7,7]),(19,14,11))
        text(img,'Dashed = paired control    /    2 Hz, slow motion    /    scripted A    /    gaps %d and %d m    /    seed %d    /    schematic lanes'%(d['gap'],rear,d['seed']),23,1015)
        video.write(img)
    video.release()
if __name__=='__main__':
    name=sys.argv[1]
    assert measure(read(name))['pass_chain']
    html(name);video(name)
