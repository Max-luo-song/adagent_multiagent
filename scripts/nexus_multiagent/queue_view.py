"""Two aligned camera crops around the same approaching vehicle."""
from verify_native_joint import *
from audit import cv2
import csv
k='f2c07282f22455b8'
front=['14d8976e18fc56c6','320fcd2e718456f5']
data=[load(p)[1] for p in [dest/'chain/nx.json',D/'chain/idm.json']]
x,y,_,_,h=data[0][3]['ego']['box']
R=np.array([[np.cos(h),-np.sin(h)],[np.sin(h),np.cos(h)]])
def local(b):
    return np.r_[(b[:2]-np.array([x,y]))@R,b[2:4],b[4]-h]
def xy(p):return np.rint(p*[22,-22]+[-155,138]).astype(np.int32)
def label(im,s,x,y,col=(245,237,225),size=.73):
    cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,col,2,cv2.LINE_AA)
def at(fs,t):
    j=int(t);a=fs[j];b=fs[min(15,j+1)]
    q={}
    for z in a:
        v=np.array(a[z]['box']);d=np.array(b.get(z,a[z])['box'])-v
        d[4]=np.angle(np.exp(1j*d[4]))
        q[z]=local(v+(t-j)*d)
    return q
def clearance(f):
    return min(Polygon(corners(f[k])).distance(Polygon(corners(f[j]))) for j in front if j in f)
video=cv2.VideoWriter(str(report/'queue_raw.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),20,(1440,820))
assert video.isOpened()
green=(125,230,65);orange=(45,186,254)
with open(report/'queue.csv','w') as fp:
    w=csv.writer(fp);w.writerow(['policy','t','x','y','distance_to_queue'])
    for i,fs in enumerate(data):
        for j in range(3,16):
            q=at(fs,j)
            w.writerow([i,j*.5,*q[k][:2],clearance(q)])
        print(i,min(clearance(at(fs,t/10)) for t in range(30,151)))
for tick in range(261):
    img=np.full((820,1440,3),(30,22,16),np.uint8)
    label(img,'3921f3   /   Same approaching car',22,40,size=.92)
    label(img,'Test car   f2c072',825,40,green)
    label(img,'Queue tracks',1150,40,orange)
    for i,fs in enumerate(data):
        t=min(3+tick/18,15 if not i else 9.4)
        f=at(fs,t)
        p=img[70+340*i:402+340*i]
        p[:]=(46,36,27)
        for z,b in sorted(f.items(),key=lambda pair:pair[0]==k):
            if b[1]>4 or b[1]<-7:continue
            color=green if z==k else orange if z in front else (119,104,91)
            if z==k:
                points=[local(np.array(q[z]['box']))[:2] for q in fs[3:int(t)+1]]+[b[:2]]
                cv2.polylines(p,[xy(np.array(points))],False,green,4,cv2.LINE_AA)
            poly=xy(corners(b))
            cv2.fillConvexPoly(p,poly,color,cv2.LINE_AA)
            cv2.polylines(p,[poly],True,(23,18,15),2)
        label(p,['Nexus + joint planner','WorldEngine IDM + route'][i],24,36)
        label(p,'Queue gap   %.2f m'%clearance(f),770,36)
        label(p,'%.2f s'%(t*.5),1260,36)
        if i and t==9.4:label(p,'Box overlap - paused',890,306,orange)
    label(img,'Native 2 Hz states   /   interpolated display   /   orange tracks may overlap each other   /   no scripted ego',22,792,size=.66)
    video.write(img)
video.release()
