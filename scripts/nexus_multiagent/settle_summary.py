"""Common native metrics. Keep regression rows even when a version fails."""
from settle_eval import frame,gap,lane,roads,key,Polygon,corners,np
from verify_native_joint import load,read,rows,D,H
import csv,json
out=H/'report/nexus_multiagent/livev8'
pair=['629900ac7e1057e7','dfac1ff27dff582e']
summary=[]
base=None
for version in ['livev5','livev6','livev7','livev8','idm']:
    isidm=version=='idm'
    if isidm:
        p=D/'chain/idm.json'
        stats=read(out/'control.json')['idm']
    else:
        d=D/version/'chain'
        p=d/'nx.json'
        stats=read(out.parent/version/'control.json')['new']
        assert read(d/'nx_07.json')['status']=='success'
        events=rows(d/'live.jsonl')
        assert len(events)==15
        assert len(events[3]['commands'])==7
    r,f=load(p)
    if base is None:base=f
    for g,h in zip(base[:4],f[:4]):
        assert g.keys()==h.keys()
        for k in g:np.testing.assert_allclose(g[k]['box'],h[k]['box'],atol=.001,rtol=0)
    final=f[-1][key]['box']
    road,offset,angle=lane(final)
    car=Polygon(corners(final))
    coverage=car.intersection(Polygon(roads[road]['polygon']).buffer(0)).area/car.area
    pair_distance=[];queue_gap=[];overlap=[]
    for j in range(30,151):
        a=frame(f,j/10)
        queue_gap.append(gap(a))
        x,y=[Polygon(corners(a[k])) for k in pair]
        pair_distance.append(x.distance(y));overlap.append(x.intersection(y).area)
    row=dict(version=version,pdm=stats['pdm']['score'],ego_contact=stats['hit'] is not None,overlap_pairs=len(stats['traffic_pairs']),min_queue_gap_m=min(queue_gap),final_lane=road,offset_m=offset,angle_deg=angle,in_lane_fraction=coverage,final_speed=np.linalg.norm(f[-1][key]['velocity'][:2]),pair_min_gap_m=min(pair_distance),pair_max_overlap_m2=max(overlap))
    summary.append({k:round(float(v),5) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
with open(out/'all_versions.csv','w') as fp:
    w=csv.DictWriter(fp,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
