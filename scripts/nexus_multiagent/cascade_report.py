"""Compare all paired runs, including failures and simultaneous responses."""
from cascade_check import *
from scene import pickle
from shapely.ops import unary_union
s=next(iter(pickle.load(open(D/'chain/scene.pkl','rb')).values()))
e=s['object_track']['ego']['state']
o=e['position'][3,:2]
h=e['heading'][3]
R=np.array([[np.cos(h),-np.sin(h)],[np.sin(h),np.cos(h)]])
lanes=unary_union([Polygon((v['polygon'][:,:2]-o)@R).buffer(0) for v in s['map_features'].values() if 'polygon' in v and v['type'].startswith('LANE_SURFACE') and len(v['polygon'])>2])
records=[]
for rear_dist in [14,22]:
    folder=D/('cascade_v8' if rear_dist==14 else 'cascade_v8_22')
    for gap_val,offset in [(16,0),(16,3.4),(20,0)]:
        for seed in [0,1,2,3,'idm']:
            d=json.loads((folder/f'{seed}_{gap_val}_{offset}.json').read_text())
            r=measure(d)
            r.update(rear_gap=rear_dist,policy='IDM' if seed=='idm' else 'V8')
            np.testing.assert_allclose(traj(d,'base','B')[0,0]-traj(d,'base','C')[0,0],rear_dist,atol=.0001)
            if seed!='idm':
                assert len({d[g]['logs'][0]['pred']['hash'] for g in arms})==1
                for x,y in [('base','brake'),('hold','transfer')]:
                    assert d[x]['logs'][0]['actions']==d[y]['logs'][0]['actions']
                for g in arms:
                    for j,log in enumerate(d[g]['logs']):
                        for k,cmd in log['actions'].items():
                            obs=traj(d,g,k)[2*j+1:2*j+3]
                            np.testing.assert_allclose(obs[:,:2],(np.array(cmd)[:,:2]-o)@R,atol=.0001)
            r['brake_coverage']=round(min(lanes.intersection(p).area/p.area for k in ('ego','B','C') for p in [Polygon(corners(z)) for z in traj(d,'brake',k)]),4)
            r['contact_arms']=','.join(hit[0] for hit in r['contacts'])
            records.append(r)
assert len(records)==30
out.mkdir(exist_ok=True,parents=True)
with open(out/'all.csv','w') as fp:
    w=csv.DictWriter(fp,fieldnames=records[0]);w.writeheader();w.writerows(records)
with open(out/'summary.csv','w') as fp:
    w=csv.writer(fp)
    w.writerow(['AB','BC','offset','policy','runs','rear_response','B_only_response','timed_chain_clear','contacts_in_brake','contacts_in_transfer','passed_seeds'])
    for a,b,z,mode in sorted({(r['gap'],r['rear_gap'],r['offset'],r['policy']) for r in records}):
        group=[r for r in records if (r['gap'],r['rear_gap'],r['offset'],r['policy'])==(a,b,z,mode)]
        passes=[r['seed'] for r in group if r['pass_chain']]
        row=[a,b,z,mode,len(group),sum(r['C_sec'] is not None for r in group),sum(r['replay_sec'] is not None for r in group),len(passes),*[sum(g in r['contact_arms'] for r in group) for g in ['brake','transfer']],passes]
        print(*row)
        w.writerow(row)
