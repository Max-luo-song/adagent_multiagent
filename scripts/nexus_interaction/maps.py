"""Restore stable nuPlan IDs and directed local lane paths from read-only data."""
import os
import json
import sqlite3
from functools import lru_cache
from pathlib import Path
import numpy as np
import shapely
from pyproj import Transformer

D=Path(os.environ.get('IG_OUT','artifacts/nexus_interaction/v1'))
ROOT=Path(os.getenv('NUPLAN_MAPS_ROOT','data/nuPlan/maps'))


@lru_cache(maxsize=12)
def connect(p):
    return sqlite3.connect('file:'+str(p)+'?mode=ro&immutable=1',uri=True)


@lru_cache(None)
def city(name):
    version=json.loads((ROOT/'nuplan-maps-v1.0.json').read_text())[name]['version']
    c=connect(ROOT/name/version/'map.gpkg')
    crs=c.execute("select * from meta where key='projectedCoordSystem'").fetchone()[-1]
    return c,Transformer.from_crs('EPSG:4326',crs,always_xy=True),version


def extract(s):
    db=connect(s['database'])
    token=(bytes.fromhex(s['token']),)
    x,y,w,i,j,k,ts=db.execute('select x,y,qw,qx,qy,qz,p.timestamp from ego_pose e join lidar_pc p on e.token=p.ego_pose_token where p.token=?',token).fetchone()
    assert ts==s['timestamp_us']
    h=np.arctan2(2*(w*k+i*j),1-2*(j*j+k*k))
    R=np.array([[np.cos(h),-np.sin(h)],[np.sin(h),np.cos(h)]])
    rows=db.execute('select x,y,hex(track_token) from lidar_box where lidar_pc_token=?',token).fetchall()
    hist=np.load(D/f"{s['uid']:03d}.npz")['history']
    ids=['ego']
    err=[]
    if len(hist)>1:
        xy=(np.array([r[:2] for r in rows])-[x,y])@R
        dist=np.linalg.norm(xy[:,None]-104*hist[None,1:,4,:2],axis=-1)
        for idx,d in zip(dist.argmin(0),dist.min(0)):
            ids.append(rows[idx][2] if d<0.15 else None)
            err.append(float(d))
    assert len(set(filter(None,ids)))==sum(bool(a) for a in ids)
    c,tr,version=city(s['map_name'])
    lon,lat=tr.transform(x,y,direction='INVERSE')
    paths=[]
    for fid,geom,lane,conn,src,dst in c.execute("""
        select b.fid,b.geom,b.lane_fid,b.lane_connector_fid,c.exit_lane_fid,c.entry_lane_fid
        from rtree_baseline_paths_geom r cross join baseline_paths b
        left join lane_connectors c on c.fid=b.lane_connector_fid
        where r.id=b.fid and r.minx<? and r.maxx>? and r.miny<? and r.maxy>?""",
        (lon+.0023,lon-.0023,lat+.0017,lat-.0017)):
        offset=8+[0,32,48,48,64][(geom[3]>>1)&7]
        g=shapely.from_wkb(geom[offset:])
        pos=(np.column_stack(tr.transform(*shapely.get_coordinates(g).T))-[x,y])@R
        if len(pos)>1 and np.min(np.linalg.norm(pos,axis=1))<155:
            paths.append([fid,lane,conn,src,dst,pos.round(3).tolist()])
    return dict(ids=ids,error=err,origin=[x,y,h],version=version,paths=paths)


if __name__=='__main__':
    for s in json.loads((D/'manifest.json').read_text())['samples']:
        dst=D/f"map_{s['uid']:03d}.json"
        if not dst.exists():
            data=extract(s)
            dst.write_text(json.dumps(data))
            if s['uid']%32==0:
                print(s['uid'],len(data['paths']),max(data['error'],default=0))
