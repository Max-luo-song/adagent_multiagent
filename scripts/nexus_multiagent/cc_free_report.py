"""Audit joint-draw selection, compare paired histories and export CC shortlists."""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from shapely.geometry import Polygon, LineString
from shapely.ops import unary_union
from shapely.prepared import prep

from cc_bank import ROOT, TYPES, LAYOUTS, NAMES
from cc_free import DEST, USE_YAW, MIRROR
from cc_bank_report import audit, responses
from cascade_check import corners


def verify_draws(record):
    assert record.get("mirrored",False)==MIRROR
    assert record.get("model_yaw",False)==USE_YAW
    for tick, roll in enumerate(record["decisions"]):
        assert "limits" not in roll and "supervisor" not in record
        assert len(roll["draws"]) == 4
        assert np.argmin(roll["costs"]) == roll["winner"]
        assert roll["prediction"] == roll["draws"][roll["winner"]]
        assert len({d["hash"] for d in roll["draws"]}) == 1
        assert all(set(d["model"]) == set(NAMES) for d in roll["draws"])
        for key in NAMES:
            for j, command in enumerate(roll["actions"][key]):
                state = record["frames"][2*tick+j][key]
                velocity = np.asarray(roll["prediction"]["model"][key][j][3:5])
                if USE_YAW:
                    yaw = roll["prediction"]["model"][key][j][2]
                    velocity = np.hypot(*velocity)*np.array([np.cos(yaw),np.sin(yaw)])
                heading = state[2]
                forward = np.array([np.cos(heading),np.sin(heading)])
                speed = max(0.,forward @ state[3:5])
                target = max(0.,forward @ velocity)
                limited = np.clip(target,max(0.,speed-1.75),speed+1.75)
                cap = min(.32,.04*(speed+limited))
                turn = np.angle(np.exp(1j*(np.arctan2(*velocity[::-1])-heading)))
                turn = np.clip(turn,-cap,cap) if limited>.1 and target>0 else 0.
                expected = limited * np.array([np.cos(heading+turn),np.sin(heading+turn)])
                np.testing.assert_allclose(command[2:4],expected,atol=1e-7)
                np.testing.assert_allclose(command[5],2*turn,atol=1e-7)


def quality(record):
    stats = audit(record)
    if record["policy"] == "nexus":
        verify_draws(record)
    lanes = unary_union([LineString(line).buffer(1.8) for line in record["centerlines"]])
    road = prep(lanes)
    track = np.asarray([[f[k] for k in NAMES] for f in record["frames"]])
    outside = 0
    for tick in range(161):
        i = min(15,tick//10)
        change = track[i+1] - track[i]
        change[:,2] = np.angle(np.exp(1j*change[:,2]))
        for state in track[i] + (tick/10-i)*change:
            if not road.covers(Polygon(corners(state))):
                outside += 1
    stats["outside_body_samples"] = outside
    stats["progress"] = np.round((track[-1,:,0]-track[0,:,0])*np.sign(track[0,:,3]),2).tolist()
    stats["max_lateral"] = np.round(abs(track[:,:,1]-track[0,:,1]).max(axis=0),2).tolist()
    return stats


def evaluate(name):
    result = dict(title=TYPES[name.split('_')[0]],layout=int(name.split('_')[1]))
    records = {}
    for policy,folder in (("nexus",DEST),("idm",ROOT)):
        control,event = [json.loads((folder/f"{name}_{flag}_{policy}.json").read_text()) for flag in (0,1)]
        for flag,r in enumerate((control,event)):
            assert f'{r["kind"]}_{r["layout"]}_{r["event"]}_{r["policy"]}' == f'{name}_{flag}_{policy}'
        assert control["history"] == event["history"]
        if policy=="nexus":
            assert control["decisions"][0] == event["decisions"][0]
            result["roads"]=control["centerlines"]
        else:
            assert control["history"] == records["nexus"][0]["history"]
            for branch,r in enumerate((control,event)):
                assert [f['ego'] for f in r['frames']] == [f['ego'] for f in records['nexus'][branch]['frames']]
        records[policy] = (control,event)
        stats = [quality(r) for r in (control,event)]
        cutoff = min((s["first_contact_s"] for s in stats if s["first_contact_s"] is not None),default=9.)
        frames = [control["frames"],event["frames"]]
        effects = responses(*frames,cutoff)
        result[policy] = dict(frames=frames,stats=stats,cutoff=cutoff,effects=effects,
                              ordered=len({v["onset"] for v in effects.values()})>=2,
                              clear=all(s["min_gap_m"]>0 and not s["outside_body_samples"] for s in stats))
    cutoff = min(result[p]["cutoff"] for p in records)
    for p in records:
        result[p]["common"] = responses(*result[p]["frames"],cutoff)
    return result


def rank(d):
    n,i=d["nexus"],d["idm"]
    return (n["clear"] and n["ordered"],i["clear"],len(n["common"])-len(i["common"]),
            sum(x["delta_mps"]<0 for x in n["common"].values()),
            len(n["effects"]), min(s["min_gap_m"] for s in n["stats"]))


def replay_template(entries,selected,limit=5):
    template=Path(__file__).with_name("cc_bank.html").read_text()
    header=template.index('<nav aria-label="推荐回放">')
    end=template.index('</nav>',header)
    buttons=''.join(f'<button data-case="{k}">{entries[k]["title"]} {chr(65+entries[k]["layout"])}</button>' for k in selected[:limit])
    template=template[:header]+'<nav aria-label="精选回放">'+buttons+template[end:]
    template=template.replace("select.value=guarded?'block_4':'opposing_4'", "select.value=Object.keys(data)[0]")
    template=template.replace("车心在路内","车身在路内").replace("车心离所有道路中心线都超过 1.8 米记为出界","车框在任一 50 毫秒采样点超出道路多边形即记为出界")
    template=template.replace("stats.center_outside_lane_frames","stats.outside_body_samples").replace("车心出界","车身出界")
    template=template.replace("Nexus 联合规划","Nexus 联合采样").replace("五车交互实验室","Nexus V4 · 五车交互")
    template=template.replace("const effect=group.effects[k]","const effect=(mode.value==='pair'?group.common:group.effects)[k]")
    template=template.replace("Object.values(d[policy].effects)","Object.values(mode.value==='pair'?d[policy].common:d[policy].effects)")
    template=template.replace("describeChain(group.limits?.[event][i])","""event ?
    '已响应　'+(Object.entries(mode.value==='pair'?group.common:group.effects)
    .filter(([k,a])=>a.onset<=t).sort((a,b)=>a[1].onset-b[1].onset)
    .map(([k,a])=>names[controls.indexOf(k)]+'车 '+a.onset.toFixed(1)+'s').join('　')||'暂无')
    :'红车未触发危险事件'""")
    template=template.replace("<th>首次响应</th>","<th>比无事件快慢 km/h</th><th>首次响应</th>")
    template=template.replace("const active=effect", """const ref=group.frames[0]
    const dv=3.6*(Math.hypot(p[3],p[4])-Math.hypot(...[3,4].map(n=>(1-u)*ref[i][k][n]+u*ref[i+1][k][n])))
    const diff=event?(dv>0?'+':'')+dv.toFixed(1):'—'
    const active=effect""").replace("<td>'+change+","<td>'+diff+'</td><td>'+change+")
    template=template.replace("const source=group.limits", """if(active){
      ctx.beginPath();ctx.arc(X(p[0]),Y(p[1]),scale*2.95,0,2*Math.PI)
      ctx.strokeStyle=color;ctx.lineWidth=2;ctx.stroke()
    }
    const source=group.limits""")
    template=template.replace("两分支中任一分支首次接触之后的数据都不计入响应。","双策略对比按四段轨迹中最早接触时刻截断，单策略按自身两分支截断。下拉菜单计数按 Nexus 自身窗口。")
    template=template.replace("接触后的画面只供排查。","发生接触的一侧停在首次接触时刻。彩圈表示已达到响应阈值。")
    template=template.replace("const fs=d[p].frames[e]", """const fs=d[p].frames[e]
   const at=Math.min(t,d[p].stats[e].first_contact_s??8),i=Math.min(15,Math.floor(2*at)),u=2*at-i""")
    template=template.replace("const ctx=$('road'+panel)", """const at=Math.min(t,stats.first_contact_s??8),i=Math.min(15,Math.floor(2*at)),u=2*at-i
  const ctx=$('road'+panel)""")
    template=template.replace("ctx.fillStyle='#172e38'", """if(stats.first_contact_s!==null && t>=stats.first_contact_s)
    $('chain'+panel).textContent='已接触 · 画面暂停在 '+at.toFixed(2)+' 秒'
  ctx.fillStyle='#172e38'""")
    template=template.replace("const diff=event?", "const diff=event&&at<group.cutoff?")
    return template


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    entries = {}
    for kind in TYPES:
        for layout in LAYOUTS:
            key=f"{kind}_{layout}"
            entries[key]=evaluate(key)
    order=sorted(entries,key=lambda k:rank(entries[k]),reverse=True)
    selected=[k for k in order if rank(entries[k])[0] and rank(entries[k])[2]>0
              and len({v["onset"] for v in entries[k]["nexus"]["common"].values()})>=2]
    order=selected+[k for k in order if k not in selected]
    rows=[]
    for k in order:
        for policy in ("nexus","idm"):
            group=entries[k][policy]
            a,b=group["stats"]
            rows.append(dict(case=k,policy=policy,selected=int(k in selected),clear_pair=int(group["clear"]),
                             ordered=int(group["ordered"]),responses=len(group["effects"]),
                             common_responses=len(group["common"]),
                             slower_at_onset=sum(v["delta_mps"]<0 for v in group["common"].values()),
                             faster_at_onset=sum(v["delta_mps"]>0 for v in group["common"].values()),
                             min_gap_m=b["min_gap_m"],
                             control_gap_min_m=a["min_gap_m"],contact=b["first_contact_s"],
                             control_contact=a["first_contact_s"],body_out=b["outside_body_samples"],
                             control_body_out=a["outside_body_samples"],center_out=b["center_outside_lane_frames"],
                             **{key:group["effects"].get(key,{}).get("onset") for key in NAMES}))
    with (out/"metrics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    template=replay_template(entries,selected)
    data={k:entries[k] for k in order}
    (out/"index.html").write_text(template.replace("__CASES__",json.dumps(data,ensure_ascii=False,separators=(',',':'))))
    for name, keys in (("selected",selected),("full",order)):
        if not keys:
            continue
        payload={k:{p:{field:v for field,v in entries[k][p].items() if field!="frames"} for p in ("nexus","idm")} for k in keys}
        manifest=dict(selected=selected,cases=payload,model_yaw=USE_YAW,mirrored=MIRROR,dt=.5,columns=["x","y","heading","vx","vy","length","width"])
        with ZipFile(out/f"{name}.zip","w",ZIP_DEFLATED) as z:
            for k in keys:
                for policy,folder in (("idm",ROOT),("nexus",DEST)):
                    for flag in (0,1):
                        file=folder/f"{k}_{flag}_{policy}.json"
                        z.write(file,file.name)
            z.writestr("manifest.json",json.dumps(manifest,indent=2))
            subset=io.StringIO()
            writer=csv.DictWriter(subset,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(row for row in rows if row["case"] in keys)
            z.writestr("metrics.csv",subset.getvalue())
            z.writestr("index.html",template.replace("__CASES__",json.dumps(
                {k:data[k] for k in keys},ensure_ascii=False,separators=(',',':'))))
            if (out/"README.md").exists():
                z.write(out/"README.md","README.md")
        with ZipFile(out/f"{name}.zip") as z:
            assert z.testzip() is None and len(z.namelist())==len(keys)*4+3+int((out/"README.md").exists())
    print(selected)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("output",type=Path)
    main(cli.parse_args().output)
