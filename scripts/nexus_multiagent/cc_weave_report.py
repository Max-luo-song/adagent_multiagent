"""Audit all paired replays and identify sustained, event-specific lane changes."""
import csv
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from cc_weave import DEST,TITLES,LAYOUTS,setup,history,NAMES,BRAKING,OFFSET,ROBUST
from cc_weave_plan import plan
from cc_bank_report import responses
from cc_report import score
from cc_free_report import replay_template

COLORS=dict(zip(NAMES,"绿蓝紫黄"))


def changes(frames):
    result={}
    for key in NAMES:
        y=np.array([f[key][1] for f in frames])
        for j in range(1,len(y)-2):
            lane=round(y[j]/3.6)
            if lane!=round(y[0]/3.6) and abs(lane)<=1 and max(abs(y[j:j+3]-3.6*lane))<.8:
                result[key]=dict(time=j/2,lane=lane,direction="上" if y[j]>y[0] else "下")
                break
    return result


def audit(d):
    initial,roads,ego=setup(d["kind"],d["layout"],d["event"])
    assert d["history"]==history(initial,ego) and d["centerlines"]==roads
    fs=d["frames"]
    assert fs[0]==d["history"][-1] and len(fs)==17
    for j,f in enumerate(fs):
        np.testing.assert_allclose(f["ego"],ego(j/2))
        assert set(f)=={"ego",*NAMES}
    if d["policy"]=="nexus":
        assert d["seed"]==231+d["layout"]+OFFSET
        prev=None
        assert len(d["decisions"])==8
        for tick,row in enumerate(d["decisions"]):
            assert len(row["draws"])==4 and all(set(v["model"])==set(NAMES) for v in row["draws"])
            last=(fs[2*tick-1] if tick else d["history"][-2])["ego"]
            same,prev=plan(fs[2*tick],row["draws"],prev,last if BRAKING else None)
            assert same["options"]==row["options"] and same["winner"]==row["winner"]
            assert row["prediction"]==same["prediction"]
            np.testing.assert_allclose(row["costs"],same["costs"])
            for key in NAMES:
                np.testing.assert_allclose(row["actions"][key],same["actions"][key])
                np.testing.assert_allclose([fs[2*tick+j][key][:5] for j in [1,2]],prev[key][:2])
    stats=score(d)
    a=np.asarray([[f[k] for k in f] for f in fs])
    samples=np.array([a[:-1]+u*(a[1:]-a[:-1]) for u in np.arange(10)/10]).reshape(-1,5,7)
    samples=np.concatenate([samples,a[-1:]])
    extent=abs(samples[:,:,1])+2.35*abs(np.sin(samples[:,:,2]))+.95*abs(np.cos(samples[:,:,2]))
    stats["outside_body_samples"]=int((extent>5.4).sum())
    stats.pop("center_outside_lane_frames")
    return stats


def evaluate(kind,layout):
    key=f"{kind}_{layout}"
    d=dict(title=TITLES[kind],layout=layout)
    reference=None
    for policy in ["nexus","idm"]:
        records=[json.loads((DEST/f"{key}_{e}_{policy}.json").read_text()) for e in [0,1]]
        assert all((r["policy"],r["event"],r["kind"],r["layout"])==(policy,e,kind,layout) for e,r in enumerate(records))
        if reference is None:
            reference=records[0]["history"]
            assert records[0]["decisions"][0]==records[1]["decisions"][0]
        assert all(r["history"]==reference for r in records)
        stats=list(map(audit,records))
        frames=[r["frames"] for r in records]
        d["roads"]=records[0]["centerlines"]
        cutoff=min([s["first_contact_s"] for s in stats if s["first_contact_s"] is not None]+[9])
        effects=responses(*frames,cutoff)
        moved=changes(frames[1])
        control=changes(frames[0])
        fresh={k:v for k,v in moved.items() if k not in control and v["time"]+1<cutoff}
        d[policy]=dict(stats=stats,frames=frames,cutoff=cutoff,effects=effects,changes=fresh,
                       ordered=len({v["onset"] for v in effects.values()})>1,
                       clear=all(s["min_gap_m"]>0 and not s["outside_body_samples"] for s in stats))
    for p in ["nexus","idm"]:
        d[p]["common"]=responses(*d[p]["frames"],min(d["idm"]["cutoff"],d["nexus"]["cutoff"]))
    return d


def page(entries,keys,picks):
    template=replay_template(entries,picks,limit=6)
    template=template.replace("Nexus V4 · 五车交互","三车道 · 多车避让").replace("Nexus 联合采样","Nexus + 联合规划")
    template=template.replace("=descriptions[kind]","=d.title+'。'+d.note+'　彩圈表示持续速度响应，切换有无事件可核对变道。'")
    template=template.replace("if(kind!=='pulse')points.push([0,0])","points.push([points[0][0],-7],[points[0][0],7])")
    template=template.replace("ctx.lineWidth=3.6*scale-1","ctx.lineWidth=3.6*scale-2")
    template=template.replace("Nexus 响应 '+Object.keys(d.nexus.effects).length+' 辆","变道 '+Object.keys(d.nexus.changes).length+' 辆 · 速度响应 '+Object.keys(d.nexus.effects).length+' 辆")
    template=template.replace("已响应　","速度响应　").replace("首次响应","首次速度响应")
    template=template.replace("const change=event", "const move=event&&group.changes[k]; const change=event")
    template=template.replace("<th>首次速度响应</th>","<th>首次速度响应</th><th>变道</th>")
    template=template.replace("<td>'+change+'</td>","<td>'+change+'</td><td>'+(move&&at>=move.time?'向'+move.direction+' '+move.time+'s':'—')+'</td>")
    template=template.replace("const source=group.limits", """if(move&&at>=move.time){
      ctx.fillStyle=color;ctx.font='bold 17px sans-serif';ctx.textAlign='center'
      ctx.fillText('已变道',X(p[0]),Y(p[1])+(p[1]>0?-36:46))
    }
    const source=group.limits""")
    return template.replace("__CASES__",json.dumps({k:entries[k] for k in keys},ensure_ascii=False,separators=(',',':')))


def main(out):
    out.mkdir(exist_ok=True,parents=True)
    entries={}
    rows=[]
    for kind in TITLES:
        for layout in range(len(LAYOUTS)):
            key=f"{kind}_{layout}"
            if ROBUST and OFFSET and not (DEST/f"{key}_1_nexus.json").exists():
                continue
            d=entries[key]=evaluate(kind,layout)
            for p in ["nexus","idm"]:
                g=d[p]
                a,b=g["stats"]
                rows.append(dict(case=key,policy=p,clear_pair=int(g["clear"]),changes=" ".join(g["changes"]),
                                 common_responses=len(g["common"]),min_gap=b["min_gap_m"],control_gap=a["min_gap_m"],
                                 contact=b["first_contact_s"],control_contact=a["first_contact_s"],
                                 outside=b["outside_body_samples"],control_outside=a["outside_body_samples"]))
            moves=d["nexus"]["changes"]
            d["note"]="".join(f'{COLORS[k]}车在 {v["time"]} 秒进入{v["direction"]}方车道。' for k,v in moves.items())
            if not d["nexus"]["clear"] or not d["idm"]["clear"]:
                d["note"]+="存在接触或越界，仅供排查。"
    def rank(k):
        n=entries[k]["nexus"]
        return len(n["changes"]),len(set(n["common"])-set(n["changes"])),min(s["min_gap_m"] for s in n["stats"])
    order=sorted(entries,key=rank,reverse=True)
    clean=[k for k in order if all(entries[k][p]["clear"] for p in ["idm","nexus"]) and rank(k)[0] and sum(rank(k)[:2])>=2]
    picks=list(dict.fromkeys(next(k for k in clean if k.split("_")[0]==key.split("_")[0]) for key in clean))
    picks+=( [k for k in clean if k not in picks][:max(0,5-len(picks))] )
    print("精选",picks)
    for label,keys in [("full",picks+[k for k in order if k not in picks]),("selected",picks)]:
        if not keys: continue
        html=page(entries,keys,picks)
        buf=io.StringIO()
        writer=csv.DictWriter(buf,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(r for r in rows if r["case"] in keys)
        if label=="full":
            (out/"index.html").write_text(html)
            (out/"metrics.csv").write_text(buf.getvalue())
        with ZipFile(out/f"{label}.zip","w",ZIP_DEFLATED) as z:
            z.writestr("index.html",html)
            z.writestr("metrics.csv",buf.getvalue())
            if (out/"README.md").exists(): z.write(out/"README.md","README.md")
            for k in keys:
                for p in DEST.glob(k+"_*.json"): z.write(p,p.name)
        with ZipFile(out/f"{label}.zip") as z:
            assert z.testzip() is None and len([p for p in z.namelist() if p.endswith(".json")])==4*len(keys)


def gallery(out):
    out.mkdir(exist_ok=True,parents=True)
    data={}
    metrics=[]
    for version in ["v5","v5b","v5c"]:
        folder=out.with_name("weave-"+version)
        text=(folder/"index.html").read_text()
        data[version]=json.loads(text.split("const data=",1)[1].split("\n",1)[0])
        with (folder/"metrics.csv").open() as f:
            metrics.extend(dict(version=version,**row) for row in csv.DictReader(f))
    cases=[
        ("v5c","brake_1","双车分流","红车急停。绿车向下绕行，蓝车向上绕行。"),
        ("v5c","brake_0","一绕一缓","红车急停。看绿车绕开后，蓝车如何减速。"),
        ("v5c","merge_0","切入与换位","红车进入中间车道，绿车换到红车原车道，蓝车减速。"),
        ("v5c","park_1","外侧停车","红车在下方车道刹停。绿车并入中间车道，蓝车留在原道。"),
        ("v5c","cross_0","连续跨道","红车继续向下跨道。绿车变道后再次遇到红车，转为减速。"),
        ("v5c","feint_2","压线撤回 · IDM 接触","绿车向下让出中间车道，紫车随后并入。IDM 在 2.65 秒接触，左侧定格。"),
    ]
    picks={}
    for version,key,title,note in cases:
        d=data[version][key]
        assert d["nexus"]["clear"] and d["nexus"]["changes"]
        assert d["idm"]["clear"] or key=="feint_2"
        d.update(title=title,note=note+"　"+version.upper()+"。",version=version)
        picks[key]=d
    html=page(picks,list(picks),list(picks)).replace('三车道 · 多车避让','三车道 · 六组变道精选')
    (out/"index.html").write_text(html)
    for row in metrics:
        row["picked"]=int(row["case"] in picks and row["version"]==picks[row["case"]]["version"])
    def table(rows):
        buf=io.StringIO()
        w=csv.DictWriter(buf,fieldnames=metrics[0])
        w.writeheader()
        w.writerows(rows)
        return buf.getvalue()
    (out/"metrics.csv").write_text(table(metrics))
    for label in ["selected","full"]:
        with ZipFile(out/(label+".zip"),"w",ZIP_DEFLATED) as z:
            z.writestr("index.html",html)
            z.writestr("metrics.csv",table(r for r in metrics if r["picked"] or label=="full"))
            z.write(out/"README.md","README.md")
            for version in data:
                src=out.with_name("weave-"+version)/"full.zip"
                if label=="full":
                    z.write(src,version+".zip")
                else:
                    with ZipFile(src) as raw:
                        for k,d in picks.items():
                            if d["version"]==version:
                                for name in raw.namelist():
                                    if name.startswith(k+"_"): z.writestr(version+"/"+name,raw.read(name))
        with ZipFile(out/(label+".zip")) as z:
            assert z.testzip() is None and len(z.namelist())==(27 if label=="selected" else 6)


if __name__=="__main__":
    (gallery if "--gallery" in sys.argv else main)(Path(sys.argv[1]))
