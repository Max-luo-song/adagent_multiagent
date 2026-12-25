"""Assemble an explicitly retrospective gallery from three separately audited runs."""
import csv
import io
import json
import math
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def braking(group):
    frames=group["frames"][1]
    speeds=[[math.hypot(*f[k][3:5]) for f in frames] for k in frames[0] if k!="ego"]
    return max(2*(a-b) for v in speeds for a,b in zip(v,v[1:]))


def gallery(out):
    variants={"base":"速度方向","yaw":"预测航向","mirror":"预测航向 + 镜像采样"}
    choices={}
    all_rows=[]
    for tag,label in variants.items():
        root=out.with_name(out.name+"-"+tag)
        page=(root/"index.html").read_text()
        data=json.loads(page.split("const data=",1)[1].split("\n",1)[0])
        with (root/"metrics.csv").open() as f:
            for row in csv.DictReader(f):
                row["variant"]=tag
                row["peak_decel_mps2"]=round(braking(data[row["case"]][row["policy"]]),3)
                row["within_variant_pick"]=row.pop("selected")
                all_rows.append(row)
        for k,d in data.items():
            n,i=d["nexus"],d["idm"]
            if not (n["clear"] and i["clear"] and n["ordered"]):
                continue
            kind=k.split("_")[0]
            diff=len(n["common"])-len(i["common"])
            slower=sum(v["delta_mps"]<0 for v in n["common"].values())
            merit=(diff,slower,min(s["min_gap_m"] for s in n["stats"]))
            note=f'响应车辆　IDM {len(i["common"])} 辆，Nexus {len(n["common"])} 辆。'
            if kind=="pulse":
                if len(n["common"])!=4 or len(i["common"])!=4 or braking(n)>=braking(i):
                    continue
                if min(math.hypot(*f[key][3:5]) for f in n["frames"][1] for key in n["common"])<1:
                    continue
                merit=(braking(i)-braking(n),)
                note=f'两边均有四车响应。四车峰值减速度　IDM {braking(i):.2f}，Nexus {braking(n):.2f} m/s²。'
            elif diff<=0:
                continue
            if kind not in choices or merit>choices[kind][0]:
                d["note"]=label+"版。"+note
                d["variant"]=tag
                choices[kind]=(merit,k,d)
    picks={k:d for _,k,d in sorted(choices.values(),key=lambda x:(not x[1].startswith("parallel_"),x[1]))}
    assert picks
    left,right=page.split("const data=",1)
    buttons=''.join(f'<button data-case="{k}">{d["title"]} {chr(65+d["layout"])}</button>' for k,d in picks.items())
    left=left.split('<nav aria-label="精选回放">')[0]+'<nav aria-label="精选回放">'+buttons+left[left.index('</nav>'):]
    page=left+"const data="+json.dumps(picks,ensure_ascii=False,separators=(',',':'))+"\n"+right.split("\n",1)[1]
    page=page.replace("=descriptions[kind]","=d.note+descriptions[kind]").replace("Nexus V4 · 五车交互","Nexus V4 · 三版实验精选")
    page=page.replace('<option value="hit">出现车框重叠</option>',"")
    (out/"index.html").write_text(page)
    for r in all_rows:
        r["gallery"]=int(picks.get(r["case"],{}).get("variant")==r["variant"])
    def table(rows):
        buf=io.StringIO()
        w=csv.DictWriter(buf,fieldnames=all_rows[0])
        w.writeheader()
        w.writerows(rows)
        return buf.getvalue()
    (out/"metrics.csv").write_text(table(all_rows))
    for name in ["selected","full"]:
        with ZipFile(out/(name+".zip"),"w",ZIP_DEFLATED) as z:
            z.write(out/"index.html","index.html")
            z.write(out/"README.md","README.md")
            z.writestr("metrics.csv",table(r for r in all_rows if r["gallery"] or name=="full"))
            z.writestr("manifest.json",json.dumps(picks,ensure_ascii=False))
            for tag in variants:
                source=out.with_name(out.name+"-"+tag)/"full.zip"
                if name=="full":
                    z.write(source,tag+".zip")
                else:
                    with ZipFile(source) as src:
                        for k,d in picks.items():
                            if d["variant"]==tag:
                                for key in src.namelist():
                                    if key.startswith(k+"_"):
                                        z.writestr(tag+"/"+key,src.read(key))
        with ZipFile(out/(name+".zip")) as z:
            assert z.testzip() is None
            assert len(z.namelist())==4+(3 if name=="full" else 4*len(picks))
    for k,d in picks.items():
        print(k,d["note"])


if __name__=="__main__":
    gallery(Path(sys.argv[1]))
