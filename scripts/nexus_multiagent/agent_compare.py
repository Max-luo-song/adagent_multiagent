"""Write the three native traces to one offline, interactive viewer."""

from pathlib import Path
import sys, json
from scene import D
from compare_agent_joint import read, load

r = read(sys.argv[1])
tag = sys.argv[2]
traces = []
hits = []
for mode in ["log", "idm", "joint"]:
    d = D / "live" / f"{tag}_{mode}"
    states, _ = (
        load(r["tool06"], r["tool07"])
        if mode == "joint"
        else load(d / "tool06.json", d / "tool07.json")
    )
    six = read(r["tool06"] if mode == "joint" else d / "tool06.json")
    hit = six["result"]["collision_report"]["first_collision"]
    hits.append(hit)
    traces.append(
        [{k: [round(v, 5) for v in x["box"]] for k, x in f.items()} for f in states]
    )
html = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>背景车逐帧对照</title><style>
body{background:#0e1823;color:#edf4fc;max-width:1340px;margin:auto;padding:16px;font:16px system-ui}
small,p{color:#b6cada}h1{font-size:25px;margin:10px 0}section{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:16px 0}
button,select{font:inherit;color:#fafafa;background:#23374b;border:1px solid #456588;border-radius:6px;padding:6px 10px}
canvas{width:100%;border-radius:8px}input{flex:1;min-width:100px}p{line-height:1.7}
</style><small>ADAgent　/　WorldEngine 原生仿真　/　Tool06</small><h1>同一攻击场景下的背景车运动</h1>
<section>跟踪车辆 <select id="car"></select><select id="view"><option value="0">全景</option><option value="1">车辆局部</option></select>
<span style="color:#64baff">■ 主车</span><span style="color:#ff786b">■ 攻击车</span><span style="color:#7de4aa">■ 接管车</span><span style="color:#ffda73">■ 选中车辆</span></section>
<canvas width="1500" height="666" id="road"></canvas>
<section><button id="play">播放</button><button id="prev">上一帧</button><input id="seek" type="range" min="0" max="15" step="1" value="3"><button id="next">下一帧</button><output id="time"></output></section>
<div id="notice" role="status" style="padding:12px;background:#1b3548;border-radius:7px"></div>
<p>三栏使用相同坐标。黄色车辆的数字表示它与同一时刻 Nexus 组同一 ID 的位置差。点线为历史位置，车体重叠请结合原生碰撞记录判断。采样间隔 0.5 秒，未插值。帧 0 至 3 为公共历史，帧 4（2 秒）开始展示接管后的运动。黄色只表示选中车辆。</p>
<script>
const {traces,ids,target,hits}=DATA;
const first=Math.min(...hits.filter(Boolean).map(x=>x.step));
const get=id=>document.getElementById(id),car=get('car'),seek=get('seek'),view=get('view'),ctx=get('road').getContext('2d'),btn=get('play');
for(let id of ids)car.add(new Option(id,id));
const all=traces.flat().flatMap(f=>Object.keys(f).filter(k=>ids.includes(k)||k==='ego'||k===target).map(k=>f[k]));
function extent(i){let a=all.map(q=>q[i]),m=Math.min(...a),M=Math.max(...a);return [(m+M)/2,M-m+16]}
let [cx,dx]=extent(0),[cy,dy]=extent(1);
function draw(){
 const n=+seek.value,k=car.value,ref=traces[2][n][k],center=+view.value&&ref?ref:[cx,cy],z=+view.value&&ref?13:Math.min(478/dx,525/dy);
 get('time').value='帧 '+n+'  ·  '+(n*.5).toFixed(1)+' s';
 const msg=get('notice');
 msg.style.background=n>=first?'#622b32':'#1b3548';
 msg.textContent=n<first?'播放将在首次主车碰撞时自动暂停。':(n===first?'首次主车碰撞。':'碰撞后回放。')+'引擎继续执行轨迹，未模拟碰撞后的物理响应。后续穿越不代表成功避让。';
 if(!timer)btn.textContent=n===first?'继续查看碰撞后轨迹':n===15?'重播':'播放';
 ctx.fillStyle='#0e1823';ctx.fillRect(0,0,1500,666);
 traces.forEach((series,i)=>{
 const f=series[n],q=f[k],X=v=>246+(v[0]-center[0])*z,Y=v=>328-(v[1]-center[1])*z;
 ctx.save();ctx.translate(i*500,0);ctx.beginPath();ctx.rect(0,0,493,666);ctx.clip();ctx.fillStyle='#192a39';ctx.fillRect(0,0,493,666);
 ctx.save();ctx.beginPath();ctx.rect(0,60,493,535);ctx.clip();
 ctx.fillStyle='#2b4050';for(let j=-200;j<=200;j+=10){ctx.fillRect(X([j,0]),0,1,666);ctx.fillRect(0,Y([0,j]),493,1)}
 const color=id=>id===k?'#ffda73':id==='ego'?'#64baff':id===target?'#ff786b':ids.includes(id)?'#7de4aa':'#687988';
 for(let id of [...ids,'ego',target]){
  if(!f[id])continue;ctx.fillStyle=color(id);
  for(let h=0;h<n;h++){let p=series[h][id];if(p){ctx.beginPath();ctx.arc(X(p),Y(p),id===k?3:1.7,0,7);ctx.fill()}}
 }
 for(let id of Object.keys(f).sort((a,b)=>Number(a===k)-Number(b===k))){
  const p=f[id];ctx.save();ctx.translate(X(p),Y(p));ctx.rotate(-p[4]);ctx.fillStyle=color(id);ctx.fillRect(-p[2]*z/2,-p[3]*z/2,p[2]*z,p[3]*z);ctx.restore();
 }
 if(q){ctx.beginPath();ctx.strokeStyle='#ffda73';ctx.lineWidth=2;ctx.arc(X(q),Y(q),Math.max(15,q[2]*z*.72),0,7);ctx.stroke()}
 if(hits[i]&&n===hits[i].step){
  for(const id of ['ego',hits[i].track_id])if(f[id]){ctx.beginPath();ctx.strokeStyle='#ff836c';ctx.lineWidth=3;ctx.arc(X(f[id]),Y(f[id]),Math.max(18,f[id][2]*z*.65),0,7);ctx.stroke()}
 }
 ctx.restore();ctx.fillStyle='#edf4fc';ctx.font='bold 23px system-ui';ctx.fillText(['原始回放','WorldEngine IDM','Nexus ＋ 联合优化'][i],18,38);
 ctx.fillStyle='#ffda73';ctx.font='20px system-ui';ctx.fillText(q&&ref?(i===2?'对照基准':'位置差  '+Math.hypot(q[0]-ref[0],q[1]-ref[1]).toFixed(2)+' m'):'该帧车辆已退出',18,640);if(hits[i]&&n>=hits[i].step){ctx.fillStyle='#ff9685';ctx.font='bold 17px system-ui';ctx.fillText((hits[i].track_id===target?'主车与攻击车':'主车与其他车')+'首次接触 '+hits[i].time_s.toFixed(1)+' s',230,640)}
 ctx.restore()})}
let timer;function stop(){clearInterval(timer);timer=null;btn.textContent='播放'}
btn.onclick=()=>{if(timer)return stop();if(+seek.value===15)seek.value=0;draw();btn.textContent='暂停';timer=setInterval(()=>{seek.value=+seek.value+1;draw();if(+seek.value===first||+seek.value===15){stop();draw()}},500)};
get('next').onclick=()=>{stop();seek.stepUp();draw()};get('prev').onclick=()=>{stop();seek.stepDown();draw()};
car.onchange=view.onchange=seek.oninput=draw;draw()
</script></html>"""
Path(sys.argv[1]).with_name("agent_compare.html").write_text(
    html.replace(
        "DATA",
        json.dumps(
            dict(traces=traces, hits=hits, ids=r["ids"], target=r["target"]),
            separators=(",", ":"),
        ),
    )
)
