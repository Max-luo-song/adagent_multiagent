"""Standalone viewer for matched WorldEngine states; all data local."""

from traffic_eval import K, out, B, load, json
from itertools import product

runs = {}
for seed in [0, 1, *range(400, 408)]:
    for b, s in product(range(2), repeat=2):
        group = "traffic_constant" if seed == 1 else "traffic_observed"
        name = f"{seed}_{b}_{s}"
        runs[name] = [
            {("rear" if k == B else k): [round(x, 5) for x in v] for k, v in f.items()}
            for f in load(K.parent / group / (name + ".json"))["frames"]
        ]
html = """<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>切入后的选择 · WorldEngine</title>
<style>
*{box-sizing:border-box}body{background:#0c151e;color:#ebf3fc;font:16px system-ui;margin:2vh auto;padding:0 14px;max-width:1180px}small,p{color:#a0b5c8}h1{font-size:clamp(21px,3vw,30px);margin:8px 0}section{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:12px 0}button,select{background:#1f3547;color:#fff;border:1px solid #446078;padding:7px 12px;border-radius:6px;font:inherit}button{cursor:pointer}input{flex:1;min-width:100px;accent-color:#76e1a4}canvas{width:100%;border-radius:10px}p{line-height:1.7;font-size:14px}b{font-weight:500}output{font-variant-numeric:tabular-nums}
</style>
<small>WORLDENGINE　 /　背景车交互　 /　原生仿真回放</small>
<h1>主车切入后，后车如何避让？</h1>
<section><label>种子 <select id=seed></select></label><select id=traffic><option value=0>外侧空闲</option><option value=1>外侧有车</option></select>
<b style="color:#78e2a2">■ 后车</b><b style="color:#69a9ff">■ 主车</b><b style="color:#ff857b">■ 前车</b><b style="color:#d19fff">■ 外侧车</b></section>
<canvas id=bev width=1360 height=880></canvas>
<section><button id=play>播放</button><input id=seek type=range min=0 max=8 step=.01 value=0><output id=clock></output><select id=speed><option value=1>1 倍</option><option value=.5>慢放</option></select></section>
<p>第一、二、三行主车执行相同切入，第四行保持直行。三辆普通车每秒联合重新规划，未给后车指定目标车道。IDM 使用 WorldEngine 默认直行跟车配置。轨迹按 0.5 秒采样，显示时插值。选取 400、407 对比外侧车流，选取 401 查看减速留道。<br>这是局部直路受控测试。右侧数字为绿色后车的纵向位移与纵向速度。<a href="compare_400.mp4" style="color:#8cc8ff">打开种子 400 对比视频</a></p>
<script>
const runs=DATA, ctx=bev.getContext('2d'),cols={ego:'#69a9ff',rear:'#78e2a2',cut_in:'#ff857b',outer:'#d19fff'};
for(let i=400;i<=407;i++)seed.add(new Option(i,i));
let playing=false,last=0;
function line(x,y,u,v,col,size=1){ctx.strokeStyle=col;ctx.lineWidth=size;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.stroke()}
function draw(){
let t=+seek.value;clock.value=t.toFixed(2)+' / 8 s';let j=Math.min(15,Math.floor(2*t)),u=2*t-j;
let titles=['IDM 跟车','Nexus ＋ 联合优化','匀速预测 ＋ 相同优化器','Nexus ＋ 联合优化　·　主车直行'];
[0,seed.value,1,seed.value].forEach((s,i)=>{
let fs=runs[s+'_'+traffic.value+'_'+(i===3?0:1)],q={};
for(let k in fs[j])q[k]=fs[j][k].map((v,l)=>v*(1-u)+fs[j+1][k][l]*u);
ctx.save();ctx.translate(0,220*i);ctx.fillStyle='#182633';ctx.fillRect(0,0,1360,215);
ctx.fillStyle='#edf4fd';ctx.font='21px system-ui';ctx.fillText(titles[i],20,29);
ctx.fillStyle=cols.rear;ctx.fillText('前进 '+(q.rear[0]+24).toFixed(1)+' m　　　 '+q.rear[3].toFixed(1)+' m/s',986,29);
let X=x=>535+15*(x-q.ego[0]),Y=y=>173-15*y;
for(let y of [-1.7,1.7,5.1,8.5]){ctx.setLineDash(y===8.5||y<0?[]:[18,18]);line(0,Y(y),1360,Y(y),'#52697e',1.4)}ctx.setLineDash([]);
for(let k of Object.keys(q)){
let [x,y,a,v,w,l,d]=q[k],c=cols[k]||'#6c7c8c';let pts=fs.slice(0,j+1).map(f=>f[k]).concat([q[k]]);
for(let h=1;h<pts.length;h++)line(X(pts[h-1][0]),Y(pts[h-1][1]),X(pts[h][0]),Y(pts[h][1]),c,2);
}
for(let k of Object.keys(q)){
let [x,y,a,v,w,l,d]=q[k],c=cols[k]||'#6c7c8c';
ctx.save();ctx.translate(X(x),Y(y));ctx.rotate(-a);ctx.fillStyle=c;ctx.fillRect(-7.5*l,-7.5*d,15*l,15*d);ctx.fillStyle='#263d52';ctx.fillRect(l*2,-5*d,2.7*l,10*d);ctx.restore()
}ctx.restore()})}
function tick(now){if(!playing)return;seek.value=Math.min(8,+seek.value+(now-last)/1000*speed.value);last=now;draw();if(+seek.value===8){playing=false;play.textContent='重播'}else requestAnimationFrame(tick)}
play.onclick=()=>{playing=!playing;if(playing){if(+seek.value>=8)seek.value=0;last=performance.now();requestAnimationFrame(tick)}play.textContent=playing?'暂停':'播放'};
seek.oninput=seed.onchange=traffic.onchange=draw;draw()
</script></html>"""
(out / "index.html").write_text(
    html.replace("DATA", json.dumps(runs, separators=(",", ":")))
)
