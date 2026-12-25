const fs=require('node:fs'),assert=require('node:assert/strict')
const elements={},noop=()=>{}
global.document={getElementById:id=>elements[id]??={add:noop,getContext:()=>new Proxy({},{get:()=>noop})}}
global.Option=class{}
const source=fs.readFileSync(process.argv[2],'utf8').split('<script>')[1].split('</script>')[0]
new Function('assert',source+`
assert.equal(rows.length,24)
console.log('demo',r.layout,r.seed,r.draw,r.ids)
assert(!r.runs.slice(0,3).some(o=>o.rolling.side===r.runs[3].rolling.side));$('compare').onclick();$('fail').onclick();assert(r.runs[3].rolling.gap<0)
for(let i=0;i<rows.length;i++){
 for(let m=0;m<2;m++){
 choose(i,m)
 for(let t of [0,40,80]){
 $('time').value=t;paint()
 for(let j=0;j<4;j++)assert(!/NaN|undefined/.test($('v'+j).innerHTML))
 }}}
$('demo').onclick();$('play').onclick();$('reset').onclick();assert(!timer)
console.log('24 cases x 2 feedback settings x 4 panels OK')
`)(assert)
