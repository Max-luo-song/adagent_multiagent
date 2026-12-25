const fs=require('node:fs'), assert=require('node:assert/strict')
const elements={},noop=()=>{}
global.document={getElementById:id=>elements[id]??={add:noop,getContext:()=>new Proxy({},{get:()=>noop})}}
global.Option=class{}
const source=fs.readFileSync(process.argv[2],'utf8').split('<script>')[1].split('</script>')[0]
new Function('assert',source+`
assert.equal(rows.length,300);assert.equal(r.delta,.3)
$('counter').onclick();assert(r.original&&!r.delta)
$('plain').onclick();assert(!r.original)
for(let i=0;i<rows.length;i++){
 choose(i)
 for(let m=0;m<4;m++){
 $('mode').selectedIndex=m
 $('time').value=[0,31,53,80][m]
 paint()
 for(let j=0;j<4;j++) assert(!/NaN|undefined/.test($('v'+j).innerHTML))
 }}
$('demo').onclick();$('play').onclick();$('reset').onclick();assert(!timer)
console.log('300 cases x 4 controls OK')
`)(assert)
