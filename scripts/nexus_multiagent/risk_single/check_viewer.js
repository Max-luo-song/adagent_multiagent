// Lightweight smoke test for offline controls, no browser dependencies.
const fs=require('node:fs'), assert=require('node:assert/strict')
const elements={},noop=()=>{}
global.document={getElementById:id=>elements[id]??={add:noop,getContext:()=>new Proxy({},{get:()=>noop})}}
global.Option=class{}
const source=fs.readFileSync(process.argv[2],'utf8').split('<script>')[1].split('</script>')[0]
new Function('assert',source+`
assert(current.removed.length)
$('toggle').onclick()
assert(!current.event)
$('same').onclick()
assert(current.reason==='no_gain')
for(let i=0;i<cases.length;i++){
 choose(i)
 for(let t of [0,40,80]){
 $('time').value=t
 $('time').oninput()
 assert(!$('v0').textContent.includes('NaN'))
 }}
$('demo').onclick()
$('play').onclick()
$('reset').onclick()
assert(!timer)
console.log('Viewer controls OK', cases.length)
`)(assert)
