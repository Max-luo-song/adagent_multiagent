const fs=require('node:fs'),assert=require('node:assert/strict')
const elements={},noop=()=>{}
global.document={getElementById:id=>elements[id]??={selectedIndex:0,add:noop,getContext:()=>new Proxy({},{get:()=>noop})}}
global.Option=class{}
const source=fs.readFileSync(process.argv[2],'utf8').split('<script>')[1].split('</script>')[0]
new Function('assert',source+`
assert.equal(rows.length,96)
console.log('demo',r.layout+1,r.seed,r.draw+1,$('msg').textContent)
$('compare').onclick();$('fail').onclick()
for(let i=0;i<rows.length;i++){
 for(let m=0;m<3;m++){
 choose(i,m)
 for(let p=0;p<(m===2?1:3);p++){
 $('panel').selectedIndex=p
 $('time').value=[0,40,80][p];paint()
 for(let j=0;j<4;j++)assert(!/NaN|undefined/.test($('v'+j).innerHTML))
 }}}
$('demo').onclick();$('play').onclick();$('reset').onclick();assert(!timer)
console.log('96 cases x 2 planners x 3 comparisons + 12 rolling cases OK')
`)(assert)
