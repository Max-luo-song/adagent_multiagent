const fs=require('node:fs'),assert=require('node:assert/strict')
const elements={},noop=()=>{}
global.document={getElementById:id=>elements[id]??={selectedIndex:0,add:noop,getContext:()=>new Proxy({},{get:()=>noop})}}
global.Option=class{}
const source=fs.readFileSync(process.argv[2],'utf8').split('<script>')[1].split('</script>')[0]
new Function('assert',source+`
assert.equal(rows.length,96)
console.log('demo',batch,level,j,$('msg').textContent)
$('fail').onclick()
for(let b=0;b<24;b++)for(let i=0;i<4;i++)for(let p=0;p<2;p++)for(let l=0;l<5;l++){
 batch=b;j=i;$('policy').selectedIndex=p;$('l'+l).onclick()
 $('time').value=(i*20+l);paint()
 for(let a=0;a<4;a++)assert(!/NaN|undefined/.test($('v'+a).innerHTML+$('n'+a).textContent))
}
$('play').onclick();$('reset').onclick();assert(!timer)
console.log('96 cases x 2 planners x 5 levels x 4 panels OK')
`)(assert)
