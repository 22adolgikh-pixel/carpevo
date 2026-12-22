const fs=require('fs'),{createCanvas}=require('@napi-rs/canvas'),assert=require('assert'),els={},window={},devicePixelRatio=1
const document={documentElement:{},createElement:()=>createCanvas(1,1),getElementById:id=>els[id]??={children:[],selectedIndex:0,style:{},showModal(){this.open=true},close(){this.open=false}}}
els.screen=Object.assign(createCanvas(780,644),{clientWidth:780,clientHeight:644,setPointerCapture(){},style:{}})
let src=fs.readFileSync('Carpevo-Quba.html','utf8').split('<script>')[1].split('</script>')[0]
const requestAnimationFrame=f=>f();const Image=require('@napi-rs/canvas').Image
eval(src+`
setTimeout(()=>{for(let d of D){console.log(d.ready,d.pile.width);assert(d.ready)}},5200)
for(let n=0;n<2;n++){
 jump(n);let count=0
 for(let l=0;l<3;l++){
  $('lang').selectedIndex=l;$('lang').onchange()
  for(let s of order[n]){
   let m=representative(s);assert(m);selectMark(m);focusMark();detail();assert(!$('content').innerHTML.includes('undefined'));$('modal').close();clearAll()
   count++
  }
 }
 for(let i=0;i<3;i++)switchMode(i)
 let m=representative(order[n][0]),[x,y,w,h]=frame(m),ev={offsetX:ox+(x+w/2)*scale,offsetY:oy+(y+h/2)*scale,pointerId:1}
 screen2.onpointerdown(ev);screen2.onpointerup(ev);assert.equal(A.s,m.s);screen2.onpointerdown(ev);screen2.onpointerup(ev);assert($('modal').open);$('modal').close();clearAll()
 console.log(n,count,D[n].used,D[n].coverage,D[n].pile.width)
}
`)
