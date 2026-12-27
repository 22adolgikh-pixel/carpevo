// Run with node cps/tests/border_period.cjs. Synthetic rectified strips, one pixel per sample.
const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict');
const html=fs.readFileSync(path.resolve(__dirname,'../index.html'),'utf8');
const code=html.slice(html.indexOf('function rcPeriod('),html.indexOf('// подсказка по ширине:'));
const measure=Function(code+'\nreturn rcPeriod')();
function strip(colors,period=48,width=720,noise=0,flat=false){
  const height=30,data=new Uint8ClampedArray(width*height*4);
  let seed=12;
  for(let x=0;x<width;x++)for(let y=0;y<height;y++){
    const r=Math.abs((x/period)%1-.5)*2+Math.abs(y-15)/17;
    const color=colors[Math.floor(x/period)%colors.length];
    const rgb=flat?color:r<.19||r>.96?[28,25,20]:r>.82?[240,209,150]:color;
    for(let k=0;k<3;k++){
      seed=(Math.imul(seed,1664525)+1013904223)>>>0;
      data[(y*width+x)*4+k]=rgb[k]+noise*(seed/4294967296-.5);
    }
  }
  return {width,height,getContext:()=>({getImageData:()=>({data})})};
}
const colors=[[190,30,40],[228,174,12],[40,95,119],[135,40,25]];
const bundle=JSON.parse(fs.readFileSync(path.resolve(__dirname,'../pixel_schemes_bundle_v2.json'),'utf8'));
const unit=bundle.items.find(it=>it.id==='t148_f02').rows.slice(0,20).reverse();
const rows=Array.from({length:17},(_,y)=>unit.map(line=>line[y+4]).join(''));
function flower(cols,period=48){
  const width=562,height=30,data=new Uint8ClampedArray(width*height*4);
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const i=rows[Math.floor((y+.5)*17/height)][Math.floor(((x+.5)%period)*20/period)];
    const rgb=i==='.'?[235,215,170]:i==='1'?[30,20,20]:cols[Math.floor(x/period)%cols.length];
    data.set(rgb,4*(y*width+x));
  }
  return {width,height,getContext:()=>({getImageData:()=>({data})})};
}
for(const p of [35,47.5,48]){
  for(const n of [1,2,3,4]){
    const result=measure(flower(colors.slice(0,n),p));
    assert.deepEqual(result,{pitch:p,cycle:n===1?null:n*p},'t148_f02 '+p+' px, '+n+' colours');
  }
  assert.deepEqual(measure(strip(colors,p,720,26)),{pitch:p,cycle:4*p});
}
const blank={pitch:null,cycle:null};
assert.deepEqual(measure(strip(colors.slice(0,1),48,720,0,true)),blank);
assert.deepEqual(measure(strip(colors.slice(0,1),48,720,26,true)),blank);
assert.deepEqual(measure(strip(colors,48,21)),blank);
console.log('Border pitch and colour cycle checks passed');
const grid=Function(html.slice(html.indexOf('function rcGridCheck('),html.indexOf('function rcPitchInfo('))+'\nreturn rcGridCheck')();
const tile={period:20,depth:17},top={side:'top',step:48,d0:39,d1:69};
const right={side:'right',step:48,d0:907,d1:939};
const check=grid([top,right],tile);
assert.equal(check.conflict,true);
assert.deepEqual(check.cells[1],{side:'right',x:32/17,y:2.4});
assert.equal(grid([top],tile).conflict,false);
assert.equal(grid([top,{...right,step:20*30/17,d1:907+17*2.4}],tile).conflict,false);
console.log('Rotated grid checks passed');

// Do not infer repeated motifs from noise or a gradual change in brightness.
let seed=8
function rand(){seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296}
let found=0
for(let n=0;n<120;n++){
 const width=200+Math.round(rand()*400),height=10+Math.floor(rand()*40),data=new Uint8ClampedArray(width*height*4)
 for(let y=0;y<height;y++)for(let x=0;x<width;x++)for(let k=0;k<3;k++)data[(x+y*width)*4+k]=rand()*80+120*(n%2?x/width:rand())
 if(measure({width,height,getContext:()=>({getImageData:()=>({data})})}).pitch)found++
}
assert.equal(found,0);
