const fs=require('fs'),{createCanvas,Image}=require('@napi-rs/canvas'),assert=require('node:assert')
const el={rug:createCanvas(1260,2048),tile:createCanvas(1512,672),slide:{value:50,style:{}}}
const document={documentElement:{},getElementById:id=>el[id]??={style:{}}}
const script=fs.readFileSync('Qaraqasli.html','utf8').split('<script>')[1].split('</script>')[0]
eval(script+`
let cnt=0
for(k=0;k<4;k++)for(j=0;j<audit[k].windows.length;j++){
 const im=atob(obs[k][j]);let n=0,m=0,both=0
 let rows=current()
 for(let y=0;y<56;y++)for(let x=0;x<126;x++){
 const id=rows[y][x],i=(y*126+x)*3
 let p=id===1||id===2,b=im.charCodeAt(i)-im.charCodeAt(i+1)>48&&im.charCodeAt(i+1)<84
 n+=p;m+=b;both+=b&&p
 if(k!==2||j!==2)assert(+model.rows[y][x]===id)
 }
 assert(Math.abs(2*both/(n+m)-audit[k].windows[j].fixed[0])<.015)
 for(let i=0;i<5;i++){shifted=false;change(i);shifted=true;change(i);cnt+=2}
}
k=1;j=1;mode=0;for(L=0;L<3;L++)local();L=0
setTimeout(()=>{console.log(base.naturalWidth,wool.naturalWidth,cnt);assert(base.naturalWidth&&wool.naturalWidth);paint();draw()},1500)
`)
