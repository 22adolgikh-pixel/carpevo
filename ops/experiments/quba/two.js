const $=id=>document.getElementById(id),screen2=$('screen'),ctx=screen2.getContext('2d')
let L=0,N=0,A=null,hover=null,zoom=1,dx=0,dy=0,mode=2,scale,ox,oy,lights=0
const t=s=>s.split('|')[L]||s.split('|')[0], titles=['Qaraqaşlı','Hacıqayıb'],order=[['t113_f01','t106_f01','t35_f05','t105_f01','t40_f03'],['t106_f03','t114_f02','t36_f04','t60_f04','t54_f01','t101_f01','t40_f03','t50_f04']]
const names={t113_f01:'Göl|Медальон|Medallion',t106_f01:'Gül|Цветок|Flower',t35_f05:'Güldan|Ваза|Vase',t105_f01:'Motiv 105.1|Фигура 105.1|Shape 105.1',t40_f03:'Qapı naxışı|Узор «Qapı»|Qapı pattern',t106_f03:'Burma|Завиток|Scroll',t114_f02:'Motiv 114.2|Фигура 114.2|Shape 114.2',t36_f04:'Motiv 36.4|Фигура 36.4|Shape 36.4',t60_f04:'Kilimgülü|Килимовый цветок|Kilim flower',t54_f01:'Küpə|Кувшин|Jar',t101_f01:'Balaketebə|Малая кетебе|Small cartouche',t50_f04:'Qaynaq|Коготь|Claw','':'Sxemsiz|Без схемы|No diagram'}
function C(w,h){let c=document.createElement('canvas');c.width=w;c.height=h;return c}
function ref(s){let r=DB[s];return r?t('Cədvəl|Таблица|Table')+' '+r.table+' · '+t('şəkil|рис.|fig.')+' '+r.fig:'Studio'}
function icon(rows,mono=false){
 let c=C(rows[0].length,rows.length),g=c.getContext('2d')
 rows.forEach((line,y)=>[...line].forEach((k,x)=>{if(k!=='.'){g.fillStyle=mono?(k==='1'?'#f8dc9d':'#8e7160'):D[N].pal[parseInt(k,32)];g.fillRect(x,y,1,1)}}))
 return c.toDataURL()
}
function layer(d,masked){
 let c=C(d.w,d.h),g=c.getContext('2d'),im=g.createImageData(d.w,d.h),p=d.pal.map(s=>parseInt(s.slice(1),16))
 for(let i=0;i<d.grid.length;i++){
 let v=p[d.grid.charCodeAt(i)],f=masked&&!d.mask.charCodeAt(i)?.18:1
 im.data[4*i]=(v>>16)*f;im.data[4*i+1]=((v>>8)&255)*f;im.data[4*i+2]=(v&255)*f;im.data[4*i+3]=255
 }
 g.putImageData(im,0,0);return c
}
function same(a,b){return a.s?a.s===b.s:a.no===b.no}
function frame(m){return m.fit&&!m.skip?m.fit:m.box}
function paint(){
 let w=screen2.clientWidth,h=screen2.clientHeight,r=Math.min(devicePixelRatio||1,2),d=D[N]
 if(screen2.width!==Math.round(w*r)||screen2.height!==Math.round(h*r)){screen2.width=Math.round(w*r);screen2.height=Math.round(h*r)}
 ctx.setTransform(r,0,0,r,0,0);ctx.clearRect(0,0,w,h)
 scale=Math.min((w-30)/d.w,(h-54)/d.h)*zoom
 dx=Math.min(d.w*scale*.49,Math.max(-d.w*scale*.49,dx));dy=Math.min(d.h*scale*.49,Math.max(-d.h*scale*.49,dy))
 ox=w/2-d.w*scale/2+dx;oy=h/2-d.h*scale/2+dy;ctx.translate(ox,oy);ctx.scale(scale,scale)
 let src=mode===2&&d.ready?d.pile:mode===0?d.masked:d.flat
 ctx.imageSmoothingEnabled=mode===2||scale<1
 ctx.shadowColor='#000b';ctx.shadowBlur=18;ctx.shadowOffsetY=7
 ctx.drawImage(src,0,0,d.w,d.h);ctx.shadowColor='transparent';ctx.shadowBlur=0;ctx.shadowOffsetY=0
 if(mode===2){
 let gr=ctx.createLinearGradient(0,0,d.w,d.h*.3),a=lights*.62+.18
 gr.addColorStop(0,'#0002');gr.addColorStop(a,'#ffdea016');gr.addColorStop(1,'#0003')
 ctx.fillStyle=gr;ctx.fillRect(0,0,d.w,d.h)
 }
 if(A){
 ctx.fillStyle='#061321aa';ctx.fillRect(0,0,d.w,d.h)
 for(let m of d.marks.filter(x=>same(A,x))){
 let [x,y,b,c]=frame(m)
 ctx.drawImage(src,x*src.width/d.w,y*src.height/d.h,b*src.width/d.w,c*src.height/d.h,x,y,b,c)
 ctx.strokeStyle=m.inferred?'#53f9f1':m===A?'#fff4cd':'#eeb355';ctx.lineWidth=(m===A?2.7:1.4)/scale
 ctx.strokeRect(x,y,b,c)
 }}
 if(hover){ctx.strokeStyle='#fff';ctx.lineWidth=2/scale;ctx.strokeRect(...frame(hover))}
 $('percent').textContent=Math.round(zoom*100)+'%'
}
function representative(s){return D[N].marks.find(m=>m.s===s&&m.cells&&!m.skip)||D[N].marks.find(m=>m.s===s)}
function selectMark(m){A=m;hover=null;paint();ui()}
function focusMark(){
 let [x,y,w,h]=frame(A),d=D[N];zoom=1;dx=dy=0;paint()
 zoom=Math.min(12,Math.min(screen2.clientWidth/w,screen2.clientHeight/h)*.62/scale)
 dx=(d.w/2-x-w/2)*scale*zoom;dy=(d.h/2-y-h/2)*scale*zoom;paint()
}
function clearAll(){zoom=1;dx=dy=0;selectMark(null)}
function jump(n,s){$('modal').close();N=n;zoom=1;dx=dy=0;selectMark(s?representative(s):null);$('side').scrollTop=0}
function switchMode(i){mode=i;ui();paint()}
function status(m){
 return t(m.inferred?'Simmetriya fərziyyəsi|Гипотеза по симметрии|Symmetry hypothesis':m.custom?'Yenidən çəkilmiş variant|Вариант отрисован заново|Redrawn variant':m.skip||!m.fit?'Rəng şəbəkəsi · uyğunluq yoxlanmalıdır|Цветовая сетка · посадка требует проверки|Colour grid · fit needs review':'Sxem yerləşdirilib|Схема наложена|Diagram fitted')
}
function ui(){
 let d=D[N],a=A||representative(order[N][0])
 $('tag').textContent=t('Quba məktəbi|Губинская школа|Guba school')
 $('about').textContent=t('Metod|Метод|Method')
 $('number').textContent='0'+(N+1)+' / 02'
 $('modes').innerHTML=['Sxemlər|Схемы|Diagrams','Rəng|Цвет|Colour','Xov|Ворс|Pile'].map((s,i)=>'<button class="'+(i===mode?'on':'')+'" onclick="switchMode('+i+')">'+t(s)+'</button>').join('')
 $('schools').innerHTML=titles.map((v,i)=>'<button class="'+(i===N?'active':'')+'" onclick="jump('+i+')"><img src="'+D[i].thumb+'">'+v+'</button>').join('')
 let total=d.marks.filter(m=>!m.inferred).length
 $('side').innerHTML='<small>'+t('Quba · Rəqəmsal eskiz|Губа · Цифровой эскиз|Guba · Digital study')+'</small><h1>'+titles[N]+'</h1><div id="hint">'+total+' '+t('təsdiqlənmiş çərçivə|подтверждённых рамок|confirmed boxes')+' · '+order[N].length+' '+t('sxem|схем|diagrams')+'</div><label>'+t('Motiv seçin|Выберите мотив|Choose a motif')+'</label><div id="list">'+order[N].map(s=>'<button class="tile '+(A&&A.s===s?'active':'')+'" onclick="selectMark(representative(\''+s+'\'))" title="'+t(names[s])+'"><img alt="'+t(names[s])+'" src="'+DB[s].src+'"></button>').join('')+'</div><hr>'+
 (A?'<small>'+ref(A.s)+'</small><h2>'+t(names[A.s])+'</h2><div id="hint">'+(A.inferred?'◇':'№ '+A.no)+' · '+status(A)+'</div><p>'+t('Təsdiqlənmiş çərçivələr|Подтверждённых рамок|Confirmed boxes')+' · '+d.marks.filter(x=>!x.inferred&&same(x,A)).length+'</p><button class="cta" onclick="detail()">'+t('Sxem və əlaqələr|Схема и связи|Diagram and links')+' ↗</button><div class="row" style="justify-content:space-between"><button onclick="focusMark()">＋ '+t('Yaxınlaşdır|Приблизить|Zoom in')+'</button><button onclick="clearAll()">× '+t('Sıfırla|Сбросить|Reset')+'</button></div>':
 '<p>'+t(N?'İki mavi motivin yanındakı burmaları seçin. Dördüncü burma simmetriya əsasında təklif olunur.|Выберите завитки по сторонам двух голубых фигур. Четвёртый завиток предложен по симметрии и выделен бирюзовым.|Select the scrolls beside the blue motifs. The fourth is a symmetry hypothesis marked in turquoise.':'Dörd qırmızı göldən birini seçin. Eyni motivin bütün təkrarlarını görə bilərsiniz.|Нажмите на любой из четырёх красных медальонов. Подсветятся все повторы, и можно будет рассмотреть узлы вблизи.|Select a red medallion to see all four repeats and zoom into the knots.')+'</p><button class="cta" onclick="selectMark(representative(order[N][0]))">'+t('Təkrarları göstər|Показать повторы|Show repeats')+' →</button>')+
 '<div class="minor">'+t(['İşıqlı sahələr sxem və yeni variantlardır. Qalan hissə rəng şəbəkəsidir.|Ярким показаны вставки по схемам и отрисованные варианты. Затемнённое поле построено по цветовой сетке.|Bright areas are chart inserts and redrawn variants. Dim areas use the colour grid.','24 rəngli şəbəkə|Сетка из 24 цветов|24-colour grid','Xovun simulyasiyası|Имитация ворса|Simulated pile'][mode])+' · '+d.w+' × '+d.h+'<br>'+t('Foto mənbəyi|Фотооснова|Photo reference')+' · <a href="'+d.url+'" target="_blank" rel="noreferrer">Urek Meniashvili</a> · <a href="https://creativecommons.org/licenses/by-sa/3.0/" target="_blank" rel="noreferrer">CC BY-SA 3.0</a></div>'
}
function popup(body){$('content').innerHTML=body;$('modal').showModal();$('modal').scrollTop=0}
function detail(){
 let m=A,s=m.s,r=DB[s],d=D[N],other=s==='t40_f03'?s:N?'t106_f01':'t106_f03'
 let [x,y,w,h]=frame(m),c=C(w,h);c.getContext('2d').drawImage(d.flat,x,y,w,h,0,0,w,h)
 popup('<small>'+titles[N]+'　/　'+ref(s)+'</small><h2>'+t(names[s])+'</h2><div class="pair"><div><img class="spec" src="'+(r?r.src:c.toDataURL())+'"><p>'+(r?s+' · '+r.w+' × '+r.h:'Studio')+'</p></div><div><img class="spec" src="'+c.toDataURL()+'"><p>'+status(m)+'</p></div></div><p>'+t(s==='t40_f03'?'Eyni sxem hər iki xalçada qeyd olunub.|Эта схема отмечена на обоих коврах. Сравните её цвет и расположение.|The same diagram is marked on both carpets. Compare colour and placement.':s.startsWith('t106')?'Eyni cədvəldə iki fərqli motiv.|Два разных мотива из одной таблицы. Общий источник сам по себе не доказывает родство.|Two different motifs on one plate. A common source does not prove kinship.':'Hər iki xalça Quba məktəbinə aiddir. Digər xalçadakı motivlə müqayisə edin.|Оба ковра относятся к губинской школе. Для сравнения можно перейти к другому ковру.|Both carpets belong to the Guba school. Compare a motif on the other carpet.')+'</p><button class="cta" onclick="jump('+(1-N)+',\''+other+'\')">'+titles[1-N]+' · '+t(names[other])+' →</button><button class="link" onclick="jump('+N+',\'t40_f03\')">'+t('Ortaq sxem|Общая схема|Shared diagram')+' · Qapı naxışı →</button><div class="minor">Carpevo · '+d.rid+' · '+(m.inferred?'◇':'№ '+m.no)+' · '+t('Lətif Kərimov|Лятиф Керимов|Latif Karimov')+'</div>')
}
$('about').onclick=()=>popup('<small>CARPEVO　/　CPS</small><h2>'+t('Çərçivədən xova|От рамки до ворса|From box to pile')+'</h2><p>'+t('Studio koordinatları və Kərimov sxemləri rəng şəbəkəsi ilə birləşdirilib. Sxemlər rejimində əlavə edilmiş hissələr işıqlıdır. Xov rəqəmsal effekt olaraq göstərilir.|Разметка Studio и схемы из каталога Керимова совмещены с цветовой сеткой. В режиме «Схемы» видны только яркие вставки на затемнённой основе. Фактура ворса рассчитана программно. Плотность узлов, цвет красителей и техника оригинала требуют проверки.|Studio coordinates and diagrams from the Kerimov catalogue are combined with a colour grid. The Diagrams view highlights inserts. Pile is simulated. Knot density, dyes and original technique await verification.')+'</p>'+D.map((d,i)=>'<hr><b>'+titles[i]+' · '+d.rid+'</b><p>'+d.used+' '+t('əlavə|вставок|inserts')+' · '+d.coverage+'% '+t('şəbəkə|сетки|of grid')+'</p><a href="'+d.url+'" target="_blank" rel="noreferrer">Wikimedia Commons · Urek Meniashvili</a>').join('')+'<p>'+t('Fotoşəkillərdən rəng və konturlar götürülüb. Hacıqayıb üçün kitabdakı çərçivələr açıq foto ilə tutuşdurulub. Dəyişdirilmiş rəng şəbəkələri|Из открытых фотографий извлечены цвета и контуры. Разметка Hacıqayıb из книги совмещена с открытым снимком. Производные цветовые сетки|Colours and outlines were extracted from open photographs. Hacıqayıb book annotations were registered to the open photograph. Adapted colour grids')+' · <a href="https://creativecommons.org/licenses/by-sa/3.0/">CC BY-SA 3.0</a></p>')
$('close').onclick=()=>$('modal').close()
$('lang').onchange=()=>{L=$('lang').selectedIndex;document.documentElement.lang=['az','ru','en'][L];ui()}
$('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen?.()
function magnify(z,x=screen2.clientWidth/2,y=screen2.clientHeight/2){
 let q=Math.min(12,Math.max(1,z))/zoom;zoom*=q
 dx=zoom<=1?0:dx*q+(x-screen2.clientWidth/2)*(1-q);dy=zoom<=1?0:dy*q+(y-screen2.clientHeight/2)*(1-q);hover=null;paint()
}
$('plus').onclick=()=>magnify(zoom*1.5);$('minus').onclick=()=>magnify(zoom/1.5);$('reset').onclick=clearAll
screen2.onwheel=e=>{e.preventDefault();magnify(zoom*Math.exp(-e.deltaY*.002),e.offsetX,e.offsetY)}
function hit(x,y){let X=(x-ox)/scale,Y=(y-oy)/scale
 return D[N].marks.filter(m=>{let [u,v,w,h]=frame(m);return X>=u&&X<=u+w&&Y>=v&&Y<=v+h}).sort((a,b)=>Number(!!a.skip)-Number(!!b.skip)||frame(a)[2]*frame(a)[3]-frame(b)[2]*frame(b)[3])[0]}
let points=new Map(),moved=false,dist=()=>{let [a,b]=points.values();return Math.hypot(a.x-b.x,a.y-b.y)}
screen2.onpointerdown=e=>{screen2.setPointerCapture(e.pointerId);points.set(e.pointerId,{x:e.offsetX,y:e.offsetY});moved=points.size>1;hover=null}
screen2.onpointermove=e=>{
 let x=e.offsetX,y=e.offsetY,b=points.get(e.pointerId)
 if(!b){lights=Math.max(0,Math.min(1,x/screen2.clientWidth));if(mode===2&&!window.queued){window.queued=true;requestAnimationFrame(()=>{window.queued=false;paint()})}let r=hit(x,y);if(r!==hover){hover=r;screen2.style.cursor=r?'pointer':'grab';screen2.title=r?t(names[r.s]):'';paint()}return}
 if(points.size===2){let d=dist();points.set(e.pointerId,{x,y});if(d>0)magnify(zoom*dist()/d,x,y);return}
 if(!moved&&Math.hypot(x-b.x,y-b.y)<4)return
 moved=true;dx+=x-b.x;dy+=y-b.y;points.set(e.pointerId,{x,y});paint()
}
screen2.onpointerup=e=>{points.delete(e.pointerId);if(!moved){let r=hit(e.offsetX,e.offsetY);if(r&&A===r)detail();else selectMark(r||null)}}
screen2.onpointercancel=e=>points.delete(e.pointerId)
screen2.onpointerleave=()=>{hover=null;paint()}
window.onresize=paint
window.onkeydown=e=>{if($('modal').open||e.target.tagName==='SELECT')return
 if(e.key==='ArrowRight'||e.key==='ArrowLeft')jump(1-N)
 if(e.key==='Escape')clearAll()
 if(e.key==='+')magnify(zoom*1.5)
 if(e.key==='-')magnify(zoom/1.5)
 if(/^[1-3]$/.test(e.key))switchMode(+e.key-1)}
for(let r of Object.values(DB))r.src=icon(r.rows,true)
for(let d of D){
 d.grid=atob(d.grid);d.mask=atob(d.mask);d.flat=layer(d,false);d.masked=layer(d,true)
 let c=C(Math.round(d.w/d.h*90),90);c.getContext('2d').drawImage(d.flat,0,0,c.width,90);d.thumb=c.toDataURL()
 d.pile=new Image();d.pile.onload=()=>{d.ready=true;paint()};d.pile.src=d.src
}
ui();paint()
