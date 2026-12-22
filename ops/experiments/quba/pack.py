import json,base64,pathlib
read=lambda f:pathlib.Path(f).read_text()
layout=read('layout').replace('Yeddi məktəb','Qaraqaşlı × Hacıqayıb').replace('<main>','<main>').replace('<nav>','<div id="modes"></div><nav>').replace('</style>','''a{color:inherit}#modes{position:absolute;top:13px;right:14px;display:flex;gap:3px;padding:4px;background:#102028e8;border-radius:5px;font-size:13px}#modes button{padding:8px 11px;border-radius:3px}.on{background:#ebd7ad;color:#152128}footer{justify-content:center}footer button{max-width:248px;justify-content:center}footer img{width:81px;object-fit:contain}#list{grid-template-columns:repeat(4,1fr)}aside{padding:clamp(18px,2.1vw,34px)}.tile img{height:clamp(31px,5.4vh,64px)}.minor{font-size:12px}#side p{font-size:15px}h2{font-size:29px}.tile{padding:6px}#side .row{font-size:14px}#screen{padding:0} @media(max-width:820px){footer img{width:44px}footer button{padding:5px;gap:5px}#modes{top:4px;right:4px}#stage{height:56dvh}} </style>''')
db={s['id']:{k:s[k] for k in ('w','h','rows','table','fig')} for s in json.loads(read('motifs.json'))}
d=[]
for n in [0,1]:
 item=json.loads(read(f'demo{n}.json'));item['src']='data:image/webp;base64,'+base64.b64encode(open(f'pile{n}.webp','rb').read()).decode()
 for m in item['marks']:m.pop('cells',None)
 d.append(item)
out=layout+'<script>const D='+json.dumps(d)+',DB='+json.dumps(db)+';\n'+read('two.js')+'</script></body></html>'
pathlib.Path('Carpevo-Quba.html').write_text(out)
