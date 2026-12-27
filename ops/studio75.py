#!/usr/bin/env python3
"""VPS only. Run from carpevo on the Docker host. No git checkout, merge or public stack restart."""
import json
import os
import signal
import subprocess as sp
import sys
import time
import uuid
from pathlib import Path

SHA = 'aa3e9d9fe01870e867e90c6ed752e51fa5003163'
BRANCH = 'integration/studio-review-recon'
STATE = Path.home() / '.carpevo-studio75.json'
URL = 'https://studio.carpets.wiki/#rug/demo_qaraqasli/recon'
# Embedded synthetic Studio fixture. No user photos or live records.
DEMO = {"recon/demo_qaraqasli.json": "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", "rug_rect/demo_qaraqasli.q.json": "eNqrViosTUxRslKIjjbQUTCI1VGINkTQhiDaAEQDGUrlQGWW5hZAVgaQZWhmAJRRSsusiC8Bcg1qAa2xEcg=", "rug_rect/demo_qaraqasli.jpg": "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", "rugs/demo_qaraqasli.json": "eNp1UctOwzAQ/JVoz1WxQaXAnQ9A9BZQ5MROavAjcWwQqvLv7NqCUigXzz7Gszv2AbSEuwqksr6ZRBCTmI2GVQVRR6Oo9ZCrT4nxTW8IrniFwNpttbt/3BH3HXm32xuM9hjxa8YwNOLDp4j5AaYkaEpdY509r6qaH5ETMkIMMrOZo4hpptmdd70OVkma0okwKhLMMnijXIbWJyeJXlMWtBtyAr1WRgLVjoIiRU9apUe7dSm8qTmHRvVZ/pKhla+jaA77853ox1LnVCpH2Sn+rS//PdU5w0RuRTFGW8Zsiq03pyatdj6QIyu0+2X2h9iSGeH1+5mMbhttB6IhXJz+//plHGD5BP/TmAw="}

COPY = """
from pathlib import Path
import base64, json, shutil, filecmp, zlib, sys
a,b=Path('/original'),Path('/trial')
if any(b.iterdir()) or not (a/'users.json').is_file() or not any((a/'work').iterdir()):
    raise RuntimeError('Неожиданное содержимое томов')
if not json.loads((a/'users.json').read_text()):
    raise RuntimeError('Нет пользователей')
files=[]
for p in a.rglob('*'):
    if p.is_symlink() or not (p.is_dir() or p.is_file()):
        raise RuntimeError('В данных есть ссылка или специальный файл')
    if p.is_file(): files.append(p)
if shutil.disk_usage(b).free < sum(p.stat().st_size for p in files)+1024**3:
    raise RuntimeError('Недостаточно места для тестовой копии')
if '--check' in sys.argv:
    if any(b.glob('*/demo_qaraqasli.*')) or any(a.glob('*/demo_qaraqasli.*')) or (a/'rug_lib/img/demo_qaraqasli.jpg').exists():
        raise RuntimeError('Демо уже есть в данных')
    print('Объём для копирования, GiB:',round(sum(p.stat().st_size for p in files)/1024**3,2))
    sys.exit(0)
shutil.copytree(a,b,dirs_exist_ok=True)
for p in files:
    if not filecmp.cmp(p,b/p.relative_to(a),shallow=False):
        raise RuntimeError('Файл скопирован с ошибкой')
demo=json.load(sys.stdin)
demo['rug_lib/img/demo_qaraqasli.jpg']=demo['rug_rect/demo_qaraqasli.jpg']
if any(b.glob('*/demo_qaraqasli.*')) or (b/'rug_lib/img/demo_qaraqasli.jpg').exists():
    raise RuntimeError('Демо уже существует, данные не перезаписаны')
for name,payload in demo.items():
    dest=b/name
    dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.open('xb') as f: f.write(zlib.decompress(base64.b64decode(payload)))
print('Проверено файлов:',len(files))
"""
CHECK = """
import json, urllib.request, urllib.error
base='http://127.0.0.1:8000'
def read(path):
    return urllib.request.urlopen(base+path,timeout=5).read()
read('/api/health')
demo=json.loads(read('/api/rugs/demo_qaraqasli/recon'))
if demo.get('readonly') or any(demo['stale'].values()): raise RuntimeError('demo read only')
p=demo['project']
if len(p['field_items'])!=36 or len(p['repeats'])!=32: raise RuntimeError('demo')
try:
    urllib.request.urlopen(urllib.request.Request(base+'/api/health',headers={'X-Forwarded-For':'192.0.2.1'}),timeout=5)
except urllib.error.HTTPError as e:
    if e.code!=401: raise
else: raise RuntimeError('Ожидался вход в Studio')
"""

def docker(*args, data=None):
    return sp.check_output(['docker',*args],input=data,text=True).strip()

def inspect(cid):
    return json.loads(docker('container','inspect',cid))[0]

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def health(cid, test):
    for _ in range(60):
        if not inspect(cid)['State']['Running']: break
        probe=CHECK if test else "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health',timeout=5)"
        if sp.run(['docker','exec',cid,'python','-c',probe],stderr=sp.DEVNULL).returncode==0:
            return
        time.sleep(3)
    raise RuntimeError('Studio не прошла проверку. Контейнер '+cid)

def back():
    state=json.loads(STATE.read_text())
    old=state['old']
    inspect(old)
    ids=docker('ps','-aq','--no-trunc','--filter','label=studio75='+state['token']).split()
    for cid in ids:
        if inspect(cid)['State']['Running']: docker('stop','-t','45',cid)
    if not inspect(old)['State']['Running']: docker('start',old)
    health(old,False)
    STATE.rename(STATE.with_name('studio75-'+state['token']+'.json'))
    print('Прежняя Studio запущена. Тестовый том сохранён:',state['volume'])

def start():
    require(not STATE.exists(),'Сначала проверьте предыдущий запуск. Для возврата используйте back.')
    ids=docker('ps','-q','--no-trunc','--filter','label=com.docker.compose.service=cps').split()
    require(len(ids)==1,'Нужен ровно один работающий сервис Compose cps')
    old=ids[0]
    info=inspect(old)
    networks=[k for k,v in info['NetworkSettings']['Networks'].items() if 'cps' in (v.get('Aliases') or [])]
    require(len(networks)==1,'Не удалось однозначно определить сеть nginx')
    require(info['HostConfig']['RestartPolicy']['Name']=='unless-stopped','Неожиданная политика перезапуска')
    mounts={m['Destination']:m['Name'] for m in info['Mounts'] if m['Type']=='volume'}
    source,scans=mounts['/app/data'],mounts['/app/scans']
    require(source!=scans,'Проверьте тома')
    require(docker('ps','-q','--no-trunc','--filter','volume='+source).split()==[old],'Том используется другим сервисом')
    sp.run(['git','fetch','origin','refs/heads/'+BRANCH],check=True)
    require(sp.check_output(['git','rev-parse','FETCH_HEAD'],text=True).strip()==SHA,'Ветка изменилась, проверьте PR 75')
    image='carpevo-studio75:'+SHA[:12]
    with sp.Popen(['git','archive',SHA+':cps'],stdout=sp.PIPE) as tar:
        sp.run(['docker','build','-t',image,'-'],stdin=tar.stdout,check=True)
        require(tar.wait()==0,'Не удалось прочитать исходники')
    token=uuid.uuid4().hex[:16]
    volume='studio75_'+token
    require(docker('volume','create',volume)==volume,'Ошибка создания тома')
    state={'old':old,'volume':volume,'token':token}
    payload=json.dumps(DEMO)
    print(docker('run','--rm','--network','none','-v',source+':/original:ro','-v',volume+':/trial',image,'python','-c',COPY,'--check'),flush=True)
    require(inspect(old)['State']['Running'],'Studio уже остановлена')
    with STATE.open('x') as f:
        json.dump(state,f)
        f.flush()
        os.fsync(f.fileno())
    try:
        print('Останавливаю Studio для копирования данных. Прежний контейнер сохранён:',old,flush=True)
        docker('stop','-t','90',old)
        require(not docker('ps','-q','--filter','volume='+source),'Обнаружена запись в том')
        print(docker('run','--rm','-i','--network','none','-v',source+':/original:ro','-v',volume+':/trial',image,'python','-c',COPY,data=payload))
        cid=docker('run','-d','--name','studio75-'+token,'--label','studio75='+token,
                   '--network','bridge','-e','CPS_NO_SCHED=1','-e','CPS_SAM=0',
                   '--mount','type=volume,src='+volume+',dst=/app/data,volume-nocopy',
                   '-v',scans+':/app/scans:ro',image)
        health(cid,True)
        docker('network','connect','--alias','cps',networks[0],cid)
        probe = """
import urllib.request,urllib.error
try:
    urllib.request.urlopen('http://cps:8000/api/health',timeout=10)
except urllib.error.HTTPError as e:
    if e.code != 401: raise
else: raise RuntimeError('Unexpected anonymous access from nginx network')
"""
        docker('run','--rm','--network',networks[0],image,'python','-c',probe)
        docker('update','--restart','unless-stopped',cid)
        health(cid,True)
    except BaseException:
        print('Возвращаю исходный контейнер',flush=True)
        back()
        raise
    print('Контейнер проверен. Проверьте внешний доступ через nginx:',URL)
    print('До запуска back не обновляйте Compose. Изменения теста останутся в томе',volume)

if __name__=='__main__':
    os.umask(0o077)
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    signal.signal(signal.SIGHUP,signal.default_int_handler)
    action=sys.argv[1] if len(sys.argv)==2 else ''
    import fcntl
    lock=STATE.with_suffix('.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if action=='trial': start()
    elif action=='back': back()
    else: sys.exit('Нужен параметр trial или back')
