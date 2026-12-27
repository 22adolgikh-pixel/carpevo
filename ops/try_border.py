#!/usr/bin/env python3
"""Run from carpevo via git show origin/test/t164-border-trial:ops/try_border.py | python3 -
Override source with CARPEVO_DATA=/.../cps/data. Never writes to the old Studio.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess as sp
import sys
import tempfile
import time
import urllib.request
import webbrowser

RID = 'cm_423a0b4434'
REF = 'origin/test/t164-border-trial'
ROOT = Path(sp.check_output(['git','rev-parse','--show-toplevel'], text=True).strip())
os.chdir(ROOT)
os.umask(0o077)
proj = Path('recon', RID+'.json')
card = Path('rugs', RID+'.json')

def locate():
    if os.environ.get('CARPEVO_DATA'):
        return Path(os.environ['CARPEVO_DATA']).expanduser().resolve()
    def lsof(*args):
        return sp.run(['lsof', '-nP', *args], stdout=sp.PIPE, text=True).stdout.splitlines()
    port = os.environ.get('CARPEVO_PORT', '8711')
    if not port.isdecimal() or not 0 < int(port) <= 65535:
        sys.exit('Проверьте CARPEVO_PORT')
    if shutil.which('lsof'):
        for pid in lsof(f'-tiTCP:{port}', '-sTCP:LISTEN'):
            if not pid.isdigit():
                continue
            for line in lsof('-a','-p',pid,'-d','cwd','-Fn'):
                if line.startswith('n/'):
                    for path in (Path(line[1:])/'data',Path(line[1:])/'cps/data'):
                        if (path/proj).is_file():
                            return path.resolve()
    sys.exit(f'Проект Qaraqaşlı не найден у сервера {port}. Укажите CARPEVO_DATA с путём к папке data разметки.')

src = locate()
print('Источник разметки', src, flush=True)
if not (src/proj).is_file() or not (src/card).is_file():
    sys.exit('Нет сохранённого проекта или карточки. Новая разметка не создана.')
python = None
probe = "import cv2, fastapi, uvicorn, multipart, PIL, numpy"
errors = []
for candidate in [sys.executable]+[str(d/v/'bin/python') for d in (src.parent,src.parent.parent,ROOT,ROOT/'cps') for v in ('.venv','venv')]:
    if not Path(candidate).is_file():
        continue
    result = sp.run([candidate, '-c', probe], stderr=sp.PIPE, text=True)
    if result.returncode == 0:
        python = candidate
        break
    errors.append(candidate + ' — ' + (result.stderr.strip().splitlines() or ['ошибка Python'])[-1])
if not python:
    print(*errors, sep='\n', flush=True)
    if os.environ.get('CARPEVO_SETUP') != '1':
        sys.exit('Для установки зависимостей в отдельную среду укажите CARPEVO_SETUP=1.')
    import venv
    folder = Path.home()/'.carpevo-trials'
    folder.mkdir(exist_ok=True)
    isolated = Path(tempfile.mkdtemp(prefix='venv-', dir=folder))
    print('Создаю отдельную среду Studio', isolated, flush=True)
    venv.create(isolated, with_pip=True)
    python = str(isolated/'bin/python')
    req = sp.check_output(['git', 'show', REF+':cps/requirements.txt'])
    (isolated/'requirements.txt').write_bytes(req)
    sp.run([python,'-m','pip','install','-r',str(isolated/'requirements.txt'),'psutil'],check=True)
    sp.run([python,'-c',probe],check=True)
home = Path.home()/'.carpevo-trials'
home.mkdir(exist_ok=True)
if any((p/'.git').exists() for p in (home.resolve(),*home.resolve().parents)):
    sys.exit('Приватная копия должна находиться вне git.')
root = Path(tempfile.mkdtemp(prefix='border-',dir=home))
backup = root/'backup'
app = root/'cps'
print('Папка теста',root,flush=True)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
r = json.loads((src/card).read_text())
p = json.loads((src/proj).read_text())
if p.get('rid')!=RID or r.get('id')!=RID or not any(not g.get('removed') for g in p.get('guides',[])):
    sys.exit('Нет активных направляющих в выбранном проекте.')
photo = Path('rug_img',RID+'.jpg')
if not (src/photo).is_file():
    photo = Path('rug_lib')/(r.get('lib_img') or 'img/'+RID+'.jpg')
files = [proj,card,photo,Path('rug_rect',RID+'.jpg'),Path('rug_rect',RID+'.q.json')]
for name in ('t148_f02','t135_f10','t136_f04'):
    rel = Path('work',name+'.json')
    if (src/rel).is_file():
        files.append(rel)
hashes={}
for rel in files:
    path=(src/rel).resolve()
    if rel.is_absolute() or '..' in rel.parts or src not in path.parents or not path.is_file():
        sys.exit('Проверьте исходный файл '+str(rel))
    hashes[str(rel)]=digest(path)
    dest=backup/rel
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(path,dest)
for rel,h in hashes.items():
    if digest(backup/rel)!=h or digest(src/rel)!=h:
        sys.exit('Данные изменились. Дождитесь сохранения и повторите запуск.')
if json.loads((backup/proj).read_text())!=p or json.loads((backup/card).read_text())!=r:
    sys.exit('Проект изменился во время копирования.')
(root/'sha256.json').write_text(json.dumps(hashes,indent=2))
print('Приватная копия проверена',backup,'· ревизия',p['rev'],flush=True)
with tempfile.TemporaryFile() as tar:
    sp.run(['git','archive',REF,'cps','i18n'],stdout=tar,check=True)
    tar.seek(0)
    sp.run(['tar','-xf','-','-C',str(root)],stdin=tar,check=True)
if (app/'data').exists():
    (app/'data').rename(root/'unused-seed')
shutil.copytree(backup,app/'data')
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    port=sock.getsockname()[1]
env={k:v for k,v in os.environ.items() if k in ('PATH','LANG','LC_ALL','TMPDIR','LD_LIBRARY_PATH')}
sitepath=sp.check_output([python,'-c','import site;print(site.getusersitepackages())'],text=True).strip()
env.update(HOME=str(root),PYTHONPATH=sitepath,CPS_NO_SCHED='1',CPS_RUGS_TEST='1',CPS_MOTIF_FAKE='1',CPS_SAM='0',CPS_VLM_MOCK='1')
cmd="import restore,uvicorn; restore.restore_all=lambda *a:None; uvicorn.run('backend:app',host='127.0.0.1',port=%d,log_level='warning')" % port
url='http://127.0.0.1:%s/' % port
srv=sp.Popen([python,'-c',cmd],cwd=app,env=env)
try:
    client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(120):
        if srv.poll() is not None:
            sys.exit('Studio не запустилась')
        try:
            with client.open(url+'api/rugs/'+RID+'/recon',timeout=5) as response:
                info=json.load(response)
            break
        except urllib.error.HTTPError:
            raise
        except OSError:
            time.sleep(.5)
    else:
        sys.exit('Studio не ответила.')
    if info.get('readonly') or not info.get('project') or any(info['stale'].values()) or info['project']['rev']!=p['rev']:
        sys.exit('Версия или геометрия изменилась. Исходная разметка оставлена без изменений.')
    with client.open(url+'api/recon/schemes?ids=t148_f02',timeout=10) as res:
        if not json.load(res)['items']:
            sys.exit('Нет матрицы t148_f02.')
    page=url+'#rug/'+RID+'/structure/strips'
    print('Studio · Qaraqaşlı · отдельная копия',page,flush=True)
    print('Правки остаются в',app/'data','· Ctrl+C остановит только тестовый сервер',flush=True)
    webbrowser.open(page)
    srv.wait()
except KeyboardInterrupt:
    pass
finally:
    if srv.poll() is None:
        srv.terminate()
        srv.wait()

