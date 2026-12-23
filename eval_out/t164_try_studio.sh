#!/bin/bash
# Run from a carpevo checkout with Studio's Python environment active.
set -eu
cd "$(git rev-parse --show-toplevel)"
rev=98f34bf71595aacd7a52c02a495a68b26f34fe8b
git cat-file -e "$rev^{commit}"
python3 -c "import fastapi,uvicorn,cv2,numpy,multipart,PIL"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/carpevo.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
git archive "$rev" cps i18n > "$tmp/src.tar"
cd "$tmp"
tar xf src.tar
cd cps
rm -rf data scans
mkdir -p data/sheets
python3 - <<'PY'
import os, sys, json, subprocess, time, webbrowser, runpy
from pathlib import Path
test = runpy.run_path('tests/run_tests.py')
test['make_rugs']('data')
card = Path('data/rugs/persp_1.json')
r = json.loads(card.read_text())
r['title'] = 'Тест каймы · временная копия'
r['layout'] = dict(quad=[[239/900,167/800],[624/900,144/800],[628/900,597/800],[325/900,584/800]],
                   quad_status='confirmed', carpet=[0,0,1,1], bounds=[], rings=['field'], status='auto',
                   field=dict(curves={k:[v]*3 for k,v in zip(['left','right','top','bot'],[80,80,90,90])},
                              w=500,h=700,status='confirmed'),
                   bands=dict(cuts=[0.5],rings=['minor','main'],status='confirmed'))
card.write_text(json.dumps(r))
env = {k:v for k,v in os.environ.items() if k in ('PATH','LANG','LC_ALL','TMPDIR','VIRTUAL_ENV','LD_LIBRARY_PATH')}
import site
env.update(PYTHONPATH=site.getusersitepackages(), HOME=os.getcwd(), CPS_RUGS_TEST='1', CPS_NO_SCHED='1', CPS_MOTIF_FAKE='1', CPS_SAM='0', CPS_VLM_MOCK='1')
port = test['free_port']()
url = f'http://127.0.0.1:{port}/'
srv = subprocess.Popen([sys.executable,'-c', "import restore,uvicorn; restore.restore_all=lambda *a:None; uvicorn.run('backend:app',host='127.0.0.1',port=%d,log_level='warning')" % port],env=env)
try:
    for _ in range(150):
        if srv.poll() is not None:
            sys.exit('Ошибка запуска Studio')
        try:
            info = test['get'](url+'api/rugs/persp_1/recon')
            break
        except OSError:
            time.sleep(.4)
    else:
        sys.exit('Studio не отвечает')
    if not info.get('draft'):
        sys.exit('Не удалось подготовить поле')
    test['post'](url+'api/rugs/persp_1/recon',dict(action='create',base_rev=0))
    page = url+'#rug/persp_1/recon'
    print('Studio · временные данные · Ctrl+C завершит тест и удалит правки',page,flush=True)
    webbrowser.open(page)
    srv.wait()
except KeyboardInterrupt:
    pass
finally:
    if srv.poll() is None:
        srv.terminate()
        srv.wait()
PY
