"""CARPETS.WIKI — закрытый сайт «Ковровое ДНК».

Запуск: uvicorn app.main:app --host 0.0.0.0 --port 8000
Переменные окружения:
  CARPET_PASSWORD        пароль входа (обязателен)
  CARPET_SECRET          ключ подписи cookie (если нет — создаётся и хранится в data/secret.key)
  CARPET_DATA            папка с content.db, thumbs/ и user.db (по умолчанию ./data)
  CARPET_ROOT_PATH       префикс URL (например /wiki)
  CARPET_COOKIE_SECURE   1 — cookie только по https (включить, когда сайт за https)
"""
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import urllib.request
from collections import defaultdict
from html import escape
from urllib.parse import quote

from fastapi import FastAPI, Form, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from itsdangerous import BadSignature, URLSafeTimedSerializer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get('CARPET_DATA', os.path.join(HERE, '..', 'data'))
PASSWORD = os.environ.get('CARPET_PASSWORD', '')
COOKIE_SECURE = os.environ.get('CARPET_COOKIE_SECURE', '0') == '1'
ROOT_PATH = ('/' + os.environ.get('CARPET_ROOT_PATH', '').strip('/')) if os.environ.get('CARPET_ROOT_PATH', '').strip('/') else ''
SESSION_DAYS = 30
STUDIO_URL = os.environ.get('CARPET_STUDIO_URL', 'https://studio.carpets.wiki').rstrip('/')
STUDIO_KEY = os.environ.get('CARPET_STUDIO_KEY', '')          # ключ-наблюдатель студии (только чтение), нужен для фото ковров
SHOW_RESTRICTED = os.environ.get('CARPET_SHOW_RESTRICTED', '0') == '1'   # показывать фото ковров с лицензией «не публиковать»
AUTOSYNC_HOURS = float(os.environ.get('CARPET_AUTOSYNC_HOURS', '24'))     # 0 — только по кнопке
PAGE = 48


def _prefix(request: Request | None = None) -> str:
    if request is not None:
        hdr = (request.headers.get('x-forwarded-prefix') or '').strip()
        if hdr:
            p = '/' + hdr.strip('/')
            return '' if p == '/' else p
    return ROOT_PATH


def _u(request: Request | None, path: str) -> str:
    px = _prefix(request)
    if not path.startswith('/'):
        path = '/' + path
    return f'{px}{path}' if px else path


def _secret():
    s = os.environ.get('CARPET_SECRET')
    if s:
        return s
    os.makedirs(DATA_DIR, exist_ok=True)
    p = os.path.join(DATA_DIR, 'secret.key')
    if not os.path.exists(p):
        with open(p, 'w') as f:
            f.write(secrets.token_hex(32))
        os.chmod(p, 0o600)
    return open(p).read().strip()


signer = URLSafeTimedSerializer(_secret(), salt='carpets-wiki-session')

# ---------- базы ----------
def content():
    db = sqlite3.connect(os.path.join(DATA_DIR, 'content.db'), check_same_thread=False)
    db.row_factory = sqlite3.Row
    return db


DB = content()


def user_db():
    db = sqlite3.connect(os.path.join(DATA_DIR, 'user.db'), check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.execute('CREATE TABLE IF NOT EXISTS notes(id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, ref TEXT, text TEXT, created REAL)')
    db.execute('CREATE INDEX IF NOT EXISTS i_notes ON notes(kind, ref)')
    db.commit()
    return db


UDB = user_db()


def meta(k):
    r = DB.execute('SELECT v FROM meta WHERE k=?', (k,)).fetchone()
    return json.loads(r['v']) if r else None


CLASSES = {c[0]: c for c in meta('classes')}
SCHOOL_TYPES = meta('school_types')
SCHOOL_NAME = {}
for sid, ru, az, groups in SCHOOL_TYPES:
    SCHOOL_NAME[sid] = ru
    for g, gru, gaz in groups:
        SCHOOL_NAME[g] = gru
        SCHOOL_NAME[sid + '/' + g] = gru
SCHOOL_NAME.update({'irevan': 'Иреван', 'nakhchivan': 'Нахчыван'})
SCHOOL_DESC = meta('school_desc')
INFO = meta('info')
TYPE_RU = {'ornament': 'Орнамент', 'composition': 'Ковёр / композиция', 'object': 'Изделие'}
ROLE_RU = {'element': 'элемент', 'composition': 'композиция', 'border': 'кайма', 'motif': 'мотив', 'object': 'изделие',
           'generic': 'общее слово', 'other': 'другое', 'place': 'место', 'group': 'группа', 'school': 'школа'}
REL_RU = {'kind_of': 'это разновидность', 'related': 'связано с', 'derived_from': 'происходит от', 'named_after': 'назван по',
          'synonym': 'синоним', 'consists_of': 'состоит из', 'alt_name_of': 'другое название для', 'spelling_variant': 'вариант написания'}
REL_BACK = {'kind_of': 'разновидности', 'related': 'связано с', 'derived_from': 'производные', 'named_after': 'названо по этому',
            'synonym': 'синоним', 'consists_of': 'входит в состав', 'alt_name_of': 'другие названия', 'spelling_variant': 'варианты написания'}
BASIS_RU = {'kerimov': 'по переводу Керимова / легенде таблицы', 'book': 'по тексту книги Керимова',
            'ai_language': 'разбор слова (ИИ)', 'place_name': 'название по месту (ИИ)', 'unknown': 'значение не установлено',
            'machine': 'машинный перевод'}
NAME_KIND_RU = {'headword': 'основное', 'attested': 'встречается', 'meaning': 'значение', 'record': 'запись', 'kerimov_translation': 'перевод Керимова',
                'meaning_rejected': 'отвергнутое значение', 'misreading': 'ошибочное чтение', 'variant': 'вариант', 'book_reading': 'чтение по книге'}
LANG_RU = {'ru': 'рус', 'az': 'az', 'az-cyrl': 'az (кир.)', 'en': 'en'}

# ---------- приложение ----------
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
templates = Jinja2Templates(directory=os.path.join(HERE, 'templates'))
app.mount('/static', StaticFiles(directory=os.path.join(HERE, 'static')), name='static')
OPEN = ('/login', '/static/', '/healthz')
fails = defaultdict(list)


def school(k):
    return SCHOOL_NAME.get(k, k)


def scheme_svg(s, max_w=None):
    """SVG схемы: '.' — фон, остальные символы — индексы палитры (base36)."""
    pal = s.get('pal') or ['#ffffff', '#1a1a1a', '#b8b8b8']
    w, h = s['w'], s['h']
    ka = s.get('ka')
    ka = ka if ka and 0.3 < ka < 3 else 1
    cw, ch = (ka, 1) if ka >= 1 else (1, 1 / ka)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w * cw:.2f} {h * ch:.2f}" class="scheme" shape-rendering="crispEdges" preserveAspectRatio="xMidYMid meet">',
           f'<rect width="{w * cw:.2f}" height="{h * ch:.2f}" fill="{escape(pal[0] or "#fff")}"/>']
    by_color = defaultdict(list)
    for j, row in enumerate(s['rows'][:h]):
        i = 0
        while i < min(len(row), w):
            c = row[i]
            if c == '.':
                i += 1
                continue
            k = i
            while k < len(row) and k < w and row[k] == c:
                k += 1
            try:
                col = pal[int(c, 36)]
            except (ValueError, IndexError):
                col = '#f0f'
            by_color[col].append(f'M{i * cw:.2f} {j * ch:.2f}h{(k - i) * cw:.2f}v{ch:.2f}h-{(k - i) * cw:.2f}z')
            i = k
    for col, parts in by_color.items():
        out.append(f'<path fill="{escape(col)}" d="{"".join(parts)}"/>')
    out.append('</svg>')
    return ''.join(out)


def render(request, name, **ctx):
    status = 404 if name == '404.html' else 200
    px = _prefix(request)
    if 'crop_style' in ctx:
        ctx['crop_style'] = lambda r, x, y, bw, bh, size=150, _px=px: crop_style(r, x, y, bw, bh, size, px=_px)
    ctx.update(
        school=school,
        INFO=INFO,
        path=request.url.path,
        q_type=request.query_params.get('type', ''),
        CLASSES=CLASSES,
        TYPE_RU=TYPE_RU,
        P=px,
    )
    return templates.TemplateResponse(request, name, ctx, status_code=status)


def logged_in(request):
    tok = request.cookies.get('cw_session')
    if not tok:
        return False
    try:
        signer.loads(tok, max_age=SESSION_DAYS * 86400)
        return True
    except BadSignature:
        return False


@app.middleware('http')
async def guard(request: Request, call_next):
    p = request.url.path
    if p == '/healthz':
        resp = await call_next(request)
    elif not PASSWORD:
        resp = PlainTextResponse('CARPET_PASSWORD is not configured.', status_code=503)
    elif p.startswith('/static/') or p == '/login' or p == '/robots.txt':
        resp = await call_next(request)
    elif not logged_in(request):
        nxt = request.url.path + (('?' + request.url.query) if request.url.query else '')
        resp = RedirectResponse(_u(request, '/login?next=' + quote(nxt, safe='')), status_code=303)
    else:
        resp = await call_next(request)
    resp.headers['X-Robots-Tag'] = 'noindex, nofollow'
    resp.headers['Cache-Control'] = 'private, no-store' if not p.startswith('/static/') else 'public, max-age=3600'
    resp.headers['X-Content-Type-Options'] = 'nosniff'
    resp.headers['Referrer-Policy'] = 'same-origin'
    return resp


@app.get('/healthz')
def healthz():
    return PlainTextResponse('ok')


@app.get('/robots.txt')
def robots():
    return PlainTextResponse('User-agent: *\nDisallow: /\n')


# ---------- вход ----------
@app.get('/login', response_class=HTMLResponse)
def login_form(request: Request, next: str = '/', bad: int = 0):
    return render(request, 'login.html', next=next, bad=bad)


@app.post('/login')
def login(request: Request, password: str = Form(''), next: str = Form('/')):
    px = _prefix(request)
    ip = request.headers.get('x-forwarded-for', request.client.host if request.client else '?').split(',')[0].strip()
    now = time.time()
    fails[ip] = [t for t in fails[ip] if now - t < 600]
    if len(fails[ip]) >= 8:
        return PlainTextResponse('Слишком много попыток. Подождите 10 минут.', status_code=429)
    if not PASSWORD or not hmac.compare_digest(password.encode(), PASSWORD.encode()):
        fails[ip].append(now)
        time.sleep(0.7)
        return RedirectResponse(_u(request, '/login?bad=1&next=' + quote(next, safe='')), status_code=303)
    if px and next.startswith(px + '/'):
        next = next[len(px):]
    elif px and next == px:
        next = '/'
    if not next.startswith('/') or next.startswith('//'):
        next = '/'
    resp = RedirectResponse(_u(request, next), status_code=303)
    resp.set_cookie('cw_session', signer.dumps({'ok': 1}), max_age=SESSION_DAYS * 86400, httponly=True,
                    samesite='lax', secure=COOKIE_SECURE, path=px or '/')
    return resp


@app.post('/logout')
def logout(request: Request):
    px = _prefix(request)
    resp = RedirectResponse(_u(request, '/login'), status_code=303)
    resp.delete_cookie('cw_session', path=px or '/')
    return resp



# ---------- связь со студией ----------
SYNC = {'running': False, 'error': None, 'last': None}
DB_PATH = os.path.join(DATA_DIR, 'content.db')


def run_sync():
    if SYNC['running']:
        return
    SYNC.update(running=True, error=None)
    try:
        from .studio_import import sync_from_github
        SYNC['last'] = sync_from_github(DB_PATH, os.path.join(DATA_DIR, 'studio_cache'))
    except Exception as e:                      # noqa: BLE001
        SYNC['error'] = str(e)[-500:]
    finally:
        SYNC['running'] = False


def autosync_loop():
    time.sleep(20)
    while True:
        has = DB.execute("SELECT name FROM sqlite_master WHERE name='rugs'").fetchone()
        last = DB.execute("SELECT v FROM sync_info WHERE k='synced_at'").fetchone() if has else None
        due = True
        if last:
            try:
                due = time.time() - time.mktime(time.strptime(last['v'], '%Y-%m-%d %H:%M')) > AUTOSYNC_HOURS * 3600
            except ValueError:
                pass
        if due:
            run_sync()
        time.sleep(1800)


if AUTOSYNC_HOURS > 0:
    threading.Thread(target=autosync_loop, daemon=True).start()


def have_studio():
    return bool(DB.execute("SELECT name FROM sqlite_master WHERE name='rugs'").fetchone())


def image_ok(r):
    return bool(STUDIO_KEY) and bool(r['has_image']) and (bool(r['open']) or SHOW_RESTRICTED)


def crop_style(r, x, y, bw, bh, size=150, px=''):
    """Стиль div, который показывает вырезку рамки из фото ковра через background (фото одно на ковёр, кешируется браузером)."""
    W, H = r['w'] or 1000, r['h'] or 1000
    pw, ph = max(bw * W, 1), max(bh * H, 1)
    k = size / max(pw, ph)
    return (f"width:{pw * k:.0f}px;height:{ph * k:.0f}px;background-image:url({px}/rugimg/{r['id']});"
            f"background-size:{W * k:.0f}px {H * k:.0f}px;background-position:-{x * W * k:.0f}px -{y * H * k:.0f}px")


def marks_by_rug(where, args, limit_rugs=40, per_rug=6):
    """Для схемы/понятия: ковры, где это найдено, и их вырезки."""
    if not have_studio():
        return []
    rows = DB.execute(f"SELECT r.*, COUNT(*) n FROM marks m JOIN rugs r ON r.id=m.rug WHERE {where} GROUP BY r.id ORDER BY n DESC, r.open DESC LIMIT ?", args + [limit_rugs]).fetchall()
    out = []
    for r in rows:
        ms = DB.execute(f"SELECT m.* FROM marks m WHERE m.rug=? AND ({where}) LIMIT ?", [r['id']] + args + [per_rug]).fetchall()
        out.append((r, ms))
    return out


@app.get('/rugimg/{rid}')
def rug_image(rid: str):
    r = DB.execute('SELECT * FROM rugs WHERE id=?', (rid,)).fetchone() if have_studio() else None
    if not r or not image_ok(r) or not re.fullmatch(r'[A-Za-z0-9_.:-]+', rid):
        return Response(status_code=404)
    cache = os.path.join(DATA_DIR, 'rugimg')
    os.makedirs(cache, exist_ok=True)
    p = os.path.join(cache, rid + '.jpg')
    if not os.path.isfile(p):
        req = urllib.request.Request(f'{STUDIO_URL}/api/open/file/raw/{rid}.jpg', headers={'X-CPS-Key': STUDIO_KEY})
        try:
            data = urllib.request.urlopen(req, timeout=60).read()
        except Exception:                       # noqa: BLE001
            return Response(status_code=502)
        with open(p + '.tmp', 'wb') as f:
            f.write(data)
        os.replace(p + '.tmp', p)
    return FileResponse(p, media_type='image/jpeg', headers={'Cache-Control': 'private, max-age=86400'})


@app.get('/rugs', response_class=HTMLResponse)
def rugs(request: Request, sch: str = '', has: str = 'marks', q: str = '', page: int = 1):
    if not have_studio():
        return render(request, 'rugs.html', rows=[], total=0, page=1, pages=1, f={'sch': sch, 'has': has, 'q': q}, ready=False, thumbs={}, sc_cnt={}, has_cnt={})
    where, args = [], []
    if sch:
        where.append('school LIKE ?'); args.append(sch + '%')
    if has == 'marks':
        where.append('n_marks>0')
    elif has == 'scheme':
        where.append('n_scheme>0')
    elif has == 'open':
        where.append('open=1')
    if q.strip():
        where.append('(title LIKE ? OR id LIKE ? OR composition LIKE ?)'); args += [f'%{q.strip()}%'] * 3
    w = ('WHERE ' + ' AND '.join(where)) if where else ''
    total = DB.execute(f'SELECT COUNT(*) FROM rugs {w}', args).fetchone()[0]
    pages = max(1, -(-total // 36))
    page = min(max(1, page), pages)
    rows = DB.execute(f'SELECT * FROM rugs {w} ORDER BY n_scheme DESC, n_marks DESC, title LIMIT 36 OFFSET ?', args + [(page - 1) * 36]).fetchall()
    sc_cnt = {sid: DB.execute('SELECT COUNT(*) FROM rugs WHERE school LIKE ?', (sid + '%',)).fetchone()[0] for sid, _ru, _az, _g in SCHOOL_TYPES}
    has_cnt = {
        'marks': DB.execute('SELECT COUNT(*) FROM rugs WHERE n_marks>0').fetchone()[0],
        'scheme': DB.execute('SELECT COUNT(*) FROM rugs WHERE n_scheme>0').fetchone()[0],
        'open': DB.execute('SELECT COUNT(*) FROM rugs WHERE open=1').fetchone()[0],
        'all': DB.execute('SELECT COUNT(*) FROM rugs').fetchone()[0],
    }
    return render(request, 'rugs.html', rows=rows, total=total, page=page, pages=pages, f={'sch': sch, 'has': has, 'q': q}, ready=True,
                  img_ok={r['id']: image_ok(r) for r in rows}, school_types=SCHOOL_TYPES, sc_cnt=sc_cnt, has_cnt=has_cnt)


@app.get('/rug/{rid}', response_class=HTMLResponse)
def rug_page(request: Request, rid: str):
    r = DB.execute('SELECT * FROM rugs WHERE id=?', (rid,)).fetchone() if have_studio() else None
    if not r:
        return render(request, '404.html', what='Ковёр не найден')
    ms = DB.execute('SELECT * FROM marks WHERE rug=? ORDER BY scheme IS NULL, scheme, grp', (rid,)).fetchall()
    by_scheme = {}
    for m in ms:
        by_scheme.setdefault(m['scheme'], []).append(m)
    sch = {}
    for sid in by_scheme:
        if sid:
            row = DB.execute('SELECT data FROM schemes WHERE id=?', (sid,)).fetchone()
            if row:
                d = json.loads(row['data']); sch[sid] = (d, scheme_svg(d))
    cn = {x['id']: x['headword'] for x in DB.execute('SELECT id, headword FROM concepts').fetchall()}
    return render(request, 'rug.html', r=r, ms=ms, by_scheme=by_scheme, sch=sch, cn=cn, img=image_ok(r), crop_style=crop_style)


@app.get('/progress', response_class=HTMLResponse)
def progress(request: Request):
    if not have_studio():
        return render(request, 'progress.html', ready=False, SYNC=SYNC)
    q = lambda sql, *a: DB.execute(sql, a).fetchone()[0]
    st = {'rugs': q('SELECT COUNT(*) FROM rugs'), 'whole': q("SELECT COUNT(*) FROM rugs WHERE frame='whole'"),
          'corners': q("SELECT COUNT(*) FROM rugs WHERE corners IN ('accepted','confirmed')"), 'field': q('SELECT COUNT(*) FROM rugs WHERE field=1'),
          'marks_rugs': q('SELECT COUNT(*) FROM rugs WHERE n_marks>0'), 'scheme_rugs': q('SELECT COUNT(*) FROM rugs WHERE n_scheme>0'),
          'marks': q('SELECT COUNT(*) FROM marks'), 'scheme_marks': q('SELECT COUNT(*) FROM marks WHERE scheme IS NOT NULL'),
          'schemes': q('SELECT COUNT(*) FROM schemes'), 'schemes_found': q('SELECT COUNT(DISTINCT scheme) FROM marks WHERE scheme IS NOT NULL'),
          'concepts_found': q("SELECT COUNT(DISTINCT motif) FROM marks WHERE motif IS NOT NULL"), 'concepts': q('SELECT COUNT(*) FROM concepts WHERE type=\'ornament\''),
          'open': q('SELECT COUNT(*) FROM rugs WHERE open=1')}
    top = DB.execute("SELECT m.scheme id, s.name, COUNT(*) n, COUNT(DISTINCT m.rug) rugs FROM marks m JOIN schemes s ON s.id=m.scheme GROUP BY m.scheme ORDER BY n DESC LIMIT 15").fetchall()
    info = {r['k']: r['v'] for r in DB.execute('SELECT * FROM sync_info').fetchall()}
    return render(request, 'progress.html', ready=True, st=st, top=top, info=info, SYNC=SYNC, key=bool(STUDIO_KEY), restricted=SHOW_RESTRICTED)


@app.post('/admin/sync')
def admin_sync(request: Request):
    if not SYNC['running']:
        threading.Thread(target=run_sync, daemon=True).start()
    return RedirectResponse(_u(request, '/progress'), status_code=303)


# ---------- главная ----------
@app.get('/', response_class=HTMLResponse)
def home(request: Request):
    q = lambda sql, *a: DB.execute(sql, a).fetchone()[0]
    stats = {
        'concepts': q('SELECT COUNT(*) FROM concepts'),
        'ornaments': q("SELECT COUNT(*) FROM concepts WHERE type='ornament'"),
        'carpets': q("SELECT COUNT(*) FROM concepts WHERE type!='ornament'"),
        'schemes': q('SELECT COUNT(*) FROM schemes'),
        'photos': q('SELECT COUNT(*) FROM photos'),
        'desc': q('SELECT COUNT(*) FROM concepts WHERE has_desc=1'),
    }
    cnt = {r[0]: r[1] for r in DB.execute('SELECT school, COUNT(DISTINCT concept) FROM concept_school GROUP BY school')}
    pcnt = {r[0]: r[1] for r in DB.execute('SELECT school, COUNT(*) FROM photos WHERE school IS NOT NULL GROUP BY school')}
    classes = []
    for r in DB.execute('SELECT cls, COUNT(*) n FROM concept_class GROUP BY cls ORDER BY n DESC'):
        if r['cls'] in CLASSES:
            classes.append((r['cls'], CLASSES[r['cls']][2], r['n']))
    sample = DB.execute('SELECT id,name,translation,carpet FROM schemes ORDER BY RANDOM() LIMIT 6').fetchall()
    schemes = [(r, scheme_svg(json.loads(DB.execute('SELECT data FROM schemes WHERE id=?', (r['id'],)).fetchone()['data']))) for r in sample]
    return render(request, 'home.html', stats=stats, school_types=SCHOOL_TYPES, cnt=cnt, pcnt=pcnt, classes=classes, schemes=schemes)


# ---------- поиск ----------
def fts_query(q):
    toks = [t for t in ''.join(ch if ch.isalnum() else ' ' for ch in q).split() if t]
    return ' '.join(f'"{t}"*' for t in toks)


@app.get('/search', response_class=HTMLResponse)
def search(request: Request, q: str = ''):
    res = {'concept': [], 'scheme': [], 'photo': []}
    if q.strip():
        fq = fts_query(q)
        if fq:
            rows = DB.execute("SELECT id, kind, title, snippet(search, 3, '\x01', '\x02', ' … ', 18) sn FROM search WHERE search MATCH ? ORDER BY bm25(search, 0, 0, 6, 1) LIMIT 300", (fq,)).fetchall()
            for r in rows:
                d = dict(r)
                d['sn'] = escape(d['sn'] or '').replace('\x01', '<mark>').replace('\x02', '</mark>')
                res[d['kind']].append(d)
    cinfo = {}
    for r in res['concept'][:80]:
        cinfo[r['id']] = DB.execute('SELECT type, meaning_ru FROM concepts WHERE id=?', (r['id'],)).fetchone()
    return render(request, 'search.html', q=q, res=res, cinfo=cinfo)


# ---------- каталог понятий ----------
def _concept_cards(rows):
    if not rows:
        return []
    ids = [r['id'] for r in rows]
    ph = ','.join('?' * len(ids))
    sch_map = {}
    for s in DB.execute(f'SELECT concept, scheme FROM scheme_concept WHERE concept IN ({ph})', ids).fetchall():
        sch_map.setdefault(s['concept'], []).append(s['scheme'])
    cards = []
    for r in rows:
        d = json.loads(r['data'])
        sids = sch_map.get(r['id']) or d.get('sch') or []
        ill = d.get('ill') or []
        thumbs = d.get('ph') or []
        thumb_file = None
        if r['type'] != 'ornament' and thumbs:
            p = DB.execute('SELECT thumb FROM photos WHERE idx=?', (thumbs[0],)).fetchone()
            if p and p['thumb']:
                thumb_file = p['thumb']
        roles = sorted((d.get('r') or {}).items(), key=lambda kv: -kv[1])[:2]
        cl = [CLASSES[k][2] for k in (d.get('cl') or [])[:2] if k in CLASSES]
        cards.append({
            'id': r['id'],
            'type': r['type'],
            'headword': r['headword'],
            'meaning_ru': r['meaning_ru'],
            'has_desc': r['has_desc'],
            'n_schemes': len(sids) or len(ill),
            'first_scheme': sids[0] if sids else (ill[0] if ill else None),
            'is_ill': bool(not sids and ill),
            'n_photos': len(thumbs),
            'thumb_file': thumb_file,
            'roles': [ROLE_RU.get(k, k) for k, _ in roles],
            'classes': cl,
        })
    return cards


@app.get('/concepts', response_class=HTMLResponse)
def concepts(request: Request, type: str = '', cls: str = '', sch: str = '', has: str = '', q: str = '', sort: str = 'az', page: int = 1):
    where, args = [], []
    if type:
        where.append('c.type=?'); args.append(type)
    if cls == '_none':
        where.append('c.id NOT IN (SELECT concept FROM concept_class)')
    elif cls:
        where.append('c.id IN (SELECT concept FROM concept_class WHERE cls=?)'); args.append(cls)
    if sch:
        where.append('c.id IN (SELECT concept FROM concept_school WHERE school=?)'); args.append(sch)
    if has == 'desc':
        where.append('c.has_desc=1')
    elif has == 'scheme':
        where.append('c.n_schemes>0')
    elif has == 'photo':
        where.append('c.n_photos>0')
    if q.strip():
        fq = fts_query(q)
        where.append("c.id IN (SELECT id FROM search WHERE kind='concept' AND search MATCH ?)"); args.append(fq or '""')
    w = ('WHERE ' + ' AND '.join(where)) if where else ''
    total = DB.execute(f'SELECT COUNT(*) FROM concepts c {w}', args).fetchone()[0]
    pages = max(1, -(-total // PAGE))
    page = min(max(1, page), pages)
    order = {
        'sch': 'c.n_schemes DESC, c.headword COLLATE NOCASE',
        'ph': 'c.n_photos DESC, c.headword COLLATE NOCASE',
        'desc': 'c.has_desc DESC, c.n_schemes DESC, c.headword COLLATE NOCASE',
    }.get(sort, 'c.headword COLLATE NOCASE')
    rows = DB.execute(
        f'SELECT c.id,c.type,c.headword,c.meaning_ru,c.n_schemes,c.n_photos,c.has_desc,c.data FROM concepts c {w} ORDER BY {order} LIMIT ? OFFSET ?',
        args + [PAGE, (page - 1) * PAGE],
    ).fetchall()
    cards = _concept_cards(rows)

    t_where = 'WHERE type=?' if type else ''
    t_args = [type] if type else []
    cls_cnt = {r[0]: r[1] for r in DB.execute(
        f'SELECT cc.cls, COUNT(DISTINCT cc.concept) FROM concept_class cc JOIN concepts c ON c.id=cc.concept {t_where} GROUP BY cc.cls',
        t_args,
    ).fetchall()}
    no_cls_cnt = DB.execute(f'SELECT COUNT(*) FROM concepts c {t_where + (" AND " if t_where else "WHERE ")} c.id NOT IN (SELECT concept FROM concept_class)', t_args).fetchone()[0]
    sch_cnt = {r[0]: r[1] for r in DB.execute(
        f'SELECT cs.school, COUNT(DISTINCT cs.concept) FROM concept_school cs JOIN concepts c ON c.id=cs.concept {t_where} GROUP BY cs.school',
        t_args,
    ).fetchall()}
    type_cnt = {r[0]: r[1] for r in DB.execute('SELECT type, COUNT(*) FROM concepts GROUP BY type').fetchall()}
    has_cnt = {
        'desc': DB.execute(f'SELECT COUNT(*) FROM concepts {t_where + (" AND " if t_where else "WHERE ")} has_desc=1', t_args).fetchone()[0],
        'scheme': DB.execute(f'SELECT COUNT(*) FROM concepts {t_where + (" AND " if t_where else "WHERE ")} n_schemes>0', t_args).fetchone()[0],
        'photo': DB.execute(f'SELECT COUNT(*) FROM concepts {t_where + (" AND " if t_where else "WHERE ")} n_photos>0', t_args).fetchone()[0],
    }

    return render(
        request,
        'concepts.html',
        cards=cards,
        total=total,
        page=page,
        pages=pages,
        f={'type': type, 'cls': cls, 'sch': sch, 'has': has, 'q': q, 'sort': sort},
        school_types=SCHOOL_TYPES,
        cls_cnt=cls_cnt,
        no_cls_cnt=no_cls_cnt,
        sch_cnt=sch_cnt,
        type_cnt=type_cnt,
        has_cnt=has_cnt,
    )


def rel_rows(cid):
    out_ = DB.execute('SELECT r.type, r.b id, c.headword h, c.meaning_ru m, r.why FROM relations r JOIN concepts c ON c.id=r.b WHERE r.a=?', (cid,)).fetchall()
    in_ = DB.execute('SELECT r.type, r.a id, c.headword h, c.meaning_ru m, r.why FROM relations r JOIN concepts c ON c.id=r.a WHERE r.b=?', (cid,)).fetchall()
    return out_, in_


@app.get('/concept/{cid}', response_class=HTMLResponse)
def concept(request: Request, cid: str):
    r = DB.execute('SELECT data FROM concepts WHERE id=?', (cid,)).fetchone()
    if not r:
        tm = meta('tmap') or {}
        if cid in tm and tm[cid] != cid:
            return RedirectResponse(_u(request, '/concept/' + tm[cid]), status_code=301)
        return render(request, '404.html', what='Понятие не найдено')
    c = json.loads(r['data'])
    out_, in_ = rel_rows(cid)
    schemes = []
    for s in DB.execute('SELECT s.id, s.data FROM schemes s JOIN scheme_concept sc ON sc.scheme=s.id WHERE sc.concept=? GROUP BY s.id', (cid,)).fetchall()[:12]:
        sd = json.loads(s['data'])
        schemes.append((s['id'], sd, scheme_svg(sd)))
    photos = []
    for i in (c.get('ph') or [])[:24]:
        p = DB.execute('SELECT idx,title,thumb,school,whole,conf FROM photos WHERE idx=?', (i,)).fetchone()
        if p:
            photos.append(p)
    carriers = DB.execute('SELECT name,date,location,museum,source FROM carriers WHERE concept=?', (cid,)).fetchall()
    plates = [json.loads(p['data']) for p in DB.execute('SELECT data FROM plates WHERE concept=? LIMIT 20', (cid,)).fetchall()]
    ill = []
    for sid in (c.get('ill') or [])[:6]:
        sd = DB.execute('SELECT data FROM schemes WHERE id=?', (sid,)).fetchone()
        if sd:
            d = json.loads(sd['data'])
            ill.append((sid, d, scheme_svg(d)))
    srcs = {r['id']: json.loads(r['data']) for r in DB.execute('SELECT id,data FROM sources').fetchall()}
    atts = {}
    for a in c['at']:
        atts.setdefault(a[0], []).append(a)
    notes = UDB.execute("SELECT id,text,created FROM notes WHERE kind='concept' AND ref=? ORDER BY id DESC", (cid,)).fetchall()
    sids = [x[0] for x in schemes]
    cond = 'm.motif=?'; cargs = [cid]
    if sids:
        cond = '(m.motif=? OR m.scheme IN (' + ','.join('?' * len(sids)) + '))'; cargs += sids
    found = marks_by_rug(cond, cargs, 24, 4)
    rel_groups_raw = {}
    for x in out_:
        rel_groups_raw.setdefault('o:' + x['type'], []).append(x)
    for x in in_:
        k = ('o:' + x['type']) if x['type'] in ('synonym', 'spelling_variant', 'alt_name_of') else ('i:' + x['type'])
        rel_groups_raw.setdefault(k, []).append(x)
    rel_order = ['o:consists_of', 'i:consists_of', 'o:kind_of', 'i:kind_of', 'o:derived_from', 'i:derived_from',
                 'o:named_after', 'i:named_after', 'o:related', 'i:related', 'o:alt_name_of', 'o:spelling_variant', 'o:synonym']
    rel_groups = []
    for rk in rel_order + [k for k in rel_groups_raw if k not in rel_order]:
        if rk not in rel_groups_raw:
            continue
        direction, rtype = rk.split(':', 1)
        title = (REL_RU if direction == 'o' else REL_BACK).get(rtype, rtype)
        rel_groups.append((title, rel_groups_raw[rk]))
    att_rows = []
    for sid, items in atts.items():
        s_short = (srcs.get(sid) or {}).get('short') or sid
        for a in items:
            att_rows.append((s_short, a[1] or '', ROLE_RU.get(a[5], a[5]) if len(a) > 5 and a[5] else '', a[3] if len(a) > 3 else '', a[4] if len(a) > 4 else ''))
    return render(request, 'concept.html', found=found, crop_style=crop_style, img_ok=image_ok, c=c, out_=out_, in_=in_,
                  rel_groups=rel_groups, att_rows=att_rows, schemes=schemes, photos=photos, carriers=carriers, plates=plates,
                  ill=ill, srcs=srcs, atts=atts, notes=notes, REL_RU=REL_RU, REL_BACK=REL_BACK, BASIS_RU=BASIS_RU, ROLE_RU=ROLE_RU,
                  NAME_KIND_RU=NAME_KIND_RU, LANG_RU=LANG_RU, time=time)


@app.post('/concept/{cid}/note')
def add_note(request: Request, cid: str, text: str = Form('')):
    text = text.strip()[:4000]
    if text and DB.execute('SELECT 1 FROM concepts WHERE id=?', (cid,)).fetchone():
        UDB.execute('INSERT INTO notes(kind,ref,text,created) VALUES(?,?,?,?)', ('concept', cid, text, time.time()))
        UDB.commit()
    return RedirectResponse(_u(request, f'/concept/{cid}#notes'), status_code=303)


@app.post('/note/{nid}/delete')
def del_note(request: Request, nid: int):
    r = UDB.execute('SELECT ref FROM notes WHERE id=?', (nid,)).fetchone()
    UDB.execute('DELETE FROM notes WHERE id=?', (nid,))
    UDB.commit()
    return RedirectResponse(_u(request, f'/concept/{r["ref"]}#notes' if r else '/notes'), status_code=303)


@app.get('/notes', response_class=HTMLResponse)
def all_notes(request: Request):
    rows = UDB.execute("SELECT id,ref,text,created FROM notes ORDER BY id DESC LIMIT 500").fetchall()
    names = {r['ref']: DB.execute('SELECT headword FROM concepts WHERE id=?', (r['ref'],)).fetchone() for r in rows}
    return render(request, 'notes.html', rows=rows, names=names, time=time)


# ---------- школы ----------
@app.get('/schools', response_class=HTMLResponse)
def schools(request: Request):
    cnt = {r[0]: r[1] for r in DB.execute('SELECT school, COUNT(DISTINCT concept) FROM concept_school GROUP BY school')}
    pcnt = {r[0]: r[1] for r in DB.execute('SELECT school, COUNT(*) FROM photos WHERE school IS NOT NULL GROUP BY school')}
    return render(request, 'schools.html', school_types=SCHOOL_TYPES, cnt=cnt, pcnt=pcnt, desc=SCHOOL_DESC)


@app.get('/school/{key}', response_class=HTMLResponse)
def school_page(request: Request, key: str):
    if key not in SCHOOL_NAME and key not in SCHOOL_DESC:
        return render(request, '404.html', what='Школа не найдена')
    desc = SCHOOL_DESC.get(key)
    carpets = DB.execute("SELECT c.id,c.headword,c.meaning_ru FROM concepts c JOIN concept_school s ON s.concept=c.id WHERE s.school=? AND c.type!='ornament' ORDER BY c.headword COLLATE NOCASE", (key,)).fetchall()
    orn = DB.execute("SELECT COUNT(DISTINCT c.id) FROM concepts c JOIN concept_school s ON s.concept=c.id WHERE s.school=? AND c.type='ornament'", (key,)).fetchone()[0]
    photos = DB.execute("SELECT idx,title,thumb,whole FROM photos WHERE (school=? OR school LIKE ?) AND thumb IS NOT NULL ORDER BY whole DESC, conf='high' DESC LIMIT 18", (key, key + '/%')).fetchall()
    sub = []
    for sid, ru, az, groups in SCHOOL_TYPES:
        if sid == key:
            sub = groups
    return render(request, 'school.html', key=key, desc=desc, carpets=carpets, orn=orn, photos=photos, sub=sub)


# ---------- схемы ----------
@app.get('/schemes', response_class=HTMLResponse)
def schemes(request: Request, sch: str = '', q: str = '', linked: str = '', page: int = 1):
    where, args = [], []
    if sch:
        where.append('school=?'); args.append(sch)
    if q.strip():
        where.append("id IN (SELECT id FROM search WHERE kind='scheme' AND search MATCH ?)"); args.append(fts_query(q) or '""')
    if linked == '1':
        where.append('id IN (SELECT scheme FROM scheme_concept)')
    elif linked == '0':
        where.append('id NOT IN (SELECT scheme FROM scheme_concept)')
    w = ('WHERE ' + ' AND '.join(where)) if where else ''
    total = DB.execute(f'SELECT COUNT(*) FROM schemes {w}', args).fetchone()[0]
    pages = max(1, -(-total // 36))
    page = min(max(1, page), pages)
    rows = DB.execute(f'SELECT id,name,translation,carpet,school,data FROM schemes {w} ORDER BY id LIMIT 36 OFFSET ?', args + [(page - 1) * 36]).fetchall()
    items = [(r, scheme_svg(json.loads(r['data']))) for r in rows]
    sc_cnt = {r[0]: r[1] for r in DB.execute('SELECT school, COUNT(*) FROM schemes WHERE school IS NOT NULL GROUP BY school').fetchall()}
    link_cnt = {
        'all': DB.execute('SELECT COUNT(*) FROM schemes').fetchone()[0],
        '1': DB.execute('SELECT COUNT(*) FROM schemes WHERE id IN (SELECT scheme FROM scheme_concept)').fetchone()[0],
        '0': DB.execute('SELECT COUNT(*) FROM schemes WHERE id NOT IN (SELECT scheme FROM scheme_concept)').fetchone()[0],
    }
    return render(request, 'schemes.html', items=items, total=total, page=page, pages=pages,
                  f={'sch': sch, 'q': q, 'linked': linked}, school_types=SCHOOL_TYPES, sc_cnt=sc_cnt, link_cnt=link_cnt)


@app.get('/scheme/{sid}.svg')
def scheme_file(sid: str):
    r = DB.execute('SELECT data FROM schemes WHERE id=?', (sid,)).fetchone()
    if not r:
        return Response(status_code=404)
    return Response(scheme_svg(json.loads(r['data'])), media_type='image/svg+xml')


@app.get('/scheme/{sid}', response_class=HTMLResponse)
def scheme_page(request: Request, sid: str):
    r = DB.execute('SELECT data FROM schemes WHERE id=?', (sid,)).fetchone()
    if not r:
        return render(request, '404.html', what='Схема не найдена')
    s = json.loads(r['data'])
    cons = DB.execute('SELECT c.id,c.headword,c.meaning_ru,c.type FROM concepts c JOIN scheme_concept sc ON sc.concept=c.id WHERE sc.scheme=?', (sid,)).fetchall()
    found = marks_by_rug('m.scheme=?', [sid])
    return render(request, 'scheme.html', sid=sid, s=s, svg=scheme_svg(s), cons=cons, found=found, crop_style=crop_style, img_ok=image_ok)


# ---------- фото ----------
@app.get('/photos', response_class=HTMLResponse)
def photos(request: Request, sch: str = '', whole: str = '', q: str = '', page: int = 1):
    where, args = ['1=1'], []
    if sch == 'none':
        where.append('school IS NULL')
    elif sch:
        where.append('school=?'); args.append(sch)
    if whole == '1':
        where.append('whole=1')
    if q.strip():
        where.append("idx IN (SELECT CAST(id AS INTEGER) FROM search WHERE kind='photo' AND search MATCH ?)"); args.append(fts_query(q) or '""')
    w = 'WHERE ' + ' AND '.join(where)
    total = DB.execute(f'SELECT COUNT(*) FROM photos {w}', args).fetchone()[0]
    pages = max(1, -(-total // 48))
    page = min(max(1, page), pages)
    rows = DB.execute(f'SELECT idx,title,thumb,school,whole,conf FROM photos {w} ORDER BY idx LIMIT 48 OFFSET ?', args + [(page - 1) * 48]).fetchall()
    sc_cnt = {r[0]: r[1] for r in DB.execute('SELECT school, COUNT(*) FROM photos WHERE school IS NOT NULL GROUP BY school').fetchall()}
    none_cnt = DB.execute('SELECT COUNT(*) FROM photos WHERE school IS NULL').fetchone()[0]
    whole_cnt = DB.execute('SELECT COUNT(*) FROM photos WHERE whole=1').fetchone()[0]
    all_cnt = DB.execute('SELECT COUNT(*) FROM photos').fetchone()[0]
    return render(request, 'photos.html', rows=rows, total=total, page=page, pages=pages,
                  f={'sch': sch, 'whole': whole, 'q': q}, school_types=SCHOOL_TYPES,
                  sc_cnt=sc_cnt, none_cnt=none_cnt, whole_cnt=whole_cnt, all_cnt=all_cnt)


@app.get('/photo/{idx}', response_class=HTMLResponse)
def photo(request: Request, idx: int):
    r = DB.execute('SELECT thumb,data FROM photos WHERE idx=?', (idx,)).fetchone()
    if not r:
        return render(request, '404.html', what='Фото не найдено')
    p = json.loads(r['data'])
    con = DB.execute('SELECT id,headword FROM concepts WHERE id=?', (p.get('concept'),)).fetchone() if p.get('concept') else None
    return render(request, 'photo.html', p=p, idx=idx, thumb=r['thumb'], con=con)


@app.get('/thumb/{name}')
def thumb(name: str):
    if '/' in name or '..' in name:
        return Response(status_code=404)
    p = os.path.join(DATA_DIR, 'thumbs', name)
    if not os.path.isfile(p):
        return Response(status_code=404)
    return FileResponse(p, media_type='image/jpeg', headers={'Cache-Control': 'private, max-age=86400'})


# ---------- источники, книги, очередь ----------
@app.get('/sources', response_class=HTMLResponse)
def sources(request: Request):
    srcs = [json.loads(r['data']) for r in DB.execute('SELECT data FROM sources').fetchall()]
    srcs.sort(key=lambda s: (s.get('year') or 0, s['id']))
    return render(request, 'sources.html', srcs=srcs)


@app.get('/books', response_class=HTMLResponse)
def books(request: Request, src: str = '', page: int = 1):
    where, args = '', []
    if src:
        where = 'WHERE src=?'; args = [src]
    total = DB.execute(f'SELECT COUNT(*) FROM plates {where}', args).fetchone()[0]
    pages = max(1, -(-total // 30))
    page = min(max(1, page), pages)
    rows = [json.loads(r['data']) for r in DB.execute(f'SELECT data FROM plates {where} ORDER BY src, rowid LIMIT 30 OFFSET ?', args + [(page - 1) * 30]).fetchall()]
    srcs = DB.execute('SELECT src, COUNT(*) n FROM plates GROUP BY src').fetchall()
    return render(request, 'books.html', rows=rows, total=total, page=page, pages=pages, src=src, srcs=srcs)


@app.get('/review', response_class=HTMLResponse)
def review(request: Request, page: int = 1):
    queue = meta('queue')
    pages = max(1, -(-len(queue) // 40))
    page = min(max(1, page), pages)
    return render(request, 'review.html', rows=queue[(page - 1) * 40: page * 40], total=len(queue), page=page, pages=pages)
