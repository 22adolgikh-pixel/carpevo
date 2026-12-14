# cloud.py — пользователи, пароли, регистрация и журнал действий (v10.19).
#
# Кто входит: все, кто пришёл не напрямую с самого компьютера (через nginx на сервере, туннель Cloudflare).
# На самом Mac (http://localhost:8000, без заголовков прокси) студия открывается без входа, как раньше —
# работа записывается на пользователя «local» (роль admin).
#
# Роли: admin — всё + список людей и журнал; editor — правит и запускает обработку; viewer — только смотрит.
# Новая регистрация → viewer; повышает до editor администратор (экран «Люди и журнал»).
# Пароли хранятся только в виде соль+PBKDF2 в data/users.json. Первый запуск создаёт dolgikh (admin), lika (editor),
# guest1 (viewer) со случайными паролями → data/INITIAL_PASSWORDS.txt (в бэкап не идёт; прочитать и удалить).
# Журнал — data/activity.jsonl: одна строка на каждое изменяющее действие.
import os, re, json, time, hmac, hashlib, secrets, threading
from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
USERS = os.path.join(DATA, "users.json")
ACTIVITY = os.path.join(DATA, "activity.jsonl")
SECRET = os.path.join(DATA, "auth_secret")
INIT_PW = os.path.join(DATA, "INITIAL_PASSWORDS.txt")
COOKIE = "cps_session"
TTL = 60 * 60 * 24 * 30
ROLES = ("admin", "editor", "viewer")
ROLE_RU = {"admin": "админ", "editor": "редактор", "viewer": "наблюдатель"}
INITIAL = (("dolgikh", "admin"), ("lika", "editor"), ("guest1", "viewer"))
NAME_RE = re.compile(r"^[a-z0-9_.\-]{3,24}$")
ITER = 200_000
# изменяющие запросы, которые журналировать не нужно / которые разрешены наблюдателю
VIEWER_OK = ("/api/dashboard/seen", "/api/logout", "/api/login", "/api/register", "/api/me/password", "/api/micro/answer", "/api/favs", "/api/open/xfind_upload", "/api/open/cluster_upload", "/api/open/wave5_batch_import")   # v11.39: микрозадачи — любой вошедший; v12.37: + итог ночного поиска по ключу
NO_LOG = VIEWER_OK + ("/api/users/role", "/api/users/reset")
_lock = threading.Lock()
_cache_lock = threading.Lock()
_users_cache = {"sig": None, "data": {}}
_secret_cache = {"val": None}
_fails = {}      # ip → [время неудачных входов]


# ---------- хранилище ----------
def _load():
    with _cache_lock:
        try:
            st = os.stat(USERS)
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            _users_cache["sig"] = None; _users_cache["data"] = {}
            return {}
        if _users_cache["sig"] != sig:
            try:
                with open(USERS, encoding="utf-8") as f:
                    data = json.load(f)
                _users_cache["data"] = data if isinstance(data, dict) else {}
                _users_cache["sig"] = sig
            except Exception:
                return {}
        return {k: dict(v) for k, v in _users_cache["data"].items()}


def _save(u):
    os.makedirs(DATA, exist_ok=True)
    tmp = USERS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f: json.dump(u, f, ensure_ascii=False, indent=1)
    os.replace(tmp, USERS)
    with _cache_lock:
        try:
            st = os.stat(USERS)
            _users_cache["sig"] = (st.st_mtime_ns, st.st_size)
        except OSError:
            _users_cache["sig"] = None
        _users_cache["data"] = {k: dict(v) for k, v in u.items()}


def _hash(pw, salt):
    return hashlib.pbkdf2_hmac("sha256", pw.encode("utf-8"), bytes.fromhex(salt), ITER).hex()


def _mk(pw, role):
    salt = secrets.token_hex(16)
    return {"salt": salt, "hash": _hash(pw, salt), "role": role, "created": int(time.time()), "last_seen": 0}


def _newpw():
    return "".join(secrets.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(10))


def bootstrap():
    """Первый запуск: создать трёх пользователей. Повторно не трогает существующих."""
    with _lock:
        u = _load()
        if u: return
        lines = []
        for name, role in INITIAL:
            pw = _newpw(); u[name] = _mk(pw, role); lines.append(f"{name}  {pw}  ({role})")
        _save(u)
        with open(INIT_PW, "w", encoding="utf-8") as f:
            f.write("Начальные пароли CPS (смените в приложении: имя вверху → «Сменить пароль»; файл потом удалите)\n" + "\n".join(lines) + "\n")


def _secret():
    if _secret_cache["val"]:
        return _secret_cache["val"]
    with _cache_lock:
        if _secret_cache["val"]:
            return _secret_cache["val"]
        try:
            with open(SECRET) as f:
                s = f.read().strip()
                if s:
                    _secret_cache["val"] = s
                    return s
        except Exception:
            pass
        s = secrets.token_hex(32); os.makedirs(DATA, exist_ok=True)
        with open(SECRET, "w") as f: f.write(s)
        _secret_cache["val"] = s
        return s


def _sign(msg): return hmac.new(_secret().encode(), msg.encode(), hashlib.sha256).hexdigest()


def _token(name):
    exp = int(time.time()) + TTL
    return f"{name}:{exp}:{_sign(f'{name}:{exp}')}"


def _check(tok):
    try:
        name, exp, sig = tok.rsplit(":", 2)
        if int(exp) < time.time() or not hmac.compare_digest(sig, _sign(f"{name}:{exp}")): return None
        return name if name in _load() else None
    except Exception: return None


def _remote(request: Request):
    h = request.headers
    if "cf-connecting-ip" in h or "cf-ray" in h or "x-forwarded-for" in h or "x-real-ip" in h: return True
    c = request.client.host if request.client else ""
    return c not in ("127.0.0.1", "::1", "localhost", "testclient", "")


def _ip(request):
    return (request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for", "").split(",")[0].strip()
            or (request.client.host if request.client else ""))


UPLOAD_PATHS = ("/api/open/xfind_upload", "/api/open/cluster_upload", "/api/open/wave5_batch_import")


def key_user(request: Request):
    """v11.98: ключ для внешних программ (?key=… или заголовок X-CPS-Key) — только GET /api/open/…, всегда как наблюдатель"""
    k = request.query_params.get("key") or request.headers.get("x-cps-key") or ""
    # v12.65: ключ наблюдателя (api_key) — только GET; загрузка итогов из Colab (xfind_upload, cluster_upload) — только отдельным
    # ключом загрузки (up_key), он же годится на GET. Раньше POST принимал и ключ наблюдателя (v12.37).
    post_ok = request.method == "POST" and request.url.path in UPLOAD_PATHS
    if len(k) < 16 or (request.method != "GET" and not post_ok) or not request.url.path.startswith("/api/open"): return None
    for n, r in _load().items():
        if r.get("up_key") and hmac.compare_digest(r["up_key"], k): return (n, "viewer")
        if not post_ok and r.get("api_key") and hmac.compare_digest(r["api_key"], k): return (n, "viewer")
    return None


def current(request: Request):
    """→ (имя, роль) или None."""
    ku = key_user(request)
    if ku: return ku
    if not _remote(request): return ("local", "admin")
    n = _check(request.cookies.get(COOKIE, ""))
    if not n: return None
    return (n, _load()[n]["role"])


def log(user, action, detail=""):
    try:
        with open(ACTIVITY, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": int(time.time()), "user": user, "do": action, "what": detail}, ensure_ascii=False) + "\n")
    except Exception: pass


def _touch(name):
    r = _load().get(name)
    if not r or time.time() - r.get("last_seen", 0) <= 60:
        return
    with _lock:
        u = _load(); r = u.get(name)
        if r and time.time() - r.get("last_seen", 0) > 60:
            r["last_seen"] = int(time.time()); _save(u)


def _describe(method, path, query):
    """Короткое «что сделал» для журнала (без тела запроса)."""
    p = path.removeprefix("/api/")
    return f"{method} {p}" + (f"?{query}" if query and len(query) < 80 else "")


def _rate_ok(ip):
    now = time.time()
    for k in list(_fails.keys()):
        fresh = [t for t in _fails[k] if now - t < 600]
        if fresh: _fails[k] = fresh
        else: _fails.pop(k, None)
    return len(_fails.get(ip, [])) < 8


LOGIN_HTML = """<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Carpet Pattern Studio — вход</title>
<style>/* v12.95: тема студии (Gruvbox Material) */
body{font-family:"Noto Sans",system-ui,sans-serif;background:#141617;color:#d4be98;display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0}
.box{background:#1d2021;border:1px solid #2e2c2b;padding:24px 26px;border-radius:8px;width:300px}
h1{font-size:15px;font-weight:600;margin:0 0 16px;display:flex;align-items:center;gap:10px}h1 .b{display:inline-flex;align-items:center;height:21px;padding:0 7px;border-radius:5px;background:#e78a4e;color:#141617;font-size:11px;font-weight:700}
.tabs{display:flex;gap:0;margin-bottom:14px;background:#282828;border-radius:6px;padding:2px}
.tabs button{flex:1;margin:0;padding:5px;background:none;color:#a89984;font-size:12.5px}.tabs button.on{background:#a89984;color:#141617;font-weight:600}
input{width:100%;box-sizing:border-box;padding:8px 10px;font-size:14px;background:#282828;color:#d4be98;border:1px solid #45403d;border-radius:5px;margin-bottom:8px}input:focus{outline:none;border-color:#7daea3}
button.go{width:100%;padding:8px;font-size:14px;font-weight:600;border:0;border-radius:6px;background:#e78a4e;color:#141617;cursor:pointer;margin-top:4px}
button{border:0;border-radius:5px;cursor:pointer}.err{color:#ea6962;font-size:13px;margin-top:10px;min-height:18px}
.hint{color:#a89984;font-size:12px;margin-top:8px}</style></head><body><div class="box"><h1><span class="b">CPS</span>Carpet Pattern Studio</h1>
<div class="tabs"><button id="t1" class="on" type="button">Вход</button><button id="t2" type="button">Регистрация</button></div>
<form id="f"><input id="u" placeholder="Имя (латиница)" autocomplete="username" autofocus>
<input id="p" type="password" placeholder="Пароль" autocomplete="current-password">
<input id="p2" type="password" placeholder="Пароль ещё раз" style="display:none" autocomplete="new-password">
<button class="go" id="go">Войти</button><div class="err" id="e"></div>
<div class="hint" id="h" style="display:none">Новый аккаунт сначала может только смотреть — права на правки выдаёт администратор.</div></form></div>
<script>let reg=false;const $=i=>document.getElementById(i);
function mode(r){reg=r;$('t1').className=r?'':'on';$('t2').className=r?'on':'';$('p2').style.display=r?'':'none';$('h').style.display=r?'':'none';$('go').textContent=r?'Зарегистрироваться':'Войти';$('e').textContent=''}
$('t1').onclick=()=>mode(false);$('t2').onclick=()=>mode(true);
$('f').onsubmit=async ev=>{ev.preventDefault();
 if(reg&&$('p').value!==$('p2').value){$('e').textContent='Пароли не совпадают';return}
 const r=await fetch(reg?'/api/register':'/api/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:$('u').value,password:$('p').value})});
 const j=await r.json().catch(()=>({}));if(r.ok)location.href=(location.pathname==='/login'?'/':location.pathname);else $('e').textContent=j.error||'Ошибка'};</script></body></html>"""


def install(app):
    bootstrap()

    @app.middleware("http")
    async def _auth(request: Request, call_next):
        path = request.url.path
        if path in ("/login", "/api/login", "/api/register"):
            return await call_next(request)
        who = current(request)
        if not who:
            if path.startswith("/api/") or path.startswith("/out/"):
                return JSONResponse({"error": "auth"}, status_code=401)
            return HTMLResponse(LOGIN_HTML, status_code=401)
        request.state.user, request.state.role = who
        mut = request.method in ("POST", "PUT", "DELETE", "PATCH")
        if mut and who[1] == "viewer" and path not in VIEWER_OK:
            return JSONResponse({"error": "Только просмотр: у вашей учётной записи нет прав на правки"}, status_code=403)
        if who[0] != "local": _touch(who[0])
        resp = await call_next(request)
        if mut and path not in NO_LOG and resp.status_code < 400:
            log(who[0], "edit", _describe(request.method, path, request.url.query))
        return resp

    @app.get("/login")
    async def _login_page(): return HTMLResponse(LOGIN_HTML)

    def _set(resp, request, name):
        https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
        resp.set_cookie(COOKIE, _token(name), max_age=TTL, httponly=True, secure=https, samesite="lax")
        return resp

    @app.post("/api/login")
    async def _login(request: Request):
        ip = _ip(request)
        if not _rate_ok(ip): return JSONResponse({"error": "Слишком много попыток, подождите 10 минут"}, status_code=429)
        b = await request.json()
        name = str(b.get("name", "")).strip().lower(); pw = str(b.get("password", ""))
        r = _load().get(name)
        if r and hmac.compare_digest(_hash(pw, r["salt"]), r["hash"]):
            log(name, "login", ip)
            return _set(JSONResponse({"ok": True}), request, name)
        _fails.setdefault(ip, []).append(time.time())
        return JSONResponse({"error": "Неверное имя или пароль"}, status_code=401)

    @app.post("/api/register")
    async def _register(request: Request):
        ip = _ip(request)
        if not _rate_ok(ip): return JSONResponse({"error": "Слишком много попыток, подождите 10 минут"}, status_code=429)
        b = await request.json()
        name = str(b.get("name", "")).strip().lower(); pw = str(b.get("password", ""))
        if not NAME_RE.match(name): return JSONResponse({"error": "Имя: 3–24 символа, латиница, цифры, _ . -"}, status_code=400)
        if len(pw) < 6: return JSONResponse({"error": "Пароль не короче 6 символов"}, status_code=400)
        _fails.setdefault(ip, []).append(time.time() - 540)    # регистрации тоже ограничены (≈8 в 10 минут → ~1 в минуту)
        with _lock:
            u = _load()
            if name in u: return JSONResponse({"error": "Такое имя уже занято"}, status_code=409)
            u[name] = _mk(pw, "viewer"); _save(u)
        log(name, "register", ip)
        return _set(JSONResponse({"ok": True}), request, name)

    @app.post("/api/logout")
    async def _logout():
        r = JSONResponse({"ok": True}); r.delete_cookie(COOKIE); return r

    @app.get("/api/me")
    async def _me(request: Request):
        n, role = getattr(request.state, "user", None), getattr(request.state, "role", None)
        return {"name": n, "role": role, "role_ru": ROLE_RU.get(role, role), "local": n == "local"}

    @app.post("/api/me/password")
    async def _chpw(request: Request):
        n = request.state.user
        if n == "local": return JSONResponse({"error": "На своём компьютере пароль не нужен"}, status_code=400)
        b = await request.json()
        with _lock:
            u = _load(); r = u[n]
            if not hmac.compare_digest(_hash(str(b.get("old", "")), r["salt"]), r["hash"]):
                return JSONResponse({"error": "Старый пароль неверен"}, status_code=403)
            new = str(b.get("new", ""))
            if len(new) < 6: return JSONResponse({"error": "Пароль не короче 6 символов"}, status_code=400)
            u[n].update({k: v for k, v in _mk(new, r["role"]).items() if k in ("salt", "hash")}); _save(u)
        log(n, "password", "")
        return {"ok": True}

    def _admin(request): return getattr(request.state, "role", None) == "admin"

    @app.get("/api/users")
    def _users(request: Request):
        if not _admin(request): return JSONResponse({"error": "Только для администратора"}, status_code=403)
        act = {}
        try:
            with open(ACTIVITY, encoding="utf-8") as f:
                for ln in f:
                    try: e = json.loads(ln)
                    except Exception: continue
                    if e.get("do") == "edit": a = act.setdefault(e["user"], {"n": 0, "last": 0}); a["n"] += 1; a["last"] = e["t"]
        except Exception: pass
        return [{"name": k, "role": v["role"], "role_ru": ROLE_RU[v["role"]], "created": v.get("created"),
                 "last_seen": v.get("last_seen"), "has_key": bool(v.get("api_key")), "has_up": bool(v.get("up_key")), "edits": act.get(k, {}).get("n", 0), "last_edit": act.get(k, {}).get("last")}
                for k, v in sorted(_load().items())]

    @app.post("/api/users/role")
    async def _role(request: Request):
        if not _admin(request): return JSONResponse({"error": "Только для администратора"}, status_code=403)
        b = await request.json(); name, role = b.get("name"), b.get("role")
        if role not in ROLES: return JSONResponse({"error": "роль?"}, status_code=400)
        with _lock:
            u = _load()
            if name not in u: return JSONResponse({"error": "нет такого"}, status_code=404)
            if name == request.state.user and role != "admin" and sum(1 for x in u.values() if x["role"] == "admin") < 2:
                return JSONResponse({"error": "Нельзя снять права с единственного администратора"}, status_code=400)
            u[name]["role"] = role; _save(u)
        log(request.state.user, "role", f"{name} → {role}")
        return {"ok": True}

    @app.post("/api/users/key")
    async def _key(request: Request):
        """v11.98: выдать / заменить / отозвать (off: true) ключ для внешних программ — только чтение /api/open"""
        if not _admin(request): return JSONResponse({"error": "Только для администратора"}, status_code=403)
        b = await request.json(); name = b.get("name"); u = _load()
        if name not in u: return JSONResponse({"error": "Нет такого пользователя"}, status_code=404)
        f = "up_key" if b.get("kind") == "up" else "api_key"   # v12.65: up — ключ загрузки итогов из Colab
        if f == "up_key" and u[name]["role"] == "viewer": return JSONResponse({"error": "Ключ загрузки — только редактору или админу"}, status_code=400)
        if b.get("off"): u[name].pop(f, None); _save(u); log(request.state.user, f + "_off", name); return {"ok": True}
        k = secrets.token_urlsafe(24); u[name][f] = k; _save(u); log(request.state.user, f, name)
        return {"ok": True, "key": k}

    @app.post("/api/users/reset")
    async def _reset(request: Request):
        if not _admin(request): return JSONResponse({"error": "Только для администратора"}, status_code=403)
        name = (await request.json()).get("name"); pw = _newpw()
        with _lock:
            u = _load()
            if name not in u: return JSONResponse({"error": "нет такого"}, status_code=404)
            u[name].update({k: v for k, v in _mk(pw, u[name]["role"]).items() if k in ("salt", "hash")}); _save(u)
        log(request.state.user, "reset", name)
        return {"ok": True, "password": pw}

    @app.get("/api/activity")
    def _activity(request: Request, limit: int = 200, user: str = ""):
        if not _admin(request): return JSONResponse({"error": "Только для администратора"}, status_code=403)
        rows = []
        try:
            with open(ACTIVITY, encoding="utf-8") as f:
                for ln in f:
                    try: e = json.loads(ln)
                    except Exception: continue
                    if not user or e.get("user") == user: rows.append(e)
        except Exception: pass
        return rows[-max(1, min(limit, 2000)):][::-1]


if __name__ == "__main__":      # python cloud.py passwd <имя> → новый случайный пароль (если забыли)
    import sys
    bootstrap()
    if len(sys.argv) == 3 and sys.argv[1] == "passwd":
        u = _load()
        if sys.argv[2] not in u: sys.exit("нет такого пользователя: " + ", ".join(u))
        pw = _newpw(); u[sys.argv[2]].update({k: v for k, v in _mk(pw, u[sys.argv[2]]["role"]).items() if k in ("salt", "hash")}); _save(u)
        print(f"Новый пароль для {sys.argv[2]}: {pw}")
    else:
        print("использование: python cloud.py passwd <имя>")
