# rugs.py — экран «Ковры» (v10.20): фото ковров, разметка элементов (рамки), связь с узорами словаря и схемами студии.
#
# Ковёр: data/rugs/<id>.json, фото data/rug_img/<id>.jpg (≤1600 px по длинной стороне), миниатюры data/rug_thumbs/ (не в бэкап).
# Метка (элемент на ковре): рамка в долях фото [x, y, w, h] (0..1), зона (поле / кайма / угол / медальон …), узор из словаря
# (models/dictionary.json — выгрузка вики-части сайта), схема студии (id рисунка), группа повторов, уверенность, статус проверки,
# кто отметил и кто подтвердил. Повторы одного элемента — метки с одинаковой group.
import os, re, json, time, threading, io, math, urllib.request, urllib.parse, hashlib, copy
from pathlib import Path
import cv2, numpy as np
import twins
import audit_policy as AP   # T-035: приоритет очереди автополя (вышивки, молитвенные, тонкая рамка)
import xfind_extra as XE      # v12.73 (T-009): append в xfind_upload, rect→raw, образец-схема Керимова
import scheme_classes as SC
import scheme_facets as SF
import scheme_shape as SSH  # T-039: форма схемы (ромб/квадрат/круг/звезда…) и «≈ похожие на эту схему»
import knot_scale as KS     # T-038: масштаб в узлах (плотность без паспорта)
from fastapi import Request, UploadFile, File, Body, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

HERE = os.path.dirname(os.path.abspath(__file__))
ZONES = {"field": "поле", "medallion": "медальон", "spandrel": "угол поля", "border": "главная кайма",
         "minor": "малая кайма", "guard": "бордюрная полоска", "end": "торцевая полоса", "other": "другое"}
STATUSES = ("proposed", "confirmed", "rejected")
# v11.90: 7 школ (+ Нахчыван) — главный уровень; 4 типа Керимова — уровень выше (Губа-Ширван = Губа + Ширван + Баку, Гянджа-Газах = Гянджа + Газах).
# Значения «guba-shirvan» / «ganja-gazakh» остаются допустимыми: школа известна только на уровне типа Керимова, не уточнена.
SCHOOLS = {"guba": "Губа", "shirvan": "Ширван", "baku": "Баку (Абшерон)", "ganja": "Гянджа", "gazakh": "Газах", "karabakh": "Карабах", "tabriz": "Тебриз",
           "nakhchivan": "Нахчыван", "guba-shirvan": "Губа-Ширван (не уточнено)", "ganja-gazakh": "Гянджа-Газах (не уточнено)", "": "—"}
SCHOOL_GROUP = {"guba": "guba-shirvan", "shirvan": "guba-shirvan", "baku": "guba-shirvan", "guba-shirvan": "guba-shirvan",
                "ganja": "ganja-gazakh", "gazakh": "ganja-gazakh", "ganja-gazakh": "ganja-gazakh", "karabakh": "karabakh", "tabriz": "tabriz", "nakhchivan": "nakhchivan"}
SCHOOL_GROUPS = {"guba-shirvan": "Губа-Ширван", "ganja-gazakh": "Гянджа-Газах", "karabakh": "Карабах", "tabriz": "Тебриз", "nakhchivan": "Нахчыван"}
COARSE = ("guba-shirvan", "ganja-gazakh")
# v11.97: в «тип ковра» попадали техники и школа — это не композиции (рамки классификации 18.11). id словаря → (техника, школа)
COMP_MOVE = {"sumax": ("безворсовый: сумах", ""), "sumax-object": ("безворсовый: сумах", ""), "zili": ("безворсовый: зили", ""),
             "verni": ("безворсовый: верни", ""), "kilim": ("безворсовый: килим", ""), "qarabag-sheddesi": ("безворсовый: шадда", "karabakh"),
             "qarabag-vernisi": ("безворсовый: верни", "karabakh"), "qarabag": ("", "karabakh"), "xan-qarabag": ("", "karabakh")}
# v11.97: вес источника значения (меньше — главнее): 0 человек, 1 азербайджанский источник, 2 музей, 3 дилер / неизвестно
SRC_RANK_RU = {0: "решение человека", 1: "азербайджанский источник", 2: "музей", 3: "дилер / сайт"}


def src_rank(src):
    s = (src or "").split("_")[0]
    if s.startswith(("kerimov", "azcarpetmuseum", "book:")): return 1
    if s in ("met", "vam", "aic", "cleveland", "commons", "wikimedia", "museum"): return 2
    return 3


def by_kind(by):
    """кем поставлено значение: human / machine / source (по полю *_by)"""
    b = str(by or "")
    if not b: return "source"
    if b.startswith(("уточнено", "по типу", "машина", "по цепочке", "перенесено")): return "machine"
    return "human"                                      # школа известна только на уровне типа Керимова


def school_group(s):
    """школа → тип Керимова (уровень выше)"""
    return SCHOOL_GROUP.get(s or "", s or "")


def school_compat(a, b):
    """не противоречат: одна и та же школа или одна — уточнение другой (Губа и Губа-Ширван)"""
    if not a or not b or a == b: return True
    return school_group(a) == school_group(b) and (a in COARSE or b in COARSE)
MAXSIDE = 4000   # v10.27: хайрез загружается почти без уменьшения (поиск повторов и совмещение всё равно уменьшают фото у себя)
SAME_FIELDS = ("school", "composition", "technique", "museum", "inv", "place", "date", "size")   # что переносится с двойника в пустые поля
PASS_FIELDS = SAME_FIELDS + ("url", "license", "notes")   # v10.26: что части разворота наследуют от исходного фото
_lock = threading.Lock()
# v11.8: тяжёлые расчёты (поиск повторов, схем, совмещение фото, проверка склеек, поиск элементов Керимова) — по одному за раз,
# остальные ждут в очереди: так сервер не захлёбывается и успевает отдавать миниатюры и сохранять правки. CPS_HEAVY — сколько одновременно.
HEAVY = threading.BoundedSemaphore(int(os.environ.get("CPS_HEAVY") or 1))          # фоновые: проверка склеек, элементы Керимова
HEAVY_UI = threading.BoundedSemaphore(int(os.environ.get("CPS_HEAVY_UI") or 1))    # v11.11: то, что человек ждёт у экрана (повторы, поиск по схеме), — своя полоса, чтобы не стоять за фоновой проверкой
heavy_q = {"wait": 0, "run": "", "since": 0, "ui_wait": 0, "ui_run": "", "ui_since": 0}
try: cv2.setNumThreads(int(os.environ.get("CPS_CV_THREADS") or 2))
except Exception: pass


def file_dims(p):
    """[ширина, высота] без декодирования фото (оригиналы с Wikimedia бывают в сотни мегапикселей)"""
    try:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(p) as im: return [im.size[0], im.size[1]]
    except Exception: pass
    a = cv2.imread(p, cv2.IMREAD_REDUCED_GRAYSCALE_8)       # запасной путь: 1/8 размера, без полного декодирования
    return None if a is None else [a.shape[1] * 8, a.shape[0] * 8]


THUMB = threading.BoundedSemaphore(4)


def read_small(p, side):
    """фото, уменьшенное до ~side px по длинной стороне; JPEG декодируется сразу в 1/2, 1/4 или 1/8 — без гигабайтного полного кадра"""
    d = file_dims(p) or [side, side]; k = max(d) / float(side)
    flag = cv2.IMREAD_REDUCED_COLOR_8 if k >= 8 else cv2.IMREAD_REDUCED_COLOR_4 if k >= 4 else cv2.IMREAD_REDUCED_COLOR_2 if k >= 2 else cv2.IMREAD_COLOR
    return cv2.imread(p, flag)


def heavy(fn, name="", ui=False):
    """выполнить fn() в очереди тяжёлых расчётов (ui=True — полоса для интерактивных запросов)"""
    sem, w, r = (HEAVY_UI, "ui_wait", "ui_run") if ui else (HEAVY, "wait", "run")
    heavy_q[w] += 1
    sem.acquire()
    heavy_q[w] -= 1; heavy_q[r] = name
    if not ui:   # v12.13: фоновый расчёт ждёт свободную память (до 20 мин), иначе система убивает процесс
        import health as _H; t0 = time.time()
        while _H.memory_low() and time.time() - t0 < 1200: time.sleep(15)
        heavy_q["since"] = int(time.time())
    else:
        heavy_q["ui_since"] = int(time.time())
    try: return fn()
    finally:
        heavy_q[r] = ""
        if not ui: heavy_q["since"] = 0
        else: heavy_q["ui_since"] = 0
        sem.release()


# v11.11: длинный расчёт не держит HTTP-запрос открытым (nginx рвёт запрос через ~60 с → 502 «не ищет»):
# ждём до 20 с, не успели — отдаём номер задачи, страница опрашивает /api/jobs/<номер>
JOBS = {}


async def job_wait(fn, name, ui=True, wait=20.0):
    import asyncio, uuid
    jid = uuid.uuid4().hex[:10]; J = {"done": False, "res": None, "err": "", "t": time.time()}
    for k in [k for k, v in JOBS.items() if time.time() - v["t"] > 1800]: JOBS.pop(k, None)
    JOBS[jid] = J

    def run():
        try: J["res"] = heavy(fn, name, ui)
        except Exception as e:
            import traceback; traceback.print_exc(); J["err"] = f"{type(e).__name__}: {e}"
        J["done"] = True
    threading.Thread(target=run, daemon=True).start()
    t0 = time.time()
    while not J["done"] and time.time() - t0 < wait: await asyncio.sleep(0.15)
    if not J["done"]: return {"pending": jid}
    JOBS.pop(jid, None)
    if J["err"]: return JSONResponse({"error": J["err"]}, 500)
    return J["res"]


imp = {"running": False, "done": 0, "total": 0, "errors": 0, "last": ""}
class _Sync(dict):
    """v11.52: состояние загрузки с Диска; каждое изменение двигает метку ts (по ней интерфейс видит, что загрузка жива, а не зависла)."""
    def update(self, *a, **k): super().update(*a, **k); super().__setitem__("ts", time.time())
    def __setitem__(self, key, v): super().__setitem__(key, v); super().__setitem__("ts", time.time())
sync = _Sync({"running": False, "stage": "", "done": 0, "total": 0, "error": "", "last_ok": None, "made": 0, "updated": 0, "t0": 0, "ts": 0})


def drive_fetch(file_id, dest, progress=None):
    """Скачать публичный («по ссылке») файл Google Drive потоком в файл (большие файлы — через подтверждение антивирус-страницы)."""
    import http.cookiejar
    cj = http.cookiejar.CookieJar(); op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    H = {"User-Agent": "Mozilla/5.0 (compatible; cps-rugs/1.0)"}
    urls = [f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t",
            f"https://drive.google.com/uc?export=download&id={file_id}&confirm=t"]
    last = ""
    for u in urls:
        with op.open(urllib.request.Request(u, headers=H), timeout=120) as r:
            if "text/html" in r.headers.get("Content-Type", ""):
                last = r.read(4000).decode("utf-8", "ignore"); continue
            total = int(r.headers.get("Content-Length") or 0); got = 0
            with open(dest, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b: break
                    f.write(b); got += len(b)
                    if progress: progress(got, total)
            return
    raise RuntimeError("Диск не отдал файл (нет доступа «по ссылке»?) " + re.sub(r"<[^>]+>", " ", last)[:200])


CYR = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюяәғҹһөүҝ", ["a","b","v","g","d","e","e","j","z","i","y","k","l","m","n","o","p","r","s","t","u","f","h","ts","c","s","s","","i","","e","yu","ya","e","g","c","h","o","u","g"]))


def fold(s):
    """Для поиска: «goch» найдёт «qoça», «Гоча» и «гоча» — азербайджанские буквы и кириллица сводятся к простой латинице."""
    s = (s or "").lower()
    s = "".join(CYR.get(c, c) for c in s)
    for a, b in (("ç", "c"), ("ş", "s"), ("ğ", "g"), ("ı", "i"), ("ö", "o"), ("ü", "u"), ("ə", "e"), ("ch", "c"), ("sh", "s"), ("zh", "j"),
                 ("dj", "c"), ("dzh", "c"), ("q", "g"), ("x", "h"), ("kh", "h"), ("w", "v"), ("-", " ")):
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s).strip()


SCHOOL_KEYS = [("celeberd", "karabakh"), ("celaberd", "karabakh"), ("celebi", "karabakh"),   # v11.90: Çələbi (на рынке «Chelaberd Kazak») у Керимова — Карабах
               ("karabag", "karabakh"), ("garabag", "karabakh"), ("karabak", "karabakh"),   # v12.06: «Qarabağ» после fold — garabag
               ("gazax", "gazakh"), ("karabah", "karabakh"), ("shusha", "karabakh"), ("susa", "karabakh"), ("lampa", "karabakh"),
               ("gazah", "gazakh"), ("kazak", "gazakh"), ("kazah", "gazakh"), ("borcal", "gazakh"), ("bordjal", "gazakh"), ("fahral", "gazakh"),
               ("ganja", "ganja"), ("genje", "ganja"), ("gence", "ganja"), ("gendje", "ganja"), ("gyanja", "ganja"),
               ("kuba", "guba"), ("guba", "guba"), ("perepedil", "guba"), ("pirebedil", "guba"), ("seichur", "guba"), ("chichi", "guba"), ("cici", "guba"),
               ("shirvan", "shirvan"), ("sirvan", "shirvan"), ("marasal", "shirvan"),
               ("baku", "baku"), ("baki", "baku"), ("absheron", "baku"), ("abseron", "baku"), ("hizi", "baku"), ("khyzy", "baku"),
               ("derbend", "guba-shirvan"), ("dagestan", "guba-shirvan"), ("daghestan", "guba-shirvan"), ("zakatal", "guba-shirvan"), ("talis", "guba-shirvan"),
               ("lenkoran", "guba-shirvan"), ("mugan", "guba-shirvan"), ("moghan", "guba-shirvan"),
               ("tabriz", "tabriz"), ("tebriz", "tabriz"), ("heriz", "tabriz"), ("serapi", "tabriz"), ("ardabil", "tabriz"), ("ardebil", "tabriz"), ("karaja", "tabriz"),
               ("sarab", "tabriz"), ("meshkin", "tabriz"), ("nakhchivan", "nakhchivan"), ("nahcivan", "nakhchivan"), ("nahicevan", "nakhchivan")]
LEG_SCHOOL = {"кар": "karabakh", "к ш": "guba-shirvan", "кш": "guba-shirvan", "г к": "ganja-gazakh", "гк": "ganja-gazakh", "теб": "tabriz"}


def skel(s):
    """Согласный «скелет» (Хила = xilə, Сараб = sərab): гласные в разных транскрипциях пишутся по-разному."""
    return re.sub(r"[aeiouy ]", "", fold(s))


def school_guess(*texts):
    """Школа по словам в названии / месте / описании / имени папки → (код, слово) или ("", "")."""
    t = fold(" ".join(x or "" for x in texts))
    for k, v in SCHOOL_KEYS:
        if k in t: return v, k
    return "", ""


def school_fine(*texts):
    """v11.90: школа уровня 7 (Губа, Ширван, Баку, Гянджа, Газах…) по словам; если названо несколько («Kuba Shirvan») —
    берётся та, после которой стоит «group / qrupu», иначе неясно → ("", "")."""
    t = fold(" ".join(x or "" for x in texts))
    hit = {}
    for k, v in SCHOOL_KEYS:
        if v not in COARSE and k in t: hit.setdefault(v, k)
    if hit.get("karabakh", "").startswith("cel"): hit.pop("gazakh", None)       # «Chelaberd Kazak» — рыночное слово Kazak, у Керимова Çələbi — Карабах
    if len(hit) == 1: return next(iter(hit.items()))
    grp = [v for v, k in hit.items() if re.search(re.escape(k) + r"\w*\s+(group|grupu|grubu|qrupu|mektebi|school)", t)]
    return (grp[0], hit[grp[0]]) if len(grp) == 1 else ("", "")


def text_facts(t):
    """Век и размер из описания (azerbaijanrugs и т.п.)."""
    out = {}
    m = re.search(r"(\d{1,2})(?:st|nd|rd|th)[ -]centur(?:y|ies)", t or "", re.I) or re.search(r"\b([XVI]{1,5})\s*(?:в\.|век)", t or "")
    if m: out["date"] = m.group(0)
    m = re.search(r"(\d{2,3})\s*[x×х]\s*(\d{2,3})\s*cm", t or "", re.I) or re.search(r"(\d{2,3})\s*[x×х]\s*(\d{2,3})\s*см", t or "")
    if m: out["size"] = f"{m.group(1)}×{m.group(2)} см"
    return out


def install(app, DATA, D_WORK):
    D_RUGS = os.path.join(DATA, "rugs"); D_IMG = os.path.join(DATA, "rug_img"); D_TH = os.path.join(DATA, "rug_thumbs")
    for d in (D_RUGS, D_IMG, D_TH): os.makedirs(d, exist_ok=True)
    DICT = json.load(open(os.path.join(HERE, "models", "dictionary.json"), encoding="utf-8"))["items"]
    BYID = {d["id"]: d for d in DICT}
    ALIAS = {}
    for d in DICT:
        for n in [d["id"]] + d["names"]: ALIAS.setdefault(n.lower(), d["id"])
    figcache = {"t": 0, "by": {}, "exp": {}, "vote": {}}
    D_CROPS = os.path.join(DATA, "crops")
    COMP = {}
    for d in DICT:
        if d["type"] == "composition":
            for n in [d["az"], d["ru"]] + d["names"]:
                COMP.setdefault(fold(n), d["id"]); COMP.setdefault("~" + skel(n), d["id"])

    def legend():
        p = os.path.join(DATA, "legend.csv"); out = {}
        if os.path.exists(p):
            import csv
            for r in csv.DictReader(open(p, encoding="utf-8")):
                out[(str(r.get("table") or "").strip(), str(r.get("fig") or "").strip())] = r
        return out
    FOLD = {d["id"]: " | ".join(fold(x) for x in [d["az"], d["ru"], d["tr"]] + d["names"]) for d in DICT}

    def user(req): return getattr(req.state, "user", None) or "local"

    _rug_cache = {}
    _rug_cache_lock = threading.Lock()
    MISSION_CACHE_TTL = float(os.environ.get("CPS_MISSION_TTL", "12"))
    _mission_cache = {}
    _mission_cache_lock = threading.Lock()

    def _invalidate_mission_cache():
        with _mission_cache_lock:
            _mission_cache.clear()

    def load(rid):
        if not rid: return None
        rid = os.path.basename(str(rid))
        p = os.path.join(D_RUGS, rid + ".json")
        try:
            st = os.stat(p); sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            with _rug_cache_lock: _rug_cache.pop(rid, None)
            return None
        with _rug_cache_lock:
            c = _rug_cache.get(rid)
            if c and c[0] == sig:
                return json.loads(c[1])
        try:
            with open(p, encoding="utf-8") as f: raw = f.read()
            data = json.loads(raw)
        except OSError:
            with _rug_cache_lock: _rug_cache.pop(rid, None)
            return None
        with _rug_cache_lock:
            if rid not in _rug_cache and len(_rug_cache) >= 400: _rug_cache.pop(next(iter(_rug_cache)))
            _rug_cache[rid] = (sig, raw)
        return data

    def save(r):
        rid = os.path.basename(str(r["id"]))
        p = os.path.join(D_RUGS, rid + ".json")
        tmp = os.path.join(D_RUGS, rid + ".json.tmp")
        raw = json.dumps(r, ensure_ascii=False, indent=1)
        with open(tmp, "w", encoding="utf-8") as f: f.write(raw)
        os.replace(tmp, p)
        try:
            st = os.stat(p); sig = (st.st_mtime_ns, st.st_size)
            with _rug_cache_lock:
                if rid not in _rug_cache and len(_rug_cache) >= 400: _rug_cache.pop(next(iter(_rug_cache)))
                _rug_cache[rid] = (sig, raw)
        except OSError:
            with _rug_cache_lock: _rug_cache.pop(rid, None)
        _invalidate_mission_cache()

    def new_id(seed):
        base = re.sub(r"[^\w\-]+", "_", seed.lower())[:40].strip("_") or "rug"
        rid, n = base, 1
        while os.path.exists(os.path.join(D_RUGS, rid + ".json")): n += 1; rid = f"{base}_{n}"
        return rid

    def store_image(rid, data):
        a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if a is None: raise ValueError("не картинка")
        h, w = a.shape[:2]; s = MAXSIDE / max(h, w)
        if s < 1: a = cv2.resize(a, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(D_IMG, rid + ".jpg"), a, [cv2.IMWRITE_JPEG_QUALITY, 88])
        th = os.path.join(D_TH, rid + ".jpg")
        if os.path.exists(th): os.remove(th)
        return a.shape[1], a.shape[0]

    def blank(rid, **kw):
        r = {"id": rid, "title": "", "source": "", "museum": "", "inv": "", "url": "", "license": "", "place": "", "date": "",
             "school": "", "composition": "", "technique": "", "size": "", "notes": "", "status": "new", "w": 0, "h": 0,
             "marks": [], "created": int(time.time()), "updated": int(time.time())}
        r.update({k: v for k, v in kw.items() if k in r and v is not None})
        return r

    def figures_by_concept():
        """Схемы студии (принятые и в работе), привязанные к узорам словаря через meta.site_id / название."""
        if time.time() - figcache["t"] < 60: return figcache["by"]
        by = {}; exp = {}; vote = {}; LEG = legend()
        for f in os.listdir(D_WORK):
            if not f.endswith(".json"): continue
            try:
                with open(os.path.join(D_WORK, f), encoding="utf-8") as fh: w = json.load(fh)
            except Exception: continue
            if not w.get("matrix") or w.get("kind") in ("photo", "junk"): continue
            m = w.get("meta") or {}
            cid = ALIAS.get((m.get("site_id") or "").lower()) or ALIAS.get((m.get("name_az") or "").lower()) or ALIAS.get((m.get("name") or "").lower())
            fid = f[:-5]
            if cid: by.setdefault(cid, []).append({"id": fid, "name": m.get("name") or "", "done": bool(w.get("done"))})
            # Керимов: у какого типа ковра встречается этот элемент (столбец «ковёр» легенды) и какая школа (столбец «тип»)
            carpet, typ = m.get("carpet") or "", m.get("type") or ""
            mt = re.match(r"t(\d+)_f0*(\d+)$", fid)
            if mt and (not carpet or not typ):
                lr = LEG.get((mt.group(1), mt.group(2))) or {}
                carpet = carpet or lr.get("carpet") or ""; typ = typ or lr.get("type") or ""
            carpet = carpet.strip().strip("|").strip()
            comp = (COMP.get(fold(carpet)) or COMP.get(fold(carpet.split()[0])) or COMP.get("~" + skel(carpet))) if carpet else None
            if comp:
                exp.setdefault(comp, []).append({"id": fid, "name": m.get("name") or "", "motif": cid or "", "done": bool(w.get("done"))})
                sc = LEG_SCHOOL.get(re.sub(r"[^а-яё ]", " ", typ.lower()).strip().replace("  ", " "))
                if sc: vote.setdefault(comp, {}).setdefault(sc, 0); vote[comp][sc] += 1
        figcache.update(t=time.time(), by=by, exp=exp, vote=vote)
        return by

    _phc = {"t": 0, "v": {}}

    def photo_q(r):
        """качество фото для грейда: длинная сторона, цветное ли (насыщенность из кэша отпечатков; нет данных — None)"""
        if time.time() - _phc["t"] > 300:
            try: _phc["v"] = json.load(open(os.path.join(DATA, "phash.json"), encoding="utf-8"))
            except Exception: _phc["v"] = {}
            _phc["t"] = time.time()
        c = _phc["v"].get(r["id"]) or []
        return {"side": max(r.get("w") or 0, r.get("h") or 0), "sat": c[3] if len(c) > 3 else None}

    def same_link(r):
        """v11.21: с кем этот ковёр в одной плитке — только пары с прямым подтверждением: ✓ человека, «тот же» новой проверки машины
        или прямое совпадение точек из каталога; ✗ человека и «разные» машины связь рвут (без цепочек через группу)"""
        ok = r.get("same_ok") or {}; ch = r.get("same_chk") or {}; out = []
        for x in r.get("same") or []:
            o = x.get("id")
            if not o: continue
            v = ok.get(o); c = ch.get(o) or {}
            if v is not None:
                if v.get("ok"): out.append(o)
                continue
            if (c.get("ver") or 1) >= 2: (out.append(o) if c.get("v") == "same" else None); continue
            if (x.get("score") or 0) >= 60 or x.get("inv"): out.append(o)
        return out

    def summary(r):
        mk = r.get("marks") or []
        return {"id": r["id"], "title": r.get("title") or r["id"], "school": r.get("school", ""), "museum": r.get("museum", ""),
                "status": r.get("status", "new"), "n": len(mk), "confirmed": sum(1 for m in mk if m.get("status") == "confirmed"),
                "motifs": len({m.get("motif") for m in mk if m.get("motif")}), "updated": r.get("updated", 0), "source": r.get("source", ""),
                "src": (r.get("cat") or {}).get("src") or ("upload" if not r.get("src_id") else (r.get("src_id") or "").split(":")[0]),
                "group": r.get("same_group", ""), "same": len(r.get("same") or []),
                "fragment": r["fragment"] if r.get("fragment") is not None else bool((r.get("cat") or {}).get("fragment", False)),
                "composition": r.get("composition", ""), "kind": r.get("technique", ""),
                "multi": len(r.get("multi") or []), "split_into": r.get("split_into") or [], "split_from": r.get("split_from", ""),
                "machine": sum(1 for m in mk if m.get("machine") and m.get("status") == "proposed"),
                "w": r.get("w") or 0, "h": r.get("h") or 0,
                "same_no": [k for k, v in (r.get("same_ok") or {}).items() if v and not v.get("ok")],
                "same_ids": [x.get("id") for x in (r.get("same") or []) if x.get("id")],
                "same_link": same_link(r), "cover": bool(r.get("cover")),
                "part": (r.get("cat") or {}).get("part", 0),
                "obj": obj_guess(r)[0], "obj_set": bool(r.get("obj")), "hidden": r.get("hidden", ""),
                "people": (r.get("people") or {}).get("n", 0),
                "tri": r.get("tri", ""), "frame": r.get("frame", ""), "seen": bool(r.get("auto")), "pw": _pw(r), "edge": sorted((r.get("edge") or {}).keys()), "use": use_of(r)[0], "use_why": use_of(r)[1], "control": bool(r.get("control")), "eltest": bool(r.get("eltest")), "quad": ((r.get("layout") or {}).get("quad_status") or "") if (r.get("layout") or {}).get("quad") else "",
                "ks": KS.scale_status(r)["lvl"]}     # T-038: 0 масштаб измерен, 1 есть размер, 2 нужен элемент со схемой

    D_LIB = os.path.join(DATA, "rug_lib"); SETF = os.path.join(DATA, "rugs_settings.json")

    def settings():
        try:
            with open(SETF, encoding="utf-8") as f: return json.load(f)
        except Exception: return {"bundle_id": os.environ.get("CPS_RUGS_BUNDLE_ID", "")}

    def comp_id(name):
        if not name: return ""
        if name in BYID: return name
        return COMP.get(fold(name)) or COMP.get("~" + skel(name)) or ""

    # ---- v11.5: тип ковра (композиция) — предположение по названию и по двойникам ----
    # Слова-названия школ, групп и техник: «Baku rug», «Quba», «Shirvan», «Sumakh» — это не тип композиции, хотя такие статьи в словаре есть.
    NOT_COMP = {"baku", "baki", "absheron", "abseron", "guba", "kuba", "sirvan", "karabah", "karabag", "garabag", "karabak", "tebriz", "tabriz",
                "gazah", "kazah", "kazak", "gence", "ganja", "genje", "nahcivan", "nakhcivan", "talis", "mugan", "sumah", "sumag", "sumak", "palaz",
                "kilim", "zili", "cecim", "verni", "hunting", "susa", "shusha", "lenkeran", "lenkoran", "derbend", "dagestan", "zagatala", "ardabil",
                "ardebil", "heriz", "salyan", "sahdag", "carpet", "rugs", "xalca", "halca", "nahicevan", "nahcevan"}
    CV = {}
    for d in DICT:
        if d["type"] != "composition": continue
        for n in [d["az"], d["ru"], d.get("tr") or ""] + d["names"]:
            if not n or n.startswith("motif_") or "?" in n: continue
            k = re.sub(r"[^a-z]", "", fold(n).replace("j", "c"))
            if len(k) >= 4 and k not in NOT_COMP and d["id"] not in CV.setdefault(k, []): CV[k].append(d["id"])
    # v12.07: английские торговые названия (подписи Gans-Ruedin, дилеры) → тип словаря; только однозначные
    TRADE = {"perepedil": "pirebedil", "seichur": "zeyve", "seichour": "zeyve", "seychour": "zeyve", "konakhend": "qonaqkend", "konaghkend": "qonaqkend",
             "marasali": "mereze-carpet", "maraseli": "mereze-carpet", "chelaberd": "chelebi", "shikhly": "shixli", "shikhli": "shixli",
             "borjalu": "borchali", "borchalo": "borchali", "karachoph": "qarachop", "karachop": "qarachop", "afshan": "efshan-carpet",
             "surakhany": "suraxani", "gymyl": "qimil", "chayly": "chayli", "chajli": "chayli", "butaly": "butali-carpet",
             "dragon": "ejdahali", "sevan": "goycheli"}
    for k, v in TRADE.items():
        k = re.sub(r"[^a-z]", "", fold(k).replace("j", "c"))                    # тот же ключ, что у словаря
        if v in BYID and BYID[v]["type"] == "composition" and v not in CV.setdefault(k, []): CV[k].append(v)
    # v11.85: fold сводит q и g, поэтому «qollu çiçi» и «göllü çiçi» дают один ключ. При совпадении ключа выбираем тип,
    # чьё написание (с q/g) стоит в тексте; иначе тот, что чаще уже подтверждён в каталоге (CPOP считает api_rugs).
    CPOP = {}
    GROUP_WORDS = {"group", "grupu", "qrupu", "grubu", "school", "mektebi", "region", "district", "rayonu", "village", "kendi"}

    def _qfold(s):
        return re.sub(r"[^a-zq]", "", fold((s or "").lower().replace("q", "ǫ")).replace("ǫ", "q").replace("j", "c"))

    def _pick(ids, raw):
        if len(ids) == 1: return ids[0]
        rq = _qfold(raw)
        hit = [i for i in ids if any(_qfold(n) and _qfold(n) in rq for n in [BYID[i]["az"]] + BYID[i]["names"] if n and "?" not in n and not n.startswith("motif_"))]
        cand = hit if len(hit) == 1 else (hit or ids)
        return max(cand, key=lambda i: CPOP.get(i, 0))

    def comp_from_text(*texts):
        """«Pirəbədil carpet, Quba group», «Ковёр Касымушагы», «Hajigayib rug» → (id, слово) или ("", ""). Самое длинное совпадение
        (1–3 слова подряд): «Qollu çiçi» важнее «çiçi»."""
        best = ("", "", 0, "")
        for t in texts:
            toks = re.findall(r"[a-z]+", fold(t or "").replace("j", "c"))
            for n in (3, 2, 1):
                for i in range(len(toks) - n + 1):
                    k = "".join(toks[i:i + n])
                    if i + n < len(toks) and toks[i + n] in GROUP_WORDS: continue     # v11.85: «Barda group», «Bərdə qrupu» — это группа, не тип
                    if k in CV and len(k) > best[2]: best = (CV[k], " ".join(toks[i:i + n]), len(k), t)
        return (_pick(best[0], best[3]) if best[0] else ""), best[1]

    _cg = {}

    def comp_guess_text(r):
        k = (r["id"], r.get("updated", 0))
        if k not in _cg:
            C = r.get("cat") or {}
            cid, w = comp_from_text(r.get("title"), " ".join(x for x in C.get("names") or [] if x), C.get("composition_name"))
            _cg[k] = {"id": cid, "why": f"слово «{w}» в названии", "kind": "title"} if cid else None
        return _cg[k]

    def comp_guess(r, others=None):
        """предположение типа для ковра без типа: сначала двойник с указанным типом (кроме отклонённых ✗), потом название"""
        if r.get("composition") in BYID: return None
        cno = set(r.get("comp_no") or [])                                        # v11.52: «нет, не этот тип» с карточки /m
        no = {k for k, v in (r.get("same_ok") or {}).items() if v and not v.get("ok")}
        ids = [x.get("id") for x in r.get("same") or [] if x.get("id") and x.get("id") not in no]
        for i in ids:
            o = (others or {}).get(i) or load(i) or {}
            c = o.get("composition")
            if c in BYID and c not in cno and c not in COMP_MOVE:
                okd = ((r.get("same_ok") or {}).get(i) or {}).get("ok")
                return {"id": c, "why": f"у двойника{' (проверен ✓)' if okd else ''}: {(o.get('title') or i)[:60]}", "kind": "twin", "from": i}
        g = comp_guess_text(r)
        if g and g["id"] not in cno and g["id"] not in COMP_MOVE: return g
        v = (_rn.get("sug") or {}).get(r["id"])                                  # v12.06: соседи по картинке единодушны (замер: ≥ 60 % голосов — верно в 85 %)
        if v and v[0] in BYID and v[0] not in cno and v[0] not in COMP_MOVE:
            return {"id": v[0], "why": f"похож по картинке на ковры этого типа ({int(v[1] * 100)} % голосов 10 соседей)", "kind": "img"}
        return None

    # ---- v11.85: название ковра = его тип (композиция); подпись источника остаётся в title ----
    def comp_school(cid):
        """школа типа по словарю, если она одна (у 168 из 228 типов); иначе пусто"""
        sc = {x for x in (BYID.get(cid) or {}).get("schools") or [] if x in SCHOOLS and x}
        if len({school_group(x) for x in sc}) != 1: return ""
        fine = {x for x in sc if x not in COARSE}                                # v11.90: Баку — уточнение Губа-Ширвана
        return next(iter(fine)) if len(fine) == 1 else school_group(next(iter(sc)))

    def school_by_type(r):
        """пустая школа + тип с одной школой → ставим школу по типу. Заполненную не трогаем (расхождение видно в паспорте)."""
        if r.get("composition") not in BYID: return False
        s = comp_school(r["composition"])
        if not s: return False
        if r.get("school"):                                                      # v11.90: заполненную трогаем только для уточнения (Губа-Ширван → Баку)
            if not (r["school"] in COARSE and s != r["school"] and school_group(s) == r["school"]): return False
            r["school_prev"] = r["school"]
        r["school"] = s; r["school_by"] = f"по типу ковра «{BYID[r['composition']]['az']}»"
        return True

    def _mtitle(r):
        """подпись ковра на карточках /m: подтверждённый тип + музей/книга, иначе подпись источника"""
        d = disp_name(r)
        return (d["nm"] + (" · " + d["nm_sub"] if d["nm_sub"] else "")) if d["nm"] else r.get("title", "")

    BOOK_RE = re.compile(r"^((?:Керимов|Журнал)[^,(]*(?:,\s*т\.\s*[IVX]+)?)(?:,\s*((?:табл|Табл|Рис|рис)\.?\s*\d+))?")

    def disp_name(r, guess=None):
        """{nm, nm_sub, nm_q}: тип ковра (подтверждённый или предположенный, nm_q=1) и то, чем этот ковёр отличается от других
        того же типа: музей и инв. номер, иначе ссылка на книгу. Нет типа — nm пустое, показывается подпись источника."""
        cid = r.get("composition") if r.get("composition") in BYID else ""
        q = 0
        if not cid and guess and guess.get("id") in BYID: cid, q = guess["id"], 1
        d = BYID.get(cid) or {}
        sub = ""
        mus, inv = (r.get("museum") or "").strip(), (r.get("inv") or "").strip()
        if re.search(r"wikimedia|commons|wikipedia", mus, re.I): mus = ""          # это хостинг фото, а не собрание
        if mus: sub = mus[:50] + (f", инв. {inv[:20]}" if inv else "")
        else:
            m = BOOK_RE.match(r.get("title") or "")
            if m: sub = m.group(1) + (", " + m.group(2) if m.group(2) else "")
        nm = d.get("az") or d.get("ru") or ""
        return {"nm": nm[:1].upper() + nm[1:], "nm_sub": sub, "nm_q": q}

    # ---- v11.6: что на фото — ковёр, изделие (сумка, конское снаряжение, бытовое) или вообще не фото ковра ----
    OBJ = {"carpet": "ковёр", "bag": "сумка, мешок", "horse": "конское снаряжение", "home": "бытовое изделие", "scene": "не фото ковра"}
    OBJ_KEYS = [("scene", ("carpet tools", "kirkid", "həvə", "hava (", "qayçı", "qaycisi", "scissors", "loom", "dəzgah", "hanası", "hanasi", " hana ", "skein", "kələf",
                           "iplik", "weaver", "toxucu", "sərgi", "yarmarka", "exhibition", "festival", "store", "shop", "mağaza", "bazaar", "içərişəhər",
                           "icherisheher", "old city", "faig ahmed", "street", "interior", "hall of", "craft room")),
                ("bag", ("məfrəş", "mefres", "mafrash", "мафраш", "xurcun", "khurjun", "khorjin", "хурджун", "heybə", "heybe", "хейбе", "çuval", "chuval",
                         "чувал", "torba", "torbası", "çanta", "canta", "qaşıqdan", "qasiqdan", "saddle bag", "saddlebag", " bag", "сумк", "мешок")),
                ("horse", ("çul ", "çul,", "çul)", "(çul", " cul ", "попона", "horse cover", "yəhərüstü", "yeherustu", "ləməqabağı", "lemeqabagi", "örkən", "orken", "qaşlıq", "qasliq")),
                ("home", ("balışüzü", "balisuzu", "dəstərxan", "desterxan", "corab", "носки", "socks", "pillow"))]

    def obj_guess(r):
        """(вид, слово) по названию / подписи / каталогу; человек ставит r["obj"] — тогда это"""
        if r.get("obj") in OBJ: return r["obj"], ""
        C = r.get("cat") or {}
        t = " " + " ".join(x for x in [r.get("title"), " ".join(y for y in C.get("names") or [] if y), C.get("object"), C.get("folder")] if x).lower() + " "
        for k, ws in OBJ_KEYS:
            for w in ws:
                if w in t: return k, w.strip(" ,()")
        if "сумка" in (C.get("object") or ""): return "bag", "каталог"
        return "carpet", ""

    def _pw(r):
        import frame_model
        try: v = frame_model.p_whole(r)
        except Exception: v = None
        return None if v is None else round(v, 3)

    # v11.45: ответы «что на фото» (карточка /m). «fragment» — снятый ответ прежних версий, встречается в старых записях.
    FRAME_RU = {"whole": "целый ковёр", "cropped": "обрезан кадром", "detail": "только деталь ковра", "not_rug": "не ковёр", "multi": "несколько ковров на фото (разворот)", "fragment": "фрагмент (прежний ответ)"}
    FRAME_SKIP = ("detail", "not_rug", "fragment", "multi")

    def use_of(r):
        """v11.35: что делать с фото — ("work"|"maybe"|"skip", причина). Не удаляет ничего: только сортирует каталог.
        work — целый ковёр, хорошее фото, без людей; maybe — обрезан кадром или фото мелкое; skip — не ковёр / двойник / фрагмент / разворот и т.п."""
        if r.get("dup_of"): return "skip", "двойник другого фото"
        if r.get("hidden"): return "skip", "скрыто вручную"
        if r.get("split_into") or r.get("multi"): return "skip", "разворот: сначала разделить на ковры"
        if obj_guess(r)[0] != "carpet": return "skip", "не ковёр (сумка, предмет, сцена)"
        if r["fragment"] if r.get("fragment") is not None else bool((r.get("cat") or {}).get("fragment")): return "skip", "фрагмент"
        if (r.get("people") or {}).get("n"): return "skip", "на фото люди"
        # Керимов — главный источник описаний (грейд A): вырезки из книги маленькие и без фона, рамка и размер для них не мерило
        if (r.get("cat") or {}).get("src", "").startswith("kerimov") or r["id"].startswith("kerimov"):
            if r.get("frame") in FRAME_SKIP: return "skip", "отмечено вручную: " + FRAME_RU[r["frame"]]
            return "work", "ковёр из книги Керимова (размер и рамка не проверяются)"
        if (r.get("cat") or {}).get("src", "").startswith("book:"):           # v11.48: вырезки из книг-каталогов (энциклопедия, Мурадов): чистое фото на белом
            if r.get("frame") in FRAME_SKIP: return "skip", "отмечено вручную: " + FRAME_RU[r["frame"]]
            if "копия" in ((r.get("cat") or {}).get("object") or ""): return "maybe", "современная копия из книги"
            return "work", "ковёр из книги-каталога (вырезка целиком, рамка не проверяется)"
        kl = any(str(x.get("id", "")).startswith("kerimov") for x in r.get("same") or [])   # то же фото, что у Керимова: не отбрасываем по картинке
        side = min(r.get("w") or 0, r.get("h") or 0)
        if side and side < 400: return ("maybe", "мелкое фото, но есть у Керимова") if kl else ("skip", "фото слишком мелкое")
        if r.get("frame") in FRAME_SKIP: return "skip", "отмечено вручную: " + FRAME_RU[r["frame"]]
        w, h = r.get("w") or 0, r.get("h") or 0
        if r.get("frame_by") in ("micro", "hand"):                              # решение человека важнее машины
            if r.get("frame") == "whole": return ("maybe", "целый (человек), но фото мелкое (<600 px)") if side < 600 else ("work", "целый ковёр — подтвердил человек")
            if r.get("frame") == "cropped": return "maybe", "ковёр обрезан кадром (человек)"
        a = r.get("auto")
        if not a: return "maybe", "кадр ещё не проверен машиной"
        # v11.44: «целый ли ковёр» — модель по ответам людей (frame_model, models/frame_v1.json); правила v11.35 — запасной путь
        import frame_model
        try: pw = frame_model.p_whole(r)
        except Exception: pw = None
        if pw is not None:
            if w and h and (w / h < 0.4 or w / h > 2.5) and pw < 0.8 and not kl: return "skip", "странные пропорции кадра"
            if pw >= 0.6: return ("maybe", "скорее целый (%d%%), но фото мелкое" % round(100 * pw)) if side < 600 else ("work", "скорее целый ковёр (машина, %d%%)" % round(100 * pw))
            if pw < 0.3: return "maybe", "скорее обрезан или фрагмент (машина, целый %d%%)" % round(100 * pw)
            return "maybe", "машина не уверена, целый ли ковёр (%d%%)" % round(100 * pw)
        if a.get("frame") == "unsure": return ("maybe", "кадр без фона, но ковёр есть у Керимова") if kl else ("skip", "машина не видит целого ковра на фоне (интерьер, крупный план?)")
        if w and h and (w / h < 0.4 or w / h > 2.5): return ("maybe", "странные пропорции, но есть у Керимова") if kl else ("skip", "странные пропорции кадра")
        if a.get("frame") == "cropped": return "maybe", "ковёр обрезан кадром"
        if side < 600: return "maybe", "фото мелкое (<600 px)"
        return "work", "целый ковёр, хорошее фото"

    CAT_FIELDS = ("title", "museum", "inv", "url", "license", "place", "date", "size", "technique", "school", "composition")

    def run_sync(bid, who):
        import zipfile, shutil
        sync.update(running=True, stage="скачиваю пакет с Диска", done=0, total=0, error="", made=0, updated=0, t0=time.time(), bid=bid)
        try:
            os.makedirs(D_LIB, exist_ok=True); tmp = os.path.join(D_LIB, "_bundle.zip")
            if os.environ.get("CPS_RUGS_TEST") and os.path.exists(bid): shutil.copy(bid, tmp)
            else: drive_fetch(bid, tmp, lambda g, t: sync.update(done=g // (1 << 20), total=t // (1 << 20)))
            sync.update(stage="распаковываю")
            with open(tmp, "rb") as fh: head = fh.read(4)
            if head[:1] in (b"{", b"["):
                # v11.8: только каталог (catalog.json, несколько МБ) — паспорта обновляются, фото остаются те, что уже на сервере
                with open(tmp, encoding="utf-8") as fh: cat = json.load(fh)
                sync.update(stage="только каталог: фото не перекачиваются")
            else:
                with zipfile.ZipFile(tmp) as z:
                    cat = json.loads(z.read("catalog.json").decode("utf-8"))
                    imgs = [n for n in z.namelist() if n.startswith("img/")]; sync.update(done=0, total=len(imgs))
                    for k, n in enumerate(imgs, 1):
                        z.extract(n, D_LIB)
                        if k % 20 == 0 or k == len(imgs): sync.update(done=k)
            os.remove(tmp)
            groups = {g["id"]: g for g in cat.get("groups", [])}
            items = cat.get("items", []); sync.update(stage="обновляю карточки ковров", done=0, total=len(items))
            for n, it in enumerate(items):
                rid = re.sub(r"[^\w\-]+", "_", it["id"])[:80]
                with _lock:
                    r = load(rid); new = r is None
                    if new: r = blank(rid, source="каталог: " + it.get("src", ""))
                    old = r.get("cat") or {}
                    val = {"title": it.get("title", ""), "museum": it.get("museum", ""), "inv": it.get("inv", ""), "url": it.get("url", ""),
                           "license": it.get("license", ""), "place": it.get("place", ""), "date": it.get("date", ""), "size": it.get("size", ""),
                           "technique": it.get("technique", ""), "school": it.get("school", ""), "composition": comp_id(it.get("composition", ""))}
                    for k in CAT_FIELDS:                                 # правка человека важнее каталога: обновляем, только если поле не трогали
                        if not r.get(k) or r.get(k) == old.get(k): r[k] = val[k]
                    if not r.get("notes") or r.get("notes") == old.get("text"): r["notes"] = it.get("text", "")
                    r["cat"] = {**val, "text": it.get("text", ""), "names": it.get("names", []), "src": it.get("src", ""), "school_why": it.get("school_why", ""),
                                "composition_name": it.get("composition", ""), "fragment": bool(it.get("fragment")), "object": it.get("object", ""),
                                "ambiguous": bool(it.get("ambiguous")), "folder": it.get("folder", ""),
                                "page_figs": it.get("page_figs") or [], "page_box": it.get("page_box") or 0,
                                **({"book": it["book"], "page": it.get("page"), "author": it.get("author", "")} if it.get("book") else {})}
                    r["src_id"] = "cat:" + it["id"]; r["lib_img"] = it.get("img", "")
                    g = groups.get(it.get("same_group") or "")
                    if g:
                        r["same_group"] = g["id"]
                        sc = {}
                        for a, b, v, cs in g.get("pairs", []):
                            if it["id"] in (a, b): sc[b if a == it["id"] else a] = v
                        r["same"] = [{"id": re.sub(r"[^\w\-]+", "_", m)[:80], "score": sc.get(m, 0)} for m in g["members"] if m != it["id"]]
                    else: r.pop("same_group", None); r["same"] = []
                    r.setdefault("same_ok", {})
                    p = os.path.join(D_LIB, r["lib_img"])
                    if os.path.exists(p) and (not r.get("w") or r.get("_lib_t") != cat.get("built")):   # v10.28: пакет с фото крупнее — обновить размер
                        d = file_dims(p)
                        if d: r["w"], r["h"] = d
                    th = os.path.join(D_TH, rid + ".jpg")
                    if os.path.exists(th) and new is False and r.get("_lib_t") != cat.get("built"): os.remove(th)
                    r["_lib_t"] = cat.get("built")
                    save(r)
                sync["made" if new else "updated"] += 1; sync["done"] = n + 1
            st = settings()
            if cat.get("extra"):                                  # v11.48: пакет-дополнение (книги) — основной пакет остаётся тем же
                st.setdefault("extra_bundles", {})[bid] = {"built": cat.get("built"), "at": time.strftime("%Y-%m-%d %H:%M"), "by": who, "n": len(items)}
                st.update(last_sync=time.strftime("%Y-%m-%d %H:%M"), by=who)
            else: st.update(bundle_id=bid, last_sync=time.strftime("%Y-%m-%d %H:%M"), built=cat.get("built"), by=who)
            with open(SETF, "w", encoding="utf-8") as f: json.dump(st, f, ensure_ascii=False)
            sync.update(stage="склеиваю одинаковые файлы")
            dedupe_files()
            sync.update(stage="связываю ковры Керимова с музеями по инв. номеру")
            link_by_inv()
            sync.update(stage="готово", last_ok=time.strftime("%Y-%m-%d %H:%M"))
        except Exception as e:
            sync.update(error=str(e)[:300], stage="ошибка")
        sync["running"] = False

    @app.get("/api/rugs_sync")
    def api_rugs_sync_state():
        st = settings(); return {**sync, "now": time.time(), "bundle_id": st.get("bundle_id", ""), "last_sync": st.get("last_sync"), "built": st.get("built"),
                                 "extra": st.get("extra_bundles") or {}}      # v11.51: пакеты-дополнения (книги) — для кнопки «⟳ книги»

    @app.post("/api/rugs_sync")
    async def api_rugs_sync(request: Request):
        b = await request.json() if (await request.body()) else {}
        bid = (b.get("bundle_id") or settings().get("bundle_id") or "").strip()
        if not (os.environ.get("CPS_RUGS_TEST") and os.path.exists(bid)):          # для проверки: путь к локальному пакету
            m = re.search(r"[-\w]{25,}", bid); bid = m.group(0) if m else ""
        if not bid: return JSONResponse({"error": "нужен id пакета (или ссылка на rugs_bundle.zip)"}, 400)
        if sync["running"]: return JSONResponse({"error": "загрузка уже идёт"}, 409)
        threading.Thread(target=run_sync, args=(bid, user(request)), daemon=True).start()
        return {"started": True, "bundle_id": bid}

    def same_set(rid, other, ok, sim, who):
        """отметка «тот же ковёр / разные» у обоих ковров пары (ok=None — снять); общая для студии и карточки /m"""
        if sim: ok = False          # v11.8: «похожи, но не одинаковые» — разные ковры одного рисунка (паспорт не переносится)
        filled = {}
        with _lock:
            ra, rb = load(rid), load(other)
            for a, c, r, o in ((rid, other, ra, rb), (other, rid, rb, ra)):
                if not r: continue
                r.setdefault("same_ok", {})
                if ok is not None and c not in {x.get("id") for x in r.get("same") or []}:
                    r.setdefault("same", []).append({"id": c, "score": 0})
                if ok is None: r["same_ok"].pop(c, None)
                else: r["same_ok"][c] = {"ok": bool(ok), "by": who, "at": int(time.time()), **({"similar": True} if sim else {})}
                # подтвердили «тот же ковёр» → пустые поля паспорта берём у двойника; заполненные НЕ трогаем
                # (если значения расходятся — обе карточки сохраняют своё, расхождение видно в паспорте)
                if ok and o:
                    got = []
                    for k in SAME_FIELDS:
                        if not r.get(k) and o.get(k):
                            r[k] = o[k]; got.append(k)
                            r.setdefault("from_twin", {})[k] = c
                    if got: filled[a] = got
                save(r)
        _dcl["t"] = 0
        return filled

    # ---- v11.97: значения с источником. Все версии хранятся: у каждого снимка своё значение (источник снимка), прежние — в hist.
    CLAIM_F = ("school", "composition", "technique")

    def hist_push(r, k, who, now, why=""):
        if not r.get(k): return
        h = r.setdefault("hist", {}).setdefault(k, [])
        h.append({"v": r[k], "by": r.get(k + "_by") or "", "at": now, "repl_by": who, **({"why": why} if why else {})}); del h[:-20]

    def _vname(k, v):
        if k == "school": return SCHOOLS.get(v, v)
        if k == "composition": return (BYID.get(v) or {}).get("az") or v
        return v

    def versions(rid, G=None):
        """по каждому полю: версии всех снимков ковра (без копий от двойника), главная — у самого весомого источника; спор — если главные расходятся"""
        out = {}
        G = G or rug_group(rid)
        rows = [g for g in (load(i) for i in sorted(G)) if g]
        for k in CLAIM_F:
            items = []
            for g in rows:
                v = g.get(k)
                if not v or (g.get("from_twin") or {}).get(k): continue
                src = (g.get("cat") or {}).get("src", ""); bk = by_kind(g.get(k + "_by") or (g.get("school_by") if k == "school" else ""))
                rank = 0 if bk == "human" else src_rank(src)
                items.append({"v": v, "name": _vname(k, v), "rid": g["id"], "src": src, "rank": rank, "how": bk, "by": g.get(k + "_by") or (g.get("school_by") if k == "school" else "") or ""})
                for hx in (g.get("hist") or {}).get(k, [])[-3:]:
                    items.append({"v": hx["v"], "name": _vname(k, hx["v"]), "rid": g["id"], "src": src, "rank": 9, "how": "old", "by": hx.get("by", ""), "repl_by": hx.get("repl_by", ""), "why": hx.get("why", "")})
            if not items: continue
            live = [x for x in items if x["rank"] < 9]
            top = min((x["rank"] for x in live), default=9)
            tv = {x["v"] for x in live if x["rank"] == top}
            if k == "school": dis = any(not school_compat(a, c) for a in tv for c in tv)
            else: dis = len(tv) > 1
            main = None if dis else (sorted(tv, key=lambda v: v in COARSE)[0] if tv else None)
            out[k] = {"items": sorted(items, key=lambda x: (x["rank"], x["v"])), "main": main, "main_name": _vname(k, main) if main else "", "rank": top,
                      "rank_ru": SRC_RANK_RU.get(top, ""), "dispute": dis, "differ": len({x["v"] for x in live}) > 1}
        return out

    def comp_cleanup():
        """v11.97, один раз: техники и школа из поля «тип» → в технику / школу (прежнее значение — в hist)"""
        mark = os.path.join(DATA, "comp_cleanup_v1.done")
        if os.path.exists(mark): return
        n = 0; now = int(time.time())
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            with _lock:
                r = load(f[:-5])
                if not r or r.get("composition") not in COMP_MOVE: continue
                tech, sch = COMP_MOVE[r["composition"]]
                hist_push(r, "composition", "машина", now, "это не композиция, а " + ("техника" if tech else "школа"))
                r["composition"] = ""; r["composition_by"] = "перенесено: не композиция"
                if tech and not r.get("technique"): r["technique"] = tech; r["technique_by"] = "перенесено из «тип ковра»"
                if sch and not r.get("school"): r["school"] = sch; r["school_by"] = "перенесено из «тип ковра»"
                save(r); n += 1
        open(mark, "w").write(str(n)); print("comp cleanup:", n); _dcl["t"] = 0

    # ---- v11.98: открытые данные для внешних программ (TouchDesigner и т. п.): только чтение, вход по ключу (?key=…), см. /api/open
    D_PAL = os.path.join(DATA, "palette"); os.makedirs(D_PAL, exist_ok=True)

    def pal_quad(r):
        L = r.get("layout") or {}
        if L.get("quad") and L.get("quad_status") in ("confirmed", "accepted", "edited"): return (rect_quad(r) or L["quad"]), "углы подтверждены"
        a = r.get("auto") or {}
        if (r.get("frame") == "whole" or a.get("frame") == "whole") and a.get("quad"): return a["quad"], "углы машины"
        return None, "без углов: центр кадра 80 %"

    def pal_colors(rid, k=12, merge=12.0):
        import palette
        r = load(rid); p = img_path(rid)
        if not r or not p: return None
        q, how = pal_quad(r)
        key = [palette.VER, int(os.path.getmtime(p)), q, int(k), float(merge)]
        f = os.path.join(D_PAL, f"{rid}.json")
        try:
            c = json.load(open(f, encoding="utf-8"))
            if c.get("key") == key: return c
        except Exception: pass
        img = cv2.imread(p)
        if img is None: return None
        c = {"key": key, "id": rid, "how": how, "colors": palette.colors(img, q, k=k, merge=merge)}
        json.dump(c, open(f, "w", encoding="utf-8"), ensure_ascii=False)
        return c

    def open_rows(q):
        """живые ковры с фильтрами: school (школа или тип Керимова), composition, src, q (текст), quad=1 — только с углами"""
        sc, cp, src, txt = q.get("school", ""), q.get("composition", ""), q.get("src", ""), (q.get("q") or "").lower()
        out = []
        for f in sorted(os.listdir(D_RUGS)):
            if not f.endswith(".json"): continue
            r = load(f[:-5])
            if not r or r.get("hidden") or r.get("dup_of") or r.get("split_into") or r.get("frame") in ("multi", "part", "notrug"): continue
            if sc and r.get("school") != sc and school_group(r.get("school")) != sc: continue
            if cp and r.get("composition") != cp: continue
            s = (r.get("cat") or {}).get("src", "")
            if src and not s.startswith(src): continue
            if txt and txt not in (r.get("title", "") + " " + r["id"] + " " + ((BYID.get(r.get("composition")) or {}).get("az") or "")).lower(): continue
            qd, how = pal_quad(r)
            if q.get("quad") in ("1", "true") and not qd: continue
            if q.get("bw") not in ("1", "true") and is_bw(r["id"]): continue          # ч/б и сепия — только по bw=1
            out.append({"id": r["id"], "name": disp_name(r, None)["nm"], "title": r.get("title", ""), "school": r.get("school", ""),
                        "school_ru": SCHOOLS.get(r.get("school", ""), ""), "composition": r.get("composition", ""),
                        "composition_az": (BYID.get(r.get("composition")) or {}).get("az", ""), "src": s, "museum": r.get("museum", ""),
                        "date": r.get("date", ""), "size": r.get("size", ""), "quad": bool(qd)})
        return out

    def _open_q(request): return {k: v for k, v in request.query_params.items() if k != "key"}

    @app.get("/api/open")
    def open_help(request: Request):
        k = request.query_params.get("key", "КЛЮЧ")
        base = str(request.base_url).rstrip("/")
        ex = lambda path: f"{base}{path}{'&' if '?' in path else '?'}key={k}"
        return HTMLResponse(f"""<!doctype html><meta charset=utf-8><title>Ковры — открытые данные</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:860px;margin:30px auto;padding:0 16px}}code{{background:#f2f0ec;padding:1px 5px;border-radius:4px;word-break:break-all}}</style>
<h1>Ковры — открытые данные (только чтение)</h1>
<p>Каждый адрес — с вашим ключом в конце: <code>key=…</code>. Ключ выдаёт администратор студии.</p>
<h2>Палитра ковра полоской</h2>
<p>PNG W×H: цвета ковра по убыванию площади, слева — самый крупный (фон поля), справа — мелкие детали. Ширина цвета = его доля в ковре (30 % → ≈ 307 из 1024 px).</p>
<p><code>{ex('/api/open/palette/ID.png')}</code><br>параметры: <code>w</code> ширина (1024), <code>h</code> высота (1), <code>k</code> сколько цветов искать (12), <code>merge</code> насколько близкие оттенки сливать (ΔE, 12; меньше — больше оттенков), <code>blend</code> мягкие переходы на стыках, px (0)</p>
<p>Те же цвета числами: <code>{ex('/api/open/palette/ID.json')}</code> — hex, rgb, Lab, доля, сколько пикселей в полоске.</p>
<h2>Какие ковры есть</h2>
<p><code>{ex('/api/open/rugs?school=karabakh&limit=50')}</code><br>фильтры: <code>school</code> (guba, shirvan, baku, ganja, gazakh, karabakh, tabriz, nakhchivan или группа guba-shirvan / ganja-gazakh), <code>composition</code> (id типа, напр. celebi), <code>src</code> (kerimov, azcarpetmuseum, met…), <code>q</code> (текст), <code>quad=1</code> (только выпрямленные — палитра точнее), <code>bw=1</code> (включить ч/б и сепию — по умолчанию их нет), <code>limit</code>, <code>offset</code>.</p>
<h2>Пачкой</h2>
<p><code>{ex('/api/open/palettes.zip?school=karabakh&quad=1&limit=200')}</code> — архив: <code>ID.png</code> полоски + <code>index.csv</code> (ковёр, школа, тип, цвета с долями). Те же фильтры и параметры полоски; до 1000 ковров.</p>
<h2>Фото</h2>
<p><code>{ex('/api/open/rug/ID.jpg')}</code> — ковёр выпрямленный по углам (если углов нет — фото как есть); <code>side</code> — длинная сторона (1600).</p>
<h2>Рабочие данные целиком (v12.02)</h2>
<p><code>{ex('/api/open/manifest?since=0')}</code> — все карточки: когда менялись, углы, отметки края, есть ли линия поля и какие картинки готовы (время файла). <code>since</code> — unix-время, <code>live=1</code> — без скрытых и дублей, <code>ids=a,b</code>.</p>
<p><code>{ex('/api/open/card/ID.json')}</code> — карточка целиком; <code>{ex('/api/open/cards.zip?since=0')}</code> — все карточки + ответы /m.</p>
<p><code>{ex('/api/open/file/raw/ID.jpg')}</code> — исходное фото; вместо <code>raw</code>: <code>rect</code> (по 4 углам), <code>mesh</code> (ровные края), <code>field</code> (и выровненное поле). <code>{ex('/api/open/part/ID/field.jpg')}</code> — части: field, top, bot, left, right.</p>
<p><code>{ex('/api/open/files.zip?kind=raw,rect,mesh&offset=0&limit=200')}</code> — пачка уже готовых файлов (ничего не пересчитывает), до 500 ковров; те же <code>since</code>, <code>live</code>, <code>ids</code>; внутри <code>index.json</code>.</p>
<p>Как считаются цвета: ковёр выпрямляется по углам (без углов — центр кадра 80 %), фон за краем не считается; ворс сглаживается, цвета группируются в Lab, близкие (ΔE &lt; 12) сливаются, доли меньше 0,3 % отбрасываются. Цвет на фото зависит от света и съёмки — это цвет снимка, не замер красителя.</p>""")

    @app.get("/api/open/rugs")
    def open_rugs(request: Request, limit: int = 100, offset: int = 0):
        rows = open_rows(_open_q(request)); limit = max(1, min(int(limit), 5000))
        return {"total": len(rows), "offset": offset, "rugs": rows[offset:offset + limit]}

    @app.get("/api/open/palette/{rid}.json")
    def open_pal_json(rid: str, k: int = 12, w: int = 1024, merge: float = 12.0):
        import palette
        c = pal_colors(os.path.basename(rid), k, merge)
        if not c: return JSONResponse({"error": "нет такого ковра или фото"}, 404)
        px = palette.widths([x["share"] for x in c["colors"]], max(len(c["colors"]), w)) if c["colors"] else []
        return {"id": c["id"], "how": c["how"], "colors": [{**x, "px": n} for x, n in zip(c["colors"], px)]}

    @app.get("/api/open/palette/{rid}.png")
    def open_pal_png(rid: str, k: int = 12, w: int = 1024, h: int = 1, blend: int = 0, merge: float = 12.0):
        import palette
        c = pal_colors(os.path.basename(rid), k, merge)
        if not c or not c["colors"]: return JSONResponse({"error": "нет такого ковра или фото"}, 404)
        return Response(palette.png(c["colors"], min(max(w, 2), 8192), min(max(h, 1), 1024), max(0, blend)), media_type="image/png",
                        headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/open/palettes.zip")
    def open_pal_zip(request: Request, k: int = 12, w: int = 1024, h: int = 1, blend: int = 0, merge: float = 12.0, limit: int = 200, offset: int = 0):
        import palette, zipfile, csv
        rows = open_rows(_open_q(request))[offset:offset + max(1, min(int(limit), 1000))]
        buf = io.BytesIO(); idx = io.StringIO(); cw = csv.writer(idx)
        cw.writerow(["id", "name", "school", "composition", "src", "how", "colors (hex:share)"])
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for x in rows:
                c = pal_colors(x["id"], k, merge)
                if not c or not c["colors"]: continue
                z.writestr(f"{x['id']}.png", palette.png(c["colors"], min(max(w, 2), 8192), min(max(h, 1), 1024), max(0, blend)))
                cw.writerow([x["id"], x["name"], x["school"], x["composition"], x["src"], c["how"], " ".join(f"{y['hex']}:{y['share']}" for y in c["colors"])])
            z.writestr("index.csv", "\ufeff" + idx.getvalue())
        return Response(buf.getvalue(), media_type="application/zip", headers={"Content-Disposition": 'attachment; filename="palettes.zip"'})

    @app.get("/api/open/rug/{rid}.jpg")
    def open_rug_jpg(rid: str, side: int = 1600):
        import rug_rect
        rid = os.path.basename(rid); r = load(rid); p = img_path(rid)
        if not r or not p: return JSONResponse({"error": "нет такого ковра или фото"}, 404)
        img = cv2.imread(p); q, _ = pal_quad(r)
        if q: img = rug_rect.rectify(img, q, side=min(max(side, 64), 4000))
        ok, b = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return Response(b.tobytes(), media_type="image/jpeg")

    # ---- v12.02: всё рабочее для внешней обработки (Claude, Colab): карточки, исходные фото, выпрямленные, сетка, поле, части.
    # Только чтение по ключу. Пачками (zip) и «что изменилось с …» (manifest?since=), чтобы докачивать только новое.
    OPEN_KINDS = ("raw", "rect", "mesh", "field", "parts")

    def _open_files(rid, r, kind, build=False):
        """→ [(имя в архиве, путь)] файлов вида kind; build=False — только уже готовые (пачкой ничего не пересчитываем)"""
        out, M = [], lambda *a: os.path.join(D_MESH, *a)
        if kind == "raw":
            p = img_path(rid)
            if p: out.append((f"raw/{rid}.jpg", p))
        elif kind == "rect":
            p = rect_path(rid, r, build=build)
            if p: out.append((f"rect/{rid}.jpg", p))
        elif kind == "mesh":
            if mesh_info(rid, r, build=build) and os.path.exists(M(rid + ".jpg")):
                out += [(f"mesh/{rid}.jpg", M(rid + ".jpg")), (f"mesh/{rid}.json", M(rid + ".json"))]
        elif kind == "field":
            p = mesh_field_img(rid, r) if build else (M(rid + ".f.jpg") if os.path.exists(M(rid + ".f.jpg")) else None)
            if p: out.append((f"field/{rid}.jpg", p))
        elif kind == "parts":
            if build: rug_parts(rid, r)
            for k in ("field", "top", "bot", "left", "right"):
                p = M("%s.p.%s.jpg" % (rid, k))
                if os.path.exists(p): out.append((f"parts/{rid}.{k}.jpg", p))
            if out and os.path.exists(M(rid + ".p.json")): out.append((f"parts/{rid}.json", M(rid + ".p.json")))
        return out

    def _open_ids(q):
        """ids=a,b — эти; иначе все карточки (live=1 — без скрытых, дублей и разрезанных), since — изменённые не раньше (unix-время)"""
        if q.get("ids"): return [os.path.basename(x.strip()) for x in q["ids"].split(",") if x.strip()]
        since = int(float(q.get("since") or 0)); live = q.get("live") in ("1", "true"); out = []
        for f in sorted(os.listdir(D_RUGS)):
            if not f.endswith(".json"): continue
            r = load(f[:-5])
            if not r or (r.get("updated") or 0) < since: continue
            if live and (r.get("hidden") or r.get("dup_of") or r.get("split_into")): continue
            out.append(r["id"])
        return out

    @app.get("/api/open/manifest")
    def open_manifest(request: Request):
        """по каждой карточке: когда менялась, есть ли углы, какие картинки уже готовы на сервере (и когда изменены)"""
        q = _open_q(request); rows = []
        def mt(p): return int(os.path.getmtime(p)) if p and os.path.exists(p) else 0
        for rid in _open_ids(q):
            r = load(rid)
            if not r: continue
            L = r.get("layout") or {}
            rows.append({"id": rid, "updated": r.get("updated") or 0, "hidden": bool(r.get("hidden")), "dup_of": r.get("dup_of") or "",
                         "frame": r.get("frame") or "", "quad_status": L.get("quad_status") or "", "edge": r.get("edge") or {},
                         "field": bool((L.get("field") or {}).get("curves")),
                         "t": {"raw": mt(img_path(rid)), "rect": mt(os.path.join(D_RECT, rid + ".jpg")), "mesh": mt(os.path.join(D_MESH, rid + ".jpg")),
                               "field": mt(os.path.join(D_MESH, rid + ".f.jpg")), "parts": mt(os.path.join(D_MESH, rid + ".p.json"))}})
        return {"now": int(time.time()), "total": len(rows), "rugs": rows}

    @app.get("/api/open/card/{rid}.json")
    def open_card(rid: str):
        r = load(os.path.basename(rid))
        return r if r else JSONResponse({"error": "нет такого ковра"}, 404)

    @app.get("/api/open/cards.zip")
    def open_cards_zip(request: Request):
        """карточки целиком (как data/rugs/<id>.json) + micro.jsonl (ответы /m)"""
        import zipfile
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for rid in _open_ids(_open_q(request)):
                p = os.path.join(D_RUGS, rid + ".json")
                if os.path.exists(p): z.write(p, f"rugs/{rid}.json")
            mj = os.path.join(DATA, "micro.jsonl")
            if os.path.exists(mj): z.write(mj, "micro.jsonl")
        return Response(buf.getvalue(), media_type="application/zip", headers={"Content-Disposition": 'attachment; filename="cards.zip"'})

    @app.get("/api/open/file/{kind}/{rid}.jpg")
    def open_file(kind: str, rid: str):
        """одна картинка: raw (исходное фото), rect (по 4 углам), mesh (ровные края), field (+ выровненное поле); при надобности строится"""
        rid = os.path.basename(rid); r = load(rid)
        if kind not in OPEN_KINDS[:4] or not r: return JSONResponse({"error": "kind: raw, rect, mesh, field; или нет такого ковра"}, 404)
        f = [x for x in _open_files(rid, r, kind, build=True) if x[0].endswith(".jpg")]
        return FileResponse(f[0][1]) if f else JSONResponse({"error": "нет картинки (нет фото, углов или линии поля)"}, 404)

    @app.get("/api/open/part/{rid}/{part}.jpg")
    def open_part(rid: str, part: str):
        rid = os.path.basename(rid); r = load(rid)
        f = dict(_open_files(rid, r, "parts", build=True)) if r else {}
        p = f.get(f"parts/{rid}.{part}.jpg")
        return FileResponse(p) if p else JSONResponse({"error": "нет частей (нужны углы и линия поля)"}, 404)

    @app.get("/api/open/files.zip")
    def open_files_zip(request: Request, offset: int = 0, limit: int = 200):
        """пачка готовых файлов: kind=raw,rect,mesh,field,parts (через запятую); ids / since / live — как в manifest; до 500 ковров за раз.
        Без сжатия (jpg и так сжат), собирается во временный файл, чтобы не держать сотни МБ в памяти."""
        import zipfile, tempfile
        from starlette.background import BackgroundTask
        q = _open_q(request); kinds = [k for k in (q.get("kind") or "raw").split(",") if k in OPEN_KINDS] or ["raw"]
        ids = _open_ids(q); part = ids[max(0, offset):max(0, offset) + max(1, min(int(limit), 500))]
        fd, tmp = tempfile.mkstemp(suffix=".zip", dir=DATA); os.close(fd); n = 0
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
            for rid in part:
                r = load(rid)
                if not r: continue
                for name, p in (x for k in kinds for x in _open_files(rid, r, k)):
                    try: z.write(p, name); n += 1
                    except OSError: pass
            z.writestr("index.json", json.dumps({"total_ids": len(ids), "offset": offset, "ids": part, "kinds": kinds, "files": n}))
        return FileResponse(tmp, media_type="application/zip", filename="files.zip", background=BackgroundTask(lambda: os.path.exists(tmp) and os.remove(tmp)))

    # ---- v11.96: один ковёр = группа снимков (связи «тот же» напрямую; как плитка каталога). Обложка, исключить снимок, перенести в другой ковёр.
    GROUP_MAX = 60

    def rug_group(rid):
        """id всех снимков этого ковра (включая rid): обход по same_link"""
        seen, st = {rid}, [rid]
        while st and len(seen) < GROUP_MAX:
            r = load(st.pop())
            if not r: continue
            for o in same_link(r):
                if o not in seen:
                    ro = load(o)
                    if ro and not ro.get("dup_of") and not ro.get("hidden"): seen.add(o); st.append(o)
        return seen

    def _unfill(a, b):
        """поля паспорта, которые a взял у b (from_twin) и не менял, — снять"""
        if not a or not b: return False
        ft = a.get("from_twin") or {}; ch = False
        for k, src in list(ft.items()):
            if src == b["id"]:
                if a.get(k) == b.get(k): a[k] = ""
                ft.pop(k); ch = True
        return ch

    def group_out(rid, who):
        """убрать снимок из его ковра: «другой ковёр» со всеми снимками группы, снять взятые друг у друга поля и обложку"""
        G = rug_group(rid) - {rid}
        for o in G: same_set(rid, o, False, False, who)
        with _lock:
            r = load(rid)
            for o in G:
                ro = load(o)
                if _unfill(r, ro): pass
                if ro and _unfill(ro, r): save(ro)
            if r:
                r.pop("cover", None); save(r)
        _dcl["t"] = 0
        return sorted(G)

    @app.post("/api/rugs/{rid}/group")
    async def api_rug_group(rid: str, request: Request):
        """v11.96: act=cover — обложка ковра; out — не этот ковёр; move — перенести в ковёр to (тот же ковёр, что снимок to)"""
        b = await request.json(); act = b.get("act"); me = user(request)
        if not load(rid): return JSONResponse({"error": "нет такого снимка"}, 404)
        if act == "cover":
            with _lock:
                for o in rug_group(rid):
                    r = load(o)
                    if not r: continue
                    if o == rid: r["cover"] = True
                    elif r.get("cover"): r.pop("cover")
                    else: continue
                    save(r)
            _dcl["t"] = 0
        elif act == "out":
            if len(rug_group(rid)) < 2: return JSONResponse({"error": "этот снимок и так один"}, 400)
            group_out(rid, f"{me} · исключён из ковра")
        elif act == "move":
            to = os.path.basename(str(b.get("to") or ""))
            if not to or to == rid or not load(to): return JSONResponse({"error": "не выбран ковёр, куда переносить"}, 400)
            if to in rug_group(rid): return JSONResponse({"error": "это уже тот же ковёр"}, 400)
            group_out(rid, f"{me} · перенесён в другой ковёр")
            same_set(rid, to, True, False, f"{me} · перенесён")
        else: return JSONResponse({"error": "act: cover / out / move"}, 400)
        return api_rug(rid)

    @app.post("/api/rugs/{rid}/same")
    async def api_rug_same(rid: str, request: Request):
        """Подтвердить / отклонить «это тот же ковёр» (отметка ставится у обоих)."""
        b = await request.json()
        filled = same_set(rid, b.get("other"), b.get("ok"), bool(b.get("similar")), user(request))
        out = api_rug(rid); out["filled"] = filled
        return out

    @app.post("/api/rugs_bulk_set")
    def api_rugs_bulk_set(body: dict = Body(...)):
        """v11.22: пачкой отметить фото: fragment=true/false/null"""
        n = 0
        with _lock:
            for rid in body.get("ids") or []:
                r = load(rid)
                if not r: continue
                if "fragment" in body: r["fragment"] = None if body["fragment"] is None else bool(body["fragment"])
                r["updated"] = int(time.time()); save(r); n += 1
        return {"ok": True, "n": n}

    @app.post("/api/rugs_same_bulk")
    def api_rugs_same_bulk(request: Request, body: dict = Body(...)):
        """v11.21: много пар сразу: pairs=[[a,b],…], ok=true (тот же ковёр) / false (разные) / null (снять ответ)"""
        ok = body.get("ok"); who = user(request); n = 0; P = {}
        for a_, b_ in (body.get("pairs") or [])[:5000]:
            if a_ and b_ and a_ != b_: P.setdefault(a_, set()).add(b_); P.setdefault(b_, set()).add(a_)
        with _lock:
            for rid, others in P.items():
                r = load(rid)
                if not r: continue
                have = {x.get("id") for x in r.get("same") or []}
                for o in others:
                    if ok is not None and o not in have: r.setdefault("same", []).append({"id": o, "score": 0})
                    so = r.setdefault("same_ok", {})
                    if ok is None: so.pop(o, None)
                    else: so[o] = {"ok": bool(ok), "by": who, "at": int(time.time()), **({"bulk": len(P)} if len(P) > 4 else {})}   # v12.29: пачка — не в калибровку порога
                    n += 1
                save(r)
        _dcl["t"] = 0
        return {"ok": True, "n": n // 2}

    # ---------------- словарь ----------------
    @app.get("/api/dict")
    def api_dict(q: str = "", type: str = "", limit: int = 40):
        ql = fold(q); figs = figures_by_concept(); out = []
        for d in DICT:
            if type and d["type"] != type: continue
            f = FOLD[d["id"]]
            if ql and ql not in f: continue
            rank = 0 if not ql else (0 if fold(d["az"]).startswith(ql) or fold(d["ru"]).startswith(ql) else (1 if (" | " + ql) in (" | " + f) or (" " + ql) in f else 2))
            out.append((rank, -len(figs.get(d["id"], [])), {**{k: d[k] for k in ("id", "type", "az", "ru", "tr", "role", "schools")}, "schemes": len(figs.get(d["id"], []))}))
        out.sort(key=lambda t: (t[0], t[1]))
        return [t[2] for t in out[:limit]]

    @app.get("/api/scheme_classes")
    def api_scheme_classes():
        """T-038 п.2: смысловые классы (рубрикация) и класс каждой схемы — для фильтра в «Узорах»."""
        return SC.payload(figures_by_concept())

    sf_cache = {}      # файл → ((mtime, size), фасеты)
    sf_lock = threading.Lock()

    @app.get("/api/scheme_facets")
    def api_scheme_facets():
        """T-038: размер / пропорции / силуэт / заливка / симметрия каждой схемы по её матрице (scheme_facets.py)."""
        by = {}
        with sf_lock:
            for f in os.listdir(D_WORK):
                if not f.endswith(".json"): continue
                p = os.path.join(D_WORK, f)
                try: st = os.stat(p); sig = (st.st_mtime_ns, st.st_size)
                except OSError: continue
                c = sf_cache.get(f)
                if not c or c[0] != sig:
                    try:
                        with open(p, encoding="utf-8") as fh: w = json.load(fh)
                        m = w.get("matrix") or {}
                        fc = SF.classify(m["rows"], m.get("w"), m.get("h")) if m.get("rows") and w.get("kind") not in ("photo", "junk") else None
                    except Exception: fc = None
                    c = sf_cache[f] = (sig, fc)
                if c[1]: by[f[:-5]] = c[1]
        return SF.payload(by)

    SHX = SSH.Index(D_WORK)

    @app.get("/api/scheme_shapes")
    def api_scheme_shapes():
        """T-039 п.3: форма каждой схемы по её матрице — подклассы геометрии (ромб, квадрат, круг, звезда, крест, медальон, треугольник, полоса)."""
        return SHX.shapes()

    @app.get("/api/scheme_similar/{fid}")
    def api_scheme_similar(fid: str, k: int = 25):
        """T-038 п.3 / T-039 п.5: схемы, похожие на эту (силуэт и обводка с учётом поворотов и зеркала, пропорции, размер в узлах, общий класс)."""
        cls = SC.by_figure(figures_by_concept())
        items, ok = SHX.similar(fid, max(1, min(40, k)), cls)
        if not ok: return JSONResponse({"error": "нет такой схемы"}, 404)
        shp = SHX.shape.get(fid)
        return {"id": fid, "shape": shp, "dino": fid in SHX.dino, "items": [{"id": i, "s": s, "shape": SHX.shape.get(i), "cls": cls.get(i, [])} for i, s in items]}

    @app.get("/api/dict/{cid}")
    def api_dict_one(cid: str):
        d = BYID.get(cid)
        if not d: return JSONResponse({"error": "нет такого"}, 404)
        rugs = []
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            r = load(f[:-5]) or {}
            n = sum(1 for m in r.get("marks", []) if m.get("motif") == cid and m.get("status") != "rejected")
            if n: rugs.append({"id": r["id"], "title": r.get("title") or r["id"], "n": n})
        figs = figures_by_concept(); v = figcache["vote"].get(cid, {})
        return {**d, "figures": figs.get(cid, []), "rugs": rugs, "expected": figcache["exp"].get(cid, []),
                "school_vote": max(v, key=v.get) if v else ""}

    # ---------------- ковры ----------------
    _sum = {}

    @app.get("/api/jobs/{jid}")
    def api_job(jid: str):
        J = JOBS.get(jid)
        if not J: return JSONResponse({"error": "задача потеряна (сервер перезапускался?) — повторите поиск"}, 404)
        if not J["done"]: return {"pending": jid}
        JOBS.pop(jid, None)
        if J["err"]: return JSONResponse({"error": J["err"]}, 500)
        return J["res"]

    @app.get("/api/heavy")
    def api_heavy():
        now = int(time.time())
        elapsed = max(0, now - int(heavy_q.get("since") or 0)) if (heavy_q.get("run") and heavy_q.get("since")) else 0
        ui_elapsed = max(0, now - int(heavy_q.get("ui_since") or 0)) if (heavy_q.get("ui_run") and heavy_q.get("ui_since")) else 0
        bg_tasks = []
        try:
            st_ms = MS.status()
            if st_ms and st_ms.get("running"):
                dn, tot = int(st_ms.get("done") or 0), int(st_ms.get("total") or 0)
                rem = max(0, tot - dn)
                eta = rem if rem > 0 else None
                bg_tasks.append({"name": f"индекс узоров ({st_ms.get('stage') or ''})".strip(), "done": dn, "total": tot, "eta_s": eta})
        except Exception:
            pass
        try:
            if dchk.get("running"):
                dn, tot = int(dchk.get("done") or 0), int(dchk.get("total") or 0)
                rem = max(0, tot - dn)
                bg_tasks.append({"name": "проверка склеек", "done": dn, "total": tot, "eta_s": rem * 2 if rem > 0 else None})
        except Exception:
            pass
        try:
            if ET.state.get("running"):
                el_d, el_t = int(ET.state.get("done") or 0), int(ET.state.get("total") or 0)
                r_d, r_t = int(ET.state.get("rug_done") or 0), int(ET.state.get("rug_total") or 0)
                stg = ET.state.get("stage") or "эталоны: поиск"
                lbl = f"{stg} ({r_d}/{r_t} ковров)" if r_t > 0 else stg
                bg_tasks.append({
                    "id": "etalon",
                    "name": lbl,
                    "done": el_d,
                    "total": el_t,
                    "eta_s": int(ET.state.get("eta_s") or 0) or None,
                    "stop_url": "/api/etalon/stop",
                    "stopping": bool(ET.state.get("stop")),
                })
        except Exception:
            pass
        try:
            if _tone.get("run"):
                bg_tasks.append({"name": "оценка цвет/чб фото"})
        except Exception:
            pass
        try:
            if _xu.get("run"):
                bg_tasks.append({"name": "индекс форм элементов"})
        except Exception:
            pass
        return {**heavy_q, "elapsed_s": elapsed, "ui_elapsed_s": ui_elapsed, "bg_tasks": bg_tasks}
    app.state.heavy_status = api_heavy

    @app.get("/api/rugs")
    def api_rugs():
        """v11.8: сводка каждого ковра кэшируется по времени изменения файла — 4000 файлов не перечитываются на каждый запрос"""
        out = []; full = {}; seen = set()
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            rid = f[:-5]; seen.add(rid)
            try: st = os.stat(os.path.join(D_RUGS, f)); k = (st.st_mtime_ns, st.st_size)
            except OSError: continue
            c = _sum.get(rid)
            if not c or c[0] != k:
                r = load(rid)
                if not r: continue
                c = _sum[rid] = (k, None if r.get("dup_of") else summary(r), {"composition": r.get("composition"), "title": r.get("title"), "same": r.get("same"),
                                  "same_ok": r.get("same_ok"), "cat": {x: (r.get("cat") or {}).get(x) for x in ("names", "composition_name")}, "id": rid, "updated": r.get("updated", 0),
                                  "museum": r.get("museum", ""), "inv": r.get("inv", ""), "school": r.get("school", "")})
            if c[1]: out.append(dict(c[1])); full[rid] = c[2]
        for rid in [x for x in _sum if x not in seen]: _sum.pop(rid, None)
        for sm in out: sm["q"] = photo_q(sm)                    # v11.22: качество фото — не в кэше сводки (кэш отпечатков обновляется отдельно)
        pop = {}
        for sm in out:
            if sm["composition"] in BYID: pop[sm["composition"]] = pop.get(sm["composition"], 0) + 1
        if pop != CPOP: CPOP.clear(); CPOP.update(pop); _cg.clear()      # v11.85: частота типов — для выбора между q/g-двойниками словаря
        nsch = 0
        for sm in out:                                          # v11.5: предположение типа ковра
            g = None
            if sm["composition"] not in BYID:
                g = comp_guess(full[sm["id"]], {i: {"composition": full[i].get("composition"), "title": full[i].get("title")} for i in sm["same_ids"] if i in full})
                if g: sm["comp_sug"] = g["id"]; sm["comp_sug_kind"] = g["kind"]
            elif not sm["school"] and comp_school(sm["composition"]): sm["sch_by_type"] = comp_school(sm["composition"]); nsch += 1
            sm.update(disp_name(full[sm["id"]], g))             # v11.85: название = тип ковра + музей/книга
        out.sort(key=lambda s: (s["status"] == "done", -s["updated"]))
        try: figures_by_concept(); elx = {k: len(v) for k, v in figcache["exp"].items() if v}
        except Exception: elx = {}
        return {"rugs": out, "import": imp, "zones": ZONES, "schools": SCHOOLS, "school_group": SCHOOL_GROUP, "school_groups": SCHOOL_GROUPS, "school_coarse": COARSE, "elx": elx, "sch_by_type": nsch}

    @app.get("/api/rugs/{rid}")
    def api_rug(rid: str):
        r = load(rid)
        if not r: return JSONResponse({"error": "нет такого ковра"}, 404)
        for m in r.get("marks", []):
            d = BYID.get(m.get("motif") or "")
            m["_motif"] = {"az": d["az"], "ru": d["ru"], "tr": d["tr"]} if d else None
        c = BYID.get(r.get("composition") or "")
        r["_composition"] = {"az": c["az"], "ru": c["ru"], "school": comp_school(c["id"])} if c else None
        g = comp_guess(r)
        if g: g["az"], g["ru"] = BYID[g["id"]]["az"], BYID[g["id"]]["ru"]; r["comp_suggest"] = g
        r["_nm"] = disp_name(r, g)
        r["_ks"] = KS.scale_status(r)                                                                    # T-038
        if not r.get("school") and not r.get("school_suggest") and not r.get("school_sim_no"):             # v11.88: школа у «очень похожих» ковров — подсказка (не сохраняется, пока не принята)
            sv = {}
            for o, v in (r.get("same_ok") or {}).items():
                if v and v.get("similar"):
                    so = (load(o) or {}).get("school")
                    if so: sv.setdefault(so, []).append(o)
            if sv:
                best = max(sv, key=lambda k: len(sv[k]))
                if len(sv) == 1 or len(sv[best]) > sum(len(x) for x in sv.values()) / 2:
                    r["school_suggest"] = {"school": best, "why": f"у {len(sv[best])} очень похож{'его' if len(sv[best]) == 1 else 'их'} ковр{'а' if len(sv[best]) == 1 else 'ов'}"}
        r["same"] = [x for x in r.get("same") or [] if not (load(x.get("id") or "") or {}).get("dup_of")]
        for x in r.get("same") or []:
            o = load(x["id"]) or {}
            x.update(title=o.get("title") or x["id"], src=(o.get("cat") or {}).get("src", ""), school=o.get("school", ""), museum=o.get("museum", ""),
                     ok=(r.get("same_ok") or {}).get(x["id"]), chk=(r.get("same_chk") or {}).get(x["id"]), n=len([m for m in o.get("marks", []) if m.get("status") != "rejected"]),
                     wh=img_size(x["id"], o))
        r["wh"] = img_size(rid, r)
        o, w = obj_guess(r); r["_obj"] = {"k": o, "why": w, "set": bool(r.get("obj"))}
        G = rug_group(rid); r["group"] = []                                     # v11.96: все снимки этого ковра
        r["versions"] = versions(rid, G)                                        # v11.97
        for i in G:
            g = r if i == rid else (load(i) or {})
            L = g.get("layout") or {}
            r["group"].append({"id": i, "title": g.get("title") or i, "src": (g.get("cat") or {}).get("src", ""), "wh": img_size(i, g), "cover": bool(g.get("cover")),
                               "quad": (L.get("quad_status") or "") if L.get("quad") else "", "n": len([m for m in g.get("marks", []) if m.get("status") != "rejected"]),
                               "frame": g.get("frame", ""), "school": g.get("school", ""), "museum": g.get("museum", ""), "inv": g.get("inv", "")})
        return r

    @app.post("/api/rugs/{rid}")
    async def api_rug_save(rid: str, request: Request):
        b = await request.json(); who = user(request); now = int(time.time())
        with _lock:
            r = load(rid)
            if not r: return JSONResponse({"error": "нет такого ковра"}, 404)
            try: rot0 = rug_rot(r)                                               # v12.57: поворот не должен меняться от первой рамки
            except Exception: rot0 = None
            for k in ("title", "museum", "inv", "url", "license", "place", "date", "school", "composition", "technique", "size", "notes", "status"):
                if k in b:
                    v = str(b[k] or "")[:2000]
                    if k in CLAIM_F and v != (r.get(k) or ""):                    # v11.97: прежнее значение — в историю, новое — «человек»
                        hist_push(r, k, who, now); r[k + "_by"] = who; r.get("from_twin", {}).pop(k, None)
                    r[k] = v
            if "composition" in b and r.get("composition") and r.get("composition") not in BYID: r["composition"] = comp_id(r["composition"]) or r["composition"]
            if school_by_type(r): r["updated_by"] = who                     # v11.85: пустая школа ← школа типа
            if b.get("school_suggest") is None and "school_suggest" in b: r.pop("school_suggest", None); r["school_sim_no"] = 1   # v11.88: подсказку по похожим больше не показывать
            old_quad_t147 = ((r.get("layout") or {}).get("quad") or None)
            if "layout" in b:
                old_l = r.get("layout") or {}; new_l = b["layout"] if isinstance(b["layout"], dict) else None
                if new_l is not None:                                            # T-039: граница поля ставится отдельным запросом (/m, Студия) — старая копия layout в редакторе её не стирает
                    for k in ("field", "mesh_bad"):
                        if k in old_l and k not in new_l: new_l[k] = old_l[k]
                r["layout"] = new_l
            if b.get("multi_no"): r["multi"] = []                     # «это один ковёр, не делить»
            if "obj" in b: r["obj"] = b["obj"] if b["obj"] in OBJ else ""            # v11.6: вид изделия (человек)
            if "hidden" in b: r["hidden"] = str(b["hidden"] or "")[:200]            # v11.6: скрыт из каталога (причина)
            if "fragment" in b: r["fragment"] = None if b["fragment"] is None else bool(b["fragment"])   # v11.22: фрагмент / остаток ковра (человек)
            if b.get("frame") in ("whole", "cropped", "fragment", "not_rug", "unsure", ""): r["frame"] = b["frame"]   # v11.34: вид кадра (этап 0)
            if b.get("tri") in ("auto", "hand", "review", ""): r["tri"] = b["tri"]
            if "control" in b: r["control"] = bool(b["control"])                    # v11.30: в контрольном наборе (мерило разбора)
            if "edge_fix" in b:                                                     # T-102: правка кривых краёв через узлы из Студии
                if b["edge_fix"] is None: r.pop("edge_fix", None)
                else:
                    fix = _ef_clean(b["edge_fix"])
                    if not fix: return JSONResponse({"error": "edge_fix?"}, status_code=400)
                    r["edge_fix"] = {**fix, "by": who, "t": now, "rot": rug_rot(r)}
            if isinstance(b.get("edge_flags"), dict):                               # v12.80: галочки краёв из Студии — как с карточки /m
                E = r.setdefault("edge", {})
                for k in ("wavy", "skew", "damaged"):
                    if k not in b["edge_flags"]: continue
                    us = set(E.get(k) or []); (us.add if b["edge_flags"][k] else us.discard)(who)
                    if us: E[k] = sorted(us)
                    else: E.pop(k, None)
                if not E: r.pop("edge", None)
            if "eltest" in b: r["eltest"] = bool(b["eltest"])                       # v11.63: тест сетей элементов — на ковре отмечены ВСЕ повторы всех элементов
            if "marks" in b:
                old = {m["id"]: m for m in r.get("marks", [])}; marks = []
                for m in b["marks"]:
                    try: box = [max(0.0, min(1.0, float(v))) for v in m["box"]][:4]
                    except Exception: continue
                    if len(box) != 4 or box[2] < 0.003 or box[3] < 0.003: continue
                    mid = str(m.get("id") or f"m{now}{len(marks)}")
                    keep = {k: m.get(k) for k in ("zone", "motif", "motif_text", "scheme", "group", "certainty", "status", "note", "angle", "flip", "machine", "score", "xfer", "variant")}
                    keep = {k: ("" if v is None else v) for k, v in keep.items()}
                    if keep["zone"] not in ZONES: keep["zone"] = "other"
                    if keep["status"] not in STATUSES: keep["status"] = "proposed"
                    keep["angle"] = int(keep["angle"] or 0) % 360 if str(keep["angle"] or 0).lstrip("-").isdigit() else 0
                    keep["flip"] = 1 if keep["flip"] else 0
                    keep["partial"] = 1 if m.get("partial") else 0      # v13.01: узор виден не полностью (обрезан краем кадра, часто в каймах)
                    _v_raw = keep["variant"]
                    _v_toks = {str(x).strip() for x in _v_raw} if isinstance(_v_raw, (list, tuple, set)) else {t.strip() for t in re.split(r"[,+\s;]+", str(_v_raw or "")) if t.strip()}
                    keep["variant"] = ",".join(k for k in ("color", "outline", "detail", "proportion", "custom") if k in _v_toks)
                    if keep["motif"] and keep["motif"] not in BYID: keep["motif_text"] = keep["motif_text"] or keep["motif"]; keep["motif"] = ""
                    o = old.get(mid, {})
                    try: poly = [[round(max(0.0, min(1.0, float(p[0]))), 5), round(max(0.0, min(1.0, float(p[1]))), 5)] for p in (m.get("poly") or [])[:600]]
                    except Exception: poly = []
                    if len(poly) >= 3: keep["poly"] = poly          # v11.28: контур SAM
                    rc_in = m.get("recolor")
                    if isinstance(rc_in, dict) and isinstance(rc_in.get("rows"), list) and isinstance(rc_in.get("palette"), list):
                        keep["recolor"] = {"palette": [str(c) for c in rc_in["palette"]], "rows": [str(rw) for rw in rc_in["rows"]]}
                    elif isinstance(o.get("recolor"), dict):
                        keep["recolor"] = o["recolor"]
                    sv_in = str(m["scheme_variant"] if "scheme_variant" in m else (o.get("scheme_variant") or "")).strip()
                    if sv_in:
                        keep["scheme_variant"] = sv_in
                    nm = {"id": mid, "box": [round(v, 5) for v in box], **keep,
                          "by": o.get("by") or (("машина → " + who) if keep.get("machine") else who), "at": o.get("at") or now,
                          "confirmed_by": o.get("confirmed_by", ""), "confirmed_at": o.get("confirmed_at", 0)}
                    for f in ("box0", "refined", "sam", "rect_box", "quad_sig", "coord_space"):       # служебные поля машины — студия их не присылает
                        if f in m: nm[f] = m[f]
                        elif f in o: nm[f] = o[f]
                    changed = not o or any(o.get(k) != nm.get(k) for k in ("box", "zone", "motif", "motif_text", "scheme", "scheme_variant", "group", "variant"))
                    if changed and o: nm["edited_by"], nm["edited_at"] = who, now
                    if nm["status"] in ("confirmed", "rejected") and (o.get("status") != nm["status"] or changed):
                        nm["confirmed_by"], nm["confirmed_at"] = who, now
                    if nm["status"] == "proposed": nm["confirmed_by"], nm["confirmed_at"] = "", 0
                    marks.append(nm)
                r["marks"] = marks
            try:
                import rug_rect as _rr_t147
                _cur_l = r.get("layout") or {}
                _cur_q = _cur_l.get("quad")
                if isinstance(_cur_q, list) and len(_cur_q) == 4 and r.get("marks"):
                    _rr_t147.sync_marks_rect_boxes(r["marks"], _cur_q, old_quad=old_quad_t147)
            except Exception:
                pass
            try:
                L = r.get("layout")
                if rot0 is not None and isinstance(L, dict) and "rot" not in L and rug_rot(r) != rot0: L["rot"] = rot0; L["rot_by"] = "auto"
            except Exception: pass
            r["updated"], r["updated_by"] = now, who
            save(r)
        if "marks" in b: _ty["t"] = 0          # элементы/эталоны пересчитаются по свежей разметке
        return api_rug(rid)

    @app.delete("/api/rugs/{rid}")
    def api_rug_del(rid: str):
        rid_b = os.path.basename(str(rid))
        for p in (os.path.join(D_RUGS, rid_b + ".json"), os.path.join(D_IMG, rid_b + ".jpg"), os.path.join(D_TH, rid_b + ".jpg")):
            if os.path.exists(p): os.remove(p)
        with _rug_cache_lock: _rug_cache.pop(rid_b, None)
        _invalidate_mission_cache()
        return {"ok": True}

    @app.post("/api/rugs_upload")
    async def api_rugs_upload(request: Request, files: list[UploadFile] = File(...)):
        made = []
        for f in files:
            name = os.path.basename(f.filename or "фото")
            if os.path.splitext(name)[1].lower() not in (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"): continue
            rid = new_id(os.path.splitext(name)[0])
            try: w, h = store_image(rid, await f.read())
            except Exception: continue
            save(blank(rid, title=os.path.splitext(name)[0], source="загрузка: " + user(request), w=w, h=h)); made.append(rid)
        return {"made": made}

    @app.post("/api/rugs_import")
    async def api_rugs_import(request: Request):
        """Каталог (catalog.json из museum_open_colab / museum_photos): [{id, title, museum, inv, place, date, url, img, license}] — фото качает сервер."""
        items = await request.json()
        if isinstance(items, dict): items = items.get("items") or []
        have = set()
        for f in os.listdir(D_RUGS):
            if f.endswith(".json"): have.add((load(f[:-5]) or {}).get("src_id"))
        todo = [it for it in items if isinstance(it, dict) and it.get("img") and it.get("id") not in have]
        if imp["running"]: return JSONResponse({"error": "импорт уже идёт"}, 409)
        who = user(request)

        def run():
            imp.update(running=True, done=0, total=len(todo), errors=0, last="")
            for it in todo:
                try:
                    req = urllib.request.Request(it["img"], headers={"User-Agent": "CarpetDNA-CPS/1.0 (research catalogue)"})
                    data = urllib.request.urlopen(req, timeout=60).read()
                    rid = new_id(it.get("id") or it.get("title") or "rug")
                    w, h = store_image(rid, data)
                    r = blank(rid, title=it.get("title") or "", museum=it.get("museum") or "", inv=it.get("inv") or "", url=it.get("url") or "",
                              license=it.get("license") or "", place=it.get("place") or "", date=it.get("date") or "", source="импорт: " + who, w=w, h=h)
                    r["src_id"] = it.get("id"); r["img_url"] = it["img"]
                    sc, why = school_guess(it.get("title"), it.get("place"), it.get("type"))
                    if sc: r["school_suggest"] = {"school": sc, "why": f"слово «{why}» в подписи музея"}
                    save(r); imp["last"] = r["title"]
                except Exception as e:
                    imp["errors"] += 1; imp["last"] = f"ошибка: {it.get('id')}: {str(e)[:80]}"
                imp["done"] += 1
            imp["running"] = False
        threading.Thread(target=run, daemon=True).start()
        return {"started": len(todo), "skipped": len(items) - len(todo)}

    # ---- v11.24: эталоны и детектор по образцам (etalon.py) ----
    import etalon as ET

    def et_names():
        return {d["id"]: d["az"] for d in DICT}

    # ---- v11.28: SAM — контур элемента целиком (sam_seg) ----
    import sam_seg
    sam_seg.configure(DATA)

    def _sam_prefetch():
        try:
            if sam_seg.available(): sam_seg._weights()
        except Exception as e: print("sam: веса не скачались:", e)
    threading.Thread(target=_sam_prefetch, daemon=True).start()

    def sam_fix(rid, ms):
        """рамки машинных находок → контур SAM (рамка по контуру + poly). Без torch/весов — молча оставляет как есть"""
        if not ms or not sam_seg.available(): return 0
        img = et_img(rid)
        if img is None: return 0
        n = 0
        for m in ms:
            m.setdefault("box0", list(m["box"]))
            try: c = sam_seg.refine_box(rid, img, m["box0"])
            except Exception as e:
                print("sam:", e); return n
            m["refined"] = 4
            if c: m["box"], m["poly"] = c["box"], c["poly"]; m["sam"] = c["score"]; n += 1
            else: m["box"] = list(m["box0"]); m.pop("poly", None); m.pop("sam", None)      # SAM ушёл в фон — оставить рамку детектора
        return n

    def _cover(a, b):
        ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
        return ix * iy / max(1e-9, min(a[2] * a[3], b[2] * b[3]))

    def et_add(rid, ms):
        sam_fix(rid, ms)
        with _lock:
            r = load(rid)
            if not r: return 0
            have = r.get("marks") or []; n = 0
            for m in ms:
                k = ET.key_of(m)
                # тот же элемент: перекрытие считаем от меньшей рамки (маленькая внутри большой — тоже повтор)
                if any((_cover(m["box"], x["box"]) > 0.5 if ET.key_of(x) == k else MS._iou(m["box"], x["box"]) > 0.6) for x in have): continue
                have.append(m); n += 1
            if n: r["marks"] = have; r["updated"] = int(time.time()); save(r); _ty["t"] = 0
            return n

    def et_run(keys=None, on_done=None):
        return ET.run(keys, _all_rugs, et_add, heavy, et_names(), on_done, load_img=et_img, save_eval=et_save_eval)

    _eimg = {}

    def et_img(rid):
        """фото для эталонов (≤1400 px), последние 40 — в памяти: самопроверка обращается к одним и тем же коврам"""
        if rid in _eimg: return _eimg[rid]
        p = img_path(rid); a = read_small(p, 1400) if p else None
        if a is not None and max(a.shape[:2]) > 1400:
            k = 1400 / max(a.shape[:2]); a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        if len(_eimg) > 40: _eimg.pop(next(iter(_eimg)))
        _eimg[rid] = a
        return a

    EVF = os.path.join(DATA, "etalon_eval.json")

    def et_save_eval(key, v):
        try: d = json.load(open(EVF, encoding="utf-8"))
        except Exception: d = {}
        d[key] = v
        json.dump(d, open(EVF, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    app.state.etalon_run = et_run

    @app.get("/api/etalon")
    def api_etalon():
        A = all_rugs_cached(); E = ET.elements(A, et_names())
        try: evd = json.load(open(EVF, encoding="utf-8"))
        except Exception: evd = {}
        try: figures_by_concept(); exp = {k: v for k, v in figcache["exp"].items() if v}
        except Exception: exp = {}
        els = [{"key": e["key"], "name": e["name"], "motif": e["motif"], "scheme": e["scheme"], "npos": len(e["pos"]), "nneg": len(e["neg"]),
                "rugs": len(e["rugs"]), "types": e["types"], "schools": e["schools"], "pending": e["pending"],
                "sample": (lambda p: {"rid": p[0], "box": p[1]})(e["pos"][0]) if e["pos"] else None, "eval": evd.get(e["key"]) or evd.get(e["key"] + "#1"),
                "shapes": [[{"rid": e["pos"][i][0], "box": e["pos"][i][1], "mid": e["pos_m"][i][1], "angle": e["pos_m"][i][2]} for i in c] for c in ET.shapes(e, A)]
                if e["pos"] else []} for e in E.values()]
        els.sort(key=lambda x: (-x["npos"], x["name"]))
        expn = {c: [{"scheme": x["id"], "motif": x.get("motif", ""), "key": ("m:" + x["motif"]) if x.get("motif") else ("s:" + x["id"]),
                     "az": (BYID.get(x.get("motif")) or {}).get("az") or x.get("name") or x["id"]} for x in xs] for c, xs in exp.items()}
        return {"state": ET.state, "elements": els, "exp": expn, "index": MS.status(), "min_pos": ET.MIN_POS}

    @app.post("/api/etalon/run")
    def api_etalon_run(body: dict = Body(default={})):
        if not MS.status().get("indexed"): return JSONResponse({"error": "индекс узоров ещё не построен (События → «Индекс узоров»)"}, 400)
        et_run(body.get("keys") or None)
        return ET.state

    @app.post("/api/etalon/stop")
    def api_etalon_stop():
        return ET.stop()

    @app.post("/api/etalon/refine")
    async def api_etalon_refine(body: dict = Body(default={})):
        """уточнить рамки уже найденных (ждущих проверки) находок: контур SAM (v11.28), без torch — шаблоном по пикселям"""
        use_sam = sam_seg.available() and not body.get("no_sam")
        def work():
            A = _all_rugs(); E = ET.elements(A, et_names()); li = lambda rid: read_small(img_path(rid), 1400) if img_path(rid) else None
            T = {}; n = 0
            for rid, r0 in A.items():
                lim = 4 if use_sam else 3
                todo = [m for m in r0.get("marks") or [] if m.get("status") == "proposed" and str(m.get("note") or "").startswith(ET.NOTE) and (m.get("refined") or 0) < lim]
                if not todo: continue
                upd = {}
                if use_sam:
                    cp = [dict(m) for m in todo]; sam_fix(rid, cp)
                    upd = {m["id"]: m for m in cp}
                else:
                    img = li(rid)
                    if img is None: continue
                    for m in todo:
                        k = ET.key_of(m)
                        if k not in T: T[k] = ET.templates(E[k], li) if k in E else []
                        rf = ET.refine(img, T[k], m["box"]) if T[k] else None
                        upd[m["id"]] = dict(m, refined=3, **({"box": rf[0], "angle": rf[1], "flip": rf[2]} if rf else {}))
                with _lock:
                    r = load(rid)
                    for m in r.get("marks") or []:
                        u = upd.get(m["id"])
                        if not u: continue
                        if u.get("box") != m.get("box"): n += 1
                        for f in ("box", "box0", "angle", "flip", "poly", "sam", "refined"):
                            if f in u: m[f] = u[f]
                        if "poly" not in u: m.pop("poly", None)
                    save(r)
            _ty["t"] = 0
            return {"ok": True, "refined": n}
        return await job_wait(work, "эталоны: контуры находок", ui=False)

    @app.post("/api/etalon/relabel")
    def api_etalon_relabel(request: Request, body: dict = Body(...)):
        """v11.29: образцы другой формы — другой элемент: items=[{rid, mid}], name — новое название (узор словаря по az-названию,
        иначе текстом); scheme_off — снять схему (она от другой фигуры)"""
        who = user(request); name = (body.get("name") or "").strip(); by = {}; n = 0
        if not name: return JSONResponse({"error": "нужно название"}, 400)
        mot = next((k for k, v in et_names().items() if k == name or (v or "").strip().lower() == name.lower()), "")
        for it in body.get("items") or []: by.setdefault(it.get("rid"), set()).add(it.get("mid"))
        with _lock:
            for rid, mids in by.items():
                r = load(rid)
                if not r: continue
                grp = {m.get("group") or m["id"] for m in r.get("marks") or [] if m.get("id") in mids}      # и все повторы этих рамок
                for m in r.get("marks") or []:
                    if m.get("id") not in mids and (m.get("group") or m["id"]) not in grp: continue
                    m["motif"], m["motif_text"] = (mot, "") if mot else ("", name)
                    if body.get("scheme_off"): m["scheme"] = ""
                    m["edited_by"], m["edited_at"] = who, int(time.time()); n += 1
                r["updated"] = int(time.time()); save(r)
        _ty["t"] = 0
        return {"ok": True, "n": n, "motif": mot}

    @app.post("/api/etalon/clear")
    def api_etalon_clear(body: dict = Body(default={})):
        """удалить непроверенные находки детектора (keys — только этих элементов)"""
        keys = set(body.get("keys") or []); n = 0
        with _lock:
            for f in os.listdir(D_RUGS):
                if not f.endswith(".json"): continue
                r = load(f[:-5])
                if not r: continue
                ms = r.get("marks") or []
                kept = [m for m in ms if not (m.get("status") == "proposed" and str(m.get("note") or "").startswith(ET.NOTE) and (not keys or ET.key_of(m) in keys))]
                if len(kept) != len(ms): n += len(ms) - len(kept); r["marks"] = kept; save(r)
        _ty["t"] = 0
        return {"ok": True, "removed": n}

    @app.get("/api/etalon/finds")
    def api_etalon_finds(key: str = "", limit: int = 300):
        """находки детектора, ждущие проверки (машинные рамки «эталон: …»)"""
        out = []
        for rid, r in all_rugs_cached().items():
            if r.get("dup_of"): continue
            for m in r.get("marks") or []:
                if m.get("status") != "proposed" or not str(m.get("note") or "").startswith(ET.NOTE): continue
                if key and ET.key_of(m) != key: continue
                out.append({"rid": rid, "mid": m["id"], "box": m["box"], "score": m.get("score", 0), "key": ET.key_of(m), "name": m["note"][len(ET.NOTE):],
                            "title": (r.get("title") or rid)[:80], "school": r.get("school", ""), "composition": r.get("composition", "")})
        out.sort(key=lambda x: -x["score"])
        return {"finds": out[:limit], "total": len(out)}

    @app.post("/api/marks_status")
    def api_marks_status(request: Request, body: dict = Body(...)):
        """проверка пачкой: items=[{rid, mid, status: confirmed|rejected}]"""
        who = user(request); by = {}; n = 0
        for it in body.get("items") or []:
            if it.get("status") in ("confirmed", "rejected", "proposed"): by.setdefault(it.get("rid"), []).append(it)
        with _lock:
            for rid, its in by.items():
                r = load(rid)
                if not r: continue
                for it in its:
                    m = next((x for x in r.get("marks") or [] if x.get("id") == it.get("mid")), None)
                    if not m: continue
                    m["status"] = it["status"]; m["confirmed_by"] = who if it["status"] == "confirmed" else m.get("confirmed_by", ""); n += 1
                r["updated"] = int(time.time()); save(r)
        _ty["t"] = 0
        return {"ok": True, "n": n}

    # ---- v11.20: словарь знаков кайм по всему каталогу (sign_lib) ----
    import sign_lib
    sign_lib.setup(DATA)
    D_SIGNS = os.path.join(DATA, "signs")

    def signs_todo(all_=False):
        ix = sign_lib.index(); out = []
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            r = load(f[:-5])
            if not r or r.get("dup_of") or r.get("split_into") or r.get("hidden") or obj_guess(r)[0] == "scene": continue
            if not all_ and (ix.get(r["id"]) or {}).get("ver", 0) >= sign_lib.VER: continue
            if img_path(r["id"]): out.append(r["id"])
        return out

    def signs_run(all_=False, on_done=None):
        todo = signs_todo(all_)
        if not todo: return 0
        sign_lib.run(todo, lambda rid: read_small(img_path(rid), 1800), heavy, on_done)
        return len(todo)

    app.state.signs_run = signs_run; app.state.signs_todo = signs_todo

    @app.get("/api/signs")
    def api_signs(min_rugs: int = 1):
        meta = {}
        for f in os.listdir(D_RUGS):
            if f.endswith(".json"):
                r = load(f[:-5])
                if r and not r.get("dup_of") and not r.get("hidden"):
                    meta[r["id"]] = {"title": (r.get("title") or r["id"])[:90], "school": r.get("school", ""), "composition": r.get("composition", ""),
                                     "src": (r.get("cat") or {}).get("src", "")}
        cl = [g for g in sign_lib.clusters(meta) if g["rugs"] >= min_rugs]
        for g in cl:
            for m in g["members"]: m.update(meta.get(m["rid"]) or {})
            sch = {}
            for m in g["members"]: sch[m.get("school") or "-"] = sch.get(m.get("school") or "-", 0) + 1
            g["schools"] = sch
        ix = sign_lib.index()
        return {"state": sign_lib.state, "queue": heavy_q, "rugs_done": len(ix), "rugs_todo": len(signs_todo()), "clusters": cl}

    @app.post("/api/signs/run")
    def api_signs_run(body: dict = Body(default={})):
        n = signs_run(bool(body.get("all")))
        return {"started": n, "state": sign_lib.state}

    @app.get("/signs/tile/{key}.jpg")
    def signs_tile(key: str):
        p = os.path.join(D_SIGNS, "tiles", os.path.basename(key) + ".jpg")
        return FileResponse(p, headers={"Cache-Control": "max-age=600"}) if os.path.exists(p) else Response(status_code=404)

    @app.post("/api/signs/name")
    def api_signs_name(body: dict = Body(...)):
        """назвать группу: name = {motif, motif_text, az} или null (снять)"""
        sign_lib.set_name(body.get("keys") or [], body.get("name"))
        return {"ok": True}

    @app.post("/api/signs/mark")
    def api_signs_mark(request: Request, body: dict = Body(...)):
        """разметить группу на всех её коврах: на каждом — группа рамок по местам повторов (машинные, ждут проверки)"""
        ix = sign_lib.index(); nm = body.get("name") or {}; made = rugs_n = 0; t0 = int(time.time())
        OR = {"l": (0, 0), "r": (0, 1), "t": (90, 0), "b": (270, 0)}
        def ov(p, q):
            ix_ = max(0, min(p[0] + p[2], q[0] + q[2]) - max(p[0], q[0])); iy = max(0, min(p[1] + p[3], q[1] + q[3]) - max(p[1], q[1]))
            return ix_ * iy / max(1e-9, min(p[2] * p[3], q[2] * q[3]))
        with _lock:
            for k in body.get("keys") or []:
                rid, _, i = k.rpartition("__"); r = load(rid)
                b = next((x for x in (ix.get(rid) or {}).get("bands") or [] if str(x["i"]) == i), None)
                if not r or not b: continue
                g = ""; n = 0
                for j, bx in enumerate(b["boxes"]):
                    if any(ov(m["box"], bx) > 0.5 for m in r.get("marks") or []): continue
                    mid = f"m{t0:x}s{i}_{j}"; a, f = OR.get((b.get("box_sides") or ["l"] * len(b["boxes"]))[j], (0, 0)); g = g or mid
                    r.setdefault("marks", []).append({"id": mid, "box": bx, "zone": "border", "motif": nm.get("motif", ""), "motif_text": nm.get("motif_text", ""),
                                                      "scheme": "", "group": g, "certainty": "sure" if b["q"] > 0.6 else "maybe", "status": "proposed",
                                                      "note": "знак каймы (словарь знаков)", "machine": 1, "score": b["q"], "angle": a, "flip": f, "by": "машина"})
                    n += 1
                if n: r["updated"] = t0; save(r); made += n; rugs_n += 1
        return {"ok": True, "marks": made, "rugs": rugs_n}

    @app.post("/api/rugs/{rid}/segment")
    async def api_rug_segment(rid: str, body: dict = Body(default={})):
        """v11.28: контур элемента (SAM). points=[[x,y,1|0],…] и/или box=[x,y,w,h] в долях фото → 3 варианта
        {poly, box, area, score} от меньшего к большему и pick — номер подходящего"""
        if not sam_seg.available(): return JSONResponse({"error": "SAM недоступен: нет torch"}, 400)
        pts = [tuple(p) for p in body.get("points") or []]; box = body.get("box")
        if not pts and not box: return JSONResponse({"error": "нужна точка или рамка"}, 400)
        if not img_path(rid): return JSONResponse({"error": "нет фото"}, 404)
        def work():
            img = et_img(rid)
            if box and body.get("grow"):
                c = sam_seg.refine_box(rid, img, box, max_k=2.5)
                return {"cands": [c] if c else [], "pick": 0}
            cs = sam_seg.segment(rid, img, points=pts or None, box=box)
            if box: pick = cs.index(sam_seg.best_for_box(cs, box)) if cs else 0
            else:      # клик: самый уверенный из вариантов не крупнее трети фото (крупнее — это поле/фон)
                ok = [i for i, c in enumerate(cs) if c["area"] < 0.33] or list(range(len(cs)))
                pick = max(ok, key=lambda i: cs[i]["score"]) if cs else 0
            return {"cands": cs, "pick": pick}
        return await job_wait(work, "контур (SAM)")

    @app.post("/api/rugs/{rid}/friezes")
    async def api_rug_friezes(rid: str):
        """v11.19: каймы как фризы — полосы, шаг повтора, «чистый» раппорт (медиана повторов) и места всех повторов.
        Новый знак без базы: раппорт можно разметить как элемент, назвать и потом искать на других коврах."""
        import sign_lab, base64
        r = load(rid); p = img_path(rid)
        if not r or not p: return JSONResponse({"error": "нет такого ковра"}, 404)
        def work():
            a = read_small(p, 1800)
            if a is None: return {"error": "фото не читается"}
            res = sign_lab.friezes(a)
            for b in res["bands"]:
                t = cv2.rotate(b.pop("tile"), cv2.ROTATE_90_CLOCKWISE)          # раппорт лёжа: вдоль каймы — слева направо
                k = 96.0 / max(1, t.shape[0]); t = cv2.resize(t, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
                b["tile"] = "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", t, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
            return res
        return await job_wait(work, "каймы: раппорты")

    @app.post("/api/rugs/{rid}/layout")
    def api_rug_layout(rid: str):
        """Автоматически найти край ковра, полосы кайм и поле (предложение; человек правит)."""
        import rug_layout
        r = load(rid); p = img_path(rid); a = cv2.imread(p) if p else None
        if not r or a is None: return JSONResponse({"error": "нет такого ковра"}, 404)
        lay = rug_layout.detect(a); lay["status"] = "auto"
        return {"layout": lay}

    D_RECT = os.path.join(DATA, "rug_rect")                 # v11.30: выпрямленные по 4 углам ковры (производные, в бэкап не идут)

    # ---- v11.72: выпрямленный ковёр — рабочая картинка ----
    # Если у ковра углы подтверждены (руками, пачкой или с телефона), всё, что человек и машина делают с ковром, идёт по выпрямленной
    # картинке: миниатюры каталога, редактор (по умолчанию), поиск повторов, поиск похожих ковров. Рамки по-прежнему хранятся
    # в долях исходного фото (их пересчёт — по 4 углам), поэтому старая разметка не ломается, а выпрямление можно пересчитать в любой момент.
    # Файл rug_rect/<id>.jpg строится заново, когда углы изменились (углы, по которым он построен, — в <id>.q.json).
    RECT_OK = ("confirmed", "accepted", "edited")
    _rsig = {}; _rlock = threading.RLock(); _rlock_map = {}    # построение одного и того же выпрямления из двух потоков не должно мешать друг другу, а разные ковры не блокируют друг друга

    def _rid_lock(rid):
        k = os.path.basename(str(rid))
        with _rlock:
            lk = _rlock_map.get(k)
            if lk is None:
                lk = _rlock_map[k] = threading.RLock()
            return lk

    # v12.30: ковры — вертикально. Поворот выпрямленного ковра задаётся сдвигом порядка углов (сами углы в карточке не меняются —
    # их учат сети углов). layout.rot (0/90/180/270) — если человек задал; иначе широкий ковёр (ширина > 1,05 высоты) поворачивается на 90°
    # по часовой, кроме: явно горизонтальный рисунок (models/rot_keep_v1.json), и ковров с рамками элементов / линией поля (их координаты — на прежней картинке).
    try: ROT_KEEP = set(json.load(open(os.path.join(HERE, "models", "rot_keep_v1.json"), encoding="utf-8")).get("ids") or [])
    except Exception: ROT_KEEP = set()

    T_ROT = 1795521600                                                           # v12.57: 24.11.2026 — с v12.30 широкие ковры показываются повёрнутыми

    def _rot_old(r):
        """рамки или линия поля, поставленные до поворота (v12.30) — ковёр остаётся как был; новые рамки поворот не отменяют (раньше первая же
        рамка разворачивала ковёр обратно — 28.11 «нашёл элементы Керимова — ковёр перевернулся»)"""
        L = r.get("layout") or {}
        ef = r.get("edge_fix")
        if ef and int(ef.get("rot") or 0) == 0: return True
        F = L.get("field")
        if F:                                                               # линия поля — в координатах той картинки, на которой её поставили
            if not (isinstance(F, dict) and F.get("none") and not F.get("curves") and not F.get("nodes") and not F.get("quad")):
                fw, fh = (F.get("w") or 0), (F.get("h") or 0)
                if not (isinstance(F, dict) and fw and fh and fw < fh and (F.get("t") or 0) >= T_ROT):
                    return True
        for m in r.get("marks") or []:
            t = m.get("at") or m.get("confirmed_at") or 0
            if not t:
                d = "".join(ch for ch in str(m.get("id") or "")[1:14] if ch.isdigit())
                t = int(d[:10]) if len(d) >= 10 else 0
            if t < T_ROT: return True
        return False

    def rug_rot(r, q=None):
        L = (r or {}).get("layout") or {}
        if "rot" in L: return int(L.get("rot") or 0) % 360
        if r.get("id") in ROT_KEEP or _rot_old(r): return 0
        q = q or L.get("quad"); w, h = r.get("w") or 0, r.get("h") or 0
        if not q or not w or not h: return 0
        import rug_rect
        W, H = rug_rect.rect_size(np.array([[x * w, y * h] for x, y in q], np.float32), 1200, (w, h))
        return 90 if W > 1.05 * H else 0

    def rot_q(q, rot):
        k = (int(rot) // 90) % 4                                                 # 90° по часовой: левый нижний угол становится левым верхним
        return [list(p) for p in (q[-k:] + q[:-k] if k else q)]

    def rect_quad(r):
        L = (r or {}).get("layout") or {}; q = L.get("quad")
        if not (q and len(q) == 4 and L.get("quad_status") in RECT_OK): return None
        rot = rug_rot(r, q)
        return rot_q(q, rot) if rot else q

    def _rect_write(rid, a, quad, fix=None):
        import rug_rect, rug_mesh
        minfo = None
        if fix:
            x, minfo = rug_mesh.mesh_rectify_safe(a, quad, 1600, fix)
        else:
            x = rug_rect.rectify(a, quad, 1600)
        with _rid_lock(rid):
            os.makedirs(D_RECT, exist_ok=True); tmp = os.path.join(D_RECT, "%s.%d.tmp.jpg" % (rid, threading.get_ident()))
            cv2.imwrite(tmp, x, [cv2.IMWRITE_JPEG_QUALITY, 90]); os.replace(tmp, os.path.join(D_RECT, rid + ".jpg"))
            try:
                tq = os.path.join(D_RECT, "%s.%d.tmp.json" % (rid, threading.get_ident()))
                meta = {"quad": [[float(u), float(v)] for u, v in quad], "w": int(x.shape[1]), "h": int(x.shape[0]), "t": int(time.time()), "fix_t": (fix or {}).get("t") or 0}
                if minfo:
                    meta["geo"] = minfo.get("geo")
                    meta["curves"] = minfo.get("curves")
                    if minfo.get("edge2d"): meta["edge2d"] = minfo["edge2d"]
                with open(tq, "w", encoding="utf-8") as _f: json.dump(meta, _f)
                os.replace(tq, os.path.join(D_RECT, rid + ".q.json"))
            except OSError: pass
        for f in (os.path.join(D_TH, rid + ".r.jpg"), os.path.join(D_TH, rid + ".rm.jpg")):
            try: os.remove(f)
            except OSError: pass
        _rsig.pop(rid, None)
        return x

    def rect_path(rid, r=None, build=True):
        """путь к выпрямленному ковру (рабочей картинке) или None, если углы не подтверждены / фото нет"""
        rid = os.path.basename(rid); r = r or load(rid); q = rect_quad(r)
        if not q: return None
        fix = edge_fix_of(r); fix_t = (fix or {}).get("t") or 0
        p = os.path.join(D_RECT, rid + ".jpg")
        try:
            with open(os.path.join(D_RECT, rid + ".q.json"), encoding="utf-8") as _f: qj = json.load(_f)
            cur = qj["quad"]; cur_ft = qj.get("fix_t") or 0
        except Exception: cur, cur_ft = None, 0
        if os.path.exists(p) and cur and cur_ft == fix_t and max(abs(float(a) - float(b)) for u, v in zip(cur, q) for a, b in zip(u, v)) < 1e-5: return p
        if not build: return None
        with _rid_lock(rid):                                     # пока ждали замок, другой поток мог уже построить — проверяем ещё раз
            try:
                with open(os.path.join(D_RECT, rid + ".q.json"), encoding="utf-8") as _f: qj = json.load(_f)
                cur = qj["quad"]; cur_ft = qj.get("fix_t") or 0
            except Exception: cur, cur_ft = None, 0
            if os.path.exists(p) and cur and cur_ft == fix_t and max(abs(float(a) - float(b)) for u, v in zip(cur, q) for a, b in zip(u, v)) < 1e-5: return p
            src = img_path(rid); a = cv2.imread(src) if src else None
            if a is None: return None
            _rect_write(rid, a, q, fix=fix); return p

    def _mark_quad(r, rq):
        """v12.60: рамки хранятся в долях «фото» через ПОВОРОТ-НЕЗАВИСИМЫЙ четырёхугольник (так их ставит студия на выпрямленном ковре); повёрнутый rect_quad
        годится только для самой картинки выпрямленного ковра. Для повёрнутых ковров (rot 90) прежнее отображение превращало образец в узкую полосу между элементами."""
        q = ((r or {}).get("layout") or {}).get("quad")
        return q if q and len(q) == 4 else rq

    def rect_boxmap(q, rid=None, r=None):
        """доли исходного фото ↔ доли выпрямленного ковра: (fwd, back), каждая — рамка [x,y,w,h] → рамка (описанный прямоугольник)"""
        if rid and (r is None or edge_fix_of(r)):
            r0 = r or load(rid)
            if edge_fix_of(r0) and rect_path(rid, r0):
                try:
                    qj = json.load(open(os.path.join(D_RECT, os.path.basename(rid) + ".q.json")))
                    if qj.get("geo") and qj.get("curves"):
                        import rug_mesh
                        return rug_mesh.mesh_boxmap(qj["geo"], qj["curves"], q, qj.get("edge2d"))
                except Exception: pass
        U = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]); Q = np.float32(q)
        Hf = cv2.getPerspectiveTransform(Q, U); Hb = cv2.getPerspectiveTransform(U, Q)
        def mk(Hm):
            def f(b):
                P = np.float32([[b[0], b[1]], [b[0] + b[2], b[1]], [b[0] + b[2], b[1] + b[3]], [b[0], b[1] + b[3]]]).reshape(-1, 1, 2)
                T = cv2.perspectiveTransform(P, Hm).reshape(-1, 2); x0, y0 = np.clip(T.min(0), 0, 1); x1, y1 = np.clip(T.max(0), 0, 1)
                return [round(float(x0), 5), round(float(y0), 5), round(float(x1 - x0), 5), round(float(y1 - y0), 5)]
            return f
        return mk(Hf), mk(Hb)

    def rect_sig(rid):
        """отпечаток выпрямленного ковра: 24×24 в Lab, 8 поворотов/отражений (снимок мог быть повёрнут). Проба 15.11 на 22 парах дублей:
        медианное место близнеца среди 618 ковров — 5 (по целому фото — 75)."""
        p = rect_path(rid)                                       # устаревший (углы поменяли) пересобирается, кэш отпечатка при этом сбрасывается
        if rid in _rsig: return _rsig[rid]
        a = read_small(p, 200) if p else None
        if a is None: return None
        t = cv2.cvtColor(cv2.resize(a, (24, 24), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
        V = []
        for k in range(4):
            for fl in (False, True):
                x = np.rot90(t, k); x = x[:, ::-1] if fl else x
                v = x.ravel() - x.mean(); V.append(v / (np.linalg.norm(v) + 1e-6))
        _rsig[rid] = np.stack(V).astype(np.float32); return _rsig[rid]

    @app.get("/rectmid/{rid}.jpg")
    def rect_mid(rid: str):
        """v11.73: выпрямленный ковёр для телефона (длинная сторона 1400); 404, если углы не подтверждены"""
        rid = os.path.basename(rid); p = os.path.join(D_TH, rid + ".rm.jpg"); rp = rect_path(rid, build=False)
        if not rp and rect_quad(load(rid)):
            with THUMB: rp = rect_path(rid)
        if not rp: return Response(status_code=404)
        if not os.path.exists(p) or os.path.getmtime(p) < os.path.getmtime(rp):
            with THUMB:
                a = read_small(rp, 1400)
                if a is None: return Response(status_code=404)
                os.makedirs(D_TH, exist_ok=True); cv2.imwrite(p, a, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return FileResponse(p, headers={"Cache-Control": "no-cache"})

    rects = {"running": False, "done": 0, "total": 0, "built": 0, "t": 0}

    def rect_all():
        if rects["running"]: return
        rects.update(running=True, done=0, built=0)
        def run():
            try:
                ids = [f[:-5] for f in sorted(os.listdir(D_RUGS)) if f.endswith(".json")]
                todo = [i for i in ids if rect_quad(load(i))]; rects["total"] = len(todo)
                for i in todo:
                    try:
                        if not rect_path(i, build=False): rect_path(i); rects["built"] += 1
                        rect_sig(i)
                    except Exception as e: print("rect_all:", i, e)
                    rects["done"] += 1
                    time.sleep(0.05)
                rects["t"] = int(time.time())
            finally: rects["running"] = False
            if not os.environ.get("CPS_NO_SCHED"): rect_dups_run()
        threading.Thread(target=run, daemon=True, name="rect-all").start()

    # ---- v11.73: новые двойники по выпрямленным ----
    # 1) кандидаты: у каждого ковра с подтверждёнными углами — 10 ближайших по отпечатку выпрямленной картинки (rect_sig; грубо, но близнец
    #    в первую десятку попадает чаще, чем в первую пятёрку из пробы 15.11);
    # 2) проверка: SIFT + гомография (rug_match.align) на выпрямленных; в пробе у настоящих пар от 28 до 4000 общих точек, у разных ковров — до 11
    #    (два «разных» по ответу человека — 43 и 47, это тоже очень похожие узоры), пороги те же, что у dup_check_run: ≥60 «тот же», 20–59 «возможно»;
    # 3) пары с ≥20 точек, которых нет в «двойниках» и по которым нет ответа, идут в /m карточкой «двойники» (вид «новые дубли»).
    # Результат — DATA/rect_pairs.json {"a~b": {n, sim, t}}, считается один раз на пару; 25 с на 66 пар (≈0,4 с на пару).
    F_RP = os.path.join(DATA, "rect_pairs.json"); RP_K, RP_MAYBE, RP_SAME = 40, 20, 60     # v11.80: K 10 → 40 — с проверкой «ковёр на ковёр» шире охват без мусора
    RP_GEO = 0.6          # v11.79: совмещение накладывает ковёр на ковёр не меньше чем на 60 % (rug_match.cover_iou), иначе это общий мотив, а не двойник
    rpr = {"running": False, "done": 0, "total": 0, "found": 0, "t": 0, "err": ""}

    def rp_load():
        try:
            with open(F_RP, encoding="utf-8") as f: return json.load(f)
        except (OSError, ValueError): return {}

    def rect_dups_run():
        import rug_match
        if rpr["running"]: return False
        rpr.update(running=True, done=0, total=0, found=0, err="")
        def run():
            try:
                rows = {}
                for f in os.listdir(D_RUGS):
                    if not f.endswith(".json"): continue
                    r = load(f[:-5])
                    if r and rect_quad(r) and not (r.get("dup_of") or r.get("hidden") or r.get("split_into") or r.get("multi")): rows[r["id"]] = r
                ids = sorted(rows); sig = {}
                for i in ids:
                    v = rect_sig(i)
                    if v is not None: sig[i] = v
                ids = sorted(sig)
                if len(ids) < 2: return
                A8 = np.stack([sig[i] for i in ids]).astype(np.float32); A0 = A8[:, 0]
                # v12.13: кусками по 128 строк — раньше одним einsum (n×n×8 чисел) память раздувалась на гигабайты
                S = np.empty((len(ids), len(ids)), np.float32)
                for b0 in range(0, len(ids), 128): S[b0:b0 + 128] = np.einsum("irk,jk->ijr", A8[b0:b0 + 128], A0).max(2)
                S = np.maximum(S, S.T); np.fill_diagonal(S, -1)
                done = rp_load(); known = set()
                for i in ids:
                    for x in rows[i].get("same") or []: known.add(tuple(sorted((i, x.get("id")))))
                todo = {}
                for a, i in enumerate(ids):
                    for b in np.argsort(-S[a])[:RP_K]:
                        k = tuple(sorted((i, ids[b])))
                        if k in known or "~".join(k) in done: continue
                        todo[k] = float(S[a, b])
                for k, v in done.items():                                         # v11.79: найденные раньше без проверки «ковёр на ковёр» — проверить заново
                    if v.get("n", 0) >= RP_MAYBE and "geo" not in v and "~" in k:
                        a, b = k.split("~", 1)
                        if a in sig and b in sig: todo[(a, b)] = v.get("sim", 0)
                rpr["total"] = len(todo)
                for (a, b), sim in sorted(todo.items(), key=lambda t: -t[1]):
                    A = cv2.imread(rect_path(a, build=False) or ""); B = cv2.imread(rect_path(b, build=False) or "")
                    n = 0; geo = 0.0
                    if A is not None and B is not None:
                        try: H, n = heavy(lambda: rug_match.align(A, B), "новые двойники"); geo = rug_match.cover_iou(H)
                        except Exception: n = 0
                    del A, B
                    done["~".join((a, b))] = {"n": int(n), "sim": round(sim, 3), "geo": round(geo, 3), "t": int(time.time())}
                    rpr["done"] += 1; rpr["found"] += n >= RP_MAYBE and geo >= RP_GEO
                    if rpr["done"] % 25 == 0:
                        try: __import__("ctypes").CDLL("libc.so.6").malloc_trim(0)   # v12.13: вернуть системе освобождённую память
                        except Exception: pass
                        tmp = F_RP + ".tmp"
                        with open(tmp, "w", encoding="utf-8") as f: json.dump(done, f)
                        os.replace(tmp, F_RP)
                    time.sleep(0.02)
                tmp = F_RP + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f: json.dump(done, f)
                os.replace(tmp, F_RP); rpr["t"] = int(time.time())
            except Exception as e: rpr["err"] = str(e)[:300]; print("rect_dups:", e)
            finally: rpr["running"] = False
        threading.Thread(target=run, daemon=True, name="rect-dups").start()
        return True

    @app.get("/api/rugs_rect_dups")
    def api_rect_dups_state():
        P = rp_load()
        return {**rpr, "pairs": len(P), "maybe": sum(1 for v in P.values() if RP_MAYBE <= v["n"] < RP_SAME), "same": sum(1 for v in P.values() if v["n"] >= RP_SAME), "geo_ok": sum(1 for v in P.values() if v["n"] >= RP_MAYBE and v.get("geo", 0) >= RP_GEO), "geo_wait": sum(1 for v in P.values() if v["n"] >= RP_MAYBE and "geo" not in v)}

    @app.post("/api/rugs_rect_dups")
    def api_rect_dups_run():
        rect_dups_run(); return rpr

    def _periodic_rect():
        time.sleep(200)
        while True:
            try: __import__("health").gated(rect_all, "rect_all")()
            except Exception as e: print("rect_all:", e)
            time.sleep(6 * 3600)

    @app.get("/api/rugs_rect_all")
    def api_rugs_rect_all_state(): return rects

    @app.post("/api/rugs_rect_all")
    def api_rugs_rect_all():
        rect_all(); return rects

    if not os.environ.get("CPS_NO_SCHED"): threading.Thread(target=_periodic_rect, daemon=True, name="rect-periodic").start()

    # ---- v11.81: края к артборду (сетка) и граница «поле / кайма» — выбор человеком ----
    # Для ковра с подтверждёнными углами: перспектива с запасом → линия края по каждой стороне → лоскут Кунса (края — прямые стороны артборда),
    # затем до 3 кандидатов в границу поля (сплошные контрастные линии на одной глубине по всем 4 сторонам, rug_mesh.field_cands).
    # Человек в /m (вид «поле») выбирает верную линию или отвечает «нет нужной» / «края испорчены». По выбранной линии поле выравнивается
    # параллельно краям (rug_mesh.field_warp) — rug_mesh/<id>.f.jpg. Рабочей картинкой (редактор, рамки) пока остаётся простое выпрямление:
    # сетку ещё надо научиться переводить в доли фото (рамки). Ответы — в micro.jsonl (type "field") для обучения выбора линии.
    D_MESH = os.path.join(DATA, "rug_mesh"); MESH_VER = 6     # v12.33: сетка только по бокам, торцы — по линии углов, правка края человеком (edge_fix); v12.22: в .json ещё fringe (признак бахромы); v12.19: сетка только если не хуже перспективы (choice в .json); v11.83: глубина линии поля своя у каждой стороны; v11.84: в .json — geo и кривые краёв (для перевода точек в фото)
    mesh_st = {"running": False, "done": 0, "total": 0, "err": "", "t": 0}

    def edge_fix_of(r):
        """правка края человеком (карточка «край»), если она сделана для текущего поворота ковра"""
        f = (r or {}).get("edge_fix")
        return f if f and (f.get("rot") or 0) == rug_rot(r) else None

    def mesh_info(rid, r=None, build=False):
        """сведения о сетке ковра (кандидаты поля) или None; build — построить, если нет или углы поменялись"""
        rid = os.path.basename(rid); r = r or load(rid); q = rect_quad(r)
        if not q: return None
        pj = os.path.join(D_MESH, rid + ".json")
        fix = edge_fix_of(r)
        try:
            m = json.load(open(pj))
            if m.get("v") == MESH_VER and (m.get("fix_t") or 0) == ((fix or {}).get("t") or 0) and max(abs(float(a) - float(b)) for u, v in zip(m["quad"], q) for a, b in zip(u, v)) < 1e-5: return m
        except Exception: pass
        if not build: return None
        import rug_mesh
        src = img_path(rid); a = cv2.imread(src) if src else None
        if a is None: return None
        def work():
            import auto_decisions
            img, info = rug_mesh.mesh_rectify_safe(a, q, 1200, fix)
            return img, info, auto_decisions.prepend_field_cand(img, rug_mesh.field_cands(img))
        img, info, cands = heavy(work, "края и поле")
        os.makedirs(D_MESH, exist_ok=True)
        tmp = os.path.join(D_MESH, "%s.%d.tmp.jpg" % (rid, threading.get_ident())); cv2.imwrite(tmp, img, [cv2.IMWRITE_JPEG_QUALITY, 88]); os.replace(tmp, os.path.join(D_MESH, rid + ".jpg"))
        m = {"v": MESH_VER, "quad": [[float(u), float(v)] for u, v in q], "w": int(img.shape[1]), "h": int(img.shape[0]),
             "edge_pct": {k: round(v, 2) for k, v in info["range_pct"].items()}, "cands": cands, "t": int(time.time()),
             "geo": info["geo"], "choice": info.get("choice"), "q_rect": info.get("q_rect"), "q_mesh": info.get("q_mesh"), "fringe": info.get("fringe"), "fix_t": (fix or {}).get("t") or 0,
             "edge_full": {k: [round(float(x), 2) for x in v] for k, v in (info.get("curves_full") or {}).items()}, "edge": {k: [round(float(x), 2) for x in v] for k, v in info["curves"].items()}, **({"edge2d": info["edge2d"]} if info.get("edge2d") else {})}
        alt = os.path.join(D_MESH, rid + ".m.jpg")                              # v12.19: сетка, которую отвергли (для проверки в /m)
        if info.get("mesh_img") is not None: cv2.imwrite(alt, info["mesh_img"], [cv2.IMWRITE_JPEG_QUALITY, 88]); m["range_mesh"] = {k: round(v, 2) for k, v in info["range_mesh"].items()}; m["edge_mesh"] = {k: [round(float(x), 2) for x in v] for k, v in info["curves_mesh"].items()}
        elif os.path.exists(alt): os.remove(alt)
        tj = pj + ".%d.tmp" % threading.get_ident(); json.dump(m, open(tj, "w")); os.replace(tj, pj)
        for f in [os.path.join(D_MESH, rid + ".f.jpg"), os.path.join(D_TH, rid + ".mm.jpg")] + [os.path.join(D_MESH, "%s.p.%s.jpg" % (rid, k)) for k in ("field", "top", "bot", "left", "right")]:
            try: os.remove(f)
            except OSError: pass
        return m

    FEQ_T = 1795600000                                       # v12.34: картинки «с полем», собранные раньше, пересобираются (теперь кайма одной ширины)

    def mesh_field_img(rid, r=None):
        """выровненный ковёр по выбранной человеком линии поля (rug_mesh/<id>.f.jpg) или None"""
        rid = os.path.basename(rid); r = r or load(rid); F = ((r or {}).get("layout") or {}).get("field") or {}
        m = mesh_info(rid, r)
        if not m or not F.get("curves"): return None
        p = os.path.join(D_MESH, rid + ".f.jpg")
        if os.path.exists(p) and os.path.getmtime(p) >= max(os.path.getmtime(os.path.join(D_MESH, rid + ".jpg")), F.get("t", 0), FEQ_T): return p
        import rug_mesh
        a = cv2.imread(os.path.join(D_MESH, rid + ".jpg"))
        if a is None: return None
        def work():                                          # v12.34: поле — прямоугольник, кайма со всех сторон одной ширины
            o, med = rug_mesh.field_warp(a, {k: np.array(v, float) for k, v in F["curves"].items()})
            return rug_mesh.border_equalize(o, med)[0], med
        out, _ = heavy(work, "поле")
        cv2.imwrite(p, out, [cv2.IMWRITE_JPEG_QUALITY, 88]); return p

    # ---- v11.84: части ковра — поле и четыре ленты каймы (rug_mesh.cut_parts) ----
    def rug_parts(rid, r=None):
        """→ {"boxes": {часть: [x,y,w,h]}, "med": …, "w","h"} и файлы rug_mesh/<id>.p.<часть>.jpg; None — нет сетки или границы поля"""
        rid = os.path.basename(rid); r = r or load(rid); F = ((r or {}).get("layout") or {}).get("field") or {}
        m = mesh_info(rid, r)
        if not m or not F.get("curves"): return None
        import rug_mesh
        pj = os.path.join(D_MESH, rid + ".p.json"); src = os.path.join(D_MESH, rid + ".jpg")
        try:
            pm = json.load(open(pj))
            if pm.get("ft") == F.get("t") and pm.get("mt") == m.get("t") and all(os.path.exists(os.path.join(D_MESH, "%s.p.%s.jpg" % (rid, k))) for k in rug_mesh.PARTS): return pm
        except Exception: pass
        a = cv2.imread(src)
        if a is None: return None
        P, B, med = heavy(lambda: rug_mesh.cut_parts(a, F["curves"]), "части ковра")
        for k, im in P.items(): cv2.imwrite(os.path.join(D_MESH, "%s.p.%s.jpg" % (rid, k)), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        pm = {"boxes": {k: [int(x) for x in v] for k, v in B.items()}, "med": med, "w": m["w"], "h": m["h"], "ft": F.get("t"), "mt": m.get("t"),
              "size": {k: [int(im.shape[1]), int(im.shape[0])] for k, im in P.items()}}
        json.dump(pm, open(pj, "w")); return pm

    @app.get("/api/rugs/{rid}/parts")
    def api_rug_parts(rid: str):
        pm = rug_parts(rid)
        if not pm: return JSONResponse({"error": "нужны подтверждённые углы и выбранная граница поля (/m, вид «поле»)"}, 400)
        return {**pm, "img": {k: "/rugpart/%s/%s.jpg" % (rid, k) for k in pm["boxes"]}}

    @app.get("/rugpart/{rid}/{part}.jpg")
    def rug_part_img(rid: str, part: str):
        rid = os.path.basename(rid)
        if part not in ("field", "top", "bot", "left", "right") or not rug_parts(rid): return Response(status_code=404)
        return FileResponse(os.path.join(D_MESH, "%s.p.%s.jpg" % (rid, part)), headers={"Cache-Control": "no-cache"})

    @app.get("/api/rugs/{rid}/part_map")
    def api_part_map(rid: str, part: str, b: str):
        """рамка на части (x,y,w,h в пикселях картинки части) → четырёхугольник и рамка в долях исходного фото"""
        r = load(rid); pm = rug_parts(rid, r); m = mesh_info(rid, r) if pm else None
        if not pm or part not in pm["boxes"]: return JSONResponse({"error": "нет частей"}, 400)
        try: x, y, w, h = [float(v) for v in b.split(",")]
        except Exception: return JSONResponse({"error": "b=x,y,w,h"}, 400)
        import rug_mesh
        q = rug_mesh.to_photo(part, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)], pm["boxes"][part], r["layout"]["field"]["curves"], m["geo"], m["edge"], m["quad"], m.get("edge2d"))
        xs, ys = [p[0] for p in q], [p[1] for p in q]
        return {"quad": q, "box": [round(min(xs), 5), round(min(ys), 5), round(max(xs) - min(xs), 5), round(max(ys) - min(ys), 5)]}

    @app.get("/rugparts/{rid}")
    def rug_parts_page(rid: str):
        """простая страница: поле и ленты каймы одного ковра"""
        import html as _h
        rid = os.path.basename(rid); pm = rug_parts(rid); e = _h.escape(rid)
        if not pm: return HTMLResponse("<p style='font:16px sans-serif'>Нужны подтверждённые углы и выбранная граница поля (/m, вид «поле»).</p>", 404)
        im = lambda k, st: "<h3>%s</h3><img src='/rugpart/%s/%s.jpg' style='%s'>" % ({"field": "Поле", "top": "Кайма: верх", "bot": "Кайма: низ (повёрнута)", "left": "Кайма: левая (повёрнута)", "right": "Кайма: правая (повёрнута)"}[k], e, k, st)
        return HTMLResponse("<meta charset='utf-8'><meta name='viewport' content='width=device-width'><body style='background:#16171b;color:#eee;font:14px sans-serif;padding:12px'><h2>%s — части</h2>%s%s<p style='color:#999'>Ленты каймы повёрнуты: внешний край ковра сверху, узор идёт слева направо.</p></body>" % (
            e, "".join(im(k, "max-width:100%;display:block") for k in ("top", "bot", "left", "right")), im("field", "max-width:100%;max-height:90vh;display:block")))

    def mesh_all():
        """фон: подготовить сетку и кандидатов поля для ковров с углами, у которых поле ещё не отвечено"""
        if mesh_st["running"]: return
        mesh_st.update(running=True, done=0, err="", t=int(time.time()))
        try:
            ids = [f[:-5] for f in os.listdir(D_RUGS) if f.endswith(".json")]
            todo = []
            for i in ids:
                r = load(i)
                if r and rect_quad(r) and not ((r.get("layout") or {}).get("field")) and not r.get("dup_of") and not r.get("hidden") and mesh_info(i, r) is None: todo.append(i)
            mesh_st["total"] = len(todo)
            for i in todo:
                try: mesh_info(i, build=True)
                except Exception as e: mesh_st["err"] = f"{i}: {str(e)[:160]}"
                mesh_st["done"] += 1
        finally:
            mesh_st["running"] = False

    def _periodic_mesh():
        time.sleep(300)
        while True:
            try: __import__("health").gated(mesh_all, "mesh_all")()
            except Exception as e: print("mesh_all:", e)
            time.sleep(3 * 3600)

    @app.get("/api/rugs_mesh_all")
    def api_mesh_all_state(): return mesh_st

    @app.post("/api/rugs_mesh_all")
    def api_mesh_all():
        threading.Thread(target=mesh_all, daemon=True).start(); return mesh_st

    @app.get("/rugmesh/{rid}.jpg")
    def rug_mesh_img(rid: str, f: int = 0, s: int = 1400, alt: int = 0):
        """v11.81: ковёр с ровными краями (f=1 — и с выровненным полем, если линия поля выбрана); s — длинная сторона"""
        rid = os.path.basename(rid); r = load(rid)
        p = mesh_field_img(rid, r) if f else (os.path.join(D_MESH, rid + (".m.jpg" if alt else ".jpg")) if mesh_info(rid, r, build=True) else None)
        if not p or not os.path.exists(p): return Response(status_code=404)
        s = max(200, min(2400, s)); t = os.path.join(D_TH, "%s.mm%s%s%d.jpg" % (rid, "f" if f else "", "a" if alt else "", s))
        if not os.path.exists(t) or os.path.getmtime(t) < os.path.getmtime(p):
            with THUMB:
                a = read_small(p, s)
                if a is None: return Response(status_code=404)
                os.makedirs(D_TH, exist_ok=True); cv2.imwrite(t, a, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return FileResponse(t, headers={"Cache-Control": "no-cache"})

    @app.post("/api/rugs/{rid}/rot")
    def api_rug_rot(rid: str, request: Request, body: dict = Body(...)):
        """v12.30: поворот выпрямленного ковра (0/90/180/270 по часовой) или «на 90° ещё» (d=90); углы не меняются"""
        rid = os.path.basename(rid)
        with _lock:
            r = load(rid)
            if not r: return JSONResponse({"error": "нет ковра"}, status_code=404)
            L = r.setdefault("layout", {}); cur = rug_rot(r)
            rot = (cur + int(body.get("d") or 0)) % 360 if "d" in body else int(body.get("rot") or 0) % 360
            if rot % 90: return JSONResponse({"error": "кратно 90"}, status_code=400)
            L["rot"] = rot; L["rot_by"] = user(request); r["updated"] = int(time.time()); save(r)
        return {"ok": True, "rot": rot}

    @app.get("/rugpad/{rid}.jpg")
    def rug_pad_img(rid: str, s: int = 900, m: int = 0, c: int = 0):
        """v12.20/v12.30: выпрямление с полями вокруг рамки (12 %). Жёлтая рамка — куда выпрямляли по углам.
        m=0 — перспектива: голубая линия — край ковра, найденный сеткой; красным — ковёр вылез за рамку, синим — ковёр не дотянулся до рамки
        (в рамке фон); тёмная штриховка — фото кончилось. m=1 — сетка: ковёр натянут в рамку, вокруг притушено то, что было за рамкой."""
        import rug_mesh
        rid = os.path.basename(rid); r = load(rid); q = rect_quad(r); p = img_path(rid)
        if not q or not p: return Response(status_code=404)
        mi = (mesh_info(rid, r, build=True) if not c else mesh_info(rid, r)) or {}; s = max(400, min(1600, s))      # после поворота сетку надо перестроить
        pm = os.path.join(D_MESH, rid + (".jpg" if mi.get("choice") in ("mesh", "human") else ".m.jpg"))
        t = os.path.join(D_TH, "%s.pad%s%s%d.r%d.jpg" % (rid, "m" if m else "", "c3" if c else "", s, rug_rot(r)))
        src = [p] + ([pm] if os.path.exists(pm) else [])
        if not os.path.exists(t) or os.path.getmtime(t) < max(os.path.getmtime(x) for x in src):
            with THUMB:
                a = cv2.imread(p)
                if a is None: return Response(status_code=404)
                cv, valid, g = rug_mesh.rectify_padded(a, q, s, pad=0.30 if c else 0.12); W, H, px, py = g["W"], g["H"], g["px"], g["py"]   # v12.45: в «крае» поля 30 %
                inv = ~valid; hatch = ((np.add.outer(np.arange(cv.shape[0]), np.arange(cv.shape[1])) // 6) % 2 == 0)
                cv[inv] = np.where(hatch[inv][:, None], 40, 90).astype(np.uint8)
                frame = np.zeros(cv.shape[:2], bool); frame[py:py + H, px:px + W] = True
                E = None if c else (mi.get("edge_mesh") or mi.get("edge")); G0 = mi.get("geo") or {}
                k = W / float(G0.get("W") or W)                                     # кривые краёв посчитаны на картинке 1200 — в масштаб этой
                txt = ""
                if m and not c:
                    mesh = cv2.imread(pm) if os.path.exists(pm) else None
                    cv = (cv * 0.35).astype(np.uint8)
                    if mesh is not None: cv[py:py + H, px:px + W] = cv2.resize(mesh, (W, H), interpolation=cv2.INTER_AREA)
                    txt = "setka"
                elif E:
                    n = len(E["top"]); u = np.linspace(0, 1, n); f = lambda key: np.array(E[key], np.float32) * k
                    top = np.c_[px + u * W, py + f("top")]; right = np.c_[px + W - 1 - f("right"), py + u * H]
                    bot = np.c_[px + (1 - u) * W, py + H - 1 - f("bot")[::-1]]; left = np.c_[px + f("left")[::-1], py + (1 - u) * H]
                    poly = np.concatenate([top, right, bot, left]).astype(np.int32)
                    rug = np.zeros(cv.shape[:2], np.uint8); cv2.fillPoly(rug, [poly], 1); rug = rug.astype(bool)
                    spill = rug & ~frame & valid; gap = frame & ~rug
                    o = cv.astype(np.float32)
                    o[spill] = o[spill] * .45 + np.array([40, 40, 255]) * .55       # красный: вылезло за рамку
                    o[gap] = o[gap] * .45 + np.array([255, 120, 40]) * .55          # синий: не дотянулось до рамки
                    cv = o.astype(np.uint8)
                    cv2.polylines(cv, [poly.reshape(-1, 1, 2)], True, (255, 220, 0), 2)
                    txt = "vylezlo %.1f%%  ne dotyanulos %.1f%%" % (100 * spill.sum() / frame.sum(), 100 * gap.sum() / frame.sum())
                if not c: cv2.rectangle(cv, (px, py), (px + W, py + H), (0, 213, 255), 2)   # v12.42: в карточке «край» (c=1) рамку рисует сама карточка, в 1 px
                oof = 100 * (1 - float(valid[py:py + H, px:px + W].mean()))
                if not c: cv2.putText(cv, (txt + ("  za kadrom %.1f%%" % oof if oof > 0.1 else "")).strip(), (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                os.makedirs(D_TH, exist_ok=True); cv2.imwrite(t, cv, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return FileResponse(t, headers={"Cache-Control": "no-cache"})

    @app.get("/rugcmp/{rid}.jpg")
    def rug_cmp_img(rid: str, s: int = 900):
        """v12.20: где сетка изменила картинку: перспектива, на которой красным закрашено, что сдвинулось (разница с сеткой > порога); без красного — не изменилось"""
        rid = os.path.basename(rid); r = load(rid); m = mesh_info(rid, r, build=False)
        pr = rect_path(rid, r, build=False)
        if not m or not pr: return Response(status_code=404)
        pm = os.path.join(D_MESH, rid + (".jpg" if m.get("choice") in ("mesh", "human") else ".m.jpg"))
        if not os.path.exists(pm): return Response(status_code=404)
        s = max(300, min(1600, s)); t = os.path.join(D_TH, "%s.cmp%d.jpg" % (rid, s))
        if not os.path.exists(t) or os.path.getmtime(t) < max(os.path.getmtime(pm), os.path.getmtime(pr)):
            with THUMB:
                a, b = read_small(pr, s), read_small(pm, s)
                if a is None or b is None: return Response(status_code=404)
                if b.shape[:2] != a.shape[:2]: b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
                d = cv2.GaussianBlur(cv2.absdiff(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)), (0, 0), 3)
                msk = (d > 22).astype(np.float32)[..., None]; red = np.zeros_like(a); red[..., 2] = 255
                o = (a * (1 - .55 * msk) + red * .55 * msk).astype(np.uint8)
                os.makedirs(D_TH, exist_ok=True); cv2.imwrite(t, o, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return FileResponse(t, headers={"Cache-Control": "no-cache"})

    @app.get("/api/rugs/{rid}/mesh")
    def api_rug_mesh(rid: str):
        r = load(rid)
        if not r: return JSONResponse({"error": "нет такого ковра"}, 404)
        m = mesh_info(rid, r, build=True)
        if not m: return JSONResponse({"error": "у ковра нет подтверждённых углов или фото"}, 400)
        return {**m, "field": (r.get("layout") or {}).get("field")}

    if not os.environ.get("CPS_NO_SCHED"): threading.Thread(target=_periodic_mesh, daemon=True, name="mesh-periodic").start()

    @app.get("/api/rugs/{rid}/rect_similar")
    async def api_rug_rect_similar(rid: str, n: int = 12):
        """v11.72: ковры, похожие на этот по выпрямленной картинке (кандидаты в «тот же ковёр»). Только среди ковров с подтверждёнными углами."""
        r = load(rid)
        if not r: return JSONResponse({"error": "нет такого ковра"}, 404)
        def work():
            if not rect_path(rid, r): return {"error": "у ковра нет подтверждённых углов — выпрямить не по чему"}
            q = rect_sig(rid)
            if q is None: return {"error": "выпрямленный ковёр не читается"}
            pool = []
            for f in os.listdir(D_RUGS):
                i = f[:-5]
                if not f.endswith(".json") or i == rid: continue
                o = load(i)
                if not o or o.get("dup_of") or o.get("hidden") or o.get("split_into") or not rect_quad(o): continue
                s = rect_sig(i)
                if s is not None: pool.append((float((q @ s[0]).max()), i, o))
            pool.sort(key=lambda t: -t[0])
            same = {x.get("id") for x in r.get("same") or []}; so = r.get("same_ok") or {}
            out = [{"id": i, "score": round(sc, 3), "title": (o.get("title") or "")[:80], "src": (o.get("cat") or {}).get("src", ""),
                    "known": i in same, "ok": (so.get(i) or {}).get("ok")} for sc, i, o in pool if not ((so.get(i) or {}).get("ok") is False and not (so.get(i) or {}).get("similar"))][:max(1, min(48, n))]   # v11.80: отклонённые не показываем
            return {"items": out, "pool": len(pool)}
        from starlette.concurrency import run_in_threadpool
        res = await run_in_threadpool(work)
        return JSONResponse(res, 400) if res.get("error") else res

    @app.post("/api/rugs/{rid}/quad")
    def api_rug_quad(rid: str):
        """v11.30: предложить 4 угла ковра на фото (человек двигает и подтверждает)."""
        import rug_rect
        p = img_path(rid); a = read_small(p, 1400) if p else None
        if a is None: return JSONResponse({"error": "нет такого ковра"}, 404)
        return rug_rect.find_quad(a)

    @app.post("/api/rugs/{rid}/rectify")
    async def api_rug_rectify(rid: str, request: Request):
        """v11.30: выпрямить ковёр по 4 углам → rug_rect/<id>.jpg; bands=1 — заодно найти каймы на выпрямленном
        (границы — доли выпрямленного ковра, одинаковые для противоположных сторон)."""
        import rug_rect, rug_layout
        b = await request.json(); p = img_path(rid)
        try: quad = [[max(-0.6, min(1.6, float(v[0]))), max(-0.6, min(1.6, float(v[1])))] for v in b["quad"]][:4]
        except Exception: quad = []
        if not p or len(quad) != 4: return JSONResponse({"error": "нужны 4 угла"}, 400)
        fix = _ef_clean(b["edge_fix"]) if isinstance(b.get("edge_fix"), dict) else (None if ("edge_fix" in b and b["edge_fix"] is None) else edge_fix_of(load(rid)))
        def work():
            a = cv2.imread(p)
            if a is None: return {"error": "фото не читается"}
            x = _rect_write(rid, a, quad, fix=fix)
            out = {"w": int(x.shape[1]), "h": int(x.shape[0]), "t": int(time.time())}
            if b.get("bands"):
                d = rug_layout.detect(x, full=True); out.update(bounds=d["bounds"], rings=d["rings"])
            return out
        from starlette.concurrency import run_in_threadpool
        res = await run_in_threadpool(work)                      # лёгкая работа (~0.2 с) — не в очередь тяжёлых задач
        return JSONResponse(res, 500) if res.get("error") else res

    D_TRI_LOG = os.path.join(DATA, "tri_log.jsonl")

    def tri_todo(limit=36):
        """ковры, которым ещё нужен этап 0–1: настоящие ковры (не сумки, не скрытые), без углов и без решения «проверить вручную»"""
        out = []
        for f in sorted(os.listdir(D_RUGS)):
            if not f.endswith(".json"): continue
            r = load(f[:-5])
            if not r or r.get("dup_of") or r.get("hidden") or obj_guess(r)[0] != "carpet": continue
            if (r.get("layout") or {}).get("quad") or r.get("tri") or r.get("multi") or r.get("split_into"): continue   # развороты с несколькими коврами сначала делим
            if r.get("fragment") or (r.get("cat") or {}).get("fragment"): continue
            if not img_path(r["id"]): continue
            u = use_of(r)[0]
            if u == "skip": continue
            out.append((u != "work", r["id"]))
        out.sort(); return [i for _, i in out]

    @app.get("/api/rugs_triage")
    def api_rugs_triage_list(limit: int = 36):
        ids = tri_todo()
        return {"ids": ids[:max(1, min(60, limit))], "left": len(ids), "stats": tri_stats()}

    @app.post("/api/rugs_triage")
    async def api_rugs_triage(body: dict = Body(...)):
        """v11.34: пачка ковров → {id: {frame, quad, conf, touch}}; результат кладётся в r["auto"] (предложение, не решение)"""
        import rug_rect
        ids = [str(i) for i in (body.get("ids") or [])][:60]
        def work():
            res = {}
            for rid in ids:
                p = img_path(rid); a = read_small(p, 1400) if p else None
                if a is None: continue
                t = rug_rect.triage(a); res[rid] = t
                with _lock:
                    r = load(rid)
                    if r: r["auto"] = {"frame": t["frame"], "quad": t["quad"], "conf": t["conf"], "area": t.get("area"), "ver": CAT_VER, "t": int(time.time())}; save(r)
            return res
        from starlette.concurrency import run_in_threadpool
        return {"res": await run_in_threadpool(work)}

    @app.post("/api/rugs_triage_accept")
    def api_rugs_triage_accept(request: Request, body: dict = Body(...)):
        """v11.34: пачка проверена: ids — всё, что было на экране; bad — то, что человек отметил неверным.
        Остальное принимается: углы → layout.quad (quad_status="accepted"), r["frame"] = вид кадра; неверные → r["tri"]="review" (открыть и поправить)."""
        ids = [str(i) for i in (body.get("ids") or [])]; bad = set(str(i) for i in (body.get("bad") or []))
        quads = body.get("quads") or {}
        ok = 0; now = int(time.time())
        with _lock:
            for rid in ids:
                r = load(rid)
                if not r or not r.get("auto"): continue
                q = quads.get(rid)
                if q and len(q) == 4 and rid not in bad:      # человек поправил углы в плитке
                    r["auto"]["quad"] = [[max(0.0, min(1.0, float(x))), max(0.0, min(1.0, float(y)))] for x, y in q]; r["auto"]["hand"] = True
                if rid in bad: r["tri"] = "review"
                else:
                    a = r["auto"]; L = r.get("layout") or {"carpet": [0, 0, 1, 1], "bounds": [], "rings": ["field"], "status": "auto"}
                    L["quad"] = a["quad"]; L["quad_status"] = "accepted"
                    xs = [q[0] for q in a["quad"]]; ys = [q[1] for q in a["quad"]]; c = lambda v: max(0.0, min(1.0, v))
                    L["carpet"] = [c(min(xs)), c(min(ys)), c(max(xs)) - c(min(xs)), c(max(ys)) - c(min(ys))]
                    r["layout"] = L; r["frame"] = a["frame"]; r["tri"] = "hand" if a.get("hand") else "auto"; ok += 1
                r["updated"] = now; save(r)
            with open(D_TRI_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": now, "n": len(ids), "bad": len(bad), "by": user(request)}, ensure_ascii=False) + "\n")
        return {"ok": ok, "bad": len(bad)}

    def tri_stats():
        """доля принятых без правки по последним пакетам + расхождение предложения машины с подтверждёнными вручную углами"""
        batches = []
        try:
            with open(D_TRI_LOG, encoding="utf-8") as f:
                for ln in f.readlines()[-8:]:
                    try: batches.append(json.loads(ln))
                    except Exception: pass
        except OSError: pass
        errs = []
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            r = load(f[:-5]) or {}
            L = r.get("layout") or {}; a = r.get("auto")
            if a and L.get("quad_status") == "confirmed" and L.get("quad") and a.get("quad"):
                errs.append(sum(((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2) ** 0.5 for x, y in zip(a["quad"], L["quad"])) / 4)
        return {"batches": [{"n": b["n"], "bad": b["bad"]} for b in batches],
                "hand": len(errs), "err": round(100 * sum(errs) / len(errs), 1) if errs else None}

    catst = {"running": False, "done": 0, "total": 0, "error": ""}
    CAT_VER = 1

    def catalog_run(force=False):
        """v11.35: фоновый проход по каталогу — машина смотрит каждое фото (этап 0): целый ковёр / обрезан / не ковёр. ≈0,3 с на фото"""
        if catst["running"]: return False
        import rug_rect
        ids = []
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            r = load(f[:-5])
            if not r or r.get("dup_of") or r.get("split_into") or r.get("hidden") or r.get("multi"): continue
            if obj_guess(r)[0] != "carpet" or (r.get("people") or {}).get("n"): continue
            # v11.54: «несколько ковров на фото» ищем сами у всех, кого ещё не смотрели (раньше — только кнопкой «развороты»)
            if not force and (r.get("auto") or {}).get("ver", 0) >= CAT_VER and ("multi" in r or r.get("split_from")): continue
            ids.append(r["id"])
        catst.update(running=True, done=0, total=len(ids), error="", multi=0)
        def run():
            try:
                for rid in ids:
                    p = img_path(rid); a = read_small(p, 1400) if p else None
                    if a is not None:
                        try:
                            r0 = load(rid)
                            if r0 and "multi" not in r0 and not r0.get("split_from") and (r0.get("cat") or {}).get("part", 0) == 0:
                                import rug_match
                                parts = rug_match.find_carpets(a)
                                with _lock:
                                    r = load(rid)
                                    if r and "multi" not in r: r["multi"] = parts; save(r)
                                if parts: catst["multi"] = catst.get("multi", 0) + 1; catst["done"] += 1; continue    # разворот: углы и кадр здесь не нужны
                            if r0 and (r0.get("auto") or {}).get("ver", 0) >= CAT_VER and not force: catst["done"] += 1; continue
                            t = rug_rect.triage(a)
                            with _lock:
                                r = load(rid)
                                if r:
                                    old = r.get("auto") or {}
                                    r["auto"] = {"frame": t["frame"], "quad": t["quad"], "conf": t["conf"], "area": t.get("area"), "ver": CAT_VER, "t": int(time.time())}
                                    save(r)
                        except Exception as e: catst["error"] = str(e)[:200]
                    catst["done"] += 1; time.sleep(0.03)
            finally:
                catst["running"] = False
        threading.Thread(target=run, daemon=True).start()
        return True

    app.state.catalog_run = catalog_run
    if not os.environ.get("CPS_NO_SCHED"): threading.Thread(target=lambda: (time.sleep(150), __import__("health").gated(catalog_run, "catalog")()), daemon=True).start()

    @app.get("/api/rugs_catalog")
    def api_catalog_state(): return catst

    @app.post("/api/rugs_catalog")
    def api_catalog_run(body: dict = Body(default={})):
        catalog_run(bool(body.get("force"))); return catst

    def _img_cache_response(request: Request, p: str, tag: str = ""):
        try:
            st = os.stat(p)
        except OSError:
            return Response(status_code=404)
        etag_raw = f"{st.st_mtime_ns}:{st.st_size}:{tag}"
        etag = f'"{hashlib.md5(etag_raw.encode(), usedforsecurity=False).hexdigest()}"'
        headers = {"Cache-Control": "public, max-age=3600", "ETag": etag}
        inm = (request.headers.get("if-none-match") or "").strip()
        if inm:
            tags = [x.strip() for x in inm.split(",")]
            if "*" in tags or etag in tags or f"W/{etag}" in tags:
                return Response(status_code=304, headers=headers)
        return FileResponse(p, headers=headers)

    @app.get("/rugrect/{rid}.jpg")
    def rug_rect_img(request: Request, rid: str, t: str = ""):
        p = os.path.join(D_RECT, os.path.basename(rid) + ".jpg")
        if not os.path.exists(p): p = rect_path(rid) or p                 # v11.72: строится по подтверждённым углам, если его ещё нет
        return _img_cache_response(request, p, tag=f"rect:{t}") if os.path.exists(p) else Response(status_code=404)

    @app.post("/api/rugs_from_figures")
    def api_rugs_from_figures(request: Request):
        """Фото ковров из книг (рисунки, помеченные в студии как «фото ковра») → ковры для разметки."""
        have = {(load(f[:-5]) or {}).get("src_id") for f in os.listdir(D_RUGS) if f.endswith(".json")}
        made = 0
        for f in sorted(os.listdir(D_WORK)):
            if not f.endswith(".json"): continue
            fid = f[:-5]
            try:
                with open(os.path.join(D_WORK, f), encoding="utf-8") as fh: w = json.load(fh)
            except Exception: continue
            if w.get("kind") != "photo" or ("fig:" + fid) in have: continue
            src = os.path.join(D_CROPS, fid + ".png")
            if not os.path.exists(src): continue
            sheet = w.get("sheet") or ""
            mp = re.search(r"page_(\d+)", sheet); book = sheet.split("/")[0]
            title = {"kerimov_vol1_patterns": "Керимов, т. I", "az_carpets_magazine_33_patterns": "Журнал «Azərbaycan xalçaları» №33"}.get(book, book)
            mt = re.match(r"t(\d+)_f0*(\d+)$", fid)
            title += (f", табл. {mt.group(1)}, фото {mt.group(2)}" if mt else "") + (f" (стр. скана {int(mp.group(1))})" if mp else "")
            rid = new_id("k_" + fid if mt else fid)
            try:
                with open(src, "rb") as fh: wd, ht = store_image(rid, fh.read())
            except Exception: continue
            r = blank(rid, title=title, source="фото из книги: " + fid, w=wd, h=ht)
            r["src_id"] = "fig:" + fid; r["notes"] = (w.get("meta") or {}).get("note") or ""
            save(r); made += 1
        return {"made": made}

    @app.post("/api/rugs_zip")
    async def api_rugs_zip(request: Request, file: UploadFile = File(...)):
        """Архив фото ковров: картинки + одноимённые .txt (описание). Школа предлагается по папке / имени / описанию."""
        import zipfile
        data = await file.read(); who = user(request)
        try: z = zipfile.ZipFile(io.BytesIO(data))
        except Exception: return JSONResponse({"error": "это не zip"}, 400)
        names = z.namelist(); low = {n.lower(): n for n in names}
        have = {(load(f[:-5]) or {}).get("src_id") for f in os.listdir(D_RUGS) if f.endswith(".json")}
        made, skipped = 0, 0
        for n in names:
            base, ext = os.path.splitext(n)
            if ext.lower() not in (".jpg", ".jpeg", ".png", ".webp") or "/." in "/" + n or n.startswith("__MACOSX"): continue
            sid = "zip:" + n
            if sid in have: skipped += 1; continue
            txt = ""
            for cand in (base + ".txt", base + ".TXT"):
                if cand.lower() in low:
                    txt = z.read(low[cand.lower()]).decode("utf-8", "ignore").strip(); break
            folder = os.path.dirname(n); stem = os.path.basename(base)
            rid = new_id(stem)
            try: wd, ht = store_image(rid, z.read(n))
            except Exception: continue
            title = (txt.split(".")[0][:90] if txt else stem.replace("_", " "))
            r = blank(rid, title=title, source="архив: " + who + (" / " + folder if folder else ""), w=wd, h=ht, notes=txt[:2000], **text_facts(txt))
            sc, why = school_guess(stem, folder, txt[:300])
            if sc: r["school_suggest"] = {"school": sc, "why": f"слово «{why}» в имени/папке/описании"}
            r["src_id"] = sid; save(r); made += 1
        return {"made": made, "skipped": skipped}

    # ---------------- машинные предложения (v10.23) ----------------
    D_OUT = os.path.join(DATA, "out")

    def marks_boxes(r): return [m["box"] for m in r.get("marks", []) if m.get("status") != "rejected"]

    def _repeats_run(rid, r, a, box, boxes, tpl, rejected, loose, b, dbg=None):
        import rug_match
        import repeat_rerank as RR
        use_hybrid = b.get("hybrid", True) and os.environ.get("CPS_HYBRID_REPEATS", "1") != "0"
        rq = rect_quad(r); rp = rect_path(rid, r) if rq else None; ra = cv2.imread(rp) if rp else None
        _d = {}
        me_mark = tpl[0] if tpl else None
        ex_zone = (me_mark.get("zone") if me_mark else None) or b.get("zone")
        me_scheme = str((me_mark or {}).get("scheme") or "").strip()
        me_group = str((me_mark or {}).get("group") or (me_mark or {}).get("id") or "")
        # Мутации/варианты узора: рамки той же группы или схемы с отметкой variant / scheme_variant
        variant_marks = [
            m for m in (r.get("marks") or [])
            if m.get("status") != "rejected"
            and isinstance(m.get("box"), (list, tuple)) and len(m["box"]) >= 4
            and (
                ((m.get("group") or m["id"]) == me_group and (m.get("variant") or m.get("scheme_variant") or m.get("status") == "confirmed"))
                or (me_scheme and m.get("scheme") == me_scheme and m.get("status") == "confirmed" and (m.get("variant") or m.get("scheme_variant")))
            )
        ]
        variant_boxes_raw = [list(m["box"][:4]) for m in variant_marks if list(m["box"][:4]) not in boxes][:8]
        ref_ids_raw = [m["id"] for m in tpl] + [m["id"] for m in variant_marks if list(m["box"][:4]) not in boxes]

        if ra is not None:                                   # v11.72: ищем на выпрямленном ковре (повторы одного размера и наклона), ответ — в долях фото
            fw, bk = rect_boxmap(_mark_quad(r, rq), rid=rid, r=r); tb = {}
            def F(bx): x = fw(bx); tb[tuple(x)] = bx; return x
            fb = _field_box(rid, r)                                  # v12.56: образец в поле — повторы только в поле; в кайме — только в кайме
            if use_hybrid:
                card_eff = r
                if fb and fb[4] and not ((r.get("layout") or {}).get("field")):
                    card_eff = {**r, "layout": {**(r.get("layout") or {}), "field": {"x": fb[0], "y": fb[1], "w": max(0.05, fb[2] - fb[0]), "h": max(0.05, fb[3] - fb[1])}}}
                hyb = RR.find_hybrid_repeats(
                    ra,
                    F(box),
                    boxes=[F(bx) for bx in boxes],
                    variant_boxes=[F(bx) for bx in variant_boxes_raw],
                    ref_ids=ref_ids_raw,
                    exclude=[F(bx) for bx in marks_boxes(r) + rejected],
                    card=card_eff,
                    exemplar_zone=ex_zone,
                    anyzone=bool(b.get("anyzone")),
                    loose=loose,
                    limit=40 if loose else 80,
                )
                c = hyb["cands"]
                stats = hyb["stats"]
                drop = int(stats.get("zone_dropped") or 0)
                _d = {"rect": [int(ra.shape[1]), int(ra.shape[0])], "algo": "hybrid_t144", "excl": len(marks_boxes(r) + rejected), "rej": len(rejected),
                      "found": len(c), "fb": fb, "sample": [round(v, 3) for v in F(box)], "tpl": len(boxes), "stats": stats,
                      "raw": [[round(v, 3) for v in x["box"]] + [round(x["score"], 3)] for x in c[:40]]}
                for x in c:
                    x["box"] = bk(x["box"])
                    if "tpl" in x:
                        x["tpl"] = tb.get(tuple(x["tpl"]), x["tpl"])
            else:
                c = rug_match.find_repeats(ra, F(box), [fw(bx) for bx in marks_boxes(r) + rejected], boxes=[F(bx) for bx in boxes], loose=loose, limit=30 if loose else 60)
                _d = {"rect": [int(ra.shape[1]), int(ra.shape[0])], "algo": rug_match.ALGO["repeats"], "excl": len(marks_boxes(r) + rejected), "rej": len(rejected),
                      "found": len(c), "fb": fb, "sample": [round(v, 3) for v in F(box)], "tpl": len(boxes), "raw": [[round(v, 3) for v in x["box"]] + [round(x["score"], 3)] for x in c[:40]]}
                if fb and fb[4] and not b.get("anyzone"):
                    tb0 = F(box); inn = lambda q: fb[0] - 0.02 <= q[0] + q[2] / 2 <= fb[2] + 0.02 and fb[1] - 0.02 <= q[1] + q[3] / 2 <= fb[3] + 0.02
                    t_in = inn(tb0); n0 = len(c)
                    c = [x for x in c if inn(x["box"]) == t_in]
                    drop = n0 - len(c)
                else: drop = 0
                for x in c: x["box"] = bk(x["box"]); x["tpl"] = tb.get(tuple(x["tpl"]), x["tpl"])
                stats = {"zone_dropped": drop}
        else:
            if use_hybrid:
                hyb = RR.find_hybrid_repeats(
                    a,
                    box,
                    boxes=boxes,
                    variant_boxes=variant_boxes_raw,
                    ref_ids=ref_ids_raw,
                    exclude=marks_boxes(r) + rejected,
                    card=r,
                    exemplar_zone=ex_zone,
                    anyzone=bool(b.get("anyzone")),
                    loose=loose,
                    limit=40 if loose else 80,
                    use_quad=True,
                )
                c = hyb["cands"]
                stats = hyb["stats"]
            else:
                c = rug_match.find_repeats(a, box, marks_boxes(r) + rejected, boxes=boxes, loose=loose, limit=30 if loose else 60)
                stats = {}
            drop = int(stats.get("zone_dropped") or 0)
        best = max([x["score"] for x in c] or [0])
        byb = {tuple(m["box"]): m["id"] for m in tpl}
        for x in c:
            if "tier" not in x:
                x["sure"] = x.get("above", True) and x["score"] >= max(0.62, best * 0.8)     # «точно такой же» / «похоже (другой цвет или близкий узор)»
                x["tier"] = "confident" if x["sure"] else "mutation"
                x["certainty"] = "sure" if x["sure"] else "maybe"
            if not x.get("ref") and "tpl" in x:
                x["ref"] = byb.get(tuple(x.pop("tpl")), "")                         # по какой рамке-образцу найдено (её поворот — отсчёт)
            else:
                x.pop("tpl", None)
                x.setdefault("ref", ref_ids_raw[0] if ref_ids_raw else "")
        confident = [x for x in c if x.get("sure")]
        mutations = [x for x in c if not x.get("sure")]
        return {"cands": c, "confident": confident, "mutations": mutations,
                "confident_count": len(confident), "mutation_count": len(mutations),
                "templates": len(boxes), "zone_dropped": drop, "hybrid": bool(use_hybrid),
                "stats": stats, "dbg": _d if ra is not None else {"rect": None}}


    @app.get("/api/open/repeats_dbg")
    def api_repeats_dbg(rid: str, mark: str, loose: int = 0):
        """v12.60: тот же поиск повторов, что и в студии, но только чтение (ничего не сохраняет): что реально считает сервер на этом ковре."""
        r = load(rid); p = img_path(rid); a = cv2.imread(p) if p else None
        if not r or a is None: return JSONResponse({"error": "нет такого ковра"}, 404)
        me = next((m for m in r.get("marks", []) if m["id"] == mark), None)
        if not me: return JSONResponse({"error": "нет такой рамки"}, 404)
        rejected = [m["box"] for m in r.get("marks", []) if m.get("status") == "rejected"]
        g = me.get("group") or me["id"]
        tpl = [m for m in r.get("marks", []) if (m.get("group") or m["id"]) == g and m.get("status") != "rejected"]
        tpl.sort(key=lambda m: (m["id"] != me["id"], m.get("status") != "confirmed", m.get("machine") and m.get("status") != "confirmed"))
        boxes = [m["box"] for m in tpl[:12]] or [me["box"]]
        out = _repeats_run(rid, r, a, me["box"], boxes, tpl, rejected, bool(loose), {})
        out["rot"] = rug_rot(r); out["marks"] = [[m["id"][-5:], m.get("status"), [round(v, 3) for v in m["box"]]] for m in r.get("marks", [])]
        return out

    @app.post("/api/rugs/{rid}/repeats")
    async def api_rug_repeats(rid: str, request: Request):
        """Человек обвёл элемент → ищем такие же на этом фото (с поворотами и отражениями). Ответ — кандидаты, сохраняет клиент."""
        import rug_match
        b = await request.json(); r = load(rid); p = img_path(rid); a = cv2.imread(p) if p else None
        if not r or a is None: return JSONResponse({"error": "нет такого ковра"}, 404)
        box = b.get("box")
        if not box:
            m = next((m for m in r.get("marks", []) if m["id"] == b.get("mark")), None)
            if not m: return JSONResponse({"error": "нет такой рамки"}, 404)
            box = m["box"]
        rejected = [m["box"] for m in r.get("marks", []) if m.get("status") == "rejected"]
        # v11.5: образцы — все рамки этого элемента (группы), кроме отклонённых: повторы в других красках находятся по «своему» образцу
        me = next((m for m in r.get("marks", []) if m["id"] == b.get("mark")), None)
        tpl = []
        if me:
            g = me.get("group") or me["id"]
            tpl = [m for m in r.get("marks", []) if (m.get("group") or m["id"]) == g and m.get("status") != "rejected"]
            tpl.sort(key=lambda m: (m["id"] != me["id"], m.get("status") != "confirmed", m.get("machine") and m.get("status") != "confirmed"))
        boxes = [m["box"] for m in tpl[:12]] or [box]
        loose = bool(b.get("loose"))
        # тяжёлый расчёт — в отдельном потоке: иначе, пока он идёт, сервер не отвечает никому (пропадают миниатюры и т. п.)
        def work(): return _repeats_run(rid, r, a, box, boxes, tpl, rejected, loose, b)
        return await job_wait(work, "поиск повторов")

    def _field_box(rid, r):
        """v12.56: прямоугольник поля в долях выпрямленного ковра [л, в, п, н]: линия поля человека, иначе уверенный кандидат машины"""
        L = (r.get("layout") or {}).get("field"); cv = W = H = None
        if L and L.get("curves"): cv, W, H = L["curves"], L["w"], L["h"]
        else:
            try: m = mesh_info(rid, r)
            except Exception: m = None
            cs = sorted((m or {}).get("cands") or [], key=lambda c: c.get("depth") or 0)
            if cs: cv, W, H = cs[0]["curves"], m["w"], m["h"]                   # машина: самая наружная линия — поле не урезается (верная граница глубже или там же)
        if not cv: return None
        av = lambda k: sum(cv[k]) / max(1, len(cv[k]))
        fb = [av("left") / W, av("top") / H, 1 - av("right") / W, 1 - av("bot") / H]
        fb.append(bool(L and L.get("curves")))
        return fb if 0 < fb[0] < 0.4 and 0 < fb[1] < 0.4 and 0.6 < fb[2] < 1 and 0.6 < fb[3] < 1 else None

    # ---------- v12.31: быстрый поиск повторов (rug_match.find_repeats_v2) и замер «v1 против v2» на подтверждённых группах ----------
    F_REP_ALGO = os.path.join(DATA, "rep_algo.json"); F_REP_EVAL = os.path.join(DATA, "rep_eval.json")
    _rpe = {"run": False, "done": 0, "total": 0, "err": "", "t": 0}

    def _rep_algo_load():
        a = os.environ.get("CPS_REP_ALGO")
        if not a:
            try: a = json.load(open(F_REP_ALGO, encoding="utf-8")).get("repeats")
            except Exception: a = None
        rug_match_mod = __import__("rug_match")
        if a in ("v1", "v2"): rug_match_mod.ALGO["repeats"] = a
    _rep_algo_load()

    def _rep_eval_groups(max_groups):
        """группы с ≥ 3 подтверждёнными рамками на одном ковре: [(rid, [рамки по порядку: сначала нарисованные рукой])]"""
        out = []
        for rid, r in all_rugs_cached().items():
            if r.get("hidden"): continue
            G = {}
            for m in r.get("marks") or []:
                if m.get("status") == "confirmed" and isinstance(m.get("box"), list) and len(m["box"]) == 4:
                    G.setdefault(m.get("group") or m["id"], []).append(m)
            for g, ms in G.items():
                if len(ms) >= 3:
                    ms.sort(key=lambda m: (bool(m.get("machine")), m["id"]))
                    out.append((rid, ms))
        out.sort(key=lambda t: (t[0], t[1][0]["id"]))
        if len(out) > max_groups:                                   # равномерно по списку, чтобы не брать только первые ковры
            step = len(out) / float(max_groups); out = [out[int(i * step)] for i in range(max_groups)]
        return out

    def _rep_eval_run(max_groups=80):
        import rug_match
        try:
            groups = _rep_eval_groups(max_groups); _rpe.update(total=len(groups), done=0, err="")
            rows = []
            for rid, ms in groups:
                def one(rid=rid, ms=ms):
                    r = load(rid); p = img_path(rid); a = cv2.imread(p) if p else None
                    if not r or a is None: return None
                    rq = rect_quad(r); rp = rect_path(rid, r) if rq else None; ra = cv2.imread(rp) if rp else None
                    if ra is not None: fw, _ = rect_boxmap(_mark_quad(r, rq), rid=rid, r=r); img = ra
                    else: fw = lambda b: b; img = a
                    B = [fw(m["box"]) for m in ms]; hand = [not m.get("machine") for m in ms]
                    row = {"rug": rid, "n": len(ms), "size_px": round(float(np.sqrt(B[0][2] * img.shape[1] * B[0][3] * img.shape[0])), 1)}
                    for mode, nt in (("one", 1), ("three", 3)):
                        if len(B) <= nt: continue
                        tg = B[nt:]; th = hand[nt:]
                        for algo in ("v1", "v2"):
                            t0 = time.time()
                            c = rug_match.find_repeats(img, B[0], [], boxes=B[:nt], limit=60, algo=algo)
                            dt = time.time() - t0
                            def inside(x, b):
                                cx, cy = x[0] + x[2] / 2, x[1] + x[3] / 2
                                return b[0] <= cx <= b[0] + b[2] and b[1] <= cy <= b[1] + b[3]
                            got = [any(inside(x["box"], b) for x in c) for b in tg]
                            row[f"{mode}_{algo}"] = {"hit": sum(got), "tg": len(tg), "hand_hit": sum(g for g, h in zip(got, th) if h),
                                                     "hand_tg": sum(th), "ret": len(c), "extra": sum(1 for x in c if not any(inside(x["box"], b) for b in tg)),
                                                     "sec": round(dt, 2)}
                    return row
                try:
                    x = heavy(one, "замер поиска повторов")
                    if x: rows.append(x)
                except Exception as e: _rpe["err"] = f"{rid}: {e}"[:200]
                _rpe["done"] += 1
            summ = {}
            for mode in ("one", "three"):
                for algo in ("v1", "v2"):
                    R_ = [x[f"{mode}_{algo}"] for x in rows if f"{mode}_{algo}" in x]
                    if not R_: continue
                    sm = lambda k: sum(v[k] for v in R_)
                    secs = sorted(v["sec"] for v in R_)
                    summ[f"{mode}_{algo}"] = {"groups": len(R_), "found": f"{sm('hit')}/{sm('tg')}", "recall": round(sm("hit") / max(1, sm("tg")), 3),
                                              "hand_recall": round(sm("hand_hit") / max(1, sm("hand_tg")), 3), "hand_tg": sm("hand_tg"),
                                              "extra": sm("extra"), "sec_total": round(sum(secs), 1), "sec_median": secs[len(secs) // 2], "sec_max": secs[-1]}
            ev = {"t": int(time.time()), "groups": len(rows), "summary": summ, "rows": rows}
            # переключение: v2 — если находит не меньше (−1 п.) и в «трёх образцах» быстрее
            a1, a2 = summ.get("three_v1") or summ.get("one_v1"), summ.get("three_v2") or summ.get("one_v2")
            if a1 and a2 and len(rows) >= 10:
                pick = "v2" if a2["recall"] >= a1["recall"] - 0.01 and a2["sec_total"] < a1["sec_total"] else "v1"
                ev["pick"] = pick
                json.dump({"repeats": pick, "t": ev["t"], "why": {"v1": a1, "v2": a2}}, open(F_REP_ALGO, "w", encoding="utf-8"), ensure_ascii=False)
                _rep_algo_load()
            with open(F_REP_EVAL, "w", encoding="utf-8") as f: json.dump(ev, f, ensure_ascii=False, indent=1)
        except Exception as e:
            import traceback; traceback.print_exc(); _rpe["err"] = str(e)[:200]
        finally:
            _rpe["run"] = False; _rpe["t"] = time.time()

    @app.get("/api/open/rep_eval")
    def api_rep_eval(run: int = 0, n: int = 80, rows: int = 0):
        """замер поиска повторов: v1 (перебор) против v2 (грубо → точно). run=1 — пересчитать в фоне (минуты), n — сколько групп;
        по итогу сервер сам выбирает способ (DATA/rep_algo.json; CPS_REP_ALGO в окружении важнее)"""
        if run and not _rpe["run"]:
            _rpe["run"] = True; threading.Thread(target=_rep_eval_run, args=(max(5, min(400, n)),), daemon=True, name="rep-eval").start()
        ev = None
        try: ev = json.load(open(F_REP_EVAL, encoding="utf-8"))
        except Exception: pass
        if ev and not rows: ev = {k: v for k, v in ev.items() if k != "rows"}
        import rug_match
        return {"algo": rug_match.ALGO["repeats"], **_rpe, "eval": ev}

    def _sym_find(r, a, g, src_ids=None):
        """v11.69: парные места по симметрии ковра. Каждая подтверждённая рамка группы g (или src_ids) зеркалится относительно
        осей ковра (по 4 углам: слева↔справа, сверху↔снизу, по диагонали = поворот на 180°); вокруг предсказанного места
        ищется лучшее совпадение сетью сравнения (DINOv3, овал) по всем образцам группы. a — фото (BGR, любой размер).
        → [{box, score, angle, flip, ref, why}] — angle/flip относительно рамки-источника ref."""
        import element_embed as EE
        q = (r.get("layout") or {}).get("quad") or ((r.get("auto") or {}).get("ref_quad") or {}).get("quad")
        if not q or len(q) != 4 or not EE.available("match"): return []
        a = EE.small(a, "match"); h, w = a.shape[:2]
        Qp = np.float32([[p[0] * w, p[1] * h] for p in q]); U = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        Hf = cv2.getPerspectiveTransform(Qp, U); Hb = cv2.getPerspectiveTransform(U, Qp)
        ms = [m for m in r.get("marks") or [] if isinstance(m.get("box"), list)]
        grp = [m for m in ms if (m.get("group") or m["id"]) == g]
        cf = sorted([m for m in grp if m.get("status") == "confirmed"], key=lambda m: (bool(m.get("machine")), -m["box"][2] * m["box"][3]))
        src = [m for m in grp if m["id"] in set(src_ids)] if src_ids else cf
        src = [m for m in src if m.get("status") != "rejected"]
        if not src: return []
        S0 = (cf or src)[0]["box"]; more = [m["box"] for m in (cf or src)[1:5]]
        thr = EE.meta("match").get("thr_pre"); thr = 0.8 if thr is None else float(thr)
        taken = [m["box"] for m in ms if m.get("status") != "rejected" or (m.get("group") or m["id"]) == g]
        def iou(p, s):
            ix = max(0, min(p[0] + p[2], s[0] + s[2]) - max(p[0], s[0])); iy = max(0, min(p[1] + p[3], s[1] + s[3]) - max(p[1], s[1])); i = ix * iy
            return i / (p[2] * p[3] + s[2] * s[3] - i + 1e-9)
        out = []
        for m in src:
            x, y, bw, bh = m["box"]
            pts = cv2.perspectiveTransform(np.float32([[[x * w, y * h], [(x + bw) * w, y * h], [(x + bw) * w, (y + bh) * h], [x * w, (y + bh) * h]]]), Hf)[0]
            for why, f, (ra, rf) in (("слева↔справа", lambda u, v: (1 - u, v), (0, 1)), ("сверху↔снизу", lambda u, v: (u, 1 - v), (180, 1)), ("напротив (180°)", lambda u, v: (1 - u, 1 - v), (180, 0))):
                mp = cv2.perspectiveTransform(np.float32([[f(float(u), float(v)) for u, v in pts]]), Hb)[0]
                x0, y0 = mp[:, 0].min() / w, mp[:, 1].min() / h; pb = [float(x0), float(y0), float(mp[:, 0].max() / w - x0), float(mp[:, 1].max() / h - y0)]
                if pb[2] <= 0 or pb[3] <= 0 or iou(pb, m["box"]) >= 0.3: continue           # элемент на оси (медальон) — пары нет
                if any(iou(pb, t) >= 0.3 for t in taken): continue                         # там уже есть рамка
                C = [[pb[0] + dx * pb[2], pb[1] + dy * pb[3], pb[2] * k, pb[3] * k] for k in (0.9, 1.0, 1.1) for dx in (-0.25, -0.12, 0, 0.12, 0.25) for dy in (-0.25, -0.12, 0, 0.12, 0.25)]
                C = [c for c in C if c[0] >= 0 and c[1] >= 0 and c[0] + c[2] <= 1 and c[1] + c[3] <= 1]
                if not C: continue
                sv = EE.verify(a, S0, C, more) or []
                if not sv: continue
                i = int(np.argmax(sv))
                if sv[i] < thr: continue
                bb = [round(v, 5) for v in C[i]]
                if any(iou(bb, t) >= 0.3 for t in taken + [o["box"] for o in out]): continue
                out.append({"box": bb, "score": round(float(sv[i]), 3), "angle": ra, "flip": rf, "ref": m["id"], "why": why})
        return out

    @app.post("/api/rugs/{rid}/symmetry")
    async def api_rug_symmetry(rid: str, request: Request):
        """v11.69: «парные места» — по симметрии ковра предложить, где ещё стоит этот элемент (см. _sym_find)"""
        b = await request.json(); r = load(rid); p = img_path(rid)
        if not r or not p: return JSONResponse({"error": "нет такого ковра"}, 404)
        me = next((m for m in r.get("marks", []) if m["id"] == b.get("mark")), None)
        if not me: return JSONResponse({"error": "нет такой рамки"}, 404)
        if not ((r.get("layout") or {}).get("quad") or ((r.get("auto") or {}).get("ref_quad") or {}).get("quad")):
            return {"cands": [], "error": "нужны 4 угла ковра — поставьте их (Z)"}
        g = me.get("group") or me["id"]; ids = None if me.get("status") == "confirmed" else [me["id"]]
        def work():
            a = read_small(p, 1400)
            if a is None: return {"cands": []}
            return {"cands": _sym_find(r, a, g, ids)}
        return await job_wait(work, "парные места (симметрия)")

    def scale_of(r, W, H):
        """Сколько пикселей фото на один узел: по любой рамке со схемой (лучше подтверждённой)."""
        ms = sorted([m for m in r.get("marks", []) if m.get("scheme") and m.get("status") != "rejected"], key=lambda m: m.get("status") != "confirmed")
        for m in ms:
            q = cv2.imread(os.path.join(D_OUT, m["scheme"] + ".png"), cv2.IMREAD_UNCHANGED)
            if q is None: continue
            kh, kw = q.shape[:2]
            if (m.get("angle") or 0) in (90, 270): kh, kw = kw, kh
            return m["box"][2] * W / kw, m["box"][3] * H / kh, m
        return None

    @app.get("/api/rugs/{rid}/scale")
    def api_rug_scale(rid: str, scheme: str = "", angle: int = 0):
        """T-123: физический масштаб px_per_knot по подтверждённым рамкам со схемой и ожидаемый размер целевой схемы."""
        rid = os.path.basename(rid)
        r = load(rid)
        if not r:
            return JSONResponse({"error": "нет такого ковра"}, status_code=404)
        dims = img_size(rid, r)
        W, H = (int(dims[0]), int(dims[1])) if dims else (int(r.get("w") or 1000), int(r.get("h") or 1400))
        info = KS.compute_rug_px_per_knot(r, W, H, work_dir=D_WORK, out_dir=D_OUT)
        exp = None
        if scheme and info.get("has_scale"):
            wh = KS.scheme_knots_wh(scheme, work_dir=D_WORK, out_dir=D_OUT)
            if wh:
                exp = KS.expected_box_px(wh, info, angle=angle)
        return {"ok": True, "rid": rid, "w": W, "h": H, **info, "status": KS.scale_status(r),
                **({"scheme": scheme, "expected_box_px": exp} if exp else {})}

    @app.post("/api/rugs/{rid}/scheme_find")
    async def api_rug_scheme_find(rid: str, request: Request):
        """Ищем на фото элемент по схеме студии (приоритетно на выпрямленном ковре); масштаб — по уже отмеченному элементу со схемой.
        at=[x,y] — элемент перетащили на ковёр в эту точку: ищем только рядом, а если масштаба ещё нет — ставим рамку примерно."""
        import rug_match
        b = await request.json(); r = load(rid); p = img_path(rid); a = cv2.imread(p) if p else None
        if not r or a is None: return JSONResponse({"error": "нет такого ковра"}, 404)
        q = cv2.imread(os.path.join(D_OUT, os.path.basename(b.get("scheme") or "") + ".png"), cv2.IMREAD_UNCHANGED)
        if q is None: return JSONResponse({"error": "у этой схемы нет картинки (рисунок не закончен в студии)"}, 404)
        rq = rect_quad(r); rp = rect_path(rid, r) if rq else None; ra = cv2.imread(rp) if rp else None
        if ra is not None:
            fw, bk = rect_boxmap(_mark_quad(r, rq), rid=rid, r=r)
            img = ra; H, W = ra.shape[:2]
            excl = [fw(bx) for bx in marks_boxes(r)]
            sc_raw = scale_of(r, a.shape[1], a.shape[0])
            if sc_raw:
                ref = sc_raw[2]; rb = fw(ref["box"])
                rq_ref = cv2.imread(os.path.join(D_OUT, ref["scheme"] + ".png"), cv2.IMREAD_UNCHANGED)
                if rq_ref is not None:
                    rkh, rkw = rq_ref.shape[:2]
                    if (ref.get("angle") or 0) in (90, 270): rkh, rkw = rkw, rkh
                    sc = (rb[2] * W / rkw, rb[3] * H / rkh, ref)
                else:
                    sc = (sc_raw[0] * (W / a.shape[1]), sc_raw[1] * (H / a.shape[0]), ref)
            else:
                sc = None
        else:
            fw = bk = lambda bx: bx
            img = a; H, W = a.shape[:2]
            excl = marks_boxes(r)
            sc = scale_of(r, W, H)
        kh, kw = q.shape[:2]; at_raw = b.get("at")
        if at_raw and ra is not None:
            ab = fw([float(at_raw[0]), float(at_raw[1]), 0.0, 0.0])
            at = [ab[0], ab[1]]
        else:
            at = at_raw
        if not sc and not at:
            return JSONResponse({"error": "сначала обведите на этом ковре хотя бы один элемент и выберите ему схему — по нему машина поймёт масштаб (сколько пикселей в узле)"}, 400)
        if sc: kx, ky, ref = sc
        else: kx = ky = min(W, H) / 7 / max(kw, kh); ref = None
        guess = None; region = None
        if at:
            gw, gh = kw * kx / W, kh * ky / H
            guess = [max(0, min(1 - gw, at[0] - gw / 2)), max(0, min(1 - gh, at[1] - gh / 2)), gw, gh]
            region = [max(0, at[0] - gw * 1.3), max(0, at[1] - gh * 1.3), 0, 0]
            region[2] = min(1 - region[0], gw * 2.6); region[3] = min(1 - region[1], gh * 2.6)
        c = await run_in_threadpool(heavy, lambda: rug_match.find_scheme(img, q, kx, ky, exclude=[] if at else excl, limit=1 if at else 3, region=region), "поиск по схеме", True)
        if ra is not None:
            for x in c:
                x["box"] = bk(x["box"])
            if guess is not None:
                guess = bk(guess)
        return {"cands": c, "scale": [round(kx, 2), round(ky, 2)], "ref": ref["id"] if ref else "", "guess": guess, "scale_known": bool(sc), "rect": ra is not None}

    _sizes = {}

    def img_size(rid, r=None):
        """размер фото (ширина, высота) — чтобы видеть, у какого двойника фото крупнее"""
        p = img_path(rid)
        if not p: return None
        k = (p, os.path.getmtime(p))
        if k not in _sizes: _sizes[k] = file_dims(p)          # v11.11: только заголовок файла — раньше фото декодировалось целиком (гигабайты при старте)
        return _sizes[k]

    _H = {}

    @app.post("/api/rugs/{rid}/transfer")
    async def api_rug_transfer(rid: str, request: Request):
        """Перенести разметку с фото rid на фото двойника (тот же ковёр, другой источник): фото совмещаются по точкам (SIFT),
        рамки переводятся в координаты другого фото. Перенесённые рамки — предложения (пунктир «?»), их проверяет человек."""
        import rug_match
        b = await request.json(); dst = b.get("to") or ""; who = user(request)
        r = load(rid); o = load(dst)
        pa, pb = img_path(rid), img_path(dst)
        if not r or not o or not pa or not pb: return JSONResponse({"error": "нет такого ковра или фото"}, 404)
        key = (pa, pb, os.path.getmtime(pa), os.path.getmtime(pb))
        if key not in _H:
            A, B = cv2.imread(pa), cv2.imread(pb)
            if len(_H) >= 100: _H.pop(next(iter(_H)))
            _H[key] = await run_in_threadpool(heavy, lambda: rug_match.align(A, B), "совмещение фото")
        H, n = _H[key]
        if H is None:
            return JSONResponse({"error": f"не получилось совместить фото (общих точек: {n}) — возможно, это всё-таки разные ковры или фото слишком разные"}, 400)
        made = skipped = 0
        with _lock:
            o = load(dst); have = {m["id"] for m in o.get("marks", [])}
            def iou(p, q):
                ix = max(0, min(p[0] + p[2], q[0] + q[2]) - max(p[0], q[0])); iy = max(0, min(p[1] + p[3], q[1] + q[3]) - max(p[1], q[1]))
                u = p[2] * p[3] + q[2] * q[3] - ix * iy
                return ix * iy / u if u > 0 else 0
            for m in r.get("marks", []):
                if m.get("status") == "rejected": continue
                nid = "x" + m["id"]
                if nid in have: skipped += 1; continue
                box, ang = rug_match.map_box(H, m["box"])
                if not box or any(iou(box, q["box"]) > 0.5 for q in o.get("marks", [])): skipped += 1; continue
                g = m.get("group") or ""
                o.setdefault("marks", []).append({**{k: m.get(k, "") for k in ("zone", "motif", "motif_text", "scheme", "certainty", "note")},
                    "id": nid, "box": box, "group": ("x" + g) if g else "", "angle": ((m.get("angle") or 0) + ang) % 360, "flip": m.get("flip") or 0,
                    "status": "proposed", "machine": 1, "score": 0, "xfer": rid,
                    "by": "перенесено с двойника → " + who, "at": int(time.time()), "confirmed_by": "", "confirmed_at": 0})
                made += 1
            o["updated"], o["updated_by"] = int(time.time()), who; save(o)
        return {"made": made, "skipped": skipped, "points": n}

    @app.post("/api/rugs/{rid}/split_detect")
    def api_rug_split_detect(rid: str):
        import rug_match
        p = img_path(rid); a = cv2.imread(p) if p else None
        if a is None: return JSONResponse({"error": "нет фото"}, 404)
        return {"parts": rug_match.find_carpets(a)}

    def part_title(r, fig, i, n):
        """название части разворота: подпись рисунка из книги, иначе «… · ковёр i из n»"""
        if fig and (fig.get("title") or fig.get("caption") or fig.get("label")):
            return fig.get("title") or ", ".join(x for x in (fig.get("label"), fig.get("caption")) if x)
        base = re.sub(r" · ковёр \d+ из \d+$", "", r.get("title") or r["id"])
        return base + f" · ковёр {i + 1} из {n}"

    def apply_part(n, r, fig, i, cnt, box):
        """паспорт части: всё, что знали о развороте, + подпись своего рисунка (если книга дала подписи по порядку).
        Заполненные человеком поля части не трогаем."""
        for k in PASS_FIELDS:
            if not n.get(k) and r.get(k): n[k] = r[k]
        cat = {**(r.get("cat") or {}), "part": i + 1, "parts": cnt}
        cat.pop("page_figs", None)
        if fig:
            for k, v in (("school", fig.get("school")), ("composition", comp_id(fig.get("composition") or "")), ("date", fig.get("date")),
                         ("technique", fig.get("technique")), ("museum", fig.get("museum")), ("inv", fig.get("inv"))):
                if v and (not n.get(k) or n.get(k) == (n.get("cat") or {}).get(k) or n.get(k) == r.get(k)): n[k] = v
            if fig.get("text") and (not n.get("notes") or n.get("notes") == r.get("notes")): n["notes"] = fig["text"]
            cat.update(names=[x for x in (fig.get("composition"), fig.get("caption")) if x], school_why=fig.get("school_why", ""),
                       composition_name=fig.get("composition", ""), text=fig.get("text", ""), fragment=bool(fig.get("fragment")),
                       fig_label=fig.get("label", ""), ambiguous=False, **{k: n.get(k, "") for k in ("school", "composition", "date", "technique")})
        else: cat["ambiguous"] = True
        n["cat"] = cat
        auto = not n.get("title") or re.search(r" · ковёр \d+ из \d+$", n.get("title") or "") or n.get("title") == (n.get("_auto_title") or "")
        if auto: n["title"] = n["_auto_title"] = part_title(r, fig, i, cnt)
        n["split_from"] = r["id"]; n["split_box"] = [round(float(v), 5) for v in box]; n["split_n"] = i
        n["src_id"] = (r.get("src_id") or r["id"]) + f"#{i + 1}"
        # двойники разворота — кандидаты и для части (человек отметит ✓ / ✗ у той части, где этот ковёр)
        have = {x.get("id") for x in n.get("same") or []}
        for x in r.get("same") or []:
            if x.get("id") and x["id"] not in have: n.setdefault("same", []).append({"id": x["id"], "score": x.get("score", 0), "via": r["id"]})

    def remap(m, ob, nb):
        """рамка в координатах старой вырезки → в координатах новой (при правке разделения)"""
        bx, by, bw, bh = m["box"]
        ax, ay = ob[0] + bx * ob[2], ob[1] + by * ob[3]; aw, ah = bw * ob[2], bh * ob[3]
        x0, y0 = max(ax, nb[0]), max(ay, nb[1]); x1, y1 = min(ax + aw, nb[0] + nb[2]), min(ay + ah, nb[1] + nb[3])
        if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) < 0.5 * aw * ah: return None
        return [round((x0 - nb[0]) / nb[2], 5), round((y0 - nb[1]) / nb[3], 5), round((x1 - x0) / nb[2], 5), round((y1 - y0) / nb[3], 5)]

    @app.post("/api/rugs_comp_accept")
    async def api_rugs_comp_accept(request: Request):
        """принять предложенный тип ковра: ids — у этих ковров; all + kind — у всех, где он предложен этим способом (title / twin)"""
        b = await request.json(); who = user(request); n = 0; now = int(time.time())
        ids = b.get("ids") or ([f[:-5] for f in os.listdir(D_RUGS) if f.endswith(".json")] if b.get("all") else [])
        with _lock:
            for rid in ids:
                r = load(rid)
                if not r or r.get("dup_of"): continue
                g = comp_guess(r)
                if not g or (b.get("kind") and g["kind"] != b["kind"]): continue
                r["composition"] = g["id"]; r["composition_by"] = f"{who} (предложено: {g['why']})"; r["updated"], r["updated_by"] = now, who
                school_by_type(r); save(r); n += 1
        return {"ok": True, "n": n}

    @app.post("/api/rugs_school_from_type")
    async def api_rugs_school_from_type(request: Request):
        """v11.85: у всех ковров с типом и без школы ставит школу типа (если у типа по словарю одна школа)"""
        who = user(request); n = 0; now = int(time.time())
        with _lock:
            for f in os.listdir(D_RUGS):
                if not f.endswith(".json"): continue
                r = load(f[:-5])
                if not r or r.get("dup_of") or not school_by_type(r): continue
                r["updated"], r["updated_by"] = now, who; save(r); n += 1
        return {"ok": True, "n": n}

    def split_do(rid, b, who):
        """Фото с несколькими коврами (разворот книги) → отдельные карточки, в порядке, который задал человек.
        Каждая часть получает паспорт разворота и, если есть, подпись своего рисунка из книги (figs — номер подписи для каждой части).
        Повторный вызов = правка разделения: части с указанным id перерезаются (их рамки переносятся), лишние удаляются.
        Исходная карточка скрывается, не удаляется."""
        parts = b.get("parts") or []; ids = b.get("ids") or []; fsel = b.get("figs") or []
        r = load(rid); p = img_path(rid); a = cv2.imread(p) if p else None
        if not r or a is None: return JSONResponse({"error": "нет такого ковра"}, 404)
        if len(parts) < 1: return JSONResponse({"error": "нет частей"}, 400)
        H, W = a.shape[:2]; made = []; pf = (r.get("cat") or {}).get("page_figs") or []
        with _lock:
            old = list(r.get("split_into") or []); keep = set()
            for i, box in enumerate(parts):
                x, y, w, h = [float(v) for v in box]
                x0, y0 = max(0, int(x * W)), max(0, int(y * H)); x1, y1 = min(W, int((x + w) * W)), min(H, int((y + h) * H))
                if x1 - x0 < 20 or y1 - y0 < 20: continue
                fi = fsel[i] if i < len(fsel) else None
                fig = pf[fi] if isinstance(fi, int) and 0 <= fi < len(pf) else (pf[i] if fi is None and len(pf) == len(parts) else None)
                cid = ids[i] if i < len(ids) else None
                n = load(cid) if cid and cid in old else None
                nid = n["id"] if n else new_id(rid + f"_{i + 1}")
                wd, ht = store_image(nid, cv2.imencode(".jpg", a[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
                if n:
                    ob = n.get("split_box"); nb = [x, y, w, h]
                    if ob:
                        ms = []
                        for m in n.get("marks", []):
                            bb = remap(m, ob, nb)
                            if bb: ms.append({**m, "box": bb})
                        n["marks"] = ms
                    n["w"], n["h"] = wd, ht
                else:
                    n = blank(nid, source=r.get("source", ""), w=wd, h=ht)
                    # рамки исходного фото, целиком попавшие в эту часть, переносим (в координатах части)
                    for m in r.get("marks", []):
                        bx, by, bw, bh = m["box"]
                        if bx >= x and by >= y and bx + bw <= x + w and by + bh <= y + h:
                            n["marks"].append({**m, "box": [round((bx - x) / w, 5), round((by - y) / h, 5), round(bw / w, 5), round(bh / h, 5)]})
                apply_part(n, r, fig, len(made), len(parts), [x, y, w, h])
                n["updated"] = int(time.time()); save(n); made.append(nid); keep.add(nid)
            for c in old:
                if c not in keep: api_rug_del(c)
            r["split_into"] = made; r["split_by"] = who; r["updated"] = int(time.time()); save(r)
        return {"made": made}

    @app.post("/api/rugs/{rid}/split")
    async def api_rug_split(rid: str, request: Request):
        return split_do(rid, await request.json(), user(request))

    @app.get("/api/rugs/{rid}/split_parts")
    def api_rug_split_parts(rid: str):
        """текущее разделение (для правки): рамки частей в порядке, их id, подписи рисунков страницы"""
        r = load(rid)
        if not r: return JSONResponse({"error": "нет такого ковра"}, 404)
        out = []
        for c in r.get("split_into") or []:
            n = load(c) or {}
            out.append({"id": c, "box": n.get("split_box"), "title": n.get("title", ""), "n": len(n.get("marks", [])), "fig": (n.get("cat") or {}).get("fig_label", "")})
        return {"parts": out, "page_figs": (r.get("cat") or {}).get("page_figs") or []}

    def repair_parts():
        """v10.26: у частей, разрезанных до этой версии, паспорт был почти пустой, а место на развороте не записано.
        Дополняем пустые поля из исходного фото и находим, где часть лежала на развороте (по совпадающим точкам)."""
        import rug_match
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            try:
                n = load(f[:-5])
                if not n or not n.get("split_from") or n.get("_repaired"): continue
                r = load(n["split_from"])
                if not r: continue
                kids = r.get("split_into") or []
                i = kids.index(n["id"]) if n["id"] in kids else 0
                box = n.get("split_box")
                if not box:
                    pa, pb = img_path(n["id"]), img_path(r["id"])
                    A, B = (cv2.imread(pa) if pa else None), (cv2.imread(pb) if pb else None)
                    if A is not None and B is not None:
                        Hm, _ = rug_match.align(A, B)
                        if Hm is not None: box, _a = rug_match.map_box(Hm, [0, 0, 1, 1])
                with _lock:
                    n = load(n["id"])
                    pf = (r.get("cat") or {}).get("page_figs") or []
                    apply_part(n, r, pf[i] if len(pf) == len(kids) else None, i, len(kids), box or [0, 0, 1, 1])
                    if not box: n.pop("split_box", None)
                    n["_repaired"] = 1; save(n)
            except Exception as e:
                print("repair_parts:", f, e)

    @app.post("/api/rugs/{rid}/unsplit")
    def api_rug_unsplit(rid: str):
        """Отменить разделение: части удаляются, исходная карточка снова видна."""
        r = load(rid)
        if not r: return JSONResponse({"error": "нет такого ковра"}, 404)
        for c in r.get("split_into") or []: api_rug_del(c)
        r.pop("split_into", None); save(r)
        return {"ok": True}

    scan = {"running": False, "done": 0, "total": 0, "found": 0}

    @app.get("/api/rugs_multi")
    def api_rugs_multi_state(): return scan

    @app.post("/api/rugs_multi")
    def api_rugs_multi():
        """Пройти все фото и пометить те, где похоже на несколько ковров (развороты книг)."""
        import rug_match
        if scan["running"]: return scan
        ids = [f[:-5] for f in os.listdir(D_RUGS) if f.endswith(".json")]

        def run():
            scan.update(running=True, done=0, total=len(ids), found=0)
            for rid in ids:
                try:
                    r = load(rid)
                    if r and "multi" not in r and not r.get("split_into") and not r.get("split_from"):
                        p = img_path(rid); a = cv2.imread(p) if p else None
                        if a is not None:
                            parts = rug_match.find_carpets(a)
                            with _lock:
                                r = load(rid); r["multi"] = parts; save(r)
                    if r and r.get("multi"): scan["found"] += 1
                except Exception: pass
                scan["done"] += 1
            scan["running"] = False
        threading.Thread(target=run, daemon=True).start()
        return scan

    # ---------------- картинки ----------------
    def img_path(rid):
        p = os.path.join(D_IMG, rid + ".jpg")
        if os.path.exists(p): return p
        r = load(rid) or {}
        q = os.path.join(D_LIB, r.get("lib_img") or ("img/" + rid + ".jpg"))
        return q if os.path.exists(q) else None

    # ---------- v11.39: микрозадачи для телефона (/m) ----------
    # Каждая карточка — один вопрос про один ковёр. Отвечать может любой вошедший (и наблюдатель).
    # Решение применяется, когда у одного ответа набрался вес ≥2: админ/редактор = 2, остальные = 1 (то есть двое согласных проверяющих).
    # Контрольные карточки (≈1 из 6): ковёр с углами, подтверждёнными вручную, — показываем верные углы или нарочно сдвинутый угол; так считаем внимательность.
    D_MICRO = os.path.join(DATA, "micro.jsonl")
    _mc = {}; _ctl_tok = {}
    _fmm = {"t": 0, "m": 0}

    def _fm_mtime():
        if time.time() - _fmm["t"] > 30:
            import frame_model
            try: _fmm["m"] = os.path.getmtime(frame_model.PATH)
            except OSError: _fmm["m"] = 0
            _fmm["t"] = time.time()
        return _fmm["m"]

    # v11.45: кадр — три значения плюс «не ковёр» (решение владельца 10.11). «Целый» включает «чуть вылез за кадр»:
    # срезано меньше ~3 % по одному краю и узор не потерян. «Деталь» — снят кусок ковра, целого на фото нет.
    # Прежний ответ «fragment» снят: им помечали в основном рваные ковры, а это теперь галочка «повреждён».
    FR_ANS = ("whole", "cropped", "detail", "not_rug", "multi")
    FR_OLD = ("fragment",)                                                       # спрашиваем заново: такого ответа больше нет
    EDGE_FL = ("wavy", "skew", "damaged")
    # v11.52: ещё четыре вида карточек. Голоса: r.micro[вид][ключ][человек] = {a, w, t}; ключ — рамка / группа рамок / тип / второй ковёр пары.
    MORE = ("marks", "name", "comp", "same", "split")
    KINDS = ("quad", "frame") + MORE + ("cdup", "xsame", "rsame", "field", "tw", "sch", "rcmp", "edge", "xfind", "ecl", "fra", "scheme_match", "recolor")
    KINDS_OFF = ("same", "rsame", "rcmp", "ecl")             # v11.86: пары по одной заменены карточкой «двойники ковра» (tw); старые виды — только по выбору

    # v11.56: «дубли» — пары понятий Carpet DNA с почти одинаковым названием (cps/concept_dups.json). Это вопрос о словах, не о фото:
    # ответы лежат отдельно от ковров, в DATA/concept_dups_votes.json; решение (вес ≥2) читает /api/concept_dups, слияние делается в модели вручную.
    F_CDUP = os.path.join(DATA, "concept_dups_votes.json"); _cd = {}

    def _cdup_pairs():
        if "p" not in _cd:
            try:
                with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "concept_dups.json"), encoding="utf-8") as f: _cd["p"] = json.load(f).get("pairs", [])
            except (OSError, ValueError): _cd["p"] = []
        return _cd["p"]

    def _cdup_votes():
        try:
            with open(F_CDUP, encoding="utf-8") as f: return json.load(f)
        except (OSError, ValueError): return {}

    def _cdup_verdict(d):
        return next((v for v in ("same", "diff") if sum(x["w"] for x in d.values() if x["a"] == v) >= 2), None)

    def _cdup_queue(me):
        V = _cdup_votes()
        return [{"type": "cdup", "pid": p["id"], "a": p["a"], "b": p["b"]} for p in _cdup_pairs() if me not in V.get(p["id"], {}) and not _cdup_verdict(V.get(p["id"], {}))]

    def _cdup_answer(me, role, a, body, rec):
        pid = str(body.get("pid", ""))
        if a not in ("same", "diff", "skip") or not any(p["id"] == pid for p in _cdup_pairs()): return JSONResponse({"error": "ответ?"}, status_code=400)
        with _lock:
            V = _cdup_votes(); d = V.setdefault(pid, {}); d[me] = {"a": a, "w": 0 if a == "skip" else _wt(role), "t": rec["t"]}
            tmp = F_CDUP + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f: json.dump(V, f, ensure_ascii=False, indent=1)
            os.replace(tmp, F_CDUP)
            v = _cdup_verdict(d); rec["pid"] = pid
            if v: rec["applied"] = "cdup:" + v
            _mlog(rec)
        return {"ok": True, "applied": ("cdup:" + v) if v else None}

    @app.get("/api/concept_dups")
    def api_concept_dups():
        """пары-кандидаты и что по ним решили люди (для переноса решений в модель Carpet DNA)"""
        V = _cdup_votes()
        return {"pairs": [{"id": p["id"], "a": p["a"]["az"], "b": p["b"]["az"], "verdict": _cdup_verdict(V.get(p["id"], {})),
                           "votes": {u: x["a"] for u, x in V.get(p["id"], {}).items()}} for p in _cdup_pairs()]}

    def _rc(r):
        """v12.03: перепроверка — человек ответил раньше, чем модель по картинке, и модель уверенно с ним не согласна"""
        v = _vf_of(r)
        if not v or v["conf"] < VF_THR or r.get("frame_by") not in ("micro", "hand") or r.get("frame") not in FR_ANS or r.get("frame") == v["frame"]: return False
        ts = [(x or {}).get("t", 0) for x in ((r.get("micro") or {}).get("frame") or {}).values()]
        return (max(ts) if ts else 0) < v.get("t", 0)

    def _mrow(rid):
        """короткая запись для очереди (кэш по времени изменения файла)"""
        f = os.path.join(D_RUGS, rid + ".json")
        import frame_model
        try: st = os.stat(f); k = (st.st_mtime_ns, st.st_size, _fm_mtime(), _rn.get("t", 0))     # v11.91: новая модель «кадр» — пересчитать вероятность; v12.06: новые соседи по картинке
        except OSError: return None
        c = _mc.get(rid)
        if c and c[0] == k: return c[1]
        r = load(rid)
        if not r: return None
        L = r.get("layout") or {}; a = r.get("auto") or {}; m = r.get("micro") or {}
        import frame_model
        try: pw = frame_model.p_whole(r)
        except Exception: pw = None
        row = {"id": rid, "use": use_of(r)[0], "seen": bool(a), "pw": pw, "conf": a.get("conf", 0), "aframe": a.get("frame"), "frame": r.get("frame", ""),
               "frame_by": r.get("frame_by", ""), "qs": L.get("quad_status", ""), "quad": L.get("quad"), "edge": r.get("edge") or {}, "aquad": a.get("quad"),
               "who": {t: list((m.get(t) or {}).keys()) for t in ("frame", "quad")}, "title": _mtitle(r), "w": r.get("w"), "h": r.get("h"),
               "vquad": ((a.get("vlm_quad") or {}).get("quad")) if ((a.get("vlm_quad") or {}).get("v", 1) >= vlm_corners.VERSION) else None,   # v11.47/v11.50: углы модели (старые v1 — без уточнения — пересчитываются)
               "fr_old": r.get("frame") in FR_OLD,                                # применён снятый ответ — спросить заново
               "vf": _vf_of(r), "rc": _rc(r),                                     # v12.03: ответ модели по картинке; спор с прежним ответом человека — перепроверка
               "old_who": [u for u, v in (m.get("frame") or {}).items() if (v or {}).get("a") in FR_OLD],
               "ctl": L.get("quad_status") == "confirmed" and r.get("tri") != "micro" and bool(L.get("quad")) and not r.get("edge"),
               "ef": bool(edge_fix_of(r)),                                         # v12.33: край поправлен человеком
               "es": r.get("esearch") or {}}                                       # v11.58: группы, где сеть уже искала повторы
        # v11.52: карточки «элементы», «имена», «тип», «двойники» — всё нужное для очередей берём здесь же, чтобы не читать ковры заново
        dead = bool(r.get("dup_of") or r.get("hidden") or r.get("split_into") or r.get("multi") or r.get("frame") == "multi")
        mk = [{"id": x["id"], "g": x.get("group") or x["id"], "st": x.get("status"), "box": x["box"], "sc": x.get("scheme") or "",
               "nm": bool(x.get("motif") or x.get("motif_text")), "mo": x.get("motif") or "", "mach": bool(x.get("machine")), "nw": bool(x.get("near_wait")),
               "zone": x.get("zone") or "", "angle": x.get("angle") or 0, "flip": x.get("flip") or 0, "rc": bool(x.get("recolor")),
               "sby": x.get("scheme_by") or x.get("named_by") or ("micro" if x.get("by") == "micro" else ""),
               "sc_cands": x.get("scheme_cands") or [],
               "et": str(x.get("note") or "")[8:].split(" ·")[0].strip() if x.get("machine") and str(x.get("note") or "").startswith("эталон: ") else ""}
              for x in r.get("marks") or [] if x.get("id") and isinstance(x.get("box"), list) and len(x["box"]) == 4]
        cg = None
        if not dead and r.get("composition") not in BYID:
            try: cg = comp_guess(r)
            except Exception: cg = None
        ok_, ch_ = r.get("same_ok") or {}, r.get("same_chk") or {}; sm = []; sev = {}
        for x in r.get("same") or []:
            o = x.get("id")
            if not o or ok_.get(o) is not None: continue                         # человек уже решил
            c = ch_.get(o) or {}
            und = (c.get("v") == "maybe") if (c.get("ver") or 1) >= 2 else not ((x.get("score") or 0) >= 60 or x.get("inv"))
            if und:                                                              # машина не уверена — спросить человека
                sm.append(o); sev[o] = {"sc": x.get("score") or 0, "inv": bool(x.get("inv")), "inl": c.get("inl")}
        row.update(fld=bool((r.get("layout") or {}).get("field")) and ((r.get("layout") or {}).get("field") or {}).get("none") != "none",   # v11.84: «нет нужной» возвращается — линию можно поставить самому
                   fv=[u for u, v in ((r.get("micro") or {}).get("field") or {}).items() if v != "none"], sd=[o for o, v in ok_.items() if v is not None], sy=[o for o, v in ok_.items() if v and v.get("ok")], sev=sev,
                   size=r.get("size") or (r.get("cat") or {}).get("size") or "", dead=dead, mp=(r.get("multi") or []) if not (r.get("dup_of") or r.get("hidden") or r.get("split_into")) else [], mk=mk, comp=r.get("composition") if r.get("composition") in BYID else "", cg=cg, sm=sm,
                   nn=list(r.get("name_none") or []), src=(r.get("cat") or {}).get("src", ""), school=r.get("school") or "",
                   sm_none=list(r.get("scheme_match_none") or []),
                   mv_sm={key: list((d or {}).keys()) for key, d in (m.get("scheme_match") or {}).items()},
                   mv_rc={key: list((d or {}).keys()) for key, d in (m.get("recolor") or {}).items()},
                   mv={t: {key: list((d or {}).keys()) for key, d in (m.get(t) or {}).items()} for t in MORE})
        _mc[rid] = (k, row); return row

    def _mrows():
        out = []
        for f in os.listdir(D_RUGS):
            if f.endswith(".json"):
                x = _mrow(f[:-5])
                if x: out.append(x)
        return out

    def _wt(role): return 2 if role in ("admin", "editor") else 1

    _micro_tail_lock = threading.Lock()
    _micro_tail = {
        "sig": None, "offset": 0, "day": "", "head": b"", "tail": b"",
        "n": {}, "ts": {}, "stats": {}, "fra": {}, "sm_done": set(), "ecl_done": set(),
    }

    def _micro_tail_reset(day):
        _micro_tail.update(
            sig=None, offset=0, day=day, head=b"", tail=b"",
            n={}, ts={}, stats={}, fra={}, sm_done=set(), ecl_done=set(),
        )

    def _micro_tail_apply(e, today):
        u = _micro_tail["stats"].setdefault(e.get("u"), {"total": 0, "today": 0, "ctl": 0, "ctl_ok": 0})
        u["total"] += 1
        if time.strftime("%Y-%m-%d", time.localtime(e.get("t", 0))) == today:
            u["today"] += 1
        if "ctl" in e:
            u["ctl"] += 1
            u["ctl_ok"] += bool(e["ctl"])
        a, ty = e.get("a"), e.get("type")
        if ty and "ctl" not in e and a not in ("skip", "unk", "unknown", ""):
            _micro_tail["n"][ty] = _micro_tail["n"].get(ty, 0) + 1
            _micro_tail["ts"].setdefault(ty, []).append(e.get("t", 0))
        if ty == "frame" and e.get("aud") and "u" in e and "rid" in e:
            _micro_tail["fra"][(e["u"], e["rid"])] = e
        if ty == "scheme_match" and a not in ("skip", "none", ""):
            _micro_tail["sm_done"].add((str(e.get("rid") or ""), str(e.get("mark_id") or e.get("scheme") or "")))
        if ty == "ecl" and a not in ("skip", "") and e.get("key"):
            _micro_tail["ecl_done"].add(str(e["key"]))

    def _micro_tail_sync_locked():
        today = time.strftime("%Y-%m-%d")
        try:
            fstat = os.stat(D_MICRO)
        except OSError:
            _micro_tail_reset(today)
            return _micro_tail
        sig = (fstat.st_ino, fstat.st_size, fstat.st_mtime_ns)
        if _micro_tail["sig"] == sig and _micro_tail["day"] == today:
            return _micro_tail
        need_reset = (
            _micro_tail["sig"] is None
            or _micro_tail["day"] != today
            or _micro_tail["sig"][0] != fstat.st_ino
            or fstat.st_size < _micro_tail["offset"]
            or (fstat.st_size == _micro_tail["offset"] and _micro_tail["sig"][2] != fstat.st_mtime_ns)
        )
        try:
            with open(D_MICRO, "rb") as f:
                if not need_reset and _micro_tail["offset"] > 0:
                    off = _micro_tail["offset"]
                    hlen, tlen = len(_micro_tail["head"]), len(_micro_tail["tail"])
                    f.seek(0)
                    if hlen and f.read(hlen) != _micro_tail["head"]:
                        need_reset = True
                    elif tlen:
                        f.seek(off - tlen)
                        if f.read(tlen) != _micro_tail["tail"]:
                            need_reset = True
                if need_reset:
                    _micro_tail_reset(today)
                off = _micro_tail["offset"]
                f.seek(off)
                chunk = f.read()
                if chunk:
                    ends_nl = chunk.endswith(b"\n")
                    raw_lines = chunk.splitlines(keepends=True)
                    consumed = 0
                    for idx, raw_ln in enumerate(raw_lines):
                        is_last = (idx == len(raw_lines) - 1)
                        ln_str = raw_ln.decode("utf-8", "replace").strip()
                        if not ln_str:
                            consumed += len(raw_ln)
                            continue
                        try:
                            e = json.loads(ln_str)
                        except ValueError:
                            if is_last and not ends_nl:
                                break
                            consumed += len(raw_ln)
                            continue
                        if isinstance(e, dict):
                            _micro_tail_apply(e, today)
                        consumed += len(raw_ln)
                    new_off = off + consumed
                    if new_off > off:
                        if off == 0:
                            f.seek(0)
                            _micro_tail["head"] = f.read(min(64, new_off))
                        tlen = min(64, new_off)
                        f.seek(new_off - tlen)
                        _micro_tail["tail"] = f.read(tlen)
                        _micro_tail["offset"] = new_off
                _micro_tail["sig"] = sig
        except OSError:
            _micro_tail_reset(today)
        return _micro_tail

    def _mlog(rec):
        with open(D_MICRO, "a", encoding="utf-8") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        _invalidate_mission_cache()

    def _mstats(name=None):
        with _micro_tail_lock:
            st = _micro_tail_sync_locked()
            S = {
                u: {
                    "total": d["total"],
                    "today": d["today"],
                    "ctl": d["ctl"],
                    "ctl_ok": d["ctl_ok"],
                    "acc": round(100 * d["ctl_ok"] / d["ctl"]) if d["ctl"] else None,
                }
                for u, d in st["stats"].items()
            }
        return S.get(name, {"total": 0, "today": 0, "ctl": 0, "ctl_ok": 0, "acc": None}) if name is not None else S

    # ---------- v11.47: углы моделью в два шага (vlm_corners.py) — в фоне, по очереди, с дневным лимитом ----------
    import queue, vlm_corners
    _vq = {"q": queue.Queue(), "seen": set(), "thr": None, "done": 0, "day": "", "err": "", "bad": 0, "off": 0, "ref": {"ok": 0, "fail": 0}, "ref_last": ""}
    VLM_MAX = int(os.environ.get("CPS_VLM_MAX", "400"))                           # ковров в сутки (≈2 запроса на ковёр)

    def _vlm_worker():
        while True:
            rid = _vq["q"].get()
            try:
                today = time.strftime("%Y-%m-%d")
                if _vq["day"] != today: _vq["day"] = today; _vq["done"] = 0
                if _vq["done"] >= VLM_MAX or time.time() < _vq["off"]: _vq["seen"].discard(rid); continue
                r = load(rid); src = img_path(rid)
                if not r or not src or ((r.get("auto") or {}).get("vlm_quad") or {}).get("v", 1) >= vlm_corners.VERSION: continue
                a = read_small(src, 1400)
                if a is None: continue
                res = vlm_corners.two_step(a); _vq["done"] += 1
                if not res: _vq["seen"].discard(rid); continue
                with _lock:
                    r = load(rid)
                    if not r: continue
                    r.setdefault("auto", {})["vlm_quad"] = {**res, "t": int(time.time())}; save(r)
                _vq["bad"] = 0; _vq["err"] = ""
                rf = res.get("refine") or ""; _vq["ref"]["ok" if rf.startswith("ok") else "fail"] += 1
                if not rf.startswith("ok"): _vq["ref_last"] = rf
            except Exception as e:                                                 # сбой сети/ключа: после 5 подряд пауза 10 минут
                _vq["seen"].discard(rid); _vq["err"] = str(e)[:160]; _vq["bad"] += 1
                if _vq["bad"] >= 5: _vq["off"] = time.time() + 600; _vq["bad"] = 0
            finally:
                _vq["q"].task_done()

    def _vlm_enqueue(rids):
        if not vlm_corners.available(): return
        if _vq["thr"] is None:
            _vq["thr"] = threading.Thread(target=_vlm_worker, daemon=True, name="vlm-corners"); _vq["thr"].start()
        for rid in rids:
            if rid not in _vq["seen"]: _vq["seen"].add(rid); _vq["q"].put(rid)

    # ---------- v12.03: «что на фото» моделью по картинке (vlm_corners.frame_judge) — фон, своя очередь и дневной лимит ----------
    _vf = {"q": queue.Queue(), "seen": set(), "thr": None, "done": 0, "day": "", "err": "", "bad": 0, "off": 0, "n": {}}
    VF_MAX = int(os.environ.get("CPS_VLM_FRAME_MAX", "800"))                    # фото в сутки (1 запрос на фото)
    VF_THR = float(os.environ.get("CPS_VF_THR", "0.85"))                        # с этой уверенности «целый» решает машина, а спор с человеком — перепроверка

    # v12.24: модель кадра по картинке без внешнего API — DINOv3-B + логистическая регрессия на ответах людей (ночь 23–24.11).
    # Предсказания посчитаны вне сервера: models/frame_v2.json {p: {id: [whole, cropped, detail, not_rug, multi_zs]}, iso: калибровка}.
    # conf — откалиброванная доля верных при такой уверенности (на ответах людей, вне обучения); multi_zs — CLIP «несколько ковров» (0..1).
    F2_PATH = os.path.join(HERE, "models", "frame_v2.json"); _f2c = {"m": None, "t": 0}
    VF2_AUTO = float(os.environ.get("CPS_VF2_AUTO", "0.97"))                     # «целый» решает машина только с этой откалиброванной уверенности

    def _f2():
        try:
            mt = os.path.getmtime(F2_PATH)
            if _f2c["m"] is None or _f2c["t"] != mt: _f2c.update(m=json.load(open(F2_PATH, encoding="utf-8")), t=mt)
        except (OSError, ValueError): _f2c.update(m={}, t=0)
        return _f2c["m"]

    def _f2_of(rid):
        M = _f2(); p = (M.get("p") or {}).get(rid)
        if not p:                                                                # v12.29: новые ковры — посчитано на сервере (dv3_all)
            try:
                mt = os.path.getmtime(F2_NEW)
                if _f2c.get("nt") != mt: _f2c.update(n=json.load(open(F2_NEW, encoding="utf-8")).get("p") or {}, nt=mt)
            except (OSError, ValueError): _f2c.update(n={}, nt=0)
            p = (_f2c.get("n") or {}).get(rid)
        if not p: return None
        cl = M["classes"]; k = max(range(len(cl)), key=lambda j: p[j]); X, Y = M["iso"]
        s = p[k]; j = 0
        while j < len(X) - 1 and X[j + 1] <= s: j += 1
        conf = Y[0] if s <= X[0] else (Y[-1] if s >= X[-1] else Y[j] + (Y[j + 1] - Y[j]) * (s - X[j]) / max(1e-9, X[j + 1] - X[j]))
        return {"frame": cl[k], "conf": round(float(conf), 3), "p": round(float(s), 3), "multi": p[len(cl)] if len(p) > len(cl) else 0.0,
                "v": vlm_corners.FRAME_VER, "t": M.get("t", 0), "model": M.get("model", "frame_v2"), "auto_p": M.get("auto_p")}

    def _fl_guess(rid):
        """v12.39: флажки «снят в перспективе» / «рваные края» по модели (models/frame_v2.json → flags; порог — точность ≥ 60 % на проверке).
        Только подсказка: в карточке «кадр» галочка ставится заранее, человек снимает, если не так."""
        F_ = (_f2() or {}).get("flags") or {}; p = (F_.get("p") or {}).get(rid)
        if not p: return None
        o = {k: True for k, v, t in (("skew", p[0], F_.get("skew_thr", 1)), ("damaged", p[1], F_.get("damaged_thr", 1))) if v >= t}
        return o or None

    def _vf_of(r):
        v = ((r or {}).get("auto") or {}).get("vlm_frame")
        if v and v.get("v", 0) >= vlm_corners.FRAME_VER: return v
        return _f2_of((r or {}).get("id", "")) if r else None

    def _vf_worker():
        while True:
            rid = _vf["q"].get()
            try:
                today = time.strftime("%Y-%m-%d")
                if _vf["day"] != today: _vf["day"] = today; _vf["done"] = 0
                if _vf["done"] >= VF_MAX or time.time() < _vf["off"]: _vf["seen"].discard(rid); continue
                r = load(rid); src = img_path(rid)
                if not r or not src or _vf_of(r): continue
                a = read_small(src, 1400)
                if a is None: continue
                res = vlm_corners.frame_judge(a); _vf["done"] += 1
                if not res: _vf["seen"].discard(rid); _vf["err"] = "не разобран ответ"; continue
                with _lock:
                    r = load(rid)
                    if not r: continue
                    r.setdefault("auto", {})["vlm_frame"] = {**res, "t": int(time.time())}; save(r)
                _vf["bad"] = 0; _vf["err"] = ""; _vf["n"][res["frame"]] = _vf["n"].get(res["frame"], 0) + 1
            except Exception as e:
                _vf["seen"].discard(rid); _vf["err"] = str(e)[:160]; _vf["bad"] += 1
                if _vf["bad"] >= 5: _vf["off"] = time.time() + 600; _vf["bad"] = 0
            finally:
                _vf["q"].task_done()

    def _vf_enqueue(rids):
        if not vlm_corners.available(): return
        if _vf["thr"] is None:
            _vf["thr"] = threading.Thread(target=_vf_worker, daemon=True, name="vlm-frame"); _vf["thr"].start()
        for rid in rids:
            if rid not in _vf["seen"]: _vf["seen"].add(rid); _vf["q"].put(rid)

    def _vf_ok(): return vlm_corners.available() and not _vf["err"] and time.time() >= _vf["off"] and _vf["done"] < VF_MAX

    def _vf_all():
        """фон: модель смотрит все фото из очереди «кадр» и все ответы людей (для перепроверки спорных) — по дневному лимиту"""
        ids = []
        for f in sorted(os.listdir(D_RUGS)):
            if not f.endswith(".json"): continue
            x = _mrow(f[:-5])
            if not x or x.get("vf") or is_bw(x["id"]) or not x["seen"]: continue
            if x["frame_by"] in ("micro", "hand") or x["use"] != "skip": ids.append(x["id"])
        _vf_enqueue(ids); return len(ids)

    def _periodic_vf():
        time.sleep(240)
        while True:
            try:
                if vlm_corners.available() and _vf["q"].qsize() < 50: __import__("health").gated(_vf_all, "vf_all")()
            except Exception as e: print("vlm frame:", e)
            time.sleep(1800)

    if not os.environ.get("CPS_NO_SCHED"): threading.Thread(target=_periodic_vf, daemon=True, name="vlm-frame-sched").start()

    @app.post("/api/vlm/frame_all")
    def api_vf_all(): return {"queued": _vf_all()}

    @app.get("/api/vlm/frame")
    def api_vf_status():
        """очередь модели «кадр» и согласие с людьми: по коврам, где ответили и человек, и модель"""
        agree = {"n": 0, "same": 0, "conf_hi": 0, "same_hi": 0, "pairs": {}}
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            x = _mrow(f[:-5])
            if not x or not x.get("vf") or x["frame_by"] not in ("micro", "hand") or x["frame"] not in vlm_corners.FRAME_ANS: continue
            v = x["vf"]; same = v["frame"] == x["frame"]; agree["n"] += 1; agree["same"] += same
            k = x["frame"] + "→" + v["frame"]; agree["pairs"][k] = agree["pairs"].get(k, 0) + 1
            if v["conf"] >= VF_THR: agree["conf_hi"] += 1; agree["same_hi"] += same
        return {"key": vlm_corners.available(), "queued": _vf["q"].qsize(), "done_today": _vf["done"] if _vf["day"] == time.strftime("%Y-%m-%d") else 0,
                "limit": VF_MAX, "thr": VF_THR, "last_error": _vf["err"], "paused": time.time() < _vf["off"], "answers": _vf["n"],
                "vs_people": agree, "auto": fr_auto_state()}

    # ---------- v12.06: факты из подписи / описания (vlm_corners.text_facts) — фон, своя очередь; только предложения, карточки не меняются ----------
    _tf = {"q": queue.Queue(), "seen": set(), "thr": None, "done": 0, "day": "", "err": "", "bad": 0, "off": 0}
    TF_MAX = int(os.environ.get("CPS_FACTS_MAX", "1500"))

    def _tf_text(r):
        C = r.get("cat") or {}
        return "\n".join(x for x in (r.get("title") or "", C.get("text") or r.get("notes") or "") if x).strip()

    def _tf_worker():
        while True:
            rid = _tf["q"].get()
            try:
                today = time.strftime("%Y-%m-%d")
                if _tf["day"] != today: _tf["day"] = today; _tf["done"] = 0
                if _tf["done"] >= TF_MAX or time.time() < _tf["off"]: _tf["seen"].discard(rid); continue
                r = load(rid)
                if not r or ((r.get("auto") or {}).get("text_facts") or {}).get("v", 0) >= vlm_corners.FACTS_VER: continue
                res = vlm_corners.text_facts(_tf_text(r), (r.get("cat") or {}).get("src", "")); _tf["done"] += 1
                with _lock:
                    r = load(rid)
                    if not r: continue
                    r.setdefault("auto", {})["text_facts"] = {**(res or {"v": vlm_corners.FACTS_VER, "empty": True}), "t": int(time.time())}; save(r)
                _tf["bad"] = 0; _tf["err"] = ""
            except Exception as e:
                _tf["seen"].discard(rid); _tf["err"] = str(e)[:160]; _tf["bad"] += 1
                if _tf["bad"] >= 5: _tf["off"] = time.time() + 600; _tf["bad"] = 0
            finally:
                _tf["q"].task_done()

    def _tf_all():
        if not vlm_corners.available(): return 0
        if _tf["thr"] is None: _tf["thr"] = threading.Thread(target=_tf_worker, daemon=True, name="text-facts"); _tf["thr"].start()
        n = 0
        for f in sorted(os.listdir(D_RUGS)):
            if not f.endswith(".json"): continue
            r = load(f[:-5])
            if not r or r.get("dup_of") or ((r.get("auto") or {}).get("text_facts") or {}).get("v", 0) >= vlm_corners.FACTS_VER: continue
            if len((r.get("cat") or {}).get("text") or r.get("notes") or "") < 8 or r["id"] in _tf["seen"]: continue
            _tf["seen"].add(r["id"]); _tf["q"].put(r["id"]); n += 1
        return n

    def _periodic_tf():
        time.sleep(420)
        while True:
            try:
                if _tf["q"].qsize() < 50: __import__("health").gated(_tf_all, "tf_all")()
            except Exception as e: print("text facts:", e)
            time.sleep(3600)

    if not os.environ.get("CPS_NO_SCHED"): threading.Thread(target=_periodic_tf, daemon=True, name="text-facts-sched").start()

    @app.post("/api/text_facts/all")
    def api_tf_all(): return {"queued": _tf_all()}

    @app.get("/api/open/text_facts")
    def api_tf_stats(examples: int = 30):
        """что дали подписи: по полям — сколько найдено, сколько нового (в карточке пусто), сколько расходится с карточкой (с цитатой)"""
        import twins as TW
        st = {k: {"found": 0, "new": 0, "agree": 0, "conflict": 0} for k in ("type", "school", "date", "size", "technique", "material", "place", "collection", "elements")}
        kinds = {}; ex = []; n = 0
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            r = load(f[:-5])
            if not r or r.get("dup_of"): continue
            F = (r.get("auto") or {}).get("text_facts")
            if not F or F.get("empty"): continue
            n += 1; Q = F.get("quotes") or {}; kinds[F.get("kind") or "?"] = kinds.get(F.get("kind") or "?", 0) + 1
            def cmp(k, fv, cv, same, q):
                if fv in (None, "", []): return
                st[k]["found"] += 1
                if not cv: st[k]["new"] += 1
                elif same: st[k]["agree"] += 1
                else:
                    st[k]["conflict"] += 1
                    if len(ex) < examples: ex.append({"id": r["id"], "field": k, "card": cv, "text": fv, "quote": q, "src": (r.get("cat") or {}).get("src", "")})
            cid, _ = comp_from_text(str(F.get("type_name") or "")) if F.get("type_name") else ("", "")
            cmp("type", cid or None, r.get("composition"), cid == r.get("composition"), Q.get("type_name"))
            sg, _ = school_guess(str(F.get("group") or ""), str(F.get("place") or ""))
            cmp("school", sg or None, r.get("school"), bool(sg) and school_group(sg) == school_group(r.get("school") or ""), Q.get("group") or Q.get("place"))
            cmp("date", F.get("date"), r.get("date"), True, Q.get("date"))
            fs = F.get("size_cm"); fs = tuple(sorted(float(x) for x in fs[:2])) if isinstance(fs, list) and len(fs) >= 2 and all(isinstance(x, (int, float)) for x in fs[:2]) else None
            cs = TW.size_of(r)
            cmp("size", fs, cs, bool(fs and cs and abs(fs[0] - cs[0]) <= max(3, 0.05 * cs[0]) and abs(fs[1] - cs[1]) <= max(3, 0.05 * cs[1])), Q.get("size_cm"))
            for k, ck in (("technique", "technique"), ("material", "material"), ("place", "place"), ("collection", "museum")):
                cmp(k, F.get(k), r.get(ck), True, Q.get(k))
            cmp("elements", F.get("elements"), None, True, Q.get("elements"))
        return {"with_facts": n, "queued": _tf["q"].qsize(), "done_today": _tf["done"], "limit": TF_MAX, "last_error": _tf["err"],
                "fields": st, "kinds": kinds, "conflicts": ex}

    def _ref_task(x):
        """v11.57: карточка углов. Если есть сеть уточнения углов (corner_refine, обучена на правках в /m) — показываем её углы,
        посчитанные от углов модели по картинке (или find_quad). Результат кешируется в r.auto.ref_quad."""
        t = {"type": "quad", "rid": x["id"], "quad": x["vquad"] or x["aquad"], "qsrc": "vlm" if x["vquad"] else "auto"}
        if not t["quad"]: return t
        try:
            import corner_refine
            if not corner_refine.available(): return t
            r = load(x["id"]) or {}; rq = (r.get("auto") or {}).get("ref_quad") or {}
            if rq.get("v") == corner_refine.VERSION and rq.get("from") == t["qsrc"] and rq.get("quad"): t["quad"], t["qsrc"] = rq["quad"], "ref"; return t
            src = img_path(x["id"]); a = read_small(src, 1400) if src else None
            q = corner_refine.refine(a, t["quad"]) if a is not None else None
            if not q: return t
            with _lock:
                r = load(x["id"])
                if r: r.setdefault("auto", {})["ref_quad"] = {"quad": q, "v": corner_refine.VERSION, "from": t["qsrc"], "t": int(time.time())}; save(r)
            t["quad"], t["qsrc"] = q, "ref"
        except Exception:
            pass
        return t

    @app.get("/api/corner_refine/status")
    def corner_refine_status():
        try:
            import corner_refine; return corner_refine.info()
        except Exception as e: return {"ok": False, "error": str(e)[:160]}

    # ---------- v11.58: сеть «отпечатков» элементов (element_embed): проверка предложений и поиск повторов ----------
    _esim = {}; _es = {"q": None, "thr": None, "seen": set(), "done": 0, "added": 0, "err": ""}

    def _emb_marks(t):
        """карточка «элементы» с образцом: близость каждой рамки к образцу; лучшие — первыми, ниже порога — заранее ✗"""
        if not t.get("sample"): return
        try:
            import element_embed as EE
            if not EE.available(): return
            key = (t["rid"], t["g"], tuple(m["id"] for m in t["items"]), tuple(t["sample"]), len(t.get("more_samples") or ()))
            if key not in _esim:
                src = img_path(t["rid"]); a = read_small(src, 1400) if src else None
                if a is None: return
                a = EE.small(a); _esim[key] = EE.verify(a, t["sample"], [m["box"] for m in t["items"]], t.get("more_samples") or ())
                if len(_esim) > 3000: _esim.clear()
            v = _esim.get(key)
            if not v: return
            thr = EE.meta("match").get("thr_pre")                               # v11.61: заранее ✗ — только если порог замерен и полезен; у DINOv2 пока нет
            for m, x in zip(t["items"], v): m["sim"] = round(x, 3)
            t["items"].sort(key=lambda m: -m["sim"])
            t["pre"] = [m["id"] for m in t["items"] if thr is not None and m["sim"] < thr]
        except Exception:
            pass

    def _es_stamp(ver, nc):
        """v11.65: поиск повторяется по мере подтверждений в группе (1, 2, 3, 4, 5–7, 8+ образцов) — образцов больше, находок точнее"""
        return f"{ver}:{nc if nc < 5 else 5 if nc < 8 else 8}"

    def _es_enqueue(rows, left, n):
        """когда карточек «элементы» мало — поиск повторов по образцу в группах, где сеть ещё не искала"""
        try:
            import element_embed as EE
            if left >= 3 * n or not EE.available("search") or EE.meta("search").get("thr_search") is None: return
        except Exception: return
        if _es["thr"] is None:
            import queue as _qm
            _es["q"] = _qm.Queue(); _es["thr"] = threading.Thread(target=_es_worker, daemon=True, name="element-search"); _es["thr"].start()
        k = 0
        for x in rows:
            if x["dead"] or x["use"] == "skip": continue
            G = {}
            for m in x["mk"]: G.setdefault(m["g"], []).append(m["st"])
            for g, st in G.items():
                nc = st.count("confirmed"); stamp = _es_stamp(EE.VERSION, nc); old = x["es"].get(g)
                if nc and "proposed" not in st and str(old) != stamp and not (nc == 1 and str(old) == str(EE.VERSION)) and (x["id"], g, stamp) not in _es["seen"]:
                    _es["seen"].add((x["id"], g, stamp)); _es["q"].put((x["id"], g, stamp)); k += 1
                    if k >= 6: return

    def _iou_b(p, s):
        ix = max(0, min(p[0] + p[2], s[0] + s[2]) - max(p[0], s[0])); iy = max(0, min(p[1] + p[3], s[1] + s[3]) - max(p[1], s[1])); i = ix * iy
        return i / (p[2] * p[3] + s[2] * s[3] - i + 1e-9)

    def _es_worker():
        import element_embed as EE
        while True:
            rid, g, stamp = _es["q"].get()
            try:
                r = load(rid); src = img_path(rid)
                if not r or not src: continue
                ms = [m for m in r.get("marks") or [] if (m.get("group") or m.get("id")) == g and isinstance(m.get("box"), list)]
                cf = sorted([m for m in ms if m.get("status") == "confirmed"], key=lambda m: (bool(m.get("machine")), -m["box"][2] * m["box"][3]))
                if not cf: continue
                a = read_small(src, 1400)
                if a is None: continue
                a = EE.small(a, "search"); q = ((r.get("layout") or {}).get("quad"))
                ng = [m["box"] for m in ms if m.get("status") == "rejected"]
                found = heavy(lambda: EE.search(a, cf[0]["box"], exclude=[m["box"] for m in r.get("marks") or [] if isinstance(m.get("box"), list)], quad=q,
                                                more=[m["box"] for m in cf[1:5]], neg=ng), "поиск элементов (сеть)")
                try: sym = heavy(lambda: _sym_find(r, a, g), "парные места (симметрия)")          # v11.69
                except Exception: sym = []
                now = int(time.time())
                with _lock:
                    r = load(rid)
                    if not r: continue
                    for i, s_ in enumerate(sym):
                        src_m = next((m for m in r.get("marks") or [] if m["id"] == s_["ref"]), cf[0])
                        if any(_iou_b(s_["box"], m["box"]) >= 0.3 for m in r.get("marks") or [] if isinstance(m.get("box"), list)): continue
                        a0, f0 = int(src_m.get("angle") or 0), int(src_m.get("flip") or 0)
                        na, nf = (s_["angle"] + (-a0 if s_["flip"] else a0)) % 360, s_["flip"] ^ f0          # как rugCompose в студии
                        r.setdefault("marks", []).append({"id": f"m{now}{i}s", "box": s_["box"], "zone": src_m.get("zone") or "other", "motif": src_m.get("motif") or "",
                            "motif_text": src_m.get("motif_text") or "", "scheme": src_m.get("scheme") or "", "group": g, "certainty": "maybe", "status": "proposed",
                            "note": "парное место: " + s_["why"], "angle": na, "flip": nf, "machine": "sym", "score": s_["score"], "xfer": "", "by": "машина (симметрия ковра)",
                            "at": now, "confirmed_by": "", "confirmed_at": 0})
                    for i, (v, b) in enumerate(found):
                        r.setdefault("marks", []).append({"id": f"m{now}{i}e", "box": b, "zone": cf[0].get("zone") or "other", "motif": cf[0].get("motif") or "",
                            "motif_text": cf[0].get("motif_text") or "", "scheme": cf[0].get("scheme") or "", "group": g, "certainty": "maybe", "status": "proposed",
                            "note": "", "angle": 0, "flip": 0, "machine": "embed", "score": round(v, 3), "xfer": "", "by": "машина (поиск по образцу, сеть)", "at": now,
                            "confirmed_by": "", "confirmed_at": 0})
                    r.setdefault("esearch", {})[g] = stamp; r["updated"] = now; save(r)
                _es["done"] += 1; _es["added"] += len(found)
            except Exception as e:
                _es["err"] = str(e)[:200]
            finally:
                _es["q"].task_done()

    # ---------- v11.59: элементы между коврами (план «группы элементов», шаги 1–2) ----------
    # Единица — одна группа повторов на одном ковре (есть подтверждённая рамка); её образец — рамка руки или самая крупная.
    # Отпечаток образца — сеть element_embed во всех 8 положениях. Для каждой единицы ищутся 3 ближайшие на других коврах;
    # пары идут в /m карточкой «xsame»: «тот же элемент?». Ответы — DATA/xsame_votes.json (вес ≥2 — решение); они же —
    # замер, насколько сеть права между коврами (/api/xsame: доля «тот же» по полосам близости). Ковры ничем не меняются.
    F_XS = os.path.join(DATA, "xsame_votes.json"); _xu = {"t": 0, "run": False, "U": [], "P": [], "err": ""}

    def _xs_votes():
        try:
            with open(F_XS, encoding="utf-8") as f: return json.load(f)
        except (OSError, ValueError): return {}

    def _xs_verdict(d): return next((v for v in ("same", "similar", "diff") if sum(x["w"] for x in d.values() if x["a"] == v) >= 2), None)

    def _xs_build(units):
        import element_embed as EE, shape_feats
        try:
            V8, V0, keep = [], [], []
            for rid in sorted({u["rid"] for u in units}):
                src = img_path(rid); a = read_small(src, 1400) if src else None
                if a is None: continue
                us = [u for u in units if u["rid"] == rid]
                for u in us:                                                     # v12.54: форма (круглый / ромб / симметричный …)
                    try: f = shape_feats.feats(a, u["box"]); u["sh"] = shape_feats.tags(f); u["shf"] = f
                    except Exception: u["sh"] = []
                a = EE.small(a)
                for u in us:
                    e = EE.emb_rot(a, u["box"]); V8.append(e); V0.append(e[0]); keep.append(u)
            P = {}; A8 = A0 = None
            if keep:
                A8 = np.stack(V8); A0 = np.stack(V0)
                S = np.einsum("irk,jk->ijr", A8, A0).max(2)                      # близость: лучшее из 8 положений
                for i, u in enumerate(keep):
                    o = [j for j in np.argsort(-S[i]) if keep[j]["rid"] != u["rid"]][:3]
                    for j in o:
                        v = float(max(S[i, j], S[j, i]))
                        if v < 0.4: continue
                        k = "~".join(sorted((u["key"], keep[j]["key"])))
                        if k not in P or P[k]["sim"] < v: P[k] = {"key": k, "a": u if u["key"] < keep[j]["key"] else keep[j], "b": keep[j] if u["key"] < keep[j]["key"] else u, "sim": round(v, 3)}
            _xu.update(U=keep, P=sorted(P.values(), key=lambda p: -p["sim"]), t=time.time(), err="", v=EE.version("match"), A8=A8, A0=A0)   # v12.48: векторы остаются — «🔍 похожие» в /m
        except Exception as e:
            _xu["err"] = str(e)[:200]
        finally:
            _xu["run"] = False

    def _xs_conflicts(rows):
        """v12.52: ответы «тот же» связывают элементы в группы между коврами; если в одной группе оказались разные имена — ответы
        на пути между ними возвращаются на перепроверку. → {ключ пары: {"names": [имя1, имя2]}}"""
        V = _xs_votes(); nm = {}; adj = {}
        for x in rows:
            for m in x["mk"]:
                if m["st"] == "confirmed" and m.get("mo"): nm.setdefault(x["id"] + "|" + m["g"], set()).add(m["mo"])
        for k, d in V.items():
            if "~" not in k or _xs_verdict(d) != "same": continue
            a, b = k.split("~", 1); adj.setdefault(a, []).append((b, k)); adj.setdefault(b, []).append((a, k))
        out, seen = {}, set()
        for s0 in adj:
            if s0 in seen: continue
            comp, st = [], [s0]; seen.add(s0)
            while st:
                u = st.pop(); comp.append(u)
                for v, _ in adj[u]:
                    if v not in seen: seen.add(v); st.append(v)
            named = [u for u in comp if len(nm.get(u, ())) == 1]
            if len({next(iter(nm[u])) for u in named}) < 2: continue
            for src in named:                                                    # кратчайший путь до ближайшего элемента с другим именем
                n0 = next(iter(nm[src])); prev = {src: None}; q = [src]; hit = None
                while q and not hit:
                    nq = []
                    for u in q:
                        for v, k in adj[u]:
                            if v in prev: continue
                            prev[v] = (u, k)
                            if len(nm.get(v, ())) == 1 and next(iter(nm[v])) != n0: hit = v; break
                            nq.append(v)
                        if hit: break
                    q = nq
                v = hit
                while v and prev[v]:
                    u, k = prev[v]; out.setdefault(k, {"names": sorted({n0, next(iter(nm[hit]))})}); v = u
        return out

    def _xs_kick(rows, EE=None):
        """v12.64: только запуск (в фоне) построения индекса элементов — без расчёта очереди и конфликтов (раньше «похожие» после деплоя ждали их полминуты)"""
        if EE is None:
            try:
                import element_embed as EE
                if not EE.available(): return
            except Exception: return
        if not _xu["run"] and (time.time() - _xu["t"] > 1800 or _xu.get("v") != EE.version("match")):                        # единицы пересчитываются раз в 30 минут
            units = []
            for x in rows:
                if x["dead"]: continue
                G = {}
                for m in x["mk"]:
                    if m["st"] == "confirmed": G.setdefault(m["g"], []).append(m)
                for g, ms in G.items():
                    ms.sort(key=lambda m: (m["mach"], -m["box"][2] * m["box"][3]))
                    units.append({"rid": x["id"], "g": g, "box": ms[0]["box"], "key": x["id"] + "|" + g, "title": x["title"], "n": len(ms)})
            _xu["run"] = True; threading.Thread(target=_xs_build, args=(units,), daemon=True, name="xsame-units").start()

    def _xs_queue(me, rows):
        try:
            import element_embed as EE
            if not EE.available(): return []
        except Exception: return []
        _xs_kick(rows, EE)
        V = _xs_votes(); out = []; ct = {x["id"]: x.get("comp") or "" for x in rows}
        re_ = []; UK = {u["key"]: u for u in _xu["U"]}
        try: CF = _xs_conflicts(rows)
        except Exception: CF = {}
        for k, c in CF.items():                                                  # v12.52: конфликты имён — первыми, пока владелец не ответит заново
            if (V.get(k, {}).get(me) or {}).get("re"): continue
            a, b = k.split("~", 1)
            if a not in UK or b not in UK: continue
            re_.append({"type": "xsame", "rid": UK[a]["rid"], "key": k, "sim": None, "p": 1.0, "re": c["names"],
                        "a": {q: UK[a][q] for q in ("rid", "g", "box", "title", "n")}, "b": {q: UK[b][q] for q in ("rid", "g", "box", "title", "n")}})
        for p in _xu["P"]:
            d = V.get(p["key"], {})
            if me in d or _xs_verdict(d): continue
            # v12.45: вероятность «тот же» — близость + совпадение / несовпадение типа композиции ковров (ответы /m: 437 пар, CV AUC 0,925 против 0,67 у одной близости)
            ca, cb = ct.get(p["a"]["rid"], ""), ct.get(p["b"]["rid"], "")
            ra, rb = p["a"]["rid"], p["b"]["rid"]; bk = lambda i: i.startswith(("azerbaycan", "intangible", "cm_")); kr = ra.startswith("kerimov") or rb.startswith("kerimov")
            z = 3.929 * (p["sim"] * 10 - 8.8) + 3.649 * bool(ca and ca == cb) - 1.072 * bool(ca and cb and ca != cb) + 1.99 * (bk(ra) and bk(rb)) - 0.714 * kr - 2.084   # + источник: книга–книга «тот же» 80 %, с Керимовым 18–24 %
            out.append({"type": "xsame", "rid": p["a"]["rid"], "key": p["key"], "sim": p["sim"], "p": round(1 / (1 + math.exp(-z)), 2),
                        "a": {k: p["a"][k] for k in ("rid", "g", "box", "title", "n")}, "b": {k: p["b"][k] for k in ("rid", "g", "box", "title", "n")}})
        out.sort(key=lambda c: -c["p"])
        import random  # чтобы замер был честным, каждая четвёртая карточка — из нижней половины по близости
        if len(out) > 8:
            hi, lo = out[:len(out) // 2], out[len(out) // 2:]; mixed = []
            while hi or lo:
                mixed += hi[:3]; hi = hi[3:]
                if lo: mixed.append(lo.pop(random.randrange(len(lo))))
            out = mixed
        return re_ + out

    @app.get("/api/open/xsame_conflicts")
    def api_xsame_conflicts():
        """v12.52: пары «тот же», которые связывают элементы с разными именами (на перепроверку)"""
        cf = _xs_conflicts(_mrows()); V = _xs_votes()
        return {"n": len(cf), "pairs": [{"key": k, "names": c["names"], "rechecked": any(x.get("re") for x in V.get(k, {}).values())} for k, c in cf.items()]}

    @app.get("/api/xsame/similar")
    def api_xsame_similar(request: Request, key: str = "", k: int = 36, tag: str = ""):
        """v12.48: «🔍 похожие» — ближайшие по форме подтверждённые элементы на других коврах (та же сеть и сравнение в 8 положениях, что у «между коврами»)"""
        if _xu.get("A8") is None:
            if not _xu["run"]:
                try: _xs_kick(_mrows())                                                   # запускает построение индекса (раз в 30 минут)
                except Exception: pass
            return {"wait": True, "items": []}
        U = _xu["U"]; i = next((j for j, u in enumerate(U) if u["key"] == key), None)
        import shape_feats; tg = [{"k": a_, "n": n_, "c": sum(1 for u in U if a_ in (u.get("sh") or []))} for a_, n_ in shape_feats.TAGS]
        it = lambda u, sim: {"key": u["key"], "rid": u["rid"], "g": u["g"], "box": u["box"], "title": u["title"], "n": u["n"], "sim": sim, "sh": u.get("sh") or []}
        if not key and tag:                                                      # v12.54: все подтверждённые элементы с этой формой
            sc = {"round": "circ", "sharp": "circ", "rhomb": "diag", "square": "diag", "sym": "sym4", "asym": "sym", "simple": "reg", "complex": "reg"}.get(tag, "circ")
            hi = tag in ("round", "rhomb", "sym", "complex")
            L = sorted([u for u in U if tag in (u.get("sh") or [])], key=lambda u: -(u.get("shf") or {}).get(sc, 0) * (1 if hi else -1))
            per = {}; items = []
            for u in L:
                if per.get(u["rid"], 0) >= 2: continue
                per[u["rid"]] = per.get(u["rid"], 0) + 1; items.append(it(u, None))
                if len(items) >= max(4, min(120, k)): break
            return {"q": None, "tag": tag, "tags": tg, "items": items, "total": len(L)}
        if i is None: return {"items": [], "tags": tg, "error": "этого элемента нет среди подтверждённых (рамка не подтверждена или группа новее индекса)"}
        A8, A0 = _xu["A8"], _xu["A0"]
        sm = np.maximum(np.einsum("rk,jk->jr", A8[i], A0).max(1), np.einsum("jrk,k->jr", A8, A0[i]).max(1))
        items = []; per = {}
        for j in np.argsort(-sm):
            u = U[int(j)]
            if int(j) == i or u["rid"] == U[i]["rid"] or per.get(u["rid"], 0) >= 2 or (tag and tag not in (u.get("sh") or [])): continue
            per[u["rid"]] = per.get(u["rid"], 0) + 1
            items.append(it(u, round(float(sm[int(j)]), 3)))
            if len(items) >= max(4, min(60, k)): break
        q = U[i]
        return {"q": {"key": q["key"], "rid": q["rid"], "box": q["box"], "title": q["title"], "n": q["n"], "sh": q.get("sh") or []}, "tag": tag, "tags": tg, "items": items, "total": len(U)}

    def _xs_answer(me, role, a, body, rec):
        k = str(body.get("key", ""))
        if a not in ("same", "similar", "diff", "skip") or "~" not in k: return JSONResponse({"error": "ответ?"}, status_code=400)
        p = next((p for p in _xu["P"] if p["key"] == k), None)
        with _lock:
            V = _xs_votes(); d = V.setdefault(k, {}); d[me] = {"a": a, "w": 0 if a == "skip" else _wt(role), "t": rec["t"], **({"sim": p["sim"]} if p else {}),
                     **({"var": True} if a == "same" and body.get("var") else {}), **({"re": True} if body.get("re") else {})}   # v12.00: тот же элемент, другое заполнение
            if a == "same" and body.get("var"): rec["var"] = True
            tmp = F_XS + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f: json.dump(V, f, ensure_ascii=False, indent=1)
            os.replace(tmp, F_XS)
            v = _xs_verdict(d); rec["key"] = k
            if p: rec["sim"] = p["sim"]
            if v: rec["applied"] = "xsame:" + v
            _mlog(rec)
        return {"ok": True, "applied": ("xsame:" + v) if v else None}

    @app.get("/api/xsame")
    def api_xsame():
        """единицы, пары и ответы людей; «bands» — замер: доля «тот же» по полосам близости сети"""
        V = _xs_votes(); bands = {}
        for k, d in V.items():
            v = _xs_verdict(d); sim = next((x.get("sim") for x in d.values() if x.get("sim") is not None), None)
            if not v or sim is None: continue
            b = "%.1f" % (int(sim * 10) / 10); c = bands.setdefault(b, {"same": 0, "similar": 0, "diff": 0}); c[v] += 1
        return {"units": len(_xu["U"]), "pairs": len(_xu["P"]), "built": int(_xu["t"]), "running": _xu["run"], "error": _xu["err"],
                "answered": sum(1 for d in V.values() if _xs_verdict(d)), "bands": dict(sorted(bands.items(), reverse=True)),
                "same": [k for k, d in V.items() if _xs_verdict(d) == "same"],
                "same_var": [k for k, d in V.items() if _xs_verdict(d) == "same" and any(x.get("var") for x in d.values() if x["a"] == "same")]}

    @app.get("/api/open/xsame_votes")
    def api_xsame_votes():
        """v12.09: все ответы «тот же элемент?» (только чтение): пара, вердикт, «другое заполнение», близость сети"""
        V = _xs_votes(); out = []; cnt = {"same": 0, "similar": 0, "diff": 0, "open": 0, "var": 0}
        for k, d in V.items():
            v = _xs_verdict(d); sim = next((x.get("sim") for x in d.values() if x.get("sim") is not None), None)
            var = any(x.get("var") for x in d.values() if x.get("a") == "same")
            cnt[v or "open"] += 1; cnt["var"] += bool(v == "same" and var)
            out.append({"key": k, "v": v, "var": var, "sim": sim, "votes": {u: x["a"] for u, x in d.items()}})
        return {"counts": cnt, "pairs": out}

    @app.get("/api/element_embed/status")
    def element_embed_status():
        try:
            import element_embed as EE
            return {**EE.info(), "search": {"queued": _es["q"].qsize() if _es["q"] else 0, "groups_done": _es["done"], "added": _es["added"], "error": _es["err"]}}
        except Exception as e: return {"ok": False, "error": str(e)[:160]}

    @app.post("/api/element_embed/fetch")
    def element_embed_fetch():
        import element_embed as EE
        return {"ok": all(EE.fetch(r, force=True) for r in EE.ROLE), **EE.info()}

    @app.post("/api/corner_refine/fetch")
    def corner_refine_fetch():
        """перекачать веса сети углов с Диска (после переобучения в Colab)"""
        import corner_refine
        ok = corner_refine.fetch(force=True); return {"ok": ok, **corner_refine.info()}

    @app.get("/api/vlm/status")
    def vlm_status():
        """есть ли ключ (сам ключ не отдаётся), сколько ковров в очереди и сколько посчитано сегодня"""
        return {"key": vlm_corners.available(), "provider": "mock" if os.environ.get("CPS_VLM_MOCK") else vlm_corners.provider(), "model": vlm_corners.MODEL, "key_info": vlm_corners.key_info(), "queued": _vq["q"].qsize(), "done_today": _vq["done"] if _vq["day"] == time.strftime("%Y-%m-%d") else 0,
                "limit": VLM_MAX, "last_error": _vq["err"], "refine": _vq["ref"], "refine_last_fail": _vq["ref_last"], "paused": time.time() < _vq["off"]}

    _ver = {}

    def _app_ver():
        """номер версии студии из index.html + короткий хеш коммита (если есть git); читаем один раз"""
        if "v" not in _ver:
            v_str = ""
            try:
                with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html"), encoding="utf-8") as f:
                    m = re.search(r'id="appVer"[^>]*>([^<]+)<', f.read())
                v_str = m.group(1).strip() if m else ""
            except OSError:
                v_str = ""
            sha = os.environ.get("CPS_BUILD_SHA", "").strip()
            if not sha:
                try:
                    import subprocess
                    repo_d = os.path.dirname(HERE) if os.path.basename(HERE) == "cps" else HERE
                    p_git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo_d, capture_output=True, text=True, timeout=2)
                    if p_git.returncode == 0:
                        sha = p_git.stdout.strip()
                except Exception:
                    sha = ""
            _ver["v"] = f"{v_str} · {sha}" if (v_str and sha) else (v_str or sha)
            _ver["sha"] = sha
        return _ver["v"]

    # v11.49: ковры, убранные из очереди «что на фото» без участия человека (ч/б и тонированные фото; «не ковёр»,
    # «несколько ковров», «деталь» — по просмотру листов моделью). Сами ковры и их данные не трогаются: только не показываются в /m.
    _hide = {}

    def _micro_hide():
        if "d" not in _hide:
            try:
                with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "micro_hide.json"), encoding="utf-8") as f: _hide["d"] = json.load(f).get("ids", {})
            except (OSError, ValueError): _hide["d"] = {}
        return _hide["d"]

    # v11.83: ч/б и тонированные (сепия) фото — не в очередях /m. Раньше был только список от 12.11 (micro_hide.json) и только для «кадра»;
    # ковры, добавленные позже, и остальные очереди он не закрывал. Признак: разброс цвета поперёк главной оси в плоскости a,b (Lab):
    # у одноцветного (серого, коричневого) фото все пиксели лежат на одной линии — малая ось ≈ 0–2; у цветного ковра (красный + синий) — 3 и больше.
    # Просмотр 16.11 на 4 032 фото: порог 2,0 — около 10 % каталога, почти все ч/б/сепия (редкие исключения — двухцветные ковры). Данные ковров не трогаются.
    F_TONE = os.path.join(DATA, "tone.json"); TONE_BW = 2.0; _tone = {"d": None, "run": False}

    def _tone_d():
        if _tone["d"] is None:
            try: _tone["d"] = json.load(open(F_TONE))
            except (OSError, ValueError): _tone["d"] = {}
        return _tone["d"]

    def tone_of(p):
        a = read_small(p, 256)
        if a is None: return None
        L = cv2.cvtColor(cv2.resize(a, (96, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        m = (L[:, 0] > 20) & (L[:, 0] < 240)
        if m.sum() < 200: return None
        return round(float(np.sqrt(max(float(np.linalg.eigvalsh(np.cov(L[m, 1:].T))[0]), 0.0))), 2)

    def is_bw(rid):
        v = _tone_d().get(rid); return v is not None and v >= 0 and v < TONE_BW

    def tone_all():
        if _tone["run"]: return
        _tone["run"] = True
        try:
            d = _tone_d(); k = 0
            for f in os.listdir(D_RUGS):
                rid = f[:-5]
                if not f.endswith(".json") or rid in d: continue
                p = img_path(rid); v = tone_of(p) if p else None
                d[rid] = -1 if v is None else v; k += 1
                if k % 200 == 0: json.dump(d, open(F_TONE + ".tmp", "w")); os.replace(F_TONE + ".tmp", F_TONE)
            if k: json.dump(d, open(F_TONE + ".tmp", "w")); os.replace(F_TONE + ".tmp", F_TONE)
        finally: _tone["run"] = False

    def _periodic_tone():
        time.sleep(60)
        while True:
            try: __import__("health").gated(tone_all, "tone_all")()
            except Exception as e: print("tone_all:", e)
            time.sleep(1800)

    if not os.environ.get("CPS_NO_SCHED"): threading.Thread(target=_periodic_tone, daemon=True, name="tone").start()

    @app.get("/api/rugs_tone")
    def api_tone(): d = _tone_d(); return {"n": len(d), "bw": sum(1 for v in d.values() if 0 <= v < TONE_BW), "running": _tone["run"]}

    @app.post("/api/rugs_tone")
    def api_tone_run(): tone_all(); return api_tone()

    _ch = {}

    def _comp_hints():
        """v11.57: cps/comp_hints.json — короткие описания типов ковра по книгам (tools/books/build_comp_hints.py)"""
        if "d" not in _ch:
            try:
                with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "comp_hints.json"), encoding="utf-8") as f: _ch["d"] = json.load(f).get("items", {})
            except (OSError, ValueError): _ch["d"] = {}
        return _ch["d"]

    def _exp_opts(cid):
        """закрытый список типа: схемы Керимова этого типа ковра, у которых есть картинка"""
        out = []
        for e in expected_of(cid):
            f = next((e["id"] + x for x in ("_x12.png", ".png") if os.path.exists(os.path.join(D_OUT, e["id"] + x))), None)
            if not f: continue
            d = BYID.get(e.get("motif") or "")
            out.append({"id": e["id"], "img": "/out/" + f, "name": (d["az"] if d else "") or e.get("name") or ""})     # v11.56: без названия — без подписи (раньше показывался служебный номер схемы)
        return out

    _fb_name_cache = {"opts": None, "t": 0.0}

    def _scheme_img_url(fid):
        f = next((fid + ext for ext in ("_x12.png", ".png") if os.path.exists(os.path.join(D_OUT, fid + ext))), None)
        return ("/out/" + f) if f else f"/sxem/{urllib.parse.quote(fid)}/wool.png"

    def _name_fallback_opts(x, cf_mark):
        """Варианты для очереди `name`, когда тип ковра (comp) не задан (T-120)."""
        out = []
        seen = set()
        for c in (cf_mark.get("sc_cands") or [])[:12]:
            fid = str(c.get("id") or "")
            if not fid or fid in seen: continue
            seen.add(fid)
            mot = c.get("motif") or ""
            d = BYID.get(mot) if mot else None
            out.append({"id": ("mo:" + mot) if mot in BYID else fid, "sc": fid, "img": _scheme_img_url(fid),
                        "name": (d["az"] if d else "") or c.get("name") or fid, "src": "scheme"})
        if out:
            return out
        if _fb_name_cache["opts"] is None or time.time() - _fb_name_cache["t"] > 300:
            sm = scheme_meta() or {}
            pool = []
            for fid, info in sorted(sm.items()):
                mot = info.get("motif") or ""
                d = BYID.get(mot) if mot else None
                nm = (d["az"] if d else "") or info.get("name") or ""
                if not nm: continue
                has_png = any(os.path.exists(os.path.join(D_OUT, fid + ext)) for ext in ("_x12.png", ".png"))
                pool.append((not has_png, fid, mot, nm))
            pool.sort(key=lambda t: (t[0], t[1]))
            res = []
            used_mot = set()
            for _, fid, mot, nm in pool:
                key = mot or nm.lower()
                if key in used_mot: continue
                used_mot.add(key)
                res.append({"id": ("mo:" + mot) if mot in BYID else fid, "sc": fid, "img": _scheme_img_url(fid), "name": nm, "src": "scheme"})
                if len(res) >= 12: break
            if not res:
                # Minimal fallback from BYID motifs or D_WORK files
                for mid, d in sorted(BYID.items()):
                    if d.get("kind") == "motif" or d.get("az"):
                        res.append({"id": "mo:" + mid, "sc": "", "img": "", "name": d.get("az") or d.get("ru") or mid, "src": "dict"})
                        if len(res) >= 12: break
            _fb_name_cache["opts"] = res
            _fb_name_cache["t"] = time.time()
        return list(_fb_name_cache["opts"] or [])

    _bundle_cache = {"by_id": None}

    def _scheme_matrix(fid):
        """Матрица схемы по fid из D_WORK/<fid>.json или pixel_schemes_bundle_v2.json."""
        wp = os.path.join(D_WORK, os.path.basename(fid) + ".json")
        if os.path.exists(wp):
            try:
                wdata = json.load(open(wp, encoding="utf-8"))
                mat = wdata.get("matrix") or {}
                if mat.get("rows"):
                    return {**mat, "id": fid, "palette": mat.get("palette") or wdata.get("palette") or ["#f5f0e6", "#1a1a1a"]}
            except Exception:
                pass
        if _bundle_cache["by_id"] is None:
            m = {}
            bp = os.path.join(HERE, "pixel_schemes_bundle_v2.json")
            if os.path.exists(bp):
                try:
                    raw = json.load(open(bp, encoding="utf-8"))
                    items = raw.get("items") if isinstance(raw, dict) and "items" in raw else (raw.get("schemes", raw) if isinstance(raw, dict) else raw)
                    if isinstance(items, dict):
                        for k, v in items.items(): m[str(k)] = v
                    elif isinstance(items, list):
                        for v in items:
                            if isinstance(v, dict) and v.get("id"): m[str(v["id"])] = v
                except Exception:
                    pass
            _bundle_cache["by_id"] = m
        s = (_bundle_cache["by_id"] or {}).get(fid)
        if s:
            mat = s.get("matrix") or s
            if mat.get("rows"):
                return {**mat, "id": fid, "palette": mat.get("palette") or s.get("palette") or ["#f5f0e6", "#1a1a1a"]}
        return None

    @app.get("/sxem/{fid}/wool.png")
    def api_scheme_wool_png(fid: str, palette: str = "guba_indigo", age: float = 0.15):
        """T-121: превью схемы Керимова в шерсти для переключателя в карточке scheme_match."""
        sch = _scheme_matrix(fid)
        if not sch:
            return JSONResponse({"error": "scheme_not_found"}, status_code=404)
        try:
            from PIL import Image as _Image
            try: from cps import wool_synth as WS
            except ImportError: import wool_synth as WS
            rows = sch.get("rows") or []
            mat = WS.rows_to_matrix(rows, w=sch.get("w"), h=sch.get("h"))
            pal_key = palette if palette in WS.SCHOOL_PALETTES else "guba_indigo"
            orig_pal = sch.get("palette") or []
            if int(mat.max()) <= 2 and len(orig_pal) <= 3:
                mat_c, pal_c = WS.colorize_bw_scheme(mat, palette_name=pal_key, seed=7)
            elif palette == "original" and orig_pal:
                mat_c, pal_c = mat, list(orig_pal)
            else:
                mat_c, pal_c = mat, list(WS.SCHOOL_PALETTES[pal_key])
            px_k = max(4, min(10, int(round(360 / max(1, max(mat_c.shape))))))
            rgb = WS.render_wool_pile(mat_c, pal_c, px_per_knot=px_k, age=float(age), seed=42)
            buf = io.BytesIO()
            _Image.fromarray(rgb).save(buf, format="PNG")
            return Response(content=buf.getvalue(), media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=501)

    # v11.79: базовые признаки двойника — пропорции, размер, цвет. Калибровка 15.11 на ответах владельца (406 «тот же», 158 «разные», 1500 случайных пар):
    #   пропорции выпрямленных: у всех «тот же» расхождение ≤7 %, у «разных» чаще больше → порог 15 %; по сырому фото (фон, поворот) — 40 %;
    #   цвет (пересечение гистограмм a,b по Lab, оба цветные): <0,25 у 1 % «тот же» и 10 % случайных;
    #   размер из паспорта (длинная сторона): расхождение >25 % — разные ковры.
    _gc = {}

    def _gfeat(x):
        rid = x["id"]; key = (rid, x.get("qs"), str(x.get("quad")), x.get("size")); c = _gc.get(key)   # углы поменяли — признаки пересчитываются
        if c is not None: return c
        import rug_rect, math
        asp, rect = None, False
        q = x.get("quad") if x.get("qs") in RECT_OK else None
        if q and x.get("w") and x.get("h"):
            try:
                W, H = rug_rect.rect_size([[u * x["w"], v * x["h"]] for u, v in q], 1000, (x["w"], x["h"])); asp, rect = max(W, H) / min(W, H), True
            except Exception: asp = None
        if asp is None and x.get("w") and x.get("h"): asp = max(x["w"], x["h"]) / min(x["w"], x["h"])
        hab, colr = None, False
        try:
            p = img_path(rid); a = read_small(p, 160) if p else None
            if a is not None:
                h, w = a.shape[:2]; a = a[int(h * .06):int(h * .94), int(w * .06):int(w * .94)]
                L8 = cv2.cvtColor(cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)
                hab = cv2.calcHist([L8], [1, 2], None, [12, 12], [0, 256, 0, 256]).ravel(); hab /= hab.sum() + 1e-9
                f = L8.astype(np.float32); colr = float(np.hypot(f[..., 1] - 128, f[..., 2] - 128).mean()) >= 6
        except Exception: hab = None
        m = re.findall(r"(\d+(?:[.,]\d+)?)\s*(?:x|×|х)\s*(\d+(?:[.,]\d+)?)\s*(cm|см|m|м)?", x.get("size") or "", re.I); sz = None
        if m:
            u, v, un = m[0]; u, v = float(u.replace(",", ".")), float(v.replace(",", "."))
            if un.lower() in ("m", "м") or max(u, v) < 10: u, v = u * 100, v * 100
            sz = max(u, v) if min(u, v) > 0 else None
        c = _gc[key] = {"asp": asp, "rect": rect, "hab": hab, "col": colr, "sz": sz}; return c

    def _pair_gate(x, y):
        """None — пару можно показывать; иначе причина, почему это точно не двойник (карточка не показывается)"""
        import math
        a, b = _gfeat(x), _gfeat(y)
        if a["asp"] and b["asp"]:
            d = abs(math.log(a["asp"] / b["asp"]))
            if d > (0.15 if a["rect"] and b["rect"] else 0.4): return "пропорции"
        if a["sz"] and b["sz"] and abs(math.log(a["sz"] / b["sz"])) > 0.25: return "размер"
        if a["hab"] is not None and b["hab"] is not None and a["col"] and b["col"] and float(np.minimum(a["hab"], b["hab"]).sum()) < 0.25: return "цвет"
        return None

    def _both_rect(x, y):
        """у обоих ковров углы подтверждены — карточка показывает выпрямленные картинки (/rectmid)"""
        return bool(x.get("quad") and y.get("quad") and x.get("qs") in RECT_OK and y.get("qs") in RECT_OK)

    def _field_queue(me, rows):
        """v11.81: «где граница поля?» — ковры с углами, у которых сетка уже построена, поле не отвечено и этот человек не отвечал"""
        out = []
        for x in rows:
            if x["dead"] or x["qs"] not in RECT_OK or x.get("fld") or is_bw(x["id"]): continue
            if me in x.get("fv", []): continue
            m = mesh_info(x["id"])
            if not m: continue
            out.append({"type": "field", "rid": x["id"], "mw": m["w"], "mh": m["h"], "edge": m["edge_pct"],
                        "cands": [{"d": c["depth"], "pct": c["depth_pct"], "p": c["p"], "curves": c["curves"]} for c in m["cands"]]})
        out.sort(key=lambda t: (len(t["cands"]) == 0, -AP.af_priority(t["rid"], None), t["rid"]))
        return out

    def _field_answer(me, role, rid, a, body, rec):
        """a: "0".."2" — номер кандидата; "none" — верной линии нет; "nofield" — у ковра нет каймы/поля; "edges" — края испорчены; "skip" """
        if a == "skip": _mlog(rec); return {"ok": True}
        if a not in ("0", "1", "2", "none", "nofield", "edges", "draw"): return JSONResponse({"error": "ответ?"}, status_code=400)
        m = mesh_info(rid)
        if not m: return JSONResponse({"error": "сетка не построена"}, status_code=400)
        rec["cands"] = [c["depth_pct"] for c in m["cands"]]
        with _lock:
            r = load(rid)
            if not r: return JSONResponse({"error": "нет ковра"}, status_code=404)
            L = r.setdefault("layout", {}); M = r.setdefault("micro", {}).setdefault("field", {}); M[me] = a
            if a.isdigit():
                k = int(a)
                if k >= len(m["cands"]): return JSONResponse({"error": "нет такой линии"}, status_code=400)
                c = m["cands"][k]
                L["field"] = {"depth_pct": c["depth_pct"], "curves": c["curves"], "w": m["w"], "h": m["h"], "by": me, "t": int(time.time()), "src": "cand%d" % k}
            elif a == "draw" and isinstance(body.get("fc"), dict):            # v12.41: граница поля углами и узлами (как в «крае»), доли выпрямленного ковра
                import rug_mesh
                fc = _ef_clean(body["fc"])
                if not fc: return JSONResponse({"error": "fc?"}, status_code=400)
                cv = rug_mesh.field_from_nodes(fc, m["w"], m["h"])
                dep = {k: float(np.median(v)) for k, v in cv.items()}
                if not all(0.01 <= dep[k] / (m["h"] if k in ("top", "bot") else m["w"]) <= 0.48 for k in dep): return JSONResponse({"error": "линия вне ковра"}, status_code=400)
                L["field"] = {"depth_pct": round(100 * min(dep.values()) / min(m["w"], m["h"]), 1), "curves": cv, "w": m["w"], "h": m["h"],
                              "by": me, "t": int(time.time()), "src": "hand2", "nodes": fc}
                rec["fc"] = fc
            elif a == "draw":                                                    # v11.84: границу поля человек поставил сам — четыре стороны, каждая отдельно (доли ширины/высоты)
                try: d = {k: float((body.get("d") or {})[k]) for k in ("top", "bot", "left", "right")}
                except Exception: return JSONResponse({"error": "d?"}, status_code=400)
                if not all(0.01 <= v <= 0.48 for v in d.values()): return JSONResponse({"error": "линия вне ковра"}, status_code=400)
                px = {"top": d["top"] * m["h"], "bot": d["bot"] * m["h"], "left": d["left"] * m["w"], "right": d["right"] * m["w"]}
                L["field"] = {"depth_pct": round(100 * min(px.values()) / min(m["w"], m["h"]), 1), "curves": {k: [round(v, 1)] * 48 for k, v in px.items()}, "w": m["w"], "h": m["h"],
                              "by": me, "t": int(time.time()), "src": "hand"}
                rec["d"] = d
            elif a == "edges": L["mesh_bad"] = {"by": me, "t": int(time.time())}; L["field"] = {"none": "edges", "by": me, "t": int(time.time())}
            else: L["field"] = {"none": a, "by": me, "t": int(time.time())}
            save(r)
        _mlog(rec); _ty["t"] = 0
        return {"ok": True}

    # ---- T-039 п.1: граница поля прямо в Студии (то же, что карточка «поле» в /m, но для любого ковра с углами) ----
    def _field_view(rid, r, m):
        L = (r or {}).get("layout") or {}; F = L.get("field") or {}
        fld = {k: F[k] for k in ("depth_pct", "curves", "w", "h", "by", "t", "src", "nodes", "none") if k in F} if F else None
        return {"rid": rid, "w": m["w"], "h": m["h"], "img": "/rugmesh/%s.jpg?s=1400" % urllib.parse.quote(rid),
                "cands": [{"d": c["depth"], "pct": c["depth_pct"], "p": c.get("p"), "curves": c["curves"]} for c in m["cands"]],
                "field": fld, "layout": L}

    @app.get("/api/rugs/{rid}/field")
    def api_rug_field(rid: str):
        """сетка ковра (ровные края), до 3 линий-кандидатов в границу поля и текущая граница; строит сетку, если её нет"""
        rid = os.path.basename(rid); r = load(rid)
        if not r: return JSONResponse({"error": "нет ковра"}, 404)
        if not rect_quad(r): return JSONResponse({"error": "сначала углы ковра: поставьте и подтвердите их (① Углы)", "need": "quad"}, 400)
        m = mesh_info(rid, r, build=True)
        if not m: return JSONResponse({"error": "сетку построить не удалось (нет фото?)"}, 400)
        return _field_view(rid, r, m)

    @app.post("/api/rugs/{rid}/field")
    def api_rug_field_set(rid: str, request: Request, body: dict = Body(...)):
        """a: "0".."2" — кандидат; "draw" + fc (углы/узлы в долях выпрямленного ковра); "nofield"; "edges"; "clear" — убрать границу.
        Записывается так же, как ответ карточки «поле» в /m (голос в micro.field, строка в micro.jsonl с src=studio)."""
        rid = os.path.basename(rid); me = user(request); role = getattr(request.state, "role", None) or "admin"
        a = str(body.get("a", ""))
        if a == "clear":
            with _lock:
                r = load(rid)
                if not r: return JSONResponse({"error": "нет ковра"}, 404)
                L = r.get("layout") or {}; L.pop("field", None); L.pop("mesh_bad", None); (r.get("micro") or {}).pop("field", None); r["updated"] = int(time.time()); save(r)
            _ty["t"] = 0
        else:
            r = load(rid)
            if not r: return JSONResponse({"error": "нет ковра"}, 404)
            if not rect_quad(r): return JSONResponse({"error": "сначала углы ковра"}, 400)
            if not mesh_info(rid, r, build=True): return JSONResponse({"error": "сетку построить не удалось"}, 400)
            rec = {"t": int(time.time()), "u": me, "type": "field", "rid": rid, "a": a, "src": "studio"}
            res = _field_answer(me, role, rid, a, body, rec)
            if isinstance(res, Response): return res
        r = load(rid); m = mesh_info(rid, r)
        return {"ok": True, **(_field_view(rid, r, m) if m else {"field": None, "layout": (r or {}).get("layout")})}

    # v12.19: «выпрямление»: перспектива рядом с сеткой краёв. Голоса — DATA/rcmp_votes.json {id: {человек: {a, t, choice}}}; a: mesh / rect / both / bad
    F_RC = os.path.join(DATA, "rcmp_votes.json")

    def _rc_votes():
        try: return json.load(open(F_RC))
        except Exception: return {}

    RC_WHY = ("not_rug", "fragment", "multi", "fringe", "corners", "photo", "other")
    RC_FRINGE = 1.3

    def _rcmp_queue(me, rows):
        """v12.22: только ковры с углами, размеченными человеком (confirmed/edited), целые, без «повреждён» и без признака бахромы.
        Сначала новые, потом те, что этот человек пропускал: у них на втором показе вместо сравнения спрашиваем, что не так"""
        V = _rc_votes(); fresh, again = [], []
        for x in rows:
            if x["dead"] or x["qs"] not in ("confirmed", "edited") or x.get("frame") != "whole" or is_bw(x["id"]) or "damaged" in (x.get("edge") or {}): continue
            mine = (V.get(x["id"]) or {}).get(me)
            if mine and mine.get("a") != "skip": continue
            if any(v.get("a") == "issue" and ("not_rug" in v.get("why", []) or "fragment" in v.get("why", []) or "multi" in v.get("why", [])) for v in (V.get(x["id"]) or {}).values()): continue
            m = mesh_info(x["id"])
            if not m or not m.get("choice") or m.get("fringe") is None or m["fringe"] >= RC_FRINGE: continue
            rg = max((m.get("range_mesh") or m.get("edge_pct") or {"a": 0}).values())
            if rg < 1.0: continue                                              # края и так ровные — сравнивать нечего
            t = {"type": "rcmp", "rid": x["id"], "choice": m["choice"], "rg": round(rg, 1), "quad": x.get("quad"), "ask": bool(mine)}
            (again if mine else fresh).append(t)
        fresh.sort(key=lambda t: (-t["rg"], t["rid"])); again.sort(key=lambda t: t["rid"])
        return fresh + again

    def _rcmp_answer(me, role, rid, a, body, rec):
        if a not in ("mesh", "rect", "both", "bad", "skip", "issue"): return JSONResponse({"error": "ответ?"}, status_code=400)
        why = [w for w in (body.get("why") or []) if w in RC_WHY][:7]
        if a == "issue" and not why: return JSONResponse({"error": "что не так?"}, status_code=400)
        if why: rec["why"] = why
        m = mesh_info(rid); rec["choice"] = (m or {}).get("choice")
        pts = []                                                                # v12.20: метки «здесь неудачно / не изменилось»: s — на какой картинке, x/y — доли картинки
        for p in (body.get("pts") or [])[:12]:
            try:
                if p.get("s") in ("rect", "mesh") and 0 <= float(p["x"]) <= 1 and 0 <= float(p["y"]) <= 1: pts.append({"s": p["s"], "x": round(float(p["x"]), 3), "y": round(float(p["y"]), 3)})
            except Exception: pass
        if pts: rec["pts"] = pts
        with _lock:
            V = _rc_votes(); V.setdefault(rid, {})[me] = {"a": a, "w": _wt(role), "t": rec["t"], "choice": rec["choice"], **({"pts": pts} if pts else {}), **({"why": why} if why else {})}
            tmp = F_RC + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f: json.dump(V, f, ensure_ascii=False, indent=1)
            os.replace(tmp, F_RC)
        _mlog(rec); return {"ok": True}

    # v12.33: карточка «край»: человек перетаскивает ручки (по три на сторону) на настоящий край ковра. Правка лежит в карточке (edge_fix),
    # выпрямление строится по ней (choice = human). Для обучения поиска края — /api/open/edge_fixes.
    EF_LIM = (-0.12, 0.25)

    def _edge_queue(me, rows):
        V = _rc_votes(); fresh, again = [], []
        for x in rows:
            if x["dead"] or x["qs"] not in ("confirmed", "edited") or x.get("frame") != "whole" or is_bw(x["id"]) or "damaged" in (x.get("edge") or {}) or x.get("ef"): continue
            vs = V.get(x["id"]) or {}; mine = vs.get(me)
            if mine and mine.get("a") != "skip": continue
            if any(v.get("a") == "issue" and ("not_rug" in v.get("why", []) or "fragment" in v.get("why", []) or "multi" in v.get("why", [])) for v in vs.values()): continue
            # сначала ковры, где в «выпрямлении» были пометки на торцах или «обе плохие» (там машина ошибалась), потом остальные
            pr = sum(1 for v in vs.values() for p in (v.get("pts") or []) if min(p["y"], 1 - p["y"]) < min(p["x"], 1 - p["x"])) + 3 * sum(1 for v in vs.values() if v.get("a") == "bad")
            t = {"type": "edge", "rid": x["id"], "quad": x.get("quad"), "ask": bool(mine), "pr": pr}
            (again if mine else fresh).append(t)
        fresh.sort(key=lambda t: (-t["pr"], t["rid"])); again.sort(key=lambda t: t["rid"])
        return fresh + again

    def _ef_clean(fix):
        """v12.40: правка края в формате v2 (углы + узлы любой стороны, доли рамки углов); v1 (по три числа) переводится в v2"""
        import rug_mesh
        if isinstance(fix, dict) and fix.get("v") != 2:
            for k in ("top", "bot", "left", "right"):
                v = fix.get(k)
                if not isinstance(v, (list, tuple)) or len(v) != 3: return None
            try: fix = rug_mesh.ef_v2({k: [min(EF_LIM[1], max(EF_LIM[0], float(x))) for x in fix[k]] for k in ("top", "bot", "left", "right")})
            except Exception: return None
        if not isinstance(fix, dict): return None
        lo, hi = rug_mesh.EF_LIM2
        def pt(p):
            x, y = float(p[0]), float(p[1])
            if not (math.isfinite(x) and math.isfinite(y)): raise ValueError
            return [round(min(hi, max(lo, x)), 4), round(min(hi, max(lo, y)), 4)]
        try:
            c = [pt(p) for p in fix.get("c") or []]
            if len(c) != 4: return None
            out = {"v": 2, "c": c, "mode": "line" if fix.get("mode") == "line" else "smooth"}
            for k in ("top", "bot", "left", "right"):
                out[k] = sorted([pt(p) for p in (fix.get(k) or [])][:8], key=lambda p: p[0] if k in ("top", "bot") else p[1])
        except Exception: return None
        return out

    def _edge_answer(me, role, rid, a, body, rec):
        if a == "skip": _mlog(rec); return {"ok": True}
        if a == "issue":
            why = [w for w in (body.get("why") or []) if w in RC_WHY][:7]
            if not why: return JSONResponse({"error": "что не так?"}, status_code=400)
            rec["why"] = why
            with _lock:
                V = _rc_votes(); V.setdefault(rid, {})[me] = {"a": "issue", "w": _wt(role), "t": rec["t"], "why": why}
                tmp = F_RC + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f: json.dump(V, f, ensure_ascii=False, indent=1)
                os.replace(tmp, F_RC)
            _mlog(rec); return {"ok": True}
        if a != "fix": return JSONResponse({"error": "ответ?"}, status_code=400)
        fix = _ef_clean(body.get("fix"))
        if not fix: return JSONResponse({"error": "fix?"}, status_code=400)
        with _lock:
            r = load(rid)
            if not r: return JSONResponse({"error": "нет ковра"}, status_code=404)
            r["edge_fix"] = {**fix, "by": me, "t": int(time.time()), "rot": rug_rot(r)}
            r.setdefault("micro", {}).setdefault("edge", {})[me] = {"a": "fix", "w": _wt(role), "t": rec["t"]}
            r["updated"] = int(time.time()); save(r)
        rec["fix"] = fix; _mlog(rec); return {"ok": True}

    # ---------- v12.36: ночной поиск «где ещё этот элемент» (Colab: tools/colab/xfind_night_colab.py) → карточка /m «на других коврах» ----------
    # Colab кладёт итог в файл Google Drive (доступ по ссылке, id — CPS_XF_FILE); сервер забирает его раз в час.
    # Карточка: образец (группа подтверждённых рамок) + до 8 находок на других коврах; ✓ — на тот ковёр ставится подтверждённая рамка
    # с названием образца (как ✓ в окне «найти на других коврах»), остальные показанные — «не он». Ответы пишутся и в motif/labels.jsonl.
    XF_ID = os.environ.get("CPS_XF_FILE", "1RE74rNCMa4Y9HwcsA3PtR9psH7TuPGtL")
    F_XF = os.path.join(DATA, "xfind_night.json"); F_XFV = os.path.join(DATA, "xfind_votes.json")
    _xf = {"t": 0, "items": [], "mt": 0, "pull": 0, "err": ""}

    def _xf_pull():
        try:
            tmp = F_XF + ".dl"; drive_fetch(XF_ID, tmp); j = json.load(open(tmp, encoding="utf-8"))
            old = 0
            try: old = json.load(open(F_XF, encoding="utf-8")).get("t") or 0
            except Exception: pass
            if j.get("items") is not None and not j.get("partial") and (j.get("t") or 0) > old: os.replace(tmp, F_XF)
            else: os.remove(tmp)
            _xf.update(pull=time.time(), err="")
        except Exception as e: _xf.update(pull=time.time(), err=str(e)[:200])

    def _xf_data():
        try: mt = os.path.getmtime(F_XF)
        except OSError: return _xf
        if mt != _xf["mt"]:
            try: j = json.load(open(F_XF, encoding="utf-8")); _xf.update(t=j.get("t") or 0, items=j.get("items") or [], mt=mt, info={k: j.get(k) for k in ("model", "nr", "groups", "rugs")})
            except Exception as e: _xf["err"] = str(e)[:200]
        return _xf

    def _xf_votes():
        try: return json.load(open(F_XFV, encoding="utf-8"))
        except Exception: return {}

    def _xf_ck(rid, box): return rid + "|" + ",".join("%.3f" % v for v in box)

    def _xf_label(r, g):
        for m in (r or {}).get("marks") or []:
            if (m.get("group") or m["id"]) == g and m.get("status") == "confirmed" and (m.get("motif") or m.get("scheme") or m.get("motif_text")):
                return {k: m.get(k) or "" for k in ("motif", "scheme", "motif_text")}
        return {"motif": "", "scheme": "", "motif_text": ""}

    def _xf_queue(me, by):
        D_ = _xf_data(); V = _xf_votes(); out = []
        for it in D_["items"]:
            q = it.get("q") or {}; rid = q.get("rid"); sc = q.get("sc") if isinstance(q.get("sc"), dict) else None
            if sc:       # v12.73: образец — схема из книги Керимова, а не рамка на другом ковре
                fid = XE.scheme_fid(D_WORK, sc.get("table"), sc.get("fig")) if sc.get("table") and sc.get("fig") else None
                if not fid or not (q.get("lab") or {}).get("motif"): continue
                qk = "sc:" + str(sc.get("code")) + "|" + fid
            else:
                if rid not in by or by[rid]["dead"]: continue
                if not any(m["g"] == q.get("g") and m["st"] == "confirmed" for m in by[rid]["mk"]): continue       # образец убрали
                qk = rid + "|" + str(q.get("g"))
            vq = V.get(qk) or {}; cs = []
            for c in it.get("c") or []:
                t = by.get(c.get("rid"))
                if not t or t["dead"]: continue
                ck = _xf_ck(c["rid"], c["box"]); d = vq.get(ck) or {}
                if me in d or sum(x.get("w", 1) for x in d.values() if x.get("a") in ("yes", "no")) >= 2: continue
                bx = c["box"]; cx, cy = bx[0] + bx[2] / 2, bx[1] + bx[3] / 2
                if any(m["st"] != "rejected" and m["box"][0] <= cx <= m["box"][0] + m["box"][2] and m["box"][1] <= cy <= m["box"][1] + m["box"][3]
                       and abs(math.log(max(1e-6, m["box"][2] * m["box"][3]) / max(1e-6, bx[2] * bx[3]))) < 1.2 for m in t["mk"]): continue   # там уже есть рамка того же размера
                cs.append({"rid": c["rid"], "box": bx, "s": c.get("s"), "title": t["title"], "ck": ck})
                if len(cs) >= 8: break
            if cs and sc:
                lb = q.get("lab") or {}
                out.append({"type": "xfind", "rid": cs[0]["rid"], "key": qk, "items": cs, "top": cs[0]["s"] or 0,
                            "q": {"sc": sc.get("code"), "img": f"/out/{qk.split('|', 1)[1]}_x12.png", "table": sc.get("table"), "fig": sc.get("fig"),
                                  "name": lb.get("name") or lb.get("motif"), "n": 1}})
            elif cs: out.append({"type": "xfind", "rid": rid, "key": qk, "q": {"rid": rid, "g": q.get("g"), "box": q.get("box"), "n": q.get("n")}, "items": cs, "top": cs[0]["s"] or 0})
        out.sort(key=lambda t: -t["top"])
        return out

    def _xf_answer(me, role, rid, a, body, rec):
        qk = str(body.get("key") or ""); g = qk.split("|", 1)[1] if "|" in qk else ""
        if a == "skip": _mlog(rec); return {"ok": True}
        if a != "done": return JSONResponse({"error": "ответ?"}, status_code=400)
        items = [x for x in (body.get("items") or []) if isinstance(x, dict) and x.get("rid") and isinstance(x.get("box"), list) and len(x["box"]) == 4][:8]
        yes = {int(i) for i in (body.get("yes") or []) if str(i).isdigit()}
        if qk.startswith("sc:"):      # v12.73: образец-схема — название из группы (словарь) и сама схема
            it = next((i for i in _xf_data()["items"] if XE.item_key(i.get("q") or {}) == qk.split("|", 1)[0]), None)
            lb = ((it or {}).get("q") or {}).get("lab") or {}
            if not lb.get("motif"): return JSONResponse({"error": "группа не найдена"}, status_code=400)
            lab = {"motif": str(lb["motif"]), "scheme": g, "motif_text": ""}; src = "kerimov:" + qk.split("|", 1)[0][3:]
        else:
            lab = _xf_label(load(rid), g); src = rid
        now = int(time.time()); added = 0
        with _lock:
            V = _xf_votes(); vq = V.setdefault(qk, {})
            for i, x in enumerate(items):
                ok = i in yes; box = [max(0.0, min(1.0, float(v))) for v in x["box"]]
                b0 = x.get("box0") if isinstance(x.get("box0"), list) and len(x["box0"]) == 4 else x["box"]       # v12.42: рамку могли поправить — голос по исходной находке
                vq.setdefault(_xf_ck(x["rid"], b0), {})[me] = {"a": "yes" if ok else "no", "w": _wt(role), "t": now, "s": x.get("s"), **({"box": box} if x.get("ed") else {})}
                if ok:
                    t = load(x["rid"])
                    if t:
                        mid = f"m{int(time.time() * 1000)}x{i}"
                        t.setdefault("marks", []).append({"id": mid, "box": [round(v, 5) for v in box], "zone": "other", **lab, "group": "g" + mid,
                                                          "certainty": "sure", "status": "confirmed", "note": "", "angle": 0, "flip": 0, "machine": "xfind",
                                                          "score": round(float(x.get("s") or 0), 3), "xfer": "", "by": "ночной поиск → " + me, **({"fixed_by": me} if x.get("ed") else {}), "at": now,
                                                          "confirmed_by": me, "confirmed_at": now, "found_from": src})
                        t["updated"], t["updated_by"] = now, me; save(t); added += 1
                MS.label_log({"key": "xfind:" + qk, "q_rug": rid, "q_mark": g, "rug": x["rid"], "box": box, "score": x.get("s"), "ok": ok, "who": me, **lab})
            tmp = F_XFV + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f: json.dump(V, f, ensure_ascii=False)
            os.replace(tmp, F_XFV)
        rec["key"] = qk; rec["yes"] = sorted(yes); rec["n"] = len(items)
        if added: rec["applied"] = f"xfind:{added}"
        _mlog(rec); return {"ok": True, "added": added, **({"applied": True} if added else {})}

    def _periodic_xf():
        time.sleep(300)
        while True:
            _xf_pull(); time.sleep(3600)

    if not os.environ.get("CPS_NO_SCHED"): threading.Thread(target=_periodic_xf, daemon=True, name="xfind-pull").start()

    @app.post("/api/open/xfind_upload")
    async def api_xfind_upload(request: Request):
        """v12.37: Colab отдаёт итог ночного поиска прямо сюда (по ключу); Drive — запасной путь"""
        try: j = await request.json()
        except Exception: return JSONResponse({"error": "не JSON"}, status_code=400)
        items = j.get("items") if isinstance(j, dict) else None
        if not isinstance(items, list) or j.get("partial"): return JSONResponse({"error": "нет items или итог неполный"}, status_code=400)
        ok = [it for it in items if isinstance(it, dict) and isinstance(it.get("q"), dict) and isinstance(it.get("c"), list)]
        def _quad(rid):       # v12.73: rect_box → box только по подтверждённым углам ковра
            r = load(rid) if rid else None
            q, why = pal_quad(r) if r else (None, "")
            ok_q = q and len(q) >= 4 and all(-0.5 <= float(v) <= 1.5 for p_ in q[:4] for v in p_[:2])   # доли кадра, не пиксели
            return q if ok_q and why == "углы подтверждены" else None
        ok = XE.fix_boxes(ok, _quad)
        if j.get("append"):   # v12.73 (T-009): дописать к очереди, а не заменить её
            try: old = json.load(open(F_XF, encoding="utf-8"))
            except Exception: old = {}
            ok = XE.merge_items(old.get("items") or [], ok)
            j = {**{k: v for k, v in old.items() if k != "items"}, "append_from": j.get("model") or j.get("source") or "", "t": max(int(old.get("t") or 0), int(j.get("t") or time.time()))}
        j = {**j, "items": ok, "t": int(j.get("t") or time.time()), "via": "upload"}
        tmp = F_XF + ".up"
        with open(tmp, "w", encoding="utf-8") as f: json.dump(j, f, ensure_ascii=False)
        os.replace(tmp, F_XF)
        return {"ok": True, "groups": len(ok), "cands": sum(len(it["c"]) for it in ok)}

    # ---------- v12.49: «кучи элементов» — Colab (tools/colab/elements_cluster_colab.py) режет ковры на повторяющиеся элементы и собирает похожие в кластеры;
    # в /m карточка «кучи»: до 12 представителей, тап по лишнему — ✗; «одна форма» → не отмеченные получают подтверждённые рамки (machine cluster), «разные» / «не элементы» — только метки.
    F_CL = os.path.join(DATA, "el_clusters.json"); F_CLV = os.path.join(DATA, "el_cluster_votes.json")

    def _cl_data():
        try: return json.load(open(F_CL, encoding="utf-8"))
        except (OSError, ValueError): return {"clusters": []}

    def _cl_votes():
        try: return json.load(open(F_CLV, encoding="utf-8"))
        except (OSError, ValueError): return {}

    @app.post("/api/open/cluster_upload")
    async def api_cluster_upload(request: Request):
        try: j = await request.json()
        except Exception: return JSONResponse({"error": "не JSON"}, status_code=400)
        cl = j.get("clusters") if isinstance(j, dict) else None
        if not isinstance(cl, list): return JSONResponse({"error": "нет clusters"}, status_code=400)
        ok = []
        for c in cl:
            if not isinstance(c, dict) or not c.get("id") or not isinstance(c.get("reps"), list): continue
            reps = [{"rid": str(x["rid"]), "box": [float(v) for v in x["box"]], "s": x.get("s")} for x in c["reps"][:16] if isinstance(x, dict) and isinstance(x.get("box"), list) and len(x["box"]) == 4]
            more = [{"rid": str(x["rid"]), "box": [float(v) for v in x["box"]]} for x in (c.get("more") or [])[:200] if isinstance(x, dict) and isinstance(x.get("box"), list) and len(x["box"]) == 4]
            if reps: ok.append({"id": str(c["id"]), "n": int(c.get("n") or len(reps)), "rugs": int(c.get("rugs") or 0), "reps": reps, "more": more})
        old = _cl_data(); keep = {c["id"]: c for c in old.get("clusters", [])} if j.get("append") else {}
        for c in ok: keep[c["id"]] = c
        out = {"v": 1, "t": int(time.time()), "params": j.get("params") or {}, "clusters": list(keep.values())}
        tmp = F_CL + ".up"
        with open(tmp, "w", encoding="utf-8") as f: json.dump(out, f, ensure_ascii=False)
        os.replace(tmp, F_CL)
        return {"ok": True, "clusters": len(out["clusters"])}

    @app.get("/api/open/clusters")
    def api_clusters():
        D_ = _cl_data(); V = _cl_votes()
        return {"t": D_.get("t"), "params": D_.get("params"), "n": len(D_["clusters"]), "voted": len(V),
                "verdicts": {v: sum(1 for d in V.values() for x in d.values() if x.get("a") == v) for v in ("ok", "mixed", "junk")}}

    def _cl_queue(me, by):
        V = _cl_votes(); out = []
        for c in _cl_data()["clusters"]:
            d = V.get(c["id"], {})
            if me in d or sum(x.get("w", 1) for x in d.values() if x.get("a") in ("ok", "mixed", "junk")) >= 2: continue
            reps = [x for x in c["reps"] if by.get(x["rid"]) and not by[x["rid"]]["dead"]][:12]
            if len(reps) < 4: continue
            def _asp(x): b = x["box"]; r = by[x["rid"]]; return (b[2] * float(r.get("w") or 1)) / max(1e-6, b[3] * float(r.get("h") or 1))
            asp = sorted(_asp(x) for x in reps)[len(reps) // 2]
            if not 0.6 <= asp <= 1.7 or sorted(x["box"][2] * x["box"][3] for x in reps)[len(reps) // 2] > 0.06: continue    # v12.51: полосы (кайма) и «пол-ковра» — не элементы
            out.append({"type": "ecl", "rid": reps[0]["rid"], "key": c["id"], "n": c["n"], "rugs": c["rugs"],
                        "items": [{"rid": x["rid"], "box": x["box"], "title": by[x["rid"]]["title"]} for x in reps]})
        out.sort(key=lambda t: (-t["rugs"], -t["n"]))
        return out

    def _cl_answer(me, role, rid, a, body, rec):
        key = str(body.get("key") or "")
        if a == "skip": _mlog(rec); return {"ok": True}
        if a not in ("ok", "mixed", "junk"): return JSONResponse({"error": "ответ?"}, status_code=400)
        c = next((c for c in _cl_data()["clusters"] if c["id"] == key), None)
        if not c: return JSONResponse({"error": "нет такой кучи"}, status_code=404)
        shown = [x for x in c["reps"]][:12]
        bad = {int(i) for i in (body.get("bad") or []) if str(i).isdigit()}
        now = int(time.time()); added = 0; g0 = "gcl" + key
        with _lock:
            V = _cl_votes(); V.setdefault(key, {})[me] = {"a": a, "w": _wt(role), "t": now, "bad": sorted(bad)}
            tmp = F_CLV + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f: json.dump(V, f, ensure_ascii=False)
            os.replace(tmp, F_CLV)
            for i, x in enumerate(shown):
                ok = a == "ok" and i not in bad
                MS.label_log({"key": "cluster:" + key, "rug": x["rid"], "box": x["box"], "score": x.get("s"), "ok": ok, "who": me, "verdict": a})
                if not ok: continue
                t = load(x["rid"])
                if not t: continue
                if any(m.get("status") != "rejected" and abs(m["box"][0] - x["box"][0]) < 0.02 and abs(m["box"][1] - x["box"][1]) < 0.02 and abs(m["box"][2] - x["box"][2]) < 0.04 for m in t.get("marks") or []): continue
                mid = f"m{int(time.time() * 1000)}c{i}"
                t.setdefault("marks", []).append({"id": mid, "box": [round(v, 5) for v in x["box"]], "zone": "other", "motif": "", "motif_text": "", "scheme": "", "group": g0 + "_" + x["rid"][:12],
                                                  "certainty": "sure", "status": "confirmed", "note": "куча элементов", "angle": 0, "flip": 0, "machine": "cluster",
                                                  "score": round(float(x.get("s") or 0), 3), "xfer": "", "by": "куча → " + me, "at": now, "confirmed_by": me, "confirmed_at": now})
                t["updated"], t["updated_by"] = now, me; save(t); added += 1
        rec["key"] = key; rec["bad"] = sorted(bad); rec["n"] = len(shown)
        if added: rec["applied"] = f"ecl:{added}"
        _mlog(rec); return {"ok": True, "added": added, **({"applied": True} if added else {})}

    @app.get("/api/open/xfind")
    def api_xfind(pull: int = 0):
        """ночной поиск элементов по коврам: когда забран, сколько групп и находок, сколько ответов"""
        if pull: _xf_pull()
        D_ = _xf_data(); V = _xf_votes()
        ans = [x for vq in V.values() for d in vq.values() for x in d.values()]
        return {"file": XF_ID, "t": D_["t"], "pulled": int(D_["pull"]), "err": D_["err"], "info": D_.get("info"), "groups": len(D_["items"]),
                "cands": sum(len(i.get("c") or []) for i in D_["items"]), "answers": {"yes": sum(1 for x in ans if x.get("a") == "yes"), "no": sum(1 for x in ans if x.get("a") == "no")}}

    @app.get("/api/rugs/{rid}/edgefix")
    def api_edgefix(rid: str):
        """данные для карточки «край»: подсказка машины по четырём сторонам (доли), стартовые ручки, прежняя правка"""
        import rug_mesh
        rid = os.path.basename(rid); r = load(rid)
        if not r or not rect_quad(r): return JSONResponse({"error": "нет подтверждённых углов"}, status_code=400)
        mi = mesh_info(rid, r, build=True)
        if not mi: return JSONResponse({"error": "сетка не построена"}, status_code=400)
        geo = mi["geo"]; full = mi.get("edge_full") or mi.get("edge") or {}
        L = {"top": geo["H"], "bot": geo["H"], "left": geo["W"], "right": geo["W"]}
        guide = {k: [round(float(x) / L[k], 4) for x in full.get(k, [0] * 64)] for k in L}
        n = len(guide["top"]); at = lambda v, t: float(np.mean(v[max(0, int(round(t * (n - 1))) - 1):int(round(t * (n - 1))) + 2]))
        init = {k: [round(at(guide[k], t), 4) if k in ("left", "right") else 0.0 for t in rug_mesh.EF_ST] for k in L}
        old = edge_fix_of(r)
        init2 = {"v": 2, "c": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], "top": [], "bot": [], "left": [], "right": [], "mode": "smooth"}   # v12.42: сначала только 4 угла, узлы — по желанию
        return {"pad": 0.30, "st": list(rug_mesh.EF_ST), "guide": guide, "init": init2, "lim2": list(rug_mesh.EF_LIM2), "lim": list(EF_LIM),
                "fix": (_ef_clean({k: v for k, v in old.items() if k not in ("by", "t", "rot")}) if old else None)}

    @app.post("/api/rugs/{rid}/edgefix_preview")
    def api_edgefix_preview(rid: str, body: dict = Body(...)):
        """как получится выпрямление по этим ручкам (ничего не сохраняет): картинка с тёмными полями вокруг рамки углов → {img: data-url}"""
        import rug_mesh, base64
        rid = os.path.basename(rid); r = load(rid); q = rect_quad(r); p = img_path(rid)
        fix = _ef_clean(body.get("fix"))
        if not q or not p or not fix: return JSONResponse({"error": "нет углов или ручек"}, status_code=400)
        def work():
            a = cv2.imread(p)
            cv, valid, g = rug_mesh.rectify_padded(a, q, 900, pad=0.12); W, H, px, py = g["W"], g["H"], g["px"], g["py"]
            canvas, v2, g2 = rug_mesh.rectify_padded(a, q, 900, pad=rug_mesh.fix_pad(fix))
            out = rug_mesh.coons_warp(canvas, g2, rug_mesh.curves_from_fix(fix, g2), rug_mesh.curves2d_from_fix(fix))
            cv = (cv * 0.35).astype(np.uint8); cv[py:py + H, px:px + W] = cv2.resize(out, (W, H), interpolation=cv2.INTER_AREA)
            cv2.rectangle(cv, (px, py), (px + W, py + H), (0, 213, 255), 2)
            return cv2.imencode(".jpg", cv, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
        jb = heavy(work, "правка края")
        return {"img": "data:image/jpeg;base64," + base64.b64encode(jb).decode()}

    @app.get("/api/open/edge_fixes")
    def api_edge_fixes():
        """правки краёв человеком: id → ручки (доли), для обучения поиска края"""
        out = {}
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            r = load(f[:-5])
            if r and r.get("edge_fix"): out[r["id"]] = {**r["edge_fix"], "quad": (r.get("layout") or {}).get("quad")}
        return {"n": len(out), "fixes": out}

    @app.get("/api/open/edge_eval")
    def api_edge_eval():
        """v12.45: насколько край, найденный машиной (edge_full в rug_mesh), отличается от правки человека: на каждой стороне среднее и наибольшее
        расхождение в % от меньшей стороны (положение края поперёк, 64 станции). Для решения, какие ковры можно принимать без ручной правки."""
        import rug_mesh
        out = {}
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            r = load(f[:-5]); fix = edge_fix_of(r) if r else None
            if not fix: continue
            try:
                m = json.load(open(os.path.join(D_MESH, r["id"] + ".json"))); geo = m["geo"]; full = m.get("edge_full") or {}
                hum = rug_mesh.curves_from_fix(fix, geo, len(next(iter(full.values()))))
                sh = min(geo["W"], geo["H"]); d = {}
                for k in ("left", "right", "top", "bot"):
                    if k in full and k in hum:
                        e = np.abs(np.array(full[k], float) - np.array(hum[k], float)) / sh * 100
                        d[k] = {"mean": round(float(e.mean()), 2), "max": round(float(e.max()), 2), "human_range": round(float(np.ptp(hum[k])) / sh * 100, 2)}
                out[r["id"]] = d
            except Exception as e:
                out[r["id"]] = {"error": str(e)[:80]}
        return {"n": len(out), "eval": out}

    # ---- v12.68: избранное (♥) — у каждого пользователя свой список ковров; файл favs.json {имя: {id: время}}
    F_FAVS = os.path.join(DATA, "favs.json"); _fav_lock = threading.Lock()

    def _favs():
        try: return json.load(open(F_FAVS, encoding="utf-8"))
        except (OSError, ValueError): return {}

    @app.get("/api/favs")
    def api_favs(request: Request):
        u = getattr(request.state, "user", None) or "local"; F = _favs()
        mine = F.get(u) or {}; cnt = {}
        for v in F.values():
            for k in v: cnt[k] = cnt.get(k, 0) + 1
        return {"ids": sorted(mine, key=lambda k: -mine[k]), "all": cnt}

    @app.post("/api/favs")
    async def api_favs_set(request: Request):
        b = await request.json(); rid = str(b.get("id") or ""); on = bool(b.get("on", True))
        if not rid or not os.path.exists(os.path.join(D_RUGS, rid + ".json")): return JSONResponse({"error": "нет такого ковра"}, status_code=404)
        u = getattr(request.state, "user", None) or "local"
        with _fav_lock:
            F = _favs(); m = F.setdefault(u, {})
            if on: m[rid] = int(time.time())
            else: m.pop(rid, None)
            tmp = F_FAVS + ".part"; json.dump(F, open(tmp, "w", encoding="utf-8"), ensure_ascii=False); os.replace(tmp, F_FAVS)
        return {"ok": True, "on": on, "n": len(m)}

    _ctta = {"run": False, "done": 0, "total": 0, "t0": 0, "err": "", "res": None, "part": {}, "stop": False}

    def _ctta_run(ids):
        import corner_refine
        out = _ctta["part"] = {}
        try:
            for rid in ids:
                if _ctta["stop"]: break
                _ctta["done"] += 1
                try:
                    r = load(rid) or {}; L = r.get("layout") or {}; a = r.get("auto") or {}
                    hq = L.get("quad"); q0 = (a.get("vlm_quad") or {}).get("quad") or a.get("quad")
                    src = img_path(rid); im = read_small(src, 1400) if src else None
                    t = corner_refine.tta(im, q0) if im is not None and hq and q0 else None
                    if not t: continue
                    h, w = im.shape[:2]; B = np.array([[x * w, y * h] for x, y in t["base"]]); H = np.array([[x * w, y * h] for x, y in hq])
                    e = np.linalg.norm(B - H, axis=1) / t["short_px"]
                    out[rid] = {"err": [round(float(x), 5) for x in e], "emax": round(float(e.max()), 5), "spread": t["spread"], "smax": t["smax"],
                                "nv": len(t["vars"]), "by": (r.get("micro") or {}).get("quad") and "micro" or r.get("tri", "")}
                except Exception as ex:
                    _ctta["err"] = f"{rid}: {str(ex)[:100]}"
            _ctta["res"] = {"rugs": out, "summary": _ctta_sum(out), "ver": corner_refine.VERSION, "t": int(time.time())}
            try: json.dump(_ctta["res"], open(os.path.join(DATA, "corner_tta.json"), "w"), ensure_ascii=False)
            except OSError: pass
        finally:
            _ctta["run"] = False

    def _ctta_sum(out):
        R = [v for v in out.values()]
        if not R: return {}
        y = np.array([v["emax"] > 0.01 for v in R]); s = np.array([v["smax"] for v in R])
        def auc(y, s):
            pos, neg = s[y], s[~y]
            if not len(pos) or not len(neg): return None
            return round(float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))), 3)
        rows = []
        for th in (0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02):
            m = s <= th; k = int(m.sum())
            rows.append({"spread_le_pct": th * 100, "accepted": k, "share": round(k / len(R), 3),
                         "bad1_pct": round(float(y[m].mean()) * 100, 1) if k else None,
                         "bad2_pct": round(float((np.array([v["emax"] for v in R])[m] > 0.02).mean()) * 100, 1) if k else None})
        return {"n": len(R), "bad1_pct_all": round(float(y.mean()) * 100, 1), "auc_spread_vs_bad1": auc(y, s), "by_threshold": rows}

    @app.get("/api/open/corner_tta")
    def api_corner_tta(run: int = 0, n: int = 400, full: int = 0, stop: int = 0):
        """v12.65: согласие сети углов при вариантах фото (зеркала, сдвиг старта, уменьшение) против углов, подтверждённых человеком.
        run=1 — запустить в фоне на n случайных коврах (n=0 — на всех); без run — состояние и итог (full=1 — по каждому ковру).
        «bad1» — худший угол сети дальше 1 % меньшей стороны от человека. Нужен для решения: можно ли принимать углы без вопроса."""
        if stop and _ctta["run"]: _ctta["stop"] = True                     # v12.66: остановить (итог — по посчитанным)
        if run and not _ctta["run"]:
            ids = []
            for f in os.listdir(D_RUGS):
                if not f.endswith(".json"): continue
                r = load(f[:-5])
                if r and (r.get("layout") or {}).get("quad_status") == "confirmed" and (r.get("layout") or {}).get("quad") and (r.get("auto") or {}).get("quad"):
                    ids.append(r["id"])
            import random; random.Random(12).shuffle(ids); ids = ids[:n] if n > 0 else ids
            _ctta.update(run=True, done=0, total=len(ids), t0=int(time.time()), err="", stop=False)
            threading.Thread(target=_ctta_run, args=(ids,), daemon=True).start()
        res = _ctta["res"]
        if res is None:
            try: res = _ctta["res"] = json.load(open(os.path.join(DATA, "corner_tta.json")))
            except (OSError, ValueError): res = None
        st = {k: _ctta[k] for k in ("run", "done", "total", "t0", "err")}
        if _ctta["run"] and _ctta["part"]: st["partial"] = _ctta_sum(dict(_ctta["part"]))   # v12.66: промежуточный итог
        if not res: return {**st, "result": None}
        return {**st, "ver": res.get("ver"), "t": res.get("t"), "summary": res.get("summary"), **({"rugs": res.get("rugs")} if full else {})}

    @app.get("/api/open/edge_pack.zip")
    def api_edge_pack(queue: int = 0, limit: int = 2000):
        """v12.59: для проверки «края» в Colab. Ковры с правкой края человеком (queue=1 — ещё и очередь «край» без правки):
        edge/<id>.jpg — фото, выпрямленное по 4 углам с запасом 15 % (ковёр W×H лежит со смещением px,py);
        edge/<id>.json — geo, hum (правка человека) и mach (край машины, edge_full): смещения края внутрь от линии углов, px, 64 станции по стороне."""
        import zipfile, rug_mesh
        ids = []
        for f in sorted(os.listdir(D_RUGS)):
            if f.endswith(".json"):
                r = load(f[:-5])
                if r and edge_fix_of(r): ids.append(r["id"])
        if queue:
            try: ids += [t["rid"] for t in _edge_queue("~pack~", _mrows()) if t["rid"] not in ids]
            except Exception: pass
        buf = io.BytesIO(); n = 0
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for rid in ids[:max(1, limit)]:
                try:
                    r = load(rid); q = rect_quad(r); src = img_path(rid); a = cv2.imread(src) if src else None
                    if not q or a is None: continue
                    canvas, valid, geo = rug_mesh.rectify_padded(a, q, 1200, pad=0.15)
                    fix = edge_fix_of(r); d = {"id": rid, "geo": geo, "quad": q}
                    if fix: d["hum"] = {k: [round(float(x), 2) for x in v] for k, v in rug_mesh.curves_from_fix(fix, geo, 64).items()}
                    m = mesh_info(rid, r, build=True) or {}
                    full = m.get("edge_full") or {}; g0 = m.get("geo") or geo
                    if full:
                        d["mach"] = {k: [round(float(x) * (geo["H"] / g0["H"] if k in ("top", "bot") else geo["W"] / g0["W"]), 2) for x in np.interp(np.linspace(0, 1, 64), np.linspace(0, 1, len(v)), v)] for k, v in full.items()}
                    ok, jb = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    z.writestr(f"edge/{rid}.jpg", jb.tobytes()); z.writestr(f"edge/{rid}.json", json.dumps(d)); n += 1
                except Exception as e:
                    z.writestr(f"edge/{rid}.err", str(e)[:200])
        return Response(buf.getvalue(), media_type="application/zip", headers={"Content-Disposition": 'attachment; filename="edge_pack.zip"', "X-N": str(n)})

    @app.get("/api/open/rcmp_votes")
    def api_rcmp_votes():
        return {"votes": _rc_votes()}

    def _rsame_queue(me, by):
        """v11.73: пары, найденные по выпрямленным (rect_pairs.json): ≥20 общих точек, нет в «двойниках», ответа нет. «Возможно» (20–59) — первыми."""
        out = []; P = rp_load(); hub = {}
        for k, v in P.items():                                                    # v11.79: «магниты» — ковёр с ≥4 «возможными» парами (шкала, линейка, мелкий
            if RP_MAYBE <= v["n"] < RP_SAME and "~" in k:                          # сплошной узор); по ответам 15.11 все такие пары — «разные»
                for i in k.split("~", 1): hub[i] = hub.get(i, 0) + 1
        for k, v in P.items():
            if v["n"] < RP_MAYBE or "~" not in k or v.get("geo", 0) < RP_GEO: continue    # v11.79: без проверки «ковёр на ковёр» не показываем
            if v["n"] < RP_SAME and any(hub.get(i, 0) >= 4 for i in k.split("~", 1)): continue
            a, b = k.split("~", 1); x, y = by.get(a), by.get(b)
            if not x or not y or x["dead"] or y["dead"] or b in x["sd"] or a in y["sd"] or b in x["sm"] or a in y["sm"]: continue
            if me in x["mv"]["same"].get(b, []) or me in y["mv"]["same"].get(a, []): continue
            if _pair_gate(x, y): continue                                        # v11.79: пропорции / размер / цвет не сходятся
            if x["comp"] and y["comp"] and x["comp"] != y["comp"]: continue     # v11.85: типы подтверждены и разные — это разные ковры
            out.append({"type": "same", "rid": a, "other": b, "title2": y["title"], "src": x["src"], "src2": y["src"], "rect": True, "inl": v["n"], "sim": v["sim"]})
        out.sort(key=lambda t: -t["inl"])                                         # v11.79: самые надёжные — первыми (раньше «возможно» шли первыми)
        return out

    def _more_queues(me, rows, by, want):
        """очереди карточек v11.52. Все четыре работают на том, что в коврах уже лежит: новых расчётов не нужно.
        marks — рамки, предложенные машиной (повторы, раппорты, элементы Керимова), ждут ✓/✗: одна карточка — одна группа, до 9 рамок;
        name  — подтверждённый элемент без имени у ковра с известным типом: выбрать схему из закрытого списка типа;
        comp  — тип ковра, предложенный по названию или по двойнику: да / нет;
        same  — пара «возможно, тот же ковёр», в которой машина не уверена."""
        out = {t: [] for t in MORE}; out["name_wait"] = 0; opts = {}
        # v12.47: знаки, по которым «эталон»-детектор на решённых рамках почти всегда неверен (по ответам 27.11: cincilim 5 %, heyvan / güldan / kilimgülü 0 %, qapı naxışı 16 %…),
        # новые предложения не показываем, пока не набралось подтверждений: решено ≥ 20 рамок, подтверждено < 25 %
        _ec = {}
        for x in rows:
            for m in x["mk"]:
                if m.get("et") and m["st"] in ("confirmed", "rejected"): c = _ec.setdefault(m["et"], [0, 0]); c[m["st"] == "rejected"] += 1
        _et_gate = {k for k, (ok, bad) in _ec.items() if ok + bad >= 20 and ok / (ok + bad) < 0.25}
        for x in rows:
            if "split" in want and len(x["mp"]) >= 2 and me not in x["mv"]["split"].get("p", []):
                out["split"].append({"type": "split", "rid": x["id"], "parts": x["mp"], "cat": x["src"]})
            if x["dead"]: continue
            G = {}
            for m in x["mk"]: G.setdefault(m["g"], []).append(m)
            if "marks" in want:
                for g, ms in G.items():
                    pr = [m for m in ms if m["st"] == "proposed" and me not in x["mv"]["marks"].get(m["id"], []) and not (m.get("et") and m["et"] in _et_gate)]
                    if not pr: continue
                    cf = sorted([m for m in ms if m["st"] == "confirmed"], key=lambda m: m["mach"])     # образец: сначала рамка, нарисованная рукой
                    sc = next((m["sc"] for m in cf + ms if m["sc"]), "")
                    f = next((sc + e for e in ("_x12.png", ".png") if sc and os.path.exists(os.path.join(D_OUT, sc + e))), None)
                    out["marks"].append({"type": "marks", "rid": x["id"], "g": g, "sample": cf[0]["box"] if cf else None, "more_samples": [m["box"] for m in cf[1:5]], "scheme": ("/out/" + f) if f else "",
                                         "items": [{"id": m["id"], "box": m["box"], **({"nw": 1} if m.get("nw") else {})} for m in pr[:9]], "more": max(0, len(pr) - 9)})
            if "name" in want:
                for g, ms in G.items():
                    cf = [m for m in ms if m["st"] == "confirmed"]
                    if not cf or any(m["sc"] or m["nm"] for m in ms if m["st"] != "rejected") or g in x["nn"] or me in x["mv"]["name"].get(g, []): continue
                    sg = _en["sug"].get(x["id"] + "|" + g)                      # v12.04: похожие по картинке среди всех элементов (без фильтра по типу и школе)
                    if sg:
                        cf.sort(key=lambda m: -(m["box"][2] * m["box"][3])); d = BYID.get(x["comp"]) or {}
                        out["name"].append({"type": "name", "rid": x["id"], "g": g, "sample": cf[0]["box"], "also": [m["box"] for m in cf[1:3]],
                                            "comp": d.get("az") or d.get("ru") or "", "opts": sg, "by": "img"}); continue
                    cf.sort(key=lambda m: -(m["box"][2] * m["box"][3]))
                    if x["comp"]:
                        if x["comp"] not in opts: opts[x["comp"]] = _exp_opts(x["comp"])
                        if opts[x["comp"]]:
                            d = BYID[x["comp"]]
                            out["name"].append({"type": "name", "rid": x["id"], "g": g, "sample": cf[0]["box"], "also": [m["box"] for m in cf[1:3]],
                                                "comp": d["az"] or d["ru"], "opts": opts[x["comp"]]}); continue
                    # T-120: снята блокировка очереди name без проставленного comp — строим список из подсказок/схем словаря
                    fb_opts = _name_fallback_opts(x, cf[0])
                    if fb_opts:
                        d = BYID.get(x["comp"]) or {}
                        out["name"].append({"type": "name", "rid": x["id"], "g": g, "sample": cf[0]["box"], "also": [m["box"] for m in cf[1:3]],
                                            "comp": d.get("az") or d.get("ru") or "", "opts": fb_opts, "by": "img"})
            if "comp" in want and x["cg"] and x["use"] != "skip" and me not in x["mv"]["comp"].get(x["cg"]["id"], []):
                d = BYID[x["cg"]["id"]]
                out["comp"].append({"type": "comp", "rid": x["id"], "cid": d["id"], "az": d["az"], "ru": d["ru"], "why": x["cg"]["why"], "kind": x["cg"]["kind"]})
            if "same" in want:
                for o in x["sm"]:
                    y = by.get(o)
                    if not y or y["dead"]: continue
                    a, b = sorted((x["id"], o))
                    if me in by[a]["mv"]["same"].get(b, []) or any(t["rid"] == a and t["other"] == b for t in out["same"]): continue
                    ev = x["sev"].get(o) or {}
                    # v11.79: пара без своего сравнения (попала в группу «по цепочке» A~B~C) — спрашиваем, только если оба уже подтверждены
                    # как «тот же» с одним и тем же третьим ковром; иначе цепочка из одной ложной склейки тянет в карточки совсем разные ковры
                    if not ev.get("sc") and not ev.get("inv") and not (ev.get("inl") or 0) >= RP_MAYBE and not (set(x["sy"]) & set(y["sy"])): continue
                    if _pair_gate(by[a], by[b]): out["same_gated"] = out.get("same_gated", 0) + 1; continue
                    if by[a]["comp"] and by[b]["comp"] and by[a]["comp"] != by[b]["comp"]: out["same_typed"] = out.get("same_typed", 0) + 1; continue   # v11.85
                    out["same"].append({"type": "same", "rid": a, "other": b, "title2": by[b]["title"], "src": by[a]["src"], "src2": by[b]["src"], "rect": _both_rect(by[a], by[b]),
                                        "inl": max(ev.get("inl") or 0, ev.get("sc") or 0) or None})
        out["same"].sort(key=lambda t: (not (by[t["rid"]]["comp"] and by[t["rid"]]["comp"] == by[t["other"]]["comp"]), -(t.get("inl") or 0)))   # v11.85: один тип — первыми; дальше где больше общих точек
        out["split"].sort(key=lambda t: (not t["cat"].startswith("kerimov"), t["rid"]))        # Керимов — главный источник: его развороты первыми
        out["marks"].sort(key=lambda t: (t["sample"] is None, t["rid"]))          # сначала группы с образцом: вопрос «тот же?» проще, чем «элемент ли это?»
        out["comp"].sort(key=lambda t: (t["kind"] != "twin", t["cid"]))            # по двойнику надёжнее; дальше подряд один тип — глаз привыкает
        if out["comp"]:                                                           # образцы типа: до четырёх ковров, у которых этот тип уже стоит (Керимов — первым)
            ref = {}
            for x in sorted(rows, key=lambda x: not x["id"].startswith("kerimov")):
                if x["comp"] and not x["dead"] and len(ref.setdefault(x["comp"], [])) < 4: ref[x["comp"]].append(x["id"])
            H = _comp_hints(); el = {}
            for t in out["comp"]:                                                 # v11.57: подсказки — что пишут книги о типе и его главные элементы (схемы Керимова)
                t["refs"] = [i for i in ref.get(t["cid"], []) if i != t["rid"]][:4]
                t["hint"] = H.get(t["cid"], [])
                if t["cid"] not in el: el[t["cid"]] = _exp_opts(t["cid"])[:8]
                t["els"] = el[t["cid"]]
                d = BYID[t["cid"]]; t["school"] = ", ".join(d.get("schools") or [])
            # сначала карточки, где есть с чем сравнить: образцы + описание; без образцов и без описания — в конец
            out["comp"].sort(key=lambda t: (-(bool(t["refs"]) + bool(t["hint"]) + bool(t["els"])), t["kind"] != "twin", t["cid"]))
        return out

    # ---- v11.82: подгонка рамок элементов (mark_refine) ----
    REF_VER = 1; REF_MOVE_IOU, REF_GAIN = 0.85, 0.08       # рамку двигаем, если на новом месте совпадение лучше хотя бы на 0,08 и место заметно другое
    REF_WEAK_ABS, REF_WEAK_REL = 0.2, 0.5                  # «слабая» — совпадение <0,2 и меньше половины медианы карточки: не показываем (рамка остаётся в ковре)

    def _refine_marks(t):
        """перед показом: каждую предложенную рамку карточки сдвинуть к лучшему месту рядом (по образцам группы), слабые убрать из карточки.
        Делается один раз на рамку (m["rf"]); исходная рамка — в m["box0"]. Без образца (группа только со схемой Керимова) — ничего не делаем."""
        refs = [b for b in [t.get("sample")] + list(t.get("more_samples") or []) if b]
        if not refs: return
        try:
            import mark_refine as MR
            a = _img_full(t["rid"])
            if a is None: return
            r0 = load(t["rid"]); b0 = {m.get("id"): m for m in (r0 or {}).get("marks") or []}; calc = {}
            for it in t["items"]:                                                 # считаем без замка (до 1 с на карточку), записываем под замком
                m = b0.get(it["id"])
                if m and m.get("status") == "proposed" and m.get("rf") != REF_VER: calc[it["id"]] = (list(m["box"]), MR.refine(a, refs, m["box"]))
            with _lock:
                r = load(t["rid"]); byid = {m.get("id"): m for m in (r or {}).get("marks") or []}; ch = False
                for it in t["items"]:
                    m = byid.get(it["id"])
                    if not m: continue
                    if it["id"] in calc and m.get("status") == "proposed" and m.get("rf") != REF_VER and m["box"] == calc[it["id"]][0]:
                        res = calc[it["id"]][1]; m["rf"] = REF_VER; ch = True
                        if res:
                            m["rf_s"] = res["s"]
                            if MR.iou(res["box"], m["box"]) < REF_MOVE_IOU and res["s"] - (res["s0"] if res["s0"] is not None else -1) >= REF_GAIN:
                                m.setdefault("box0", m["box"]); m["box"] = res["box"]; m["rf_moved"] = res["moved"]
                    it["box"] = m["box"]; it["rs"] = m.get("rf_s")
                if ch: save(r)
            ss = sorted(x["rs"] for x in t["items"] if x.get("rs") is not None)
            if len(ss) >= 3:
                med = ss[len(ss) // 2]
                weak = [x for x in t["items"] if x.get("rs") is not None and x["rs"] < REF_WEAK_ABS and x["rs"] < REF_WEAK_REL * med]
                if weak and len(weak) < len(t["items"]):
                    t["items"] = [x for x in t["items"] if x not in weak]; t["weak"] = len(weak)
        except Exception as e:
            print("refine_marks:", e)

    def _marks_trap(me, t, x):
        """контрольная рамка в карточке «элементы» (примерно в каждой третьей): отклонённая рамка той же группы (её надо отметить ✗)
        или уже подтверждённая (её трогать не надо). В ковре ничего не меняет — считает внимательность."""
        import random
        if not t.get("sample") or random.random() > 0.12: return                  # v11.83: 35 % → 12 % карточек
        ms = [m for m in x["mk"] if m["g"] == t["g"] and m["box"] != t["sample"]]
        bad = [m for m in ms if m["st"] == "rejected"]; good = [m for m in ms if m["st"] == "confirmed"]
        pool = ([("bad", m) for m in bad] + [("ok", m) for m in good])
        if not pool: return
        exp, m = random.choice(pool); tok = "%x" % random.getrandbits(48); _ctl_tok[tok] = (me, exp, time.time())
        t["items"] = t["items"][:8]; t["items"].insert(random.randrange(len(t["items"]) + 1), {"id": "c:" + tok, "box": m["box"]})

    def _micro_more(me, role, typ, rid, a, body, rec):
        """ответ на карточки v11.52; решение применяется при весе ≥2 (как у кадра и углов)"""
        now = rec["t"]; skip = a == "skip"; w = 0 if skip else _wt(role); applied = None; ctl = None; pair = None
        # «не знаю» тоже записываем (с весом 0): иначе та же карточка возвращалась бы этому человеку в каждой пачке
        if typ == "same":
            other = os.path.basename(str(body.get("other", "")))
            if a not in ("same", "similar", "diff", "skip") or not other: return JSONResponse({"error": "ответ?"}, status_code=400)
            rec["other"] = other
        if typ == "split" and a not in ("split", "one", "skip"): return JSONResponse({"error": "ответ?"}, status_code=400)
        split_parts = None
        with _lock:
            r = load(rid)
            if not r: return JSONResponse({"error": "нет ковра"}, status_code=404)
            M = r.setdefault("micro", {}).setdefault(typ, {})
            sumw = lambda d, v: sum(x["w"] for x in d.values() if x["a"] == v)
            if typ == "marks":
                ans = {str(i): "ok" for i in body.get("ok") or []}; ans.update({str(i): "bad" for i in body.get("bad") or []})
                ans.update({str(i): "var" for i in body.get("var") or []})      # v11.75: «≈ тот же, но иначе» — подтверждение с отметкой «другие детали"
                near = [str(i) for i in body.get("near") or [] if not str(i).startswith("c:")]          # v11.82: «рядом, но промах»
                fix = {str(k): v for k, v in (body.get("fix") or {}).items() if not str(k).startswith("c:")}   # v11.82: рамка поправлена пальцем
                for i in near + list(fix): ans.pop(i, None)
                if skip: ans = {str(i): "skip" for i in body.get("ids") or []}
                for i in [i for i in ans if i.startswith("c:")]:                 # контрольные рамки: в ковёр не идут
                    v = _ctl_tok.pop(i[2:], None); got = ans.pop(i)
                    if v and v[0] == me: ctl = (ctl is not False) and ("ok" if got == "var" else got) == v[1]
                byid = {m.get("id"): m for m in r.get("marks") or []}; n = 0
                fixed = {}
                for mid, b in fix.items():                                        # поправленная рамка — это ответ «верно» по новой рамке
                    m = byid.get(mid)
                    try: b = [round(max(0.0, min(1.0, float(v))), 5) for v in b][:4]
                    except Exception: continue
                    if not m or m.get("status") != "proposed" or len(b) != 4 or b[2] < 0.003 or b[3] < 0.003: continue
                    m.setdefault("box0", m["box"]); m["box"] = b; m["fixed_by"] = me; m["fixed_at"] = now; fixed[mid] = b; ans[mid] = "ok"
                near_ok = {}
                if near:
                    a_img = _img_full(rid)
                    for mid in near:
                        m = byid.get(mid)
                        if not m or m.get("status") != "proposed": continue
                        res = None
                        if a_img is not None:
                            import mark_refine as MR
                            gk = m.get("group") or m.get("id")
                            grp = [x["box"] for x in r.get("marks") or [] if x.get("status") == "confirmed" and (x.get("group") or x.get("id")) == gk]
                            res = MR.refine(a_img, grp, m["box"], search=1.0, exclude=m["box"]) if grp else None
                        M.pop(mid, None)                                         # голоса по старой рамке больше не считаются: рамка вернётся на проверку
                        m.setdefault("box0", m["box"]); m["near_by"] = me; m["near_at"] = now
                        if res and res["s"] > 0.2:
                            m["box"] = res["box"]; m["rf_s"] = res["s"]; m["rf"] = REF_VER; m.pop("near_wait", None); near_ok[mid] = res["box"]
                        else:
                            m["near_wait"] = True                                # сравнить не с чем или ничего похожего — пусть человек поправит пальцем
                for mid, v in ans.items():
                    m = byid.get(mid)
                    if not m or m.get("status") != "proposed": continue
                    d = M.setdefault(mid, {}); d[me] = {"a": v, "w": w, "t": now}
                    if sumw(d, "ok") + sumw(d, "var") >= 2:
                        m["status"] = "confirmed"; m["confirmed_by"] = "/m: " + ", ".join(sorted(u for u, x in d.items() if x["a"] in ("ok", "var"))); m["confirmed_at"] = now; n += 1
                        if sumw(d, "var") >= sumw(d, "ok") and not m.get("variant"): m["variant"] = "detail"; m["variant_by"] = "/m"
                    elif sumw(d, "bad") >= 2: m["status"] = "rejected"; n += 1
                rec["ok"] = [i for i, v in ans.items() if v == "ok"]; rec["var"] = [i for i, v in ans.items() if v == "var"]; rec["bad"] = [i for i, v in ans.items() if v == "bad"]
                if fixed: rec["fix"] = fixed                                      # v11.82: точные рамки от человека — лучшие данные для обучения поиска
                if near: rec["near"] = near; rec["near_box"] = near_ok
                if near or fixed: n += len(near_ok) + len(fixed)
                if body.get("pre"): rec["pre"] = [str(i) for i in body["pre"]][:20]          # v11.58: где ✗ заранее поставила сеть — для замера, сколько снимают
                if ctl is not None: rec["ctl"] = ctl
                if n: applied = "marks:%d" % n
            elif typ == "name":
                g = str(body.get("g", "")); ids = {e["id"]: e for e in expected_of(r.get("composition"))} if r.get("composition") in BYID else {}
                sm = scheme_meta()
                if a.startswith(("mo:", "tx:")):                                 # v12.04: вариант из подсказки по картинке — узор словаря или название; sc — номер схемы
                    sc = str(body.get("sc") or "")
                    if a.startswith("mo:") and a[3:] not in BYID: return JSONResponse({"error": "нет такого узора"}, status_code=400)
                    ids[a] = {"motif": a[3:] if a.startswith("mo:") else "", "name": a[3:] if a.startswith("tx:") else "", "sc": sc if sc in sm else ""}
                elif a not in ("none", "skip") and a not in ids and (a in sm or _scheme_matrix(a)):
                    info = sm.get(a) or {}
                    ids[a] = {"motif": info.get("motif") or "", "name": info.get("name") or a}
                if not g or (a not in ("none", "skip") and a not in ids): return JSONResponse({"error": "ответ?"}, status_code=400)
                d = M.setdefault(g, {}); d[me] = {"a": a, "w": w, "t": now}; rec["g"] = g
                if a not in ("none", "skip") and sumw(d, a) >= 2:
                    e = ids[a]
                    for m in r.get("marks") or []:
                        if (m.get("group") or m.get("id")) != g or m.get("status") == "rejected" or m.get("scheme") or m.get("motif"): continue
                        if a.startswith(("mo:", "tx:")):
                            if e.get("sc"): m["scheme"] = e["sc"]
                        else: m["scheme"] = a
                        m["named_by"] = "/m"
                        if e.get("motif") in BYID: m["motif"] = m.get("motif") or e["motif"]
                        elif not m.get("motif_text"): m["motif_text"] = e.get("name") or ""
                    applied = "name"
                elif a == "none" and sumw(d, "none") >= 2:
                    if g not in (r.get("name_none") or []): r.setdefault("name_none", []).append(g)
                    applied = "none"
            elif typ == "comp":
                cid = str(body.get("cid", ""))
                if a not in ("yes", "no", "skip") or cid not in BYID: return JSONResponse({"error": "ответ?"}, status_code=400)
                d = M.setdefault(cid, {}); d[me] = {"a": a, "w": w, "t": now}; rec["cid"] = cid
                if sumw(d, "yes") >= 2 and r.get("composition") not in BYID:
                    r["composition"] = cid; r["composition_by"] = "/m: " + ", ".join(sorted(u for u, x in d.items() if x["a"] == "yes")); applied = "comp"
                    school_by_type(r)
                elif sumw(d, "no") >= 2:
                    if cid not in (r.get("comp_no") or []): r.setdefault("comp_no", []).append(cid)
                    applied = "comp_no"
            elif typ == "split":
                # «разделить»: рамки берём те, что показывали на карточке (r.multi); «один ковёр» — снять пометку разворота, ковёр вернётся в очереди
                d = M.setdefault("p", {}); d[me] = {"a": a, "w": w, "t": now}
                if sumw(d, "split") >= 2 and len(r.get("multi") or []) >= 2 and not r.get("split_into"):
                    split_parts = list(r["multi"]); applied = "split"
                elif sumw(d, "one") >= 2:
                    r["multi"] = []
                    if r.get("frame") == "multi": r["frame"] = ""; r.pop("frame_by", None)
                    applied = "one"
            else:
                d = M.setdefault(rec["other"], {}); d[me] = {"a": a, "w": w, "t": now}
                v = next((v for v in ("same", "similar", "diff") if sumw(d, v) >= 2), None)
                if v: pair = (rec["other"], v, ", ".join(sorted(u for u, x in d.items() if x["a"] == v))); applied = "same:" + v
            r["updated"] = now; save(r)
            if applied: rec["applied"] = applied
            _mlog(rec)
        if split_parts:
            res = split_do(rid, {"parts": split_parts}, "/m")                          # вне замка: функция берёт его сама
            if isinstance(res, dict): rec["made"] = res.get("made")
        if pair: same_set(rid, pair[0], pair[1] == "same", pair[1] == "similar", "/m: " + pair[2])   # вне замка: функция берёт его сама
        _ty["t"] = 0
        return {"ok": True, "applied": applied, **({"ctl": ctl} if ctl is not None else {})}

    # ---- v11.91: «целый ковёр» — авторешение машины по порогу модели (frame_model auto_thr: на перекрёстной проверке ≥ 98,5 % верных).
    # Такие фото не идут в карточку «кадр», кроме контрольных (каждое 10-е). Если люди на контрольных не согласны с машиной
    # чаще 3 % (при ≥ 20 ответах) — авторешение выключается само, фото возвращаются в очередь.
    FR_CTL_EVERY = 10
    _frs = {"t": 0, "v": None}

    def fr_ctl(rid):
        return int(hashlib.md5(("frctl:" + rid).encode()).hexdigest(), 16) % FR_CTL_EVERY == 0

    def fr_auto_state():
        import frame_model
        if _frs["v"] and time.time() - _frs["t"] < 60: return _frs["v"]
        m = frame_model._load() or {}
        thr = m.get("auto_thr")
        st = {"thr": thr, "on": bool(thr), "ctl_n": 0, "ctl_bad": 0, "trained": m.get("trained"), "vf_on": True, "vf_ctl_n": 0, "vf_ctl_bad": 0}
        vl = {}
        try:                                                                     # v12.03: контрольные для «целый» по модели по картинке
            with open(D_MICRO, encoding="utf-8") as f:
                for ln in f:
                    if '"vfa"' not in ln: continue
                    try: e = json.loads(ln)
                    except Exception: continue
                    if e.get("type") == "frame" and e.get("vfa") and e.get("a") in FR_ANS: vl[e["rid"]] = e["a"]
        except OSError: pass
        st["vf_ctl_n"] = len(vl); st["vf_ctl_bad"] = sum(1 for v in vl.values() if v != "whole")
        if st["vf_ctl_n"] >= 20 and st["vf_ctl_bad"] > 0.03 * st["vf_ctl_n"]: st["vf_on"] = False; st["vf_off_why"] = f"люди не согласны с моделью по картинке на {st['vf_ctl_bad']} из {st['vf_ctl_n']} контрольных"
        if thr:
            try: t0 = time.mktime(time.strptime(m.get("trained") or "2000-01-01 00:00", "%Y-%m-%d %H:%M"))
            except ValueError: t0 = 0
            last = {}
            try:
                with open(D_MICRO, encoding="utf-8") as f:
                    for ln in f:
                        if '"frame"' not in ln: continue
                        try: e = json.loads(ln)
                        except Exception: continue
                        if e.get("type") == "frame" and e.get("t", 0) > t0 and e.get("a") in FR_ANS and e.get("pw") is not None and e["pw"] >= thr:
                            last[e["rid"]] = e["a"]
            except OSError: pass
            st["ctl_n"] = len(last); st["ctl_bad"] = sum(1 for v in last.values() if v != "whole")
            if st["ctl_n"] >= 20 and st["ctl_bad"] > 0.03 * st["ctl_n"]: st["on"] = False; st["off_why"] = f"люди не согласны с машиной на {st['ctl_bad']} из {st['ctl_n']} контрольных"
        _frs.update(t=time.time(), v=st)
        return st

    def fr_auto(x, st=None):
        """решила машина: «целый ковёр» (человек ещё не отвечал, вероятность ≥ порога, авторешение включено)"""
        st = st or fr_auto_state()
        if x.get("frame_by") in ("micro", "hand") or x.get("frame"): return False
        if st["on"] and st["thr"] and x.get("pw") is not None and x["pw"] >= st["thr"]: return True
        v = x.get("vf")                                                          # v12.03: «целый» по модели по картинке (и вероятностная модель не против)
        if v and v.get("auto_p") and st.get("vf_on"):                           # v12.38: модель v3 (фото + выпрямленный): порог по P(целый),
            return bool(v["frame"] == "whole" and v["p"] >= v["auto_p"] and (v.get("multi") or 0) < 0.9)   # подобран на проверке: «целый» верно ≥ 98 %
        thr = VF2_AUTO if v and str(v.get("model", "")).startswith("dinov3") else VF_THR
        return bool(st.get("vf_on") and v and v["frame"] == "whole" and v["conf"] >= thr and (x.get("pw") is None or x["pw"] >= 0.25) and (v.get("multi") or 0) < 0.9)

    # ---------- v12.44: счётчики для всех видов, «проверено» и шкала до переобучения ----------
    # Раньше очередь строилась только у включённых видов, у выключенных кнопка показывала 0. Теперь число считается и для них
    # (не чаще раза в минуту), а у «между коврами» (дорогой расчёт) берётся последнее известное значение.
    _idle = {"t": 0.0, "me": None, "off": (), "d": {}}; _last_cnt = {}
    RETRAIN_FRAME = int(os.environ.get("CPS_RETRAIN_FRAME", "200"))              # сколько новых ответов «кадр» после обучения модели, чтобы пора было переобучать
    RETRAIN_QUAD = int(os.environ.get("CPS_RETRAIN_QUAD", "250"))                # то же для сети углов (все ответы на карточках «углы»)
    RETRAIN_TWINS = int(os.environ.get("CPS_RETRAIN_TWINS", "300"))              # то же для двойников (twin_score_v1)

    def _idle_counts(me, rows, by, off):
        off = tuple(off)
        if _idle["me"] == me and _idle["off"] == off and time.time() - _idle["t"] < 60: return _idle["d"]
        d = {}
        def run(k, f):
            try: d[k] = len(f())
            except Exception: pass
        mo = [t for t in off if t in MORE]
        if mo:
            try:
                mq = _more_queues(me, rows, by, mo)
                for t in mo: d[t] = len(mq[t])
            except Exception: pass
        if "cdup" in off: run("cdup", lambda: _cdup_queue(me))
        if "field" in off: run("field", lambda: _field_queue(me, rows))
        if "edge" in off: run("edge", lambda: _edge_queue(me, rows))
        if "xfind" in off: run("xfind", lambda: _xf_queue(me, by))
        if "ecl" in off: run("ecl", lambda: _cl_queue(me, by))
        if "tw" in off: run("tw", lambda: _tw_queue(me, by))
        if "sch" in off: run("sch", lambda: [t for t in _sch_queue(me) if t["rid"] in by])
        if "scheme_match" in off: run("scheme_match", lambda: _scheme_match_queue(me, rows))
        if "recolor" in off: run("recolor", lambda: _recolor_queue(me, rows))
        for t in off:                                                            # дорогие виды: последнее известное значение (если вид хоть раз был включён)
            if t == "xsame" and (me, t) in _last_cnt: d[t] = _last_cnt[(me, t)]
        _idle.update(t=time.time(), me=me, off=off, d=d)
        return d

    def _mcounts():
        """ответы по видам карточек из журнала: {"n": {вид: сколько ответов}, "ts": {вид: [время ответа, …]}} (контрольные и «не знаю» не считаются); инкрементальный tail-кэш"""
        with _micro_tail_lock:
            st = _micro_tail_sync_locked()
            return {"n": dict(st["n"]), "ts": {k: list(v) for k, v in st["ts"].items()}}

    def _as_ts(v):
        """время обучения модели → секунды Unix: число или строка «2026-11-21 01:02» / «2026-11-21»"""
        if isinstance(v, (int, float)): return float(v)
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try: return time.mktime(time.strptime(str(v), fmt))
            except ValueError: pass
        return None

    def _retrain_meters(mc):
        """сколько новых ответов накопилось после последнего обучения 7 моделей; need — порог переобучения (CPS_RETRAIN_*)"""
        try:
            from cps import latif_next_actions as _LNA
        except ImportError:
            import latif_next_actions as _LNA
        ovr = {}
        try:
            t_fr = _as_ts((_f2() or {}).get("t"))
            if t_fr: ovr["frame"] = t_fr
        except Exception: pass
        try:
            import corner_refine; ci = corner_refine.info() or {}
            if ci.get("ok"):
                t_qd = _as_ts(ci.get("trained"))
                if t_qd: ovr["quad"] = t_qd
        except Exception: pass
        try:
            ts_p = os.path.join(HERE, "models", "twin_score_v1.json")
            if os.path.exists(ts_p):
                t_tw = _as_ts(json.load(open(ts_p, encoding="utf-8")).get("t"))
                if t_tw: ovr["tw"] = t_tw
        except Exception: pass
        return _LNA.compute_retrain_meters(
            mc,
            models_dir=Path(HERE) / "models",
            data_dir=Path(DATA),
            overrides=ovr,
            include_untrained=True,
        )

    # ---- v12.58: разовая проверка автоприёма «целый» — случайные 100 ковров, которые модель кадра приняла сама (человек их не видел).
    # Карточка та же «кадр», но без подсказки модели (вслепую). Ответ — обычный голос «кадр» плюс пометка aud=1 в журнале;
    # итог — /api/open/frame_audit: сколько из проверенных люди назвали не «целый».
    FRA_N = int(os.environ.get("CPS_FRA_N", "100"))

    def _fra_pick(rows, fst):
        z = [x for x in rows if not x["dead"] and fr_auto(x, fst) and not fr_ctl(x["id"]) and not is_bw(x["id"])]
        z.sort(key=lambda x: hashlib.md5(("fra:" + x["id"]).encode()).hexdigest())
        return z[:FRA_N]

    def _fra_queue(me, rows, fst):
        done = _fra_done()
        return [{"type": "frame", "rid": x["id"], "aud": 1} for x in _fra_pick(rows, fst) if (me, x["id"]) not in done]

    def _fra_done():
        with _micro_tail_lock:
            st = _micro_tail_sync_locked()
            return {k: dict(v) for k, v in st["fra"].items()}

    @app.get("/api/open/frame_audit")
    def api_frame_audit():
        E = list(_fra_done().values()); ans = [e for e in E if e.get("a") not in ("skip", "unk", "")]
        from collections import Counter
        c = Counter(e["a"] for e in ans); bad = [e for e in ans if e["a"] != "whole"]
        return {"answered": len(ans), "skipped": len(E) - len(ans), "by_answer": dict(c), "not_whole": len(bad),
                "not_whole_share": round(len(bad) / len(ans), 3) if ans else None,
                "bad": [{"rid": e["rid"], "a": e["a"], "p": e.get("p")} for e in bad]}

    # ---------- T-120 / T-121 / T-122: «Генеральная линия», scheme_match, recolor ----------
    def _recolor_etalon_paths():
        paths = [os.path.join(DATA, "recolor_etalons.jsonl")]
        rp = os.path.join(os.path.dirname(HERE), "data", "recolor_etalons.jsonl")
        if os.path.abspath(rp) != os.path.abspath(paths[0]):
            paths.append(rp)
        return paths

    def _recolor_etalon_keys():
        keys = set()
        for p in _recolor_etalon_paths():
            try:
                with open(p, encoding="utf-8") as f:
                    for ln in f:
                        ln = ln.strip()
                        if not ln: continue
                        try: e = json.loads(ln)
                        except Exception: continue
                        rid_, mid_, sid_ = str(e.get("rid") or ""), str(e.get("mark_id") or ""), str(e.get("scheme_id") or "")
                        if rid_:
                            keys.add((rid_, mid_ or sid_))
            except OSError:
                pass
        return keys

    def _recolor_etalon_count():
        seen = set()
        n = 0
        for p in _recolor_etalon_paths():
            try:
                with open(p, encoding="utf-8") as f:
                    for ln in f:
                        ln = ln.strip()
                        if not ln: continue
                        try: e = json.loads(ln)
                        except Exception: continue
                        k = (str(e.get("rid") or ""), str(e.get("mark_id") or ""), str(e.get("scheme_id") or ""))
                        if k != ("", "", ""):
                            if k in seen: continue
                            seen.add(k)
                        n += 1
            except OSError:
                pass
        return n

    def _scheme_match_done_count(rows):
        done = set()
        for x in rows:
            for m in x["mk"]:
                if m["sc"] and m.get("sby") in ("micro", "/m"):
                    done.add((x["id"], m["id"]))
        with _micro_tail_lock:
            st = _micro_tail_sync_locked()
            done |= st["sm_done"]
        return len(done)

    def _ecl_done_count():
        done = set()
        for k, d in _cl_votes().items():
            if any((v or {}).get("a") in ("ok", "mixed", "junk") for v in (d or {}).values()):
                done.add(k)
        with _micro_tail_lock:
            st = _micro_tail_sync_locked()
            done |= st["ecl_done"]
        return len(done)

    def _scheme_match_queue(me, rows):
        out = []
        for x in rows:
            if x["dead"] or x["qs"] not in RECT_OK or is_bw(x["id"]): continue
            sm_none = set(x.get("sm_none") or [])
            mv_sm = x.get("mv_sm") or {}
            for m in x["mk"]:
                if m["st"] != "confirmed" or m["sc"]: continue
                if m["id"] in sm_none or me in mv_sm.get(m["id"], []): continue
                out.append({
                    "type": "scheme_match", "rid": x["id"], "mark_id": m["id"],
                    "box": m["box"], "zone": m.get("zone") or "", "mo": m.get("mo") or "",
                    "sc_cands": m.get("sc_cands") or [],
                })
        return out

    def _scheme_match_populate(t, x_row=None):
        smeta = scheme_meta() or {}
        cands = []
        pre = t.pop("sc_cands", None) or []
        for c in pre[:3]:
            fid = str(c.get("id") or "")
            if not fid: continue
            m = smeta.get(fid) or {}
            mot = c.get("motif") or m.get("motif") or ""
            d = BYID.get(mot) if mot else None
            cands.append({
                "id": fid, "name": m.get("name") or c.get("name") or fid,
                "az": (d["az"] if d else "") or m.get("name") or fid,
                "ru": (d["ru"] if d else "") or "",
                "motif": mot, "kw": int(c.get("kw") or 0), "kh": int(c.get("kh") or 0),
                "score": round(float(c.get("score") or 0.0), 3),
                "img": _scheme_img_url(fid), "wool_img": f"/sxem/{urllib.parse.quote(fid)}/wool.png",
                "engine": c.get("engine") or "scheme_bridge_t108",
            })
        if not cands:
            p = img_path(t["rid"])
            a = cv2.imread(p) if p else None
            est = None
            if a is not None:
                H, W = a.shape[:2]
                try:
                    r0 = load(t["rid"]) or {}; sc0 = scale_of(r0, W, H); q0, _ = pal_quad(r0)
                    est = KS.selection_knots(r0, t["box"], W, H, rug_box=KS.quad_box(q0), px_per_knot=(sc0[0], sc0[1]) if sc0 else None)
                except Exception:
                    est = None
                try:
                    try: from cps import wool_scheme_search as WSS
                    except ImportError: import wool_scheme_search as WSS
                    wss_res = WSS.suggest_for_shape_hint(a, t["box"], smeta, est=est, zone=t.get("zone") or None, limit=3) or []
                except Exception:
                    wss_res = []
                if not wss_res:
                    try:
                        shape_index()
                        if SH._idx["ids"]:
                            x0, y0, bw, bh = [float(v) for v in t["box"]]
                            crop = a[max(0, int(y0 * H)):max(4, int((y0 + bh) * H)), max(0, int(x0 * W)):max(4, int((x0 + bw) * W))]
                            wss_res = SH.match_schemes(crop, limit=3, est=est, zone=t.get("zone") or None) or []
                    except Exception:
                        wss_res = []
                for c in wss_res[:3]:
                    fid = str(c["id"])
                    m = smeta.get(fid) or {}
                    mot = c.get("motif") or m.get("motif") or ""
                    d = BYID.get(mot) if mot else None
                    cands.append({
                        "id": fid, "name": m.get("name") or c.get("name") or fid,
                        "az": (d["az"] if d else "") or m.get("name") or fid,
                        "ru": (d["ru"] if d else "") or "",
                        "motif": mot, "kw": int(c.get("kw") or 0), "kh": int(c.get("kh") or 0),
                        "score": round(float(c.get("score") or 0.0), 3),
                        "img": _scheme_img_url(fid), "wool_img": f"/sxem/{urllib.parse.quote(fid)}/wool.png",
                        "engine": c.get("engine") or "wool_mlp",
                    })
        if not cands:
            # Pure metadata/bundle fallback when image/embedder isn't available (e.g. lightweight server or unit tests)
            pool = []
            for fid, m in sorted(smeta.items()):
                mot = m.get("motif") or ""
                has_png = any(os.path.exists(os.path.join(D_OUT, fid + ext)) for ext in ("_x12.png", ".png"))
                pool.append((not (t.get("mo") and mot == t["mo"]), not has_png, fid, m))
            if not pool:
                _scheme_matrix("__init__")
                for fid in sorted((_bundle_cache["by_id"] or {}).keys())[:12]:
                    pool.append((True, True, fid, {"name": fid, "motif": ""}))
            pool.sort(key=lambda item: (item[0], item[1], item[2]))
            for _, _, fid, m in pool[:3]:
                mot = m.get("motif") or ""
                d = BYID.get(mot) if mot else None
                sch_m = _scheme_matrix(fid)
                cands.append({
                    "id": fid, "name": m.get("name") or fid,
                    "az": (d["az"] if d else "") or m.get("name") or fid,
                    "ru": (d["ru"] if d else "") or "",
                    "motif": mot,
                    "kw": int((sch_m or {}).get("w") or 0), "kh": int((sch_m or {}).get("h") or 0),
                    "score": 0.5,
                    "img": _scheme_img_url(fid), "wool_img": f"/sxem/{urllib.parse.quote(fid)}/wool.png",
                    "engine": "fallback",
                })
        t["cands"] = cands

    def _scheme_match_answer(me, role, rid, a, body, rec):
        mid = str(body.get("mark_id") or "")
        if not mid:
            return JSONResponse({"error": "mark_id?"}, status_code=400)
        rec["mark_id"] = mid
        if a == "skip":
            _mlog(rec)
            return {"ok": True}
        sid = str(body.get("scheme") or "").strip()
        if not sid and a in ("0", "1", "2"):
            cands = body.get("cands") or []
            idx = int(a)
            if 0 <= idx < len(cands) and isinstance(cands[idx], dict):
                sid = str(cands[idx].get("id") or "")
        if not sid and a != "none":
            sid = a
        if a != "none" and not sid:
            return JSONResponse({"error": "scheme?"}, status_code=400)
        now = rec["t"]; w = _wt(role); applied = None
        with _lock:
            r = load(rid)
            if not r:
                return JSONResponse({"error": "нет ковра"}, status_code=404)
            m = next((x for x in r.get("marks") or [] if x.get("id") == mid), None)
            if not m:
                return JSONResponse({"error": "нет рамки"}, status_code=404)
            M = r.setdefault("micro", {}).setdefault("scheme_match", {})
            M.setdefault(mid, {})[me] = {"a": "none" if a == "none" else sid, "w": w, "t": now}
            if a == "none":
                if mid not in (r.get("scheme_match_none") or []):
                    r.setdefault("scheme_match_none", []).append(mid)
                applied = "none"
            else:
                m["scheme"] = sid
                m["by"] = "micro"
                m["scheme_by"] = "micro"
                m["named_by"] = "micro"
                sm = scheme_meta() or {}
                mot = (sm.get(sid) or {}).get("motif") or ""
                if mot and mot in BYID and not m.get("motif"):
                    m["motif"] = mot
                rec["scheme"] = sid
                applied = "scheme_match:" + sid
            r["updated"] = now
            save(r)
            if applied:
                rec["applied"] = applied
            _mlog(rec)
        return {"ok": True, "applied": applied, **({"scheme": sid} if a != "none" else {}), "mark_id": mid}

    def _recolor_queue(me, rows):
        done_et = _recolor_etalon_keys()
        out = []
        for x in rows:
            if x["dead"] or x["qs"] not in RECT_OK or is_bw(x["id"]): continue
            mv_rc = x.get("mv_rc") or {}
            for m in x["mk"]:
                if m["st"] != "confirmed" or not m["sc"] or m.get("rc"): continue
                if (x["id"], m["id"]) in done_et or (x["id"], m["sc"]) in done_et: continue
                if me in mv_rc.get(m["id"], []): continue
                out.append({
                    "type": "recolor", "rid": x["id"], "mark_id": m["id"],
                    "box": m["box"], "scheme": m["sc"], "angle": m.get("angle") or 0,
                    "flip": m.get("flip") or 0, "zone": m.get("zone") or "",
                })
        return out

    def _recolor_populate(t):
        sid = t["scheme"]
        sch = _scheme_matrix(sid)
        sm = scheme_meta() or {}
        info = sm.get(sid) or {}
        d = BYID.get(info.get("motif") or "")
        t["scheme_name"] = (d["az"] if d else "") or info.get("name") or sid
        preview = None
        if sch:
            try:
                from PIL import Image as _Image
                try: from cps import scheme_fit as _SF
                except ImportError: import scheme_fit as _SF
                p = img_path(t["rid"])
                if p and os.path.exists(p):
                    rgb = np.asarray(_Image.open(p).convert("RGB"))
                    H, W = rgb.shape[:2]
                    bx, by_, bw, bh = [float(v) for v in t["box"]]
                    x0, y0 = max(0, int(round(bx * W))), max(0, int(round(by_ * H)))
                    x1, y1 = min(W, max(x0 + 4, int(round((bx + bw) * W)))), min(H, max(y0 + 4, int(round((by_ + bh) * H))))
                    crop = rgb[y0:y1, x0:x1]
                    cpal = _SF.extract_carpet_palette(rgb, k_max=7)
                    res = _SF.fit_scheme_to_crop(crop, sch, carpet_palette=cpal, split_regions=True)
                    fs = res.get("fitted_scheme") or {}
                    ori = res.get("orientation") or {}
                    if fs.get("rows") and fs.get("palette"):
                        preview = {
                            "palette": fs["palette"], "rows": fs["rows"],
                            "r2": round(float(res.get("fit_score") or 0.0), 4),
                            "rot_deg": int(ori.get("rot_deg") or 0), "flip_h": bool(ori.get("flip_h")),
                        }
            except Exception:
                preview = None
            if preview is None:
                preview = {
                    "palette": list(sch.get("palette") or ["#f5f0e6", "#1a1a1a"]),
                    "rows": list(sch.get("rows") or []),
                    "r2": 0.0, "rot_deg": int(t.get("angle") or 0), "flip_h": bool(t.get("flip")),
                }
        t["preview"] = preview or {"palette": ["#f5f0e6", "#1a1a1a"], "rows": ["01", "10"], "r2": 0.0, "rot_deg": 0, "flip_h": False}

    def _recolor_answer(me, role, rid, a, body, rec):
        mid = str(body.get("mark_id") or "")
        sid = str(body.get("scheme_id") or body.get("scheme") or "").strip()
        if a not in ("etalon", "bad", "studio", "skip"):
            return JSONResponse({"error": "ответ?"}, status_code=400)
        rec["mark_id"] = mid
        rec["scheme_id"] = sid
        if a in ("skip", "studio"):
            _mlog(rec)
            return {"ok": True}
        now = rec["t"]; w = _wt(role); applied = None
        with _lock:
            r = load(rid)
            if not r:
                return JSONResponse({"error": "нет ковра"}, status_code=404)
            M = r.setdefault("micro", {}).setdefault("recolor", {})
            M.setdefault(mid or sid, {})[me] = {"a": a, "w": w, "t": now}
            m = next((x for x in r.get("marks") or [] if x.get("id") == mid), None)
            if a == "etalon":
                pal = [str(c) for c in (body.get("palette") or [])]
                rows_m = [str(rw) for rw in (body.get("rows") or [])]
                if (not pal or not rows_m) and sid:
                    sch = _scheme_matrix(sid)
                    if sch:
                        pal = pal or list(sch.get("palette") or [])
                        rows_m = rows_m or list(sch.get("rows") or [])
                if m and pal and rows_m:
                    m["recolor"] = {"palette": pal, "rows": rows_m, "by": me, "t": now}
                out_p = os.path.join(DATA, "recolor_etalons.jsonl")
                os.makedirs(DATA, exist_ok=True)
                etalon_rec = {
                    "rid": rid,
                    "mark_id": mid,
                    "scheme_id": sid or (m.get("scheme") if m else ""),
                    "box": body.get("box") or (m.get("box") if m else []),
                    "angle": int(body.get("angle") or (m.get("angle") if m else 0) or 0),
                    "flip": int(body.get("flip") or (m.get("flip") if m else 0) or 0),
                    "palette": pal,
                    "rows": rows_m,
                    "who": me,
                    "ts": now,
                    "source": "micro_recolor",
                }
                with open(out_p, "a", encoding="utf-8") as f:
                    f.write(json.dumps(etalon_rec, ensure_ascii=False) + "\n")
                applied = "recolor:etalon"
            else:
                applied = "recolor:bad"
            r["updated"] = now
            save(r)
            rec["applied"] = applied
            _mlog(rec)
        return {"ok": True, "applied": applied}

    @app.post("/api/micro/answer")
    def micro_answer(request: Request, body: dict = Body(...)):
        res = _micro_answer_impl(request, body)
        if not isinstance(res, JSONResponse) or res.status_code < 400:
            _invalidate_mission_cache()
        return res

    def _mission_cfg():
        default_cfg = {
            "title": "Генеральная линия",
            "subtitle": "Цели текущего этапа разметки",
            "priority_queues": ["scheme_match", "marks", "xfind", "ecl", "name", "recolor"],
            "default_rect_only": True,
            "goals": [
                {"id": "scheme_match", "queue": "scheme_match", "label": "Вырезка ↔ Схема Керимова", "unit": "связок", "target": 100},
                {"id": "ecl", "queue": "ecl", "label": "Карточки T-100 в «кучи»", "unit": "карточек", "target": 98},
                {"id": "recolor", "queue": "recolor", "label": "Эталоны автораскраски", "unit": "эталонов", "target": 15},
            ],
            "sections": [
                {"id": "priority", "icon": "🎯", "title": "Приоритет сейчас", "queues": ["scheme_match", "marks", "xfind", "ecl", "name", "recolor"], "rect_only_default": True},
                {"id": "mech", "icon": "📐", "title": "Механика и геометрия", "queues": ["frame", "quad", "field", "split", "tw", "fra"], "rect_only_default": False},
                {"id": "theory", "icon": "📚", "title": "Теория и атрибуция", "queues": ["sch", "comp", "cdup"], "rect_only_default": False},
            ],
        }
        for p in (os.path.join(DATA, "micro_mission.json"), os.path.join(os.path.dirname(HERE), "data", "micro_mission.json")):
            if os.path.exists(p):
                try:
                    d = json.load(open(p, encoding="utf-8"))
                    if isinstance(d, dict) and d.get("goals"):
                        return {**default_cfg, **d}
                except Exception:
                    pass
        return default_cfg

    @app.get("/api/micro/mission")
    def micro_mission(request: Request, rect_only: int = 1):
        """T-120: конфиг и живой прогресс «Генеральной линии» + счётчики 3 разделов стартового экрана /m."""
        me = user(request)
        ro = int(bool(rect_only))
        now = time.time()
        with _mission_cache_lock:
            ent = _mission_cache.get((me, ro))
            if ent and (now - ent["t"]) < MISSION_CACHE_TTL:
                return copy.deepcopy(ent["v"])
        cfg = _mission_cfg()
        rows = _mrows(); H = _micro_hide(); fst = fr_auto_state()
        by = {x["id"]: x for x in rows}
        all_q = ("scheme_match", "marks", "xfind", "ecl", "name", "recolor", "frame", "quad", "field", "split", "tw", "fra", "sch", "comp", "cdup")
        more = _more_queues(me, rows, by, [q for q in MORE if q in all_q])
        fr_q = [x for x in rows if (x["use"] != "skip" or x["fr_old"] or x.get("rc")) and x["seen"] and (x["frame_by"] not in ("micro", "hand") or x["fr_old"] or x.get("rc"))
                and (me not in x["who"]["frame"] or me in x["old_who"] or x.get("rc")) and x["id"] not in H and not is_bw(x["id"]) and (not fr_auto(x, fst) or fr_ctl(x["id"]))]
        qd_q = [x for x in rows if x["use"] != "skip" and x["aquad"] and ((x["frame"] == "whole" and x["frame_by"] in ("micro", "hand")) or (fr_auto(x, fst) and not fr_ctl(x["id"]))) and x["qs"] != "confirmed"
                and me not in x["who"]["quad"] and not is_bw(x["id"])]
        sm_q = _scheme_match_queue(me, rows)
        rc_q = _recolor_queue(me, rows)
        xf_q = _xf_queue(me, by)
        cl_q = _cl_queue(me, by)
        if rect_only:
            marks_rect = [c for c in more["marks"] if (by.get(c["rid"]) or {}).get("qs") in RECT_OK]
            name_rect = [c for c in more["name"] if (by.get(c["rid"]) or {}).get("qs") in RECT_OK]
            xf_rect = [c for c in xf_q if (by.get(c["rid"]) or {}).get("qs") in RECT_OK]
        else:
            marks_rect, name_rect, xf_rect = more["marks"], more["name"], xf_q
        left = {
            "scheme_match": len(sm_q),
            "recolor": len(rc_q),
            "marks": len(marks_rect),
            "name": len(name_rect),
            "xfind": len(xf_rect),
            "ecl": len(cl_q),
            "frame": len(fr_q),
            "quad": len(qd_q),
            "field": len(_field_queue(me, rows)),
            "split": len(more["split"]),
            "tw": len(_tw_queue(me, by)),
            "fra": len(_fra_queue(me, rows, fst)),
            "sch": len([t for t in _sch_queue(me) if t["rid"] in by]),
            "comp": len(more["comp"]),
            "cdup": len(_cdup_queue(me)),
        }
        done_map = {
            "scheme_match": _scheme_match_done_count(rows),
            "ecl": _ecl_done_count(),
            "recolor": _recolor_etalon_count(),
        }
        goals = []
        tot_done, tot_target = 0, 0
        for g in cfg.get("goals") or []:
            gid = str(g.get("id") or "")
            tgt = max(1, int(g.get("target") or 1))
            dn = int(done_map.get(gid, 0))
            tot_done += min(dn, tgt)
            tot_target += tgt
            goals.append({
                "id": gid,
                "queue": g.get("queue") or gid,
                "label": g.get("label") or gid,
                "unit": g.get("unit") or "",
                "done": dn,
                "target": tgt,
                "pct": round(min(100.0, 100.0 * dn / tgt), 1),
                "left": left.get(g.get("queue") or gid, 0),
            })
        labels = {
            "scheme_match": ("Вырезка ↔ Схема", "Подтвердить схему Керимова для рамки"),
            "marks": ("Элементы", "Проверить найденные рамки узоров"),
            "xfind": ("На других коврах", "Похожие элементы по каталогу"),
            "ecl": ("Кучи ⭐", "Проверить кластеры элементов (T-100)"),
            "name": ("Имена", "Выбрать название/схему элемента"),
            "recolor": ("Автораскраска", "Проверить SchemeFit v3 → в эталон"),
            "frame": ("Кадр", "Целый ковёр или обрезан"),
            "quad": ("Углы", "Проверить 4 угла ковра"),
            "field": ("Поле", "Граница поля и каймы"),
            "split": ("Развороты", "Разрезать несколько ковров на фото"),
            "tw": ("Двойники", "Тот же самый ковёр"),
            "fra": ("Проверка «целый»", "Контрольная проверка автоприёма"),
            "sch": ("Школа", "Уточнить школу ковра"),
            "comp": ("Тип ковра", "Подтвердить композицию"),
            "cdup": ("Дубли слов", "Связать варианты названий"),
        }
        sections = []
        for sec in cfg.get("sections") or []:
            items = []
            for qk in sec.get("queues") or []:
                nm, desc = labels.get(qk, (qk, ""))
                items.append({"k": qk, "name": nm, "desc": desc, "left": left.get(qk, 0)})
            sections.append({
                "id": sec.get("id") or "",
                "icon": sec.get("icon") or "",
                "title": sec.get("title") or "",
                "rect_only_default": bool(sec.get("rect_only_default")),
                "items": items,
            })
        try:
            from cps import latif_next_actions as _LNA
        except ImportError:
            import latif_next_actions as _LNA
        mc = _mcounts()
        goals, stage_transitions = _LNA.apply_mission_auto_transition(
            goals,
            data_dir=Path(DATA),
            models_dir=Path(HERE) / "models",
            mc=mc,
            left=left,
        )
        tot_done = sum(min(int(g.get("done") or 0), int(g.get("target") or 1)) for g in goals)
        tot_target = sum(max(1, int(g.get("target") or 1)) for g in goals)
        meters = _retrain_meters(mc)
        bs_cnt = len(_sch_baku_shirvan_queue(me, by))
        left["sch_baku_shirvan"] = bs_cnt
        na = _LNA.build_next_actions(
            data_dir=Path(DATA),
            models_dir=Path(HERE) / "models",
            meters=meters,
            mc=mc,
            left=left,
            recolor_etalons_count=done_map["recolor"],
            baku_shirvan_count=bs_cnt,
            catalog_rugs_count=len(rows),
        )
        res = {
            "title": cfg.get("title") or "Генеральная линия",
            "subtitle": cfg.get("subtitle") or "",
            "priority_queues": cfg.get("priority_queues") or ["scheme_match", "marks", "xfind", "ecl", "name", "recolor"],
            "default_rect_only": bool(cfg.get("default_rect_only", True)),
            "goals": goals,
            "total_done": tot_done,
            "total_target": max(1, tot_target),
            "pct": round(min(100.0, 100.0 * tot_done / max(1, tot_target)), 1),
            "sections": sections,
            "left": left,
            "retrain": meters,
            "stage_transitions": stage_transitions,
            "next_actions": na["actions"],
            "ver": _app_ver(),
            "me": {"name": me, **_mstats(me)},
        }
        with _mission_cache_lock:
            _mission_cache[(me, ro)] = {"t": time.time(), "v": copy.deepcopy(res)}
        return res

    @app.post("/api/micro/mission/advance")
    def micro_mission_advance(body: dict = Body(default={})):
        """T-129: ручной или авто-переход закрытого этапа миссии на следующий этап."""
        try:
            from cps import latif_next_actions as _LNA
        except ImportError:
            import latif_next_actions as _LNA
        gid = str(body.get("goal_id") or "recolor")
        to_stage = str(body.get("to_stage") or "recolor_verify")
        st = _LNA.load_mission_state(Path(DATA))
        if gid == "recolor":
            st["recolor_stage"] = to_stage
            st["recolor_stage_ts"] = int(time.time())
        _LNA.save_mission_state(Path(DATA), st)
        _invalidate_mission_cache()
        return {"ok": True, "state": st}

    @app.get("/api/micro/next")
    def micro_next(request: Request, n: int = 6, k: str = "", pool: str = "", require_quad: int = 0, guest: int = 0, order: str = "", rect_only: int = 0, sch_focus: str = ""):
        import random
        try: from cps import pipeline_gates as _PG
        except ImportError: import pipeline_gates as _PG
        me = user(request); n = max(1, min(12, n)); rows = _mrows(); H = _micro_hide()
        is_gold_pool = (pool == "gold")
        if is_gold_pool:
            try: from cps import gold_pool
            except ImportError: import gold_pool
            rows = gold_pool.filter_gold_rows(rows)
        # v11.45: ковры с прежним ответом «фрагмент» возвращаются в очередь — в новом наборе ответов такого больше нет
        fr =[x for x in rows if (x["use"] != "skip" or x["fr_old"] or x.get("rc")) and x["seen"] and (x["frame_by"] not in ("micro", "hand") or x["fr_old"] or x.get("rc"))
              and (me not in x["who"]["frame"] or me in x["old_who"] or x.get("rc")) and x["id"] not in H and not is_bw(x["id"])]
        fst = fr_auto_state()
        fr = [x for x in fr if not fr_auto(x, fst) or fr_ctl(x["id"])]             # v11.91: очевидные «целый» решает машина; человеку — контрольные
        fr.sort(key=lambda x: (abs((x["pw"] if x["pw"] is not None else 0.5) - 0.5), x["conf"]))   # v11.44: где модель меньше всего уверена — первыми
        if vlm_corners.available(): _vf_enqueue([x["id"] for x in fr if not x.get("vf")][:30])
        if vlm_corners.available() or _f2():                                     # v12.03: сначала перепроверки, потом где модель по картинке не уверена или спорит
            # v12.24: и раньше всех — похожие на «несколько ковров» (CLIP), чтобы их быстрее разметить
            fr.sort(key=lambda x: (not x.get("rc"), not (x.get("vf") and not x["frame_by"] and (x["vf"].get("multi") or 0) >= 0.97), not x.get("vf"), (x["vf"] or {}).get("conf", 0) if x.get("vf") else 1))
        head, pool = fr[:60], fr[:]; random.shuffle(pool); mix = []                 # половина — сомнительные, половина — случайные (иначе выборка перекошена и точность машины не измерить)
        for a, b in zip(head, pool): mix += [a, b]
        fr = list({x["id"]: x for x in mix + fr}.values())
        # v11.42: углы спрашиваем только у ковров, которые человек уже признал «целыми» (по данным 124 ответов машинное «целый» верно лишь в 2 из 11)
        qd = [x for x in rows if x["use"] != "skip" and x["aquad"] and ((x["frame"] == "whole" and x["frame_by"] in ("micro", "hand")) or (fr_auto(x, fst) and not fr_ctl(x["id"]))) and x["qs"] != "confirmed"
              and me not in x["who"]["quad"] and not is_bw(x["id"])]
        qd.sort(key=lambda x: x["conf"])
        # v11.47: углы модели считаются заранее. Пока модель работает исправно, карточку углов показываем только когда её углы уже готовы
        # (иначе ковёр уйдёт к человеку со старыми углами, а расчёт пропадёт зря); ковры без углов модели ставятся в очередь расчёта.
        # Если модель не отвечает (ошибка, пауза, лимит) — показываем прежние углы, чтобы очередь не вставала.
        n_wait = 0
        if vlm_corners.available():
            wait = [x for x in qd if not x["vquad"]]; _vlm_enqueue([x["id"] for x in wait[:18]])
            if not _vq["err"] and time.time() >= _vq["off"] and _vq["done"] < VLM_MAX:
                n_wait = len(wait); qd = [x for x in qd if x["vquad"]]
        want = [x for x in KINDS if x in k.split(",")] or [x for x in KINDS if x not in KINDS_OFF]   # v11.52: какие виды карточек показывать (кнопки вверху /m)
        if guest: want = _PG.filter_want_for_guest(want, True)
        by = {x["id"]: x for x in rows}
        more = _more_queues(me, rows, by, want)
        if order == "active":                                                   # T-106: порядок активного обучения (TypiClust → margin), A/B по неделям
            try: from cps import active_queue as _AQ
            except ImportError: import active_queue as _AQ
            _plan = _AQ.load_order(os.path.join(DATA, "active_queue.json")); _bx = _AQ.bench_exclude()
            for _kind, _pl in _plan.items():
                if isinstance(_pl, dict) and _kind in more and more[_kind]:
                    _rk = {r: i for i, r in enumerate(_pl.get("order") or [])}
                    more[_kind] = _AQ.reorder([c for c in more[_kind] if c.get("rid") not in _bx], _rk)
        if is_gold_pool and more.get("marks"):
            try: from cps import gold_pool as _gp
            except ImportError: import gold_pool as _gp
            for _mk_card in more["marks"]:
                _r = by.get(_mk_card["rid"])
                _mk_card["items"] = [it for it in _mk_card["items"] if _gp.is_gold_mark_box(_r, it["box"])]
            more["marks"] = [c for c in more["marks"] if c["items"]]
        Q = {"quad": [_ref_task(x) for x in qd[:n]],
             "frame": [{"type": "frame", "rid": x["id"], **({"ctl": 1} if fr_auto(x, fst) else {}), **({"rc": 1, "vf": x["vf"]["frame"], "was": x["frame"]} if x.get("rc") else {}),
                        **({"guess": x["vf"]["frame"], "gconf": x["vf"]["conf"], "gmulti": x["vf"].get("multi") or 0} if x.get("vf") else {}),
                        **({"flg": _fl_guess(x["id"])} if _fl_guess(x["id"]) else {})} for x in fr[:n]], **{t: more[t][:n] for t in MORE}}
        cdq = _cdup_queue(me) if "cdup" in want else []; Q["cdup"] = cdq[:n]
        xsq = _xs_queue(me, rows) if "xsame" in want else []; Q["xsame"] = xsq[:n]
        rsq = _rsame_queue(me, by) if "rsame" in want else []; Q["rsame"] = rsq[:n]
        fdq = _field_queue(me, rows) if "field" in want else []; Q["field"] = fdq[:n]
        rcq = _rcmp_queue(me, rows) if "rcmp" in want else []; Q["rcmp"] = rcq[:n]
        edq = _edge_queue(me, rows) if "edge" in want else []; Q["edge"] = edq[:n]
        xfq = _xf_queue(me, by) if "xfind" in want else []; Q["xfind"] = xfq[:n]
        clq = _cl_queue(me, by) if "ecl" in want else []; Q["ecl"] = clq[:n]
        twq = _tw_queue(me, by) if "tw" in want else []; Q["tw"] = twq[:n]
        schq = (_sch_baku_shirvan_queue(me, by) if sch_focus == "baku_shirvan" else [t for t in _sch_queue(me) if t["rid"] in by]) if "sch" in want else []; Q["sch"] = schq[:n]
        faq = _fra_queue(me, rows, fst) if "fra" in want else []; Q["fra"] = faq[:n]
        smq = _scheme_match_queue(me, rows) if "scheme_match" in want else []; Q["scheme_match"] = smq[:n]
        rcq2 = _recolor_queue(me, rows) if "recolor" in want else []; Q["recolor"] = rcq2[:n]
        if rect_only:
            for _rk in ("marks", "name", "xfind", "scheme_match", "recolor"):
                if _rk in Q and Q[_rk]:
                    Q[_rk] = [c for c in Q[_rk] if (by.get(c.get("rid")) or {}).get("qs") in RECT_OK]
        if is_gold_pool or require_quad:
            for _qk in _PG.ELEMENT_QUEUE_KINDS:
                if _qk in Q and Q[_qk]:
                    Q[_qk] = _PG.filter_queue_require_quad(Q[_qk], by, _qk)
        tasks = []; order = [t for t in want if Q[t]]
        while len(tasks) < n and order:                                           # по кругу: по одной карточке каждого вида
            for t in list(order):
                if len(tasks) >= n: break
                tasks.append(Q[t].pop(0))
                if not Q[t]: order.remove(t)
        for t in tasks:
            if t["type"] == "marks": _refine_marks(t); _emb_marks(t); _marks_trap(me, t, by[t["rid"]])
            elif t["type"] == "scheme_match": _scheme_match_populate(t, by.get(t["rid"]))
            elif t["type"] == "recolor": _recolor_populate(t)
        if "marks" in want: _es_enqueue(rows, len(more["marks"]), n)
        ctl = [x for x in rows if x["ctl"]]
        if ctl and len(tasks) >= 3 and "quad" in want and random.random() < 0.3:   # контрольная карточка; v11.83: в 3 пачках из 10 (была в каждой — владелец: «уже сделанные попадаются слишком часто»)
            x = random.choice(ctl); q = [list(p) for p in x["quad"]]; good = random.random() < 0.5
            if not good:
                kk = random.randrange(4); q[kk] = [q[kk][0] + random.choice([-1, 1]) * 0.07, q[kk][1] + random.choice([-1, 1]) * 0.07]
            tok = "%x" % random.getrandbits(48); _ctl_tok[tok] = (me, "ok" if good else "notok", time.time())
            tasks.insert(random.randrange(1, len(tasks)), {"type": "quad", "rid": x["id"], "quad": q, "c": tok})
        by = {x["id"]: x for x in rows}
        for t in tasks:
            if t["type"] == "cdup": continue                                     # карточка о словах: ковра у неё нет
            if t["type"] == "tw":
                for it in t["items"]: it.update(w=by[it["id"]]["w"], h=by[it["id"]]["h"])
            x = by[t["rid"]]; t.update(title=x["title"], w=x["w"], h=x["h"])
        left = {"frame": len(fr), "quad": len(qd) + n_wait, "hidden": len(H), **{t: len(more[t]) for t in MORE}, "cdup": len(cdq), "xsame": len(xsq), "rsame": len(rsq), "field": len(fdq), "rcmp": len(rcq), "edge": len(edq), "xfind": len(xfq), "ecl": len(clq), "tw": len(twq), "sch": len(schq), "fra": len(faq), "scheme_match": len(smq), "recolor": len(rcq2), "name_wait": more["name_wait"], "frame_auto": sum(1 for x in rows if fr_auto(x, fst) and not fr_ctl(x["id"])), "frame_auto_on": fst["on"]}
        if "xsame" in want: _last_cnt[(me, "xsame")] = left["xsame"]
        off = [t for t in KINDS if t not in want and t not in KINDS_OFF]       # старые виды (same / rsame / rcmp) на кнопках не показываются
        if off: left.update(_idle_counts(me, rows, by, off))                  # v12.44: у выключенных кнопок тоже настоящее число, а не 0
        mc = _mcounts()
        return {"tasks": tasks, "left": left, "ans": mc["n"], "retrain": _retrain_meters(mc),
                "kinds": want, "me": {"name": me, **_mstats(me)}, "ver": _app_ver(), "rs": {k: rpr[k] for k in ("running", "done", "total", "found", "t", "err")}, "ms": dict(mesh_st)}

    def _micro_answer_impl(request: Request, body: dict):
        me = user(request); role = getattr(request.state, "role", None) or "admin"
        typ, rid, a = body.get("type"), os.path.basename(str(body.get("rid", ""))), str(body.get("a", ""))
        rec = {"t": int(time.time()), "u": me, "type": typ, "rid": rid, "a": a}
        qsrc = body.get("s") if body.get("s") in ("vlm", "ref") else None             # v11.57: "ref" — углы сети уточнения
        if typ == "quad" and qsrc: rec["s"] = qsrc                                  # v11.47: человек видел углы модели (для сравнения точности)
        tok = body.get("c")
        if tok:                                                                  # контрольная: ничего не меняем в ковре
            v = _ctl_tok.pop(tok, None)
            if v and v[0] == me:
                rec["ctl"] = (a == "ok") == (v[1] == "ok"); _mlog(rec)
            return {"ok": True, "ctl": rec.get("ctl")}
        if typ == "scheme_match": return _scheme_match_answer(me, role, rid, a, body, rec)
        if typ == "recolor": return _recolor_answer(me, role, rid, a, body, rec)
        if typ == "cdup": return _cdup_answer(me, role, a, body, rec)
        if typ == "xsame": return _xs_answer(me, role, a, body, rec)
        if typ == "field": return _field_answer(me, role, rid, a, body, rec)
        if typ == "rcmp": return _rcmp_answer(me, role, rid, a, body, rec)
        if typ == "edge": return _edge_answer(me, role, rid, a, body, rec)
        if typ == "xfind": return _xf_answer(me, role, rid, a, body, rec)
        if typ == "ecl": return _cl_answer(me, role, rid, a, body, rec)
        if typ == "tw": return _tw_answer(me, role, rid, a, body, rec)
        if typ == "sch": return _sch_answer(me, role, rid, a, body, rec)
        if typ in MORE: return _micro_more(me, role, typ, rid, a, body, rec)
        if typ not in ("frame", "quad") or a == "skip":
            if a == "skip": _mlog(rec)
            return {"ok": True}
        if typ == "frame" and a not in FR_ANS: return JSONResponse({"error": "ответ?"}, status_code=400)
        if typ == "quad" and a not in ("ok", "fix", "bad"): return JSONResponse({"error": "ответ?"}, status_code=400)
        q = body.get("q")
        if typ == "quad" and a == "fix":
            if not (isinstance(q, list) and len(q) == 4): return JSONResponse({"error": "углы?"}, status_code=400)
            q = [[round(max(-0.6, min(1.6, float(x))), 5), round(max(-0.6, min(1.6, float(y))), 5)] for x, y in q]; rec["q"] = q
        applied = None
        fl = body.get("flags") or {}
        with _lock:
            r = load(rid)
            if not r: return JSONResponse({"error": "нет ковра"}, status_code=404)
            # v11.43: отметки «края кривые» / «перспектива» / «повреждён» — не мешают ответу, копятся по людям
            # v11.45: трогаем только те галочки, что пришли с карточки (у карточек они разные)
            E = r.setdefault("edge", {})
            for k in EDGE_FL:
                if k not in fl: continue
                us = set(E.get(k) or [])
                (us.add if fl.get(k) else us.discard)(me)
                if us: E[k] = sorted(us)
                else: E.pop(k, None)
            if not E: r.pop("edge", None)
            if fl: rec["flags"] = {k: bool(fl[k]) for k in EDGE_FL if k in fl}
            M = r.setdefault("micro", {}).setdefault(typ, {})
            if typ == "frame":                                                   # v11.45: снятые ответы не держат ковёр в очереди
                rec["pw"] = _pw(r)                                               # v11.91: для подсчёта контрольных (машина ≥ порога, что сказал человек)
                _v = _vf_of(r)
                if _v and _v["frame"] == "whole" and _v["conf"] >= VF_THR and not r.get("frame") and (rec["pw"] is None or rec["pw"] >= 0.25): rec["vfa"] = 1
                if _rc(r): rec["rc"] = 1
                if body.get("aud"):                                              # v12.58: разовая проверка автоприёма
                    rec["aud"] = 1; _v2 = _f2_of(rid)
                    if _v2: rec["p"] = _v2["p"]; rec["mv"] = _v2.get("model")
                for u in [u for u, v in M.items() if (v or {}).get("a") in FR_OLD]: M.pop(u)
            M[me] = {"a": a, "w": _wt(role), "t": rec["t"], **({"q": q} if q else {}), **({"s": qsrc} if qsrc else {})}
            votes = list(M.values())
            if typ == "frame":
                for v in FR_ANS:
                    if sum(x["w"] for x in votes if x["a"] == v) >= 2:
                        r["frame"] = v; r["frame_by"] = "micro"; applied = v
                        if v == "multi" and not r.get("multi"):                      # v11.54: разворот — найти рамки ковров (≈50 мс), дальше карточка «разделить»
                            try:
                                import rug_match
                                pa = img_path(rid); im = read_small(pa, 1400) if pa else None
                                r["multi"] = rug_match.find_carpets(im) if im is not None else []
                            except Exception: r["multi"] = []
                        break
            else:
                ok = sum(x["w"] for x in votes if x["a"] == "ok"); bad = sum(x["w"] for x in votes if x["a"] == "bad")
                fx = [x for x in votes if x["a"] == "fix"]
                qq = None
                if ok >= 2:
                    oks = [x for x in votes if x["a"] == "ok"]; vq = ((r.get("auto") or {}).get("vlm_quad") or {}).get("quad")
                    rq = ((r.get("auto") or {}).get("ref_quad") or {}).get("quad")
                    qq = rq if (rq and all(x.get("s") == "ref" for x in oks)) else vq if (vq and all(x.get("s") == "vlm" for x in oks)) else (r.get("auto") or {}).get("quad")   # «да» — к тем углам, что человек видел
                elif fx:
                    strong = [x for x in fx if x["w"] >= 2]
                    if strong: qq = strong[-1]["q"]
                    elif len(fx) >= 2:                                           # два «поправил» сходятся (≤2% кадра на угол) → среднее
                        A, B = fx[-1]["q"], fx[-2]["q"]
                        if max(((a1[0] - b1[0]) ** 2 + (a1[1] - b1[1]) ** 2) ** 0.5 for a1, b1 in zip(A, B)) <= 0.02:
                            qq = [[(a1[0] + b1[0]) / 2, (a1[1] + b1[1]) / 2] for a1, b1 in zip(A, B)]
                if qq:
                    L = r.get("layout") or {"carpet": [0, 0, 1, 1], "bounds": [], "rings": ["field"], "status": "auto"}
                    L["quad"] = qq; L["quad_status"] = "confirmed"; r["layout"] = L; r["tri"] = "micro"; applied = "quad"
                    if not r.get("frame"): r["frame"] = "whole"
                elif bad >= 2: r["tri"] = "review"; applied = "review"
            r["updated"] = rec["t"]; save(r)
            if applied: rec["applied"] = applied
            _mlog(rec)
        return {"ok": True, "applied": applied}

    @app.post("/api/micro/answer")
    def micro_answer(request: Request, body: dict = Body(...)):
        res = _micro_answer_impl(request, body)
        if not isinstance(res, JSONResponse) or res.status_code < 400:
            _invalidate_mission_cache()
        return res

    @app.get("/api/micro/stats")
    def micro_stats():
        import frame_model
        try:
            import corner_refine; cr = corner_refine.info()
        except Exception: cr = {"ok": False}
        pre = {"kept": 0, "removed": 0, "cards": 0}                                # v11.58: заранее поставленные сетью ✗ — сколько люди сняли
        try:
            with open(D_MICRO, encoding="utf-8") as f:
                for l in f:
                    if '"pre"' not in l: continue
                    r = json.loads(l); P = set(r.get("pre") or []); B = set(r.get("bad") or [])
                    pre["cards"] += 1; pre["kept"] += len(P & B); pre["removed"] += len(P - B)
        except (OSError, ValueError): pass
        try:
            import element_embed as EE; ee = {"roles": EE.ROLE, "loaded": {k: v["net"] is not None for k, v in EE._ST.items()}}
        except Exception: ee = {"ok": False}
        return {"users": _mstats(), "frame_model": {**(frame_model.info() or {}), "auto": fr_auto_state()}, "corner_refine": cr, "quad_by_day": _quad_days(), "element_embed": ee, "marks_pre": pre}

    @app.get("/api/latif/models")
    def latif_models():
        """v12.94 + T-129: экран Latif AI → «Модели»: все 7 моделей и новые ответы /m (порог — CPS_RETRAIN_*)"""
        import frame_model
        mc = _mcounts(); met = {m["k"]: m for m in _retrain_meters(mc)}
        out = []
        fi = frame_model.info() or {}
        out.append({"k": "frame", "name": "Кадр", "acc": fi.get("cv_acc"), "acc_lbl": "точность", "trained": fi.get("trained"), "n": fi.get("n"),
                    "what": "целый / обрезан / деталь / не ковёр", "thr": fi.get("auto_thr"), "server": True, "meter": met.get("frame")})
        try:
            import corner_refine; ci = corner_refine.info() or {}
        except Exception: ci = {"ok": False}
        t = ci.get("test") if isinstance(ci.get("test"), dict) else {}
        out.append({"k": "quad", "name": "Углы", "acc": t.get("worst_corner_le_1pct_after") or t.get("acc"), "acc_lbl": "худший угол ≤ 1 %", "trained": ci.get("trained"),
                    "n": ci.get("n_train"), "what": "уточнение 4 углов ковра", "ok": ci.get("ok"), "meter": met.get("quad")})
        tw = {}
        try:
            tp = os.path.join(HERE, "models", "twin_score_v1.json")
            if os.path.exists(tp): tw = json.load(open(tp, encoding="utf-8"))
        except Exception: pass
        out.append({"k": "tw", "name": "Двойники", "acc": tw.get("auc") or tw.get("cv_auc"), "acc_lbl": "AUC", "trained": tw.get("t"), "n": tw.get("n"),
                    "what": "тот же ковёр в разных источниках", "meter": met.get("tw")})
        # T-129: 4 new models (scheme_match / T-108, recolor / T-130, name / T-109, sch / T-115)
        sm_m = met.get("scheme_match") or {}
        out.append({"k": "scheme_match", "name": "Схема ↔ фото (T-108)", "acc": 0.485 if sm_m.get("model_present") else None, "acc_lbl": "top-1 схем",
                    "trained": sm_m.get("trained_ts"), "n": None, "what": "связь вырезки ковра со схемой Керимова", "meter": sm_m})
        rc_m = met.get("recolor") or {}
        rc_cal = {}
        try:
            cp = os.path.join(HERE, "models", "schemefit_calib_v1.json")
            if os.path.exists(cp): rc_cal = json.load(open(cp, encoding="utf-8"))
        except Exception: pass
        out.append({"k": "recolor", "name": "Автораскраска (SchemeFit T-130)", "acc": rc_cal.get("loo_mean_de00"), "acc_lbl": "ΔE00 LOO",
                    "trained": rc_cal.get("trained_ts") or rc_m.get("trained_ts"), "n": rc_cal.get("n_etalons"),
                    "what": "калибровка слияния подрегионов и палитры", "server": True, "meter": rc_m})
        nm_m = met.get("name") or {}
        out.append({"k": "name", "name": "Имена (T-109)", "acc": 0.802 if nm_m.get("model_present") else None, "acc_lbl": "T2 top-1",
                    "trained": nm_m.get("trained_ts"), "n": None, "what": "DINOv3-S LoRA для названий орнаментов", "meter": nm_m})
        sc_m = met.get("sch") or {}
        out.append({"k": "sch", "name": "Школа (T-115)", "acc": 0.88 if sc_m.get("model_present") else None, "acc_lbl": "T6 acc",
                    "trained": sc_m.get("trained_ts"), "n": None, "what": "структурный классификатор школы ковра", "server": True, "meter": sc_m})
        return {"models": out, "answers": sum((mc.get("n") or {}).values())}

    @app.get("/api/latif/next_actions")
    def api_latif_next_actions(request: Request):
        """T-129: самонапоминающий движок «Что нужно Latif прямо сейчас» по всем 7 моделям."""
        try:
            from cps import latif_next_actions as _LNA
        except ImportError:
            import latif_next_actions as _LNA
        me = user(request)
        rows = _mrows()
        by = {x["id"]: x for x in rows}
        mc = _mcounts()
        meters = _retrain_meters(mc)
        bs_cnt = len(_sch_baku_shirvan_queue(me, by))
        res = _LNA.build_next_actions(
            data_dir=Path(DATA),
            models_dir=Path(HERE) / "models",
            meters=meters,
            mc=mc,
            recolor_etalons_count=_recolor_etalon_count(),
            baku_shirvan_count=bs_cnt,
            catalog_rugs_count=len(rows),
        )
        res["ver"] = _app_ver()
        return res

    _calib_job = {"running": False, "done": 0, "total": 0, "result": None, "error": None, "started": 0}

    @app.get("/api/latif/calibrate_schemefit/status")
    def api_latif_calibrate_schemefit_status():
        """T-130: статус фоновой калибровки SchemeFit."""
        tot = int(_calib_job.get("total") or 0)
        dn = int(_calib_job.get("done") or 0)
        return {
            "ok": True,
            "running": bool(_calib_job["running"]),
            "done": dn,
            "total": tot,
            "pct": round(100.0 * dn / tot, 1) if tot > 0 else 0.0,
            "result": _calib_job.get("result"),
            "error": _calib_job.get("error"),
        }

    @app.post("/api/latif/calibrate_schemefit")
    def api_latif_calibrate_schemefit(body: dict = Body(default={})):
        """T-130: запустить калибровку SchemeFit в фоне (или sync=1 для тестов)."""
        try:
            from cps.tools import calibrate_schemefit as _CS
        except ImportError:
            from tools import calibrate_schemefit as _CS
        et_paths = [Path(body["etalons_path"])] if body.get("etalons_path") else [Path(p) for p in _recolor_etalon_paths()]
        eval_base = (Path(os.path.dirname(HERE)) / "eval_out") if os.path.basename(HERE) == "cps" else (Path(DATA) / "eval_out")
        force_save = bool(body.get("force"))

        def _do_run():
            return _CS.run_calibration(
                etalons_paths=et_paths,
                work_dir=Path(D_WORK),
                img_dir=Path(D_IMG),
                rect_dir=Path(D_RECT),
                rugs_dir=Path(D_RUGS),
                img_resolver=lambda rid: rect_path(rid, build=False) or img_path(rid),
                out_model=Path(HERE) / "models" / "schemefit_calib_v1.json",
                out_report=eval_base / "t130_schemefit_calib.md",
                force_save=force_save,
                progress_cb=lambda dn, tot: _calib_job.update(done=dn, total=tot),
            )

        if body.get("sync"):
            try:
                return _do_run()
            except Exception as e:
                return JSONResponse({"ok": False, "error": str(e)}, status_code=500)

        if _calib_job["running"]:
            return {"ok": True, "started": False, "running": True, "done": _calib_job["done"], "total": _calib_job["total"]}

        _calib_job.update(running=True, done=0, total=0, result=None, error=None, started=int(time.time()))

        def _bg():
            try:
                res = _do_run()
                _calib_job.update(running=False, result=res, error=None)
            except Exception as e:
                _calib_job.update(running=False, result=None, error=str(e))

        threading.Thread(target=_bg, daemon=True).start()
        return {"ok": True, "started": True, "running": True}

    def _quad_days():
        """v11.57: карточки углов по дням и по тому, чьи углы показаны (auto — find_quad, vlm — модель по картинке, ref — сеть уточнения):
        сколько раз ответили «да» сразу, сколько поправили. Растёт доля «да» — значит, углы стали точнее."""
        out = {}
        try:
            with open(D_MICRO, encoding="utf-8") as f:
                for l in f:
                    try: r = json.loads(l)
                    except ValueError: continue
                    if r.get("type") != "quad" or r.get("a") not in ("ok", "fix", "bad") or r.get("ctl") is not None: continue
                    d = time.strftime("%Y-%m-%d", time.localtime(r.get("t", 0))); k = r.get("s") or "auto"
                    c = out.setdefault(d, {}).setdefault(k, {"ok": 0, "fix": 0, "bad": 0}); c[r["a"]] += 1
        except OSError: pass
        return dict(sorted(out.items())[-10:])

    @app.get("/rugmid/{rid}.jpg")
    def rug_mid(rid: str):
        """фото для телефона: длинная сторона 1400 (оригиналы бывают по 10–20 МБ)"""
        rid = os.path.basename(rid); p = os.path.join(D_TH, rid + ".m.jpg"); src = img_path(rid)
        if not os.path.exists(p) and src:
            with THUMB:
                if not os.path.exists(p):
                    a = read_small(src, 1400)
                    if a is not None:
                        k = 1400 / max(a.shape[:2])
                        if k < 1: a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                        cv2.imwrite(p, a, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return FileResponse(p, headers={"Cache-Control": "max-age=3600"}) if os.path.exists(p) else Response(status_code=404)

    @app.get("/m")
    def micro_page(): return FileResponse(os.path.join(os.path.dirname(os.path.abspath(__file__)), "m.html"), headers={"Cache-Control": "no-store"})

    @app.get("/rugimg/{rid}.jpg")
    def rug_img(rid: str):
        p = img_path(os.path.basename(rid))
        return FileResponse(p) if p else Response(status_code=404)

    @app.get("/rugthumb/{rid}.jpg")
    def rug_thumb(request: Request, rid: str, raw: int = 0, t: str = ""):
        rid = os.path.basename(rid)
        if not raw:                                              # v11.72: у ковров с подтверждёнными углами миниатюра — выпрямленный ковёр
            rp = rect_path(rid, build=False)
            p = os.path.join(D_TH, rid + ".r.jpg")
            if rp:
                rp_mt = os.path.getmtime(rp)
                if os.path.exists(p) and os.path.getmtime(p) >= rp_mt:
                    return _img_cache_response(request, p, tag=f"thumb:r:{t}")
                with THUMB:
                    if not (os.path.exists(p) and os.path.getmtime(p) >= rp_mt):
                        a = read_small(rp, 220)
                        if a is not None:
                            s = 220 / max(a.shape[:2]); a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                            os.makedirs(D_TH, exist_ok=True); cv2.imwrite(p, a, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if os.path.exists(p): return _img_cache_response(request, p, tag=f"thumb:r:{t}")
            else:
                r = load(rid); q = rect_quad(r)
                if q:
                    rug_json = os.path.join(D_RUGS, rid + ".json")
                    try: rug_mt = os.path.getmtime(rug_json)
                    except OSError: rug_mt = 0.0
                    if os.path.exists(p) and os.path.getmtime(p) >= rug_mt:
                        return _img_cache_response(request, p, tag=f"thumb:r:{t}")
                    src = img_path(rid)
                    if src:
                        with THUMB:
                            if not (os.path.exists(p) and os.path.getmtime(p) >= rug_mt):
                                import rug_rect
                                a = read_small(src, 440)
                                if a is not None:
                                    x = rug_rect.rectify(a, q, side=220)
                                    os.makedirs(D_TH, exist_ok=True); cv2.imwrite(p, x, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if os.path.exists(p): return _img_cache_response(request, p, tag=f"thumb:r:{t}")
        p = os.path.join(D_TH, rid + ".jpg")
        if os.path.exists(p): return _img_cache_response(request, p, tag=f"thumb:{raw}:{t}")
        src = img_path(rid)
        if src:
            with THUMB:                                          # не больше 4 разверток одновременно: страница просит сотни миниатюр сразу
                if not os.path.exists(p):
                    a = read_small(src, 220)
                    if a is not None:
                        s = 220 / max(a.shape[:2]); a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                        os.makedirs(D_TH, exist_ok=True); cv2.imwrite(p, a, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return _img_cache_response(request, p, tag=f"thumb:{raw}:{t}") if os.path.exists(p) else Response(status_code=404)

    _imc = {"k": None, "a": None}; _rc_imc = {"k": None, "a": None}; _imc_lock = threading.Lock()

    def _img_rect_cached(rp):
        if not rp: return None
        try: k = (rp, os.stat(rp).st_mtime_ns)
        except OSError: return None
        with _imc_lock:
            if _rc_imc["k"] == k: return _rc_imc["a"]
            a = cv2.imread(rp)
            if a is not None and a.nbytes <= 120_000_000: _rc_imc.update(k=k, a=a)
            return a

    def _img_full(rid):
        """оригинал фото; последний прочитанный держим в памяти (v11.52: карточка /m просит до 10 вырезок одного ковра подряд)"""
        p = img_path(rid)
        if not p: return None
        try: k = (p, os.stat(p).st_mtime_ns)
        except OSError: return None
        with _imc_lock:
            if _imc["k"] == k: return _imc["a"]
            a = cv2.imread(p)
            if a is not None and a.nbytes <= 120_000_000: _imc.update(k=k, a=a)   # очень большие фото в памяти не держим
            return a

    @app.get("/api/rugs/{rid}/crop")
    def rug_crop(rid: str, b: str = Query(...), s: int = 160, pad: float = 0.0, mark: int = 0, rect: int = 0):
        """вырезка рамки; rect=1 — из выпрямленного ковра (/rugrect), pad — поля вокруг, mark=1 — рамка обведена"""
        rid_b = os.path.basename(rid)
        if rect:
            rp = rect_path(rid_b)
            if rp:
                a = _img_rect_cached(rp)
            else:
                a = _img_full(rid_b)
                if a is not None:
                    try:
                        rcard = load(rid_b)
                        q = (rcard.get("layout") or {}).get("quad") if rcard else None
                        if isinstance(q, list) and len(q) == 4:
                            import rug_rect
                            a = rug_rect.rectify(a, q, 1600)
                    except Exception:
                        pass
        else:
            a = _img_full(rid_b)
        if a is None: return Response(status_code=404)
        try: x, y, w, h = [float(v) for v in b.split(",")]
        except Exception: return Response(status_code=400)
        H, W = a.shape[:2]; pad = max(0.0, min(1.5, pad))
        bx0, by0, bx1, by1 = int(x * W), int(y * H), max(int(x * W) + 2, int((x + w) * W)), max(int(y * H) + 2, int((y + h) * H))
        x0, y0 = max(0, int(bx0 - pad * (bx1 - bx0))), max(0, int(by0 - pad * (by1 - by0)))
        x1, y1 = min(W, int(bx1 + pad * (bx1 - bx0))), min(H, int(by1 + pad * (by1 - by0)))
        c = a[y0:y1, x0:x1].copy(); k = min(4.0, max(1, s) / max(c.shape[:2]))
        c = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_NEAREST)
        if mark:
            p0 = (int((bx0 - x0) * k), int((by0 - y0) * k)); p1 = (int((bx1 - x0) * k), int((by1 - y0) * k))
            cv2.rectangle(c, p0, p1, (0, 0, 0), 4); cv2.rectangle(c, p0, p1, (60, 230, 255), 2)
        return Response(cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes(), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})

    # ---------------- v11.4: «где ещё встречается этот узор» — поиск по всем коврам (motif_search.py) ----------------
    import motif_search as MS
    MS.configure(DATA, img_path, D_RUGS)

    def _all_rugs():
        out = {}
        for fn in os.listdir(D_RUGS):
            if not fn.endswith(".json"): continue
            try:
                r = load(fn[:-5])
                if r is not None: out[fn[:-5]] = r
            except Exception: pass
        return out

    @app.get("/api/motif/status")
    def api_motif_status():
        return {**MS.status(), "labels": MS.label_stats()}

    @app.post("/api/motif/index")
    def api_motif_index(body: dict = Body(default={})):
        """построить / дополнить индекс (в фоне); stop=true — остановить"""
        if body.get("stop"): MS.stop(); return MS.status()
        if not MS.available(): return JSONResponse({"error": "на сервере нет torch — признаки посчитать нечем (нужен контейнер с torch, как на VPS)"}, 400)

        def done(res):
            try:
                import events
                events.add("Индекс узоров: " + res, "теперь «🔎 найти на других коврах» ищет и по этим фото", link={"to": "events"})
            except Exception: pass
        MS.build(limit=body.get("limit"), on_done=done)
        return MS.status()

    # v12.32: второй шаг поиска по коврам — первые ковры сетки (DINOv2) перепроверяются овальной вырезкой DINOv3 (element_embed «match»,
    # те же 8 положений образца, что в «элементах»). Замер 25.11 на 119 названных элементах (12 названий, 47 ковров + 433 чужих):
    # верное место на 1-м ковре 15 % → 28 %, среди 5 первых 46 % → 56 %, mAP по местам 0,083 → 0,104. Цена ≈ 6–10 с на запрос.
    MS_RERANK = int(os.environ.get("CPS_MS_RERANK", "30"))

    def _ms_rerank(res, ex, nr=None):
        import element_embed as EE
        nr = MS_RERANK if nr is None else nr
        if not res or not nr or EE._load("match") is None: return res
        try:
            Q = []
            for rid, bx in ex[:5]:
                p = img_path(rid); a = read_small(p, 1400) if p else None
                if a is not None: Q.append(EE.emb_rot(a, bx, "match"))
            if not Q: return res
            Q = np.concatenate(Q)
            def jit(bb):
                x, y, w, h = bb; cx, cy = x + w / 2, y + h / 2; out = []
                for sc, dx, dy in ((1, 0, 0), (1, -.25, 0), (1, .25, 0), (1, 0, -.25), (1, 0, .25), (.8, 0, 0), (1.25, 0, 0)):
                    ww, hh = w * sc, h * sc; out.append([max(0.0, cx + dx * w - ww / 2), max(0.0, cy + dy * h - hh / 2), min(1.0, ww), min(1.0, hh)])
                return out
            top = []
            for h in res[:nr]:
                p = img_path(h["rid"]); a = read_small(p, 1400) if p else None
                if a is None: top.append(h); continue
                bs = [j for bx in h["boxes"] for j in jit(bx["box"])]
                sc = (EE.emb(a, bs, "match") @ Q.T).max(1)
                cand = sorted(zip(sc.tolist(), bs), key=lambda t: -t[0]); keep = []
                for v, bb in cand:
                    if all(MS._iou(bb, k["box"]) < 0.3 for k in keep): keep.append({"box": [round(t, 4) for t in bb], "score": round(float(v), 4)})
                    if len(keep) >= max(1, len(h["boxes"])): break
                top.append({**h, "s1": h["score"], "score": keep[0]["score"], "boxes": keep, "rerank": 1})
            top.sort(key=lambda t: -t["score"])
            return top + res[nr:]
        except Exception as e:
            print("motif rerank:", e); return res

    @app.post("/api/motif/search")
    async def api_motif_search(request: Request):
        """mode=mark — по выбранной рамке; motif / scheme — по всем подтверждённым рамкам с этим узором словаря / схемой (+ выбранная)."""
        b = await request.json(); r = load(b.get("rug") or "")
        if not r: return JSONResponse({"error": "нет такого ковра"}, 404)
        m = next((x for x in r.get("marks", []) if x.get("id") == b.get("mark")), None)
        box = b.get("box") or (m and m["box"]); mode = b.get("mode") or "mark"
        if not box: return JSONResponse({"error": "выберите рамку элемента"}, 400)
        limit = max(6, min(200, int(b.get("limit") or 60)))

        def work():
            A = _all_rugs(); ex = []
            if mode in ("motif", "scheme"):
                fld = mode; val = (m or {}).get(fld) or b.get(fld)
                if not val: return {"error": "у рамки не указан " + ("узор из словаря" if fld == "motif" else "схема")}
                key = f"{fld}:{val}"
                for rid, t in A.items():
                    for mk in t.get("marks") or []:
                        if mk.get(fld) == val and (mk.get("status") == "confirmed" or (rid == r["id"] and m and mk["id"] == m["id"])):
                            ex.append((rid, mk["box"]))
                ex = ex[:80]
            else:
                key = f"mark:{r['id']}:{m['id'] if m else ','.join(str(round(v, 3)) for v in box)}"; ex = [(r["id"], box)]
            vs, sizes = [], []
            for rid, bx in ex:
                G = MS.ensure(rid)
                if G is None: continue
                v, sz = MS.vec(G, bx); vs.append(v); sizes.append(sz)
            if not vs:
                st = MS.status()
                return {"error": "индекс узоров ещё не построен" if not st["indexed"] else "у этого фото ещё нет признаков — дождитесь расчёта индекса", "need_index": True, "index": st}
            q = np.mean(vs, 0); q = q / max(np.linalg.norm(q), 1e-8)
            qsize = (float(np.median([s[0] for s in sizes])), float(np.median([s[1] for s in sizes])))
            only = None
            if b.get("school"): only = {rid for rid, t in A.items() if t.get("school") == b["school"] or school_group(t.get("school")) == b["school"]}   # v11.90: группа включает свои школы
            res = MS.search(q, qsize, exclude=[r["id"]], only=only, limit=limit)
            if b.get("rerank", True) and MS_RERANK: res = _ms_rerank(res, ex)
            L = MS.labels(key); twins = {x.get("id") for x in r.get("same") or []}; grp = r.get("same_group")
            out = []
            for h in res:
                t = A.get(h["rid"]) or {}
                for bx in h["boxes"]:
                    bb = bx["box"]
                    lab = next((l for l in reversed(L) if l.get("rug") == h["rid"] and MS._iou(l.get("box") or [0, 0, 0, 0], bb) > 0.4), None)
                    bx["label"] = None if not lab else ("yes" if lab.get("ok") else "no")
                    bx["label_mark"] = (lab or {}).get("mark", "")
                    fld = mode if mode in ("motif", "scheme") else None; val = (m or {}).get(fld) if fld else None
                    bx["marked"] = any(MS._iou(mk["box"], bb) > 0.3 and mk.get("status") != "rejected" and
                                       (not val or mk.get(fld) == val or (m and (mk.get("motif") and mk.get("motif") == m.get("motif")))) for mk in t.get("marks") or [])
                out.append({**h, "title": t.get("title") or h["rid"], "school": t.get("school", ""), "src": (t.get("cat") or {}).get("src", ""),
                            "museum": t.get("museum", ""), "twin": h["rid"] in twins or bool(grp and t.get("same_group") == grp), "w": t.get("w", 0), "h": t.get("h", 0)})
            return {"key": key, "examples": len(vs), "results": out, "index": MS.status()}
        j = await run_in_threadpool(heavy, work, "поиск узора по коврам")
        if j.get("error") and not j.get("need_index"): return JSONResponse(j, 400)
        return j

    # ---------------- v11.5: «на что это похоже» — подсказка названия по форме (shape_hint.py) ----------------
    import shape_hint as SH
    _sm = {"t": 0, "v": {}}

    def scheme_meta():
        """все схемы студии с картинкой: {id: {name, motif, done}} (узор словаря — как в figures_by_concept)"""
        if time.time() - _sm["t"] < 120: return _sm["v"]
        out = {}
        for f in os.listdir(D_WORK):
            if not f.endswith(".json"): continue
            try:
                with open(os.path.join(D_WORK, f), encoding="utf-8") as fh: w = json.load(fh)
            except Exception: continue
            if not w.get("matrix") or w.get("kind") in ("photo", "junk"): continue
            m = w.get("meta") or {}
            cid = ALIAS.get((m.get("site_id") or "").split(",")[0].strip().lower()) or ALIAS.get((m.get("name_az") or "").lower()) or ALIAS.get((m.get("name") or "").lower()) or ""
            out[f[:-5]] = {"name": m.get("name_az") or m.get("name") or "", "motif": cid if cid in BYID and BYID[cid]["type"] != "composition" else "", "done": bool(w.get("done"))}
        _sm.update(t=time.time(), v=out)
        return out

    def shape_index():
        return SH.build_index(D_OUT, scheme_meta(), os.path.join(DATA, "motif", "shape_schemes.npz"))

    def warm_shape_index():
        time.sleep(5)
        # A short-lived Studio instance may already have released its data directory.
        if os.path.isdir(D_WORK):
            shape_index()

    if not os.environ.get("CPS_NO_SCHED"):
        threading.Thread(target=warm_shape_index, daemon=True, name="shape-warmup").start()

    _nm = {"t": 0, "v": []}

    def named_marks():
        """подтверждённые рамки с названием на всех коврах: [(ковёр, рамка, узор, название)]"""
        if time.time() - _nm["t"] < 60: return _nm["v"]
        out = []
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            try:
                t = load(f[:-5])
                if not t: continue
            except Exception: continue
            if t.get("dup_of"): continue
            for m in t.get("marks") or []:
                if m.get("status") == "confirmed" and (m.get("motif") or m.get("motif_text")):
                    out.append((t["id"], m, m.get("motif") or "", (BYID.get(m.get("motif") or "") or {}).get("az") or m.get("motif_text") or ""))
        _nm.update(t=time.time(), v=out)
        return out

    @app.post("/api/rugs/{rid}/shape_hint")
    async def api_shape_hint(rid: str, request: Request):
        """Обведённый элемент → на что он похож: схемы студии (с поворотом) и названные элементы на других коврах."""
        b = await request.json()
        try: x, y, w, h = [float(v) for v in b.get("box")][:4]
        except Exception: return JSONResponse({"error": "нет рамки"}, 400)
        lim = b.get("limit"); lim = max(1, min(40, lim)) if type(lim) is int else 8     # T-160: поле отсеивает каймы — нужен запас

        def work():
            p = img_path(rid); a = cv2.imread(p) if p else None
            if a is None: return JSONResponse({"error": "нет такого ковра"}, 404)
            H, W = a.shape[:2]
            r0 = load(rid) or {}
            rq0 = rect_quad(r0); rp0 = rect_path(rid, r0, build=False) if rq0 else None; ra0 = cv2.imread(rp0) if rp0 else None
            if ra0 is not None:
                fw0, _ = rect_boxmap(_mark_quad(r0, rq0), rid=rid, r=r0)
                sbox = fw0([x, y, w, h]); simg = ra0
            else:
                sbox = [x, y, w, h]; simg = a
            sH, sW = simg.shape[:2]
            sx0, sy0 = max(0, int(sbox[0] * sW)), max(0, int(sbox[1] * sH))
            sx1, sy1 = min(sW, max(sx0 + 4, int((sbox[0] + sbox[2]) * sW))), min(sH, max(sy0 + 4, int((sbox[1] + sbox[3]) * sH)))
            crop = simg[sy0:sy1, sx0:sx1]
            # T-038: сколько узлов в рамке — по измеренному масштабу, паспорту или типу / школе; схемы переранжируются по размеру
            # T-041: зона выделения (field / border) по layout.field или явному параметру
            est, zone = None, b.get("zone") or None
            try:
                sc0 = scale_of(r0, W, H); q0, _ = pal_quad(r0)
                px_k = (sc0[0], sc0[1]) if sc0 else None
                if px_k is None:
                    ks0 = KS.compute_rug_px_per_knot(r0, W, H, work_dir=D_WORK, out_dir=D_OUT)
                    if ks0.get("has_scale"):
                        px_k = (ks0["kx"], ks0["ky"])
                est = KS.selection_knots(r0, [x, y, w, h], W, H, rug_box=KS.quad_box(q0), px_per_knot=px_k)
                if not zone:
                    import zone_search as ZS
                    zone = ZS.detect_box_zone(r0, [x, y, w, h])
            except Exception as e: print("knot_scale:", e)
            motifs_t109 = []
            try:
                import wool_scheme_search as WSS
                sch = WSS.suggest_for_shape_hint(simg, sbox, scheme_meta(), est=est, zone=zone, limit=lim)
                mb = WSS.get_motif_bank()
                if mb.available():
                    import element_embed as _EE
                    if _EE.available("match"):
                        _emb = _EE.emb_rot(_EE.small(simg, "match"), sbox, "match")
                        if _emb is not None and len(_emb):
                            motifs_t109 = mb.predict_from_emb(_emb, limit=5)
            except Exception:
                sch = None
            if not sch:
                shape_index(); sch = SH.match_schemes(crop, limit=lim, est=est, zone=zone)
            for c in sch:
                d = BYID.get(c["motif"]) if c["motif"] else None
                if d: c.update(az=d["az"], ru=d["ru"], tr=d["tr"])
            near = []
            G = MS.ensure(rid) if MS.status()["indexed"] else None
            if G is not None:
                q, _ = MS.vec(G, [x, y, w, h]); best = {}
                for trid, m, motif, name in named_marks():
                    if trid == rid and m.get("box") == [x, y, w, h]: continue
                    Gt = G if trid == rid else MS.grid(trid)
                    if Gt is None: continue
                    v, _ = MS.vec(Gt, m["box"]); sc = float(v @ q); k = motif or name.lower()
                    if k not in best or sc > best[k]["score"]:
                        best[k] = {"rug": trid, "mark": m["id"], "box": m["box"], "motif": motif, "name": name, "scheme": m.get("scheme") or "",
                                   "score": round(sc, 3), "same_rug": trid == rid}
                near = sorted(best.values(), key=lambda t: -t["score"])[:6]
                for c in near:
                    d = BYID.get(c["motif"]) if c["motif"] else None
                    if d: c.update(az=d["az"], ru=d["ru"], tr=d["tr"])
            return {"schemes": sch, "marks": near, "motifs_t109": motifs_t109, "n_schemes": len(SH._idx["ids"]), "est": KS.short_est(est), "zone": zone}
        return await run_in_threadpool(work)

    @app.get("/api/knot_scale/report")
    def api_knot_scale_report(pool: str = "gold", save: int = 1):
        """T-038: масштаб в узлах по пулу ковров (gold — золотой пул, all — все). Сколько ковров без масштаба: ни элемента
        со схемой, ни размера в паспорте — их надо посмотреть руками (в студии — фильтр «📏 нужен элемент»).
        save=1 — записать data/knot_scale_<pool>.json и .md"""
        rows = [x for x in _mrows() if x]
        if pool == "gold":
            try: from cps import gold_pool
            except ImportError: import gold_pool
            rows = gold_pool.filter_gold_rows(rows)
        rs = [r for r in (load(x["id"]) for x in rows) if r]
        rep = KS.pool_report(rs)
        if save:
            with open(os.path.join(DATA, "knot_scale_%s.json" % pool), "w", encoding="utf-8") as f: json.dump(rep, f, ensure_ascii=False, indent=1)
            with open(os.path.join(DATA, "knot_scale_%s.md" % pool), "w", encoding="utf-8") as f: f.write(KS.report_md(rep, "золотой пул" if pool == "gold" else "все ковры"))
        return {"pool": pool, "counts": rep["counts"], "need": [x["id"] for x in rep["rows"] if x["need_element"]], "rows": rep["rows"][:300]}

    # ---------------- v12.04: название элемента по картинке среди всех (elem_name) ----------------
    import elem_name as EN
    _en = {"B": None, "run": False, "err": "", "eval": None, "t": 0, "sug": {}}
    F_EN = os.path.join(DATA, "elem_name_eval.json")

    def _en_build(do_eval=False):
        try:
            import element_embed as EE
            if EE._load("match") is None: _en["err"] = "нет сети element_embed: " + (EE._ST[EE._n("match")].get("err") or ""); return   # ждём загрузку (available() в первый раз не ждёт)
            smeta = scheme_meta(); A = list(all_rugs_cached().values())
            B = EN.build(EE, A, smeta, D_OUT, img_path, read_small)
            _en.update(B=B, t=time.time(), err="")
            if do_eval:
                imgs = {}
                def crop(u):
                    if u["rid"] not in imgs:
                        p = img_path(u["rid"]); imgs.clear(); imgs[u["rid"]] = read_small(p, 1400) if p else None
                    a = imgs[u["rid"]]
                    if a is None: return None
                    H, W = a.shape[:2]; x, y, w, h = u["box"]
                    return a[max(0, int(y * H)):max(int(y * H) + 4, int((y + h) * H)), max(0, int(x * W)):max(int(x * W) + 4, int((x + w) * W))]
                def shape(u):
                    c = crop(u)
                    if c is None or not c.size: return None
                    shape_index()
                    return [c2["motif"] or ("n:" + (c2.get("name") or "").strip().lower()) for c2 in SH.match_schemes(c, limit=10)]
                def closed(u):
                    if not u["comp"]: return None
                    return [EN.scheme_label(o["id"], smeta) for o in _exp_opts(u["comp"])]
                ev = EN.evaluate(B, closed=closed, shape=shape); ev["t"] = int(time.time())
                _en["eval"] = ev
                with open(F_EN, "w", encoding="utf-8") as f: json.dump(ev, f, ensure_ascii=False, indent=1)
        except Exception as e:
            import traceback; _en["err"] = str(e)[:200]; traceback.print_exc()
        finally:
            _en["run"] = False

    def _en_name(lab):
        if lab.startswith("n:"): return lab[2:]
        d = BYID.get(lab) or {}; return d.get("az") or d.get("ru") or lab

    def _en_sug():
        """подсказки для всех подтверждённых групп без названия (свой ковёр в банке не участвует)"""
        B = _en["B"]; out = {}
        if not B: return out
        key = {u["rid"] + "|" + u["g"]: i for i, u in enumerate(B["U"])}
        same = {}                                                                # v12.04: «тот же элемент» из карточки «между коврами» — название соседа первым
        for k, d in _xs_votes().items():
            if _xs_verdict(d) != "same" or "~" not in k: continue
            a, b = k.split("~", 1); same.setdefault(a, []).append(b); same.setdefault(b, []).append(a)
        for i, u in enumerate(B["U"]):
            if u["lab"] or u.get("none"): continue
            k = u["rid"] + "|" + u["g"]; sg = EN.suggest(B, i, exclude_rid=u["rid"], k=6)
            for o in same.get(k, []):
                j = key.get(o)
                if j is not None and B["U"][j]["lab"]:
                    lab = B["U"][j]["lab"]; sg = [(lab, 1.0, "rug", j)] + [x for x in sg if x[0] != lab]
            out[k] = EN.options(B, sg[:6], _en_name)
            for o in out[k]:
                if o["sim"] == 1.0 and o["src"] == "rug": o["src"] = "same"           # подтверждено людьми: «тот же элемент»
            try:
                import auto_decisions
                out[k] = auto_decisions.merge_kerimov_elem_opts(u["rid"], out[k], box=u.get("box"))
            except Exception:
                pass
        return out

    def _periodic_en():
        time.sleep(300)
        while True:
            try:
                sig = sum(int(os.path.getmtime(os.path.join(D_RUGS, f))) for f in os.listdir(D_RUGS) if f.endswith(".json"))
                if sig != _en.get("sig") and not _en["run"]:
                    _en["run"] = True; __import__("health").gated(_en_build, "en_build")(False); _en["sug"] = _en_sug(); _en["sig"] = sig
            except Exception as e: print("elem_name:", e)
            time.sleep(1800)

    if not os.environ.get("CPS_NO_SCHED"): threading.Thread(target=_periodic_en, daemon=True, name="elem-name").start()

    @app.post("/api/elem_name/build")
    def api_en_build():
        """пересчитать банк и подсказки сейчас (ждёт; для тестов и после большой разметки)"""
        _en["run"] = True; _en_build(False); _en["sug"] = _en_sug()
        return {"units": len((_en["B"] or {}).get("U") or []), "sug": len(_en["sug"]), "error": _en["err"]}

    @app.get("/api/open/elem_eval")
    def api_en_eval(run: int = 0):
        """замер подсказки названий по картинке (run=1 — пересчитать в фоне; ≈ минуты)"""
        if run and not _en["run"]:
            _en["run"] = True; threading.Thread(target=_en_build, args=(True,), daemon=True, name="elem-name-eval").start()
        ev = _en["eval"]
        if ev is None and os.path.exists(F_EN):
            try: ev = json.load(open(F_EN, encoding="utf-8"))
            except Exception: ev = None
        return {"running": _en["run"], "error": _en["err"], "eval": ev}

    # ---------------- v12.05: тип ковра по соседям по картинке + рисунки Gans-Ruedin (rug_nn) ----------------
    import rug_nn as RN
    _rn = {"B": None, "run": False, "err": "", "eval": None, "t": 0, "gans": [], "sug": {}}
    RN_SHARE = float(os.environ.get("CPS_COMP_NN_SHARE", "0.6"))
    F_RN = os.path.join(DATA, "comp_nn_eval.json")

    def _rn_gans():
        """рисунки Gans-Ruedin: [(id, картинка, тип по подписи)]"""
        out, seen = [], []
        for f in sorted(os.listdir(D_WORK)):
            if not f.startswith("gr") or not f.endswith(".json"): continue
            try: w = json.load(open(os.path.join(D_WORK, f), encoding="utf-8"))
            except Exception: continue
            m = w.get("meta") or {}; t = m.get("name") or m.get("name_az") or ""
            cid, _ = comp_from_text(t) if t else ("", "")
            p = os.path.join(DATA, "sheets", w.get("sheet") or "")
            seen.append({"id": w.get("id") or f[:-5], "title": t, "comp": cid or ""})
            if cid and os.path.exists(p): out.append((w.get("id") or f[:-5], read_small(p, 800), cid))
        _rn["gans"] = seen
        return out

    def _rn_build(do_eval=False):
        try:
            import element_embed as EE
            if EE._load("match") is None: _rn["err"] = "нет сети element_embed: " + (EE._ST[EE._n("match")].get("err") or ""); return
            A = list(all_rugs_cached().values())
            def get_img(r):
                p = rect_path(r["id"], r, build=False) or img_path(r["id"])
                return read_small(p, 600) if p else None
            B = RN.build(EE, A, get_img, _rn_gans())
            sug = {}
            for i, rid in enumerate(B["ids"]):
                if B["comp"][i]: continue
                sg = RN.suggest(B, i, k=10, use_gans=False)
                if sg and sg[0][1] >= RN_SHARE: sug[rid] = (sg[0][0], round(sg[0][1], 2))
            _rn.update(B=B, sug=sug, t=time.time(), err="")
            if do_eval:
                ev = RN.evaluate(B); ev["t"] = int(time.time())
                ev["gans_titles"] = {"all": len(_rn["gans"]), "with_type": sum(1 for g in _rn["gans"] if g["comp"]),
                                     "no_type_examples": [g["title"] for g in _rn["gans"] if g["title"] and not g["comp"]][:25]}
                _rn["eval"] = ev
                with open(F_RN, "w", encoding="utf-8") as f: json.dump(ev, f, ensure_ascii=False, indent=1)
        except Exception as e:
            import traceback; _rn["err"] = str(e)[:200]; traceback.print_exc()
        finally:
            _rn["run"] = False

    def _periodic_rn():
        time.sleep(900)
        while True:
            try:
                if not _rn["run"]: _rn["run"] = True; __import__("health").gated(_rn_build, "rn_build")(False)
            except Exception as e: print("comp nn:", e)
            time.sleep(6 * 3600)

    if not os.environ.get("CPS_NO_SCHED"): threading.Thread(target=_periodic_rn, daemon=True, name="comp-nn").start()

    # ---------- v12.29: DINOv3-B на сервере: отпечатки всех ковров → соседи-двойники (DATA/twin_nn_v2.json) и кадр v2 для новых ковров ----------
    import dv3 as _dv3
    D_DV3 = os.path.join(DATA, "dv3"); _dvs = {"run": False, "done": 0, "new": 0, "err": 0, "t": 0, "nn": 0, "f2": 0, "last": ""}
    F2_NEW = os.path.join(DATA, "frame_v2_new.json")

    def _dv3_rect_src(rid, r, a):
        """выпрямленный ковёр: готовая рабочая картинка, иначе по любым углам (человек → уточнённые → машина), иначе всё фото"""
        p = rect_path(rid, r, build=False)
        if p and os.path.exists(p):
            x = cv2.imread(p)
            if x is not None: return x
        L = r.get("layout") or {}; au = r.get("auto") or {}
        q = L.get("quad") or (au.get("ref_quad") or {}).get("quad") or au.get("quad")
        if q and len(q) == 4:
            try:
                import rug_rect
                return rug_rect.rectify(a, q, side=448)
            except Exception: pass
        return a

    def _dv3_one(rid):
        r = load(rid); p = img_path(rid)
        if not r or not p: return False
        out = os.path.join(D_DV3, rid + ".npy"); src = [p] + [x for x in [rect_path(rid, r, build=False)] if x]
        if os.path.exists(out) and os.path.getmtime(out) >= max(os.path.getmtime(x) for x in src if os.path.exists(x)): return False
        a = cv2.imread(p)
        if a is None: return False
        k = 1024 / max(a.shape[:2])
        if k < 1: a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        e = _dv3.embed(DATA, [a, _dv3_rect_src(rid, r, a)]).astype(np.float16)
        os.makedirs(D_DV3, exist_ok=True); tmp = out + ".tmp.npy"; np.save(tmp, e); os.replace(tmp, out)
        return True

    def _dv3_load_all():
        ids, E = [], []
        for f in sorted(os.listdir(D_DV3)) if os.path.isdir(D_DV3) else []:
            if not f.endswith(".npy") or f.endswith(".tmp.npy"): continue
            try: E.append(np.load(os.path.join(D_DV3, f))); ids.append(f[:-4])
            except Exception: pass
        return ids, (np.stack(E).astype(np.float32) if E else np.zeros((0, 2, 1536), np.float32))

    def _dv3_nn(ids, E):
        """соседи по выпрямленному ковру (CLS), 12 на ковёр — тот же формат, что models/twin_nn_v2.json"""
        X = _dv3.nz(E[:, 1, :768]); nn = {}
        for b0 in range(0, len(ids), 256):
            S = X[b0:b0 + 256] @ X.T
            for j in range(S.shape[0]): S[j, b0 + j] = -9
            top = np.argpartition(-S, 12, axis=1)[:, :12] if len(ids) > 13 else np.argsort(-S, axis=1)[:, :12]
            for j in range(S.shape[0]):
                o = sorted(top[j], key=lambda t: -S[j, t]); nn[ids[b0 + j]] = [[ids[t], round(float(S[j, t]), 4)] for t in o]
        tmp = os.path.join(DATA, "twin_nn_v2.json.tmp")
        json.dump({"v": 2, "model": "dinov3-b rect cls (сервер)", "t": int(time.time()), "thr": 0.90, "nn": nn}, open(tmp, "w"), separators=(",", ":"))
        os.replace(tmp, os.path.join(DATA, "twin_nn_v2.json")); return len(nn)

    def _f2_new(ids, E):
        """кадр v2 для ковров, которых нет в models/frame_v2.json (новые после 24.11): та же регрессия (models/frame_v2_lr.json)"""
        import frame_model
        try: LR = json.load(open(os.path.join(HERE, "models", "frame_v2_lr.json"), encoding="utf-8"))
        except Exception: return 0
        have = set(((_f2() or {}).get("p") or {}).keys()); out = {}
        mu, sc, W, b = (np.array(LR[k], np.float32) for k in ("mean", "scale", "coef", "b"))
        for n, rid in enumerate(ids):
            if rid in have: continue
            r = load(rid)
            if not r: continue
            try: tab = np.array(frame_model.feat(r)[:-2], np.float32)
            except Exception: continue
            parts = [_dv3.nz(E[n, 0, :768]), _dv3.nz(E[n, 0, 768:])] + ([_dv3.nz(E[n, 1, :768]), _dv3.nz(E[n, 1, 768:])] if LR.get("feat") == "rect" else [])
            x = np.concatenate(parts + [tab])
            if x.shape[0] != mu.shape[0]: continue
            z = ((x - mu) / sc) @ W.T + b; p = np.exp(z - z.max()); p /= p.sum()
            out[rid] = [round(float(v), 3) for v in p] + [0.0]
        tmp = F2_NEW + ".tmp"; json.dump({"t": int(time.time()), "p": out}, open(tmp, "w"), separators=(",", ":")); os.replace(tmp, F2_NEW)
        return len(out)

    def dv3_all():
        if _dvs["run"] or not _dv3.available(DATA): return
        _dvs.update(run=True, t=time.time(), new=0, err=0)
        try:
            ids = sorted(f[:-5] for f in os.listdir(D_RUGS) if f.endswith(".json"))
            for i in range(0, len(ids), 20):                                   # кусками по 20 ковров: между кусками уступаем очередь
                def chunk(part=ids[i:i + 20]):
                    for rid in part:
                        try: _dvs["new"] += bool(_dv3_one(rid))
                        except Exception as e: _dvs["err"] += 1; _dvs["last"] = f"{rid}: {e}"[:200]
                heavy(chunk, "отпечатки DINOv3")
                _dvs["done"] = min(len(ids), i + 20)
            def fin():
                I, E = _dv3_load_all()
                if len(I) >= 50: _dvs["nn"] = _dv3_nn(I, E)
                _dvs["f2"] = _f2_new(I, E)
            heavy(fin, "соседи DINOv3")
        finally:
            _dvs["run"] = False; _dvs["t"] = time.time(); _dv3._m["model"] = None; import gc; gc.collect()   # сеть (~350 МБ) не держим между проходами
            try: import ctypes; ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception: pass

    def _periodic_dv3():
        time.sleep(1200)
        while True:
            try: __import__("health").gated(dv3_all, "dv3_all")()
            except Exception as e: print("dv3:", e)
            time.sleep(6 * 3600)

    if not os.environ.get("CPS_NO_SCHED"): threading.Thread(target=_periodic_dv3, daemon=True, name="dv3").start()

    @app.get("/api/open/dv3")
    def api_dv3(run: int = 0):
        if run and not _dvs["run"]: threading.Thread(target=dv3_all, daemon=True).start()
        n = len([f for f in os.listdir(D_DV3) if f.endswith(".npy")]) if os.path.isdir(D_DV3) else 0
        return {"available": _dv3.available(DATA), "files": n, **_dvs}

    # v12.81: отпечатки схем DINOv3-B → «≈ похожие схемы» (смесь с силуэтом, scheme_shape.neighbors)
    import scheme_dino as _sd
    _sdn = {"run": False, "n": 0, "new": 0, "err": 0, "t": 0, "last": ""}

    def _sd_load():
        v, _ = _sd.load(DATA); SHX.set_dino(v); _sdn["n"] = len(v)
    try: _sd_load()
    except Exception as e: print("scheme_dino:", e)

    def sdino_all():
        if _sdn["run"] or not _dv3.available(DATA): return
        _sdn.update(run=True, t=time.time(), new=0, err=0)
        try:
            items = SHX.items()
            for _ in range(200):                                              # по 64 схемы за раз, между кусками уступаем очередь
                res = {}
                def part(): res["r"] = _sd.update(DATA, items, lambda ims: _dv3.embed(DATA, ims), limit=64)
                heavy(part, "отпечатки схем DINOv3")
                v, n, e = res["r"]; _sdn["new"] += n; _sdn["err"] += e; _sdn["n"] = len(v)
                SHX.set_dino(v)
                if n == 0: break
        except Exception as e:
            _sdn["last"] = str(e)[:200]
        finally:
            _sdn["run"] = False; _sdn["t"] = time.time(); _dv3._m["model"] = None; import gc; gc.collect()
            try: import ctypes; ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception: pass

    def _periodic_sdino():
        time.sleep(420)
        while True:
            try: __import__("health").gated(sdino_all, "scheme_dino")()
            except Exception as e: print("scheme_dino:", e)
            time.sleep(6 * 3600)

    if not os.environ.get("CPS_NO_SCHED"): threading.Thread(target=_periodic_sdino, daemon=True, name="scheme-dino").start()

    @app.get("/api/open/scheme_dino")
    def api_scheme_dino(run: int = 0):
        if run and not _sdn["run"]: threading.Thread(target=sdino_all, daemon=True).start()
        return {"available": _dv3.available(DATA), "w": SSH.DINO_W, **_sdn}

    @app.get("/api/open/dv3.npz")
    def api_dv3_npz():
        """v12.38: все отпечатки DINOv3-B одним файлом (ids, E[n, 2 (фото, выпрямленный), 1536 (CLS + среднее)], float16) — обучать модели вне сервера"""
        ids, E = _dv3_load_all(); b = io.BytesIO(); np.savez_compressed(b, ids=np.array(ids), E=E.astype(np.float16))
        return Response(b.getvalue(), media_type="application/octet-stream", headers={"Content-Disposition": "attachment; filename=dv3.npz"})

    @app.get("/api/open/kerimov_gap")
    def api_kerimov_gap():
        """v12.15: каких рисунков Керимова т. I нет среди вырезок. Сверка с легендой по КНИЖНЫМ номерам (через book_map: студийные
        номера таблиц и рисунков отличаются от книжных). Лист + рамка → (книжная таблица, книжный рисунок)."""
        import csv as _csv, glob as _glob, re as _re
        base = os.path.dirname(os.path.abspath(__file__)); kf = os.path.join(base, "tools", "kerimov_fix")
        leg = {}
        try:
            for r in _csv.DictReader(open(os.path.join(kf, "legend_book.csv"), encoding="utf-8")):
                try: leg.setdefault(int(r["table"]), set()).add(int(r["fig"]))
                except Exception: pass
            bm = json.load(open(os.path.join(kf, "book_map.json"), encoding="utf-8")).get("pages", {})
        except Exception as e: return {"error": str(e)}
        have, pages, extra = {}, {}, []
        for p in sorted(_glob.glob(os.path.join(DATA, "sheets", "kerimov_vol1_patterns_page_*_jpg.json"))):
            try: m = json.load(open(p, encoding="utf-8")); pg = int(_re.search(r"page_(\d+)", p).group(1))
            except Exception: continue
            info = bm.get(str(pg)) or {}
            if info.get("drop"): continue
            for b in (m.get("boxes") or []):
                f = b.get("fig")
                if f is None: continue
                if info: bt = info.get("book_table"); bf = int((info.get("figs") or {}).get(str(f), f))
                else: bt = m.get("table"); bf = int(f)
                have.setdefault(bt, set()).add(bf); pages.setdefault(bt, set()).add(pg)
                if bt in leg and bf not in leg[bt]: extra.append({"page": pg, "table": bt, "fig": bf})
        out = []
        for t in sorted(leg):
            miss = sorted(leg[t] - have.get(t, set()))
            if miss: out.append({"table": t, "missing": miss, "legend_figs": len(leg[t]), "found": len(have.get(t, set())), "pages": sorted(pages.get(t, set()))})
        try: dp = json.load(open(os.path.join(DATA, "drive_pages.json"), encoding="utf-8"))
        except Exception: dp = None
        try: kc = json.load(open(os.path.join(DATA, "kcut_v12.json"), encoding="utf-8"))
        except Exception: kc = None
        return {"n_missing": sum(len(o["missing"]) for o in out), "n_tables": len(out), "tables": out, "not_in_legend": extra,
                "legend_tables": len(leg), "legend_figs": sum(len(v) for v in leg.values()), "kcut": kc, "drive_pages": dp}

    # v12.23: веса открытых сетей для исследований вне сервера (у песочницы Claude нет выхода на huggingface). Только список ниже.
    WF = {"dinov2_s": "https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/main/model.safetensors",
          "dinov2_b": "https://huggingface.co/timm/vit_base_patch14_dinov2.lvd142m/resolve/main/model.safetensors",
          "dinov2_b_reg": "https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m/resolve/main/model.safetensors",
          "dinov3_s": "https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/resolve/main/model.safetensors",
          "dinov3_b": "https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m/resolve/main/model.safetensors",
          "clip_b16": "https://huggingface.co/timm/vit_base_patch16_clip_224.openai/resolve/main/open_clip_pytorch_model.bin",
          "clip_l14": "https://huggingface.co/timm/vit_large_patch14_clip_224.openai/resolve/main/open_clip_pytorch_model.bin",
          "siglip2_b16": "https://huggingface.co/timm/ViT-B-16-SigLIP2/resolve/main/open_clip_pytorch_model.bin",
          "siglip2_tok": "https://huggingface.co/timm/ViT-B-16-SigLIP2/resolve/main/tokenizer.json",
          "siglip2_tokcfg": "https://huggingface.co/timm/ViT-B-16-SigLIP2/resolve/main/tokenizer_config.json",
          "siglip2_spm": "https://huggingface.co/timm/ViT-B-16-SigLIP2/resolve/main/tokenizer.model",
          "siglip2_cfg": "https://huggingface.co/timm/ViT-B-16-SigLIP2/resolve/main/open_clip_config.json"}
    D_WF = os.path.join(DATA, "wcache"); _wf = {}

    def _wf_job(n):
        os.makedirs(D_WF, exist_ok=True); dst = os.path.join(D_WF, n); _wf[n] = {"st": "run", "got": 0}
        try:
            with urllib.request.urlopen(urllib.request.Request(WF[n], headers={"User-Agent": "cps-rugs/1.0"}), timeout=120) as r, open(dst + ".part", "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b: break
                    f.write(b); _wf[n]["got"] += len(b)
                    if _wf[n]["got"] > 1_200_000_000: raise RuntimeError("слишком большой")
            os.replace(dst + ".part", dst); _wf[n]["st"] = "ok"
        except Exception as e:
            _wf[n] = {"st": "err", "err": str(e)[:200]}
            try: os.remove(dst + ".part")
            except OSError: pass

    @app.get("/api/open/wfetch")
    def api_wfetch(name: str = ""):
        out = {}
        for n in ([name] if name else []):
            if n not in WF: continue
            if os.path.exists(os.path.join(D_WF, n)): out[n] = {"st": "ok", "size": os.path.getsize(os.path.join(D_WF, n))}
            elif (_wf.get(n) or {}).get("st") != "run": threading.Thread(target=_wf_job, args=(n,), daemon=True).start(); out[n] = {"st": "start"}
        return {"started": out, "state": _wf, "have": sorted(os.listdir(D_WF)) if os.path.isdir(D_WF) else []}

    @app.get("/api/open/wfile/{name}")
    def api_wfile(name: str):
        p = os.path.join(D_WF, os.path.basename(name))
        return FileResponse(p, media_type="application/octet-stream") if name in WF and os.path.exists(p) else JSONResponse({"error": "нет"}, status_code=404)

    @app.get("/api/open/frame2")
    def api_frame2():
        """v12.26: как работает модель кадра v2 на сервере: согласие с людьми, перепроверки, авторешения, кандидаты «несколько ковров»"""
        rows = [x for x in _mrows() if x and x.get("vf")]; st = fr_auto_state()
        hum = [x for x in rows if x["frame_by"] in ("micro", "hand") and x["frame"] in FR_ANS]
        multi = sorted((x for x in rows if not x["frame_by"] and (x["vf"].get("multi") or 0) >= 0.97), key=lambda x: -x["vf"]["multi"])
        return {"model": (_f2() or {}).get("model"), "with_vf": len(rows), "human": len(hum), "agree": sum(1 for x in hum if x["vf"]["frame"] == x["frame"]),
                "rc": sum(1 for x in rows if x.get("rc")), "auto_whole": sum(1 for x in rows if fr_auto(x, st)), "auto_state": st,
                "multi_cand": len(multi), "multi_top": [x["id"] for x in multi[:20]]}

    @app.get("/api/open/twin_data")
    def api_twin_data():
        """v12.23: пары-кандидаты двойников, состояние прохода и есть ли соседи по отпечатку (для исследования вне сервера)"""
        out = {}
        for k, fn in (("pairs", "twin_pairs.json"), ("state", "twin_state.json"), ("nn", "twin_nn_v1.json")):
            p = os.path.join(DATA, fn)
            try: out[k] = json.load(open(p, encoding="utf-8")) if k != "nn" else {"n": len((json.load(open(p, encoding="utf-8")).get("nn") or {})), "t": os.path.getmtime(p)}
            except Exception as e: out[k] = {"error": str(e)[:100]}
        return out

    @app.get("/api/open/kscan/{page}.jpg")
    def api_kscan(page: int):
        """v12.11: скан листа Керимова т. I (только чтение) — для отладки авторазметки"""
        scans = os.path.abspath(os.environ.get("CPS_SCANS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "scans")))
        p = os.path.join(scans, "kerimov_vol1_patterns", f"page_{int(page):03d}.jpg")
        if not os.path.exists(p): return JSONResponse({"error": "нет скана"}, status_code=404)
        return FileResponse(p, media_type="image/jpeg")

    @app.get("/api/open/ksheet/{page}.json")
    def api_ksheet(page: int):
        """v12.11: разметка листа Керимова (рамки, таблица, кем размечено)"""
        mp = os.path.join(DATA, "sheets", f"kerimov_vol1_patterns_page_{int(page):03d}_jpg.json")
        if not os.path.exists(mp): return JSONResponse({"error": "нет разметки"}, status_code=404)
        return json.load(open(mp, encoding="utf-8"))

    @app.get("/api/open/comp_eval")
    def api_rn_eval(run: int = 0):
        """замер подсказки типа ковра по соседям по картинке и рисункам Gans-Ruedin (run=1 — пересчитать в фоне)"""
        if run and not _rn["run"]:
            _rn["run"] = True; threading.Thread(target=_rn_build, args=(True,), daemon=True, name="comp-nn-eval").start()
        ev = _rn["eval"]
        if ev is None and os.path.exists(F_RN):
            try: ev = json.load(open(F_RN, encoding="utf-8"))
            except Exception: ev = None
        return {"running": _rn["run"], "error": _rn["err"], "eval": ev, "suggested": len(_rn["sug"]), "built": int(_rn["t"])}

    # ---------------- v11.7: рабочий лист типа ковра (элементы Керимова → фото этого типа) ----------------
    _ty = {"t": 0, "rugs": None, "files": {}}
    _ty_lock = threading.Lock()

    def all_rugs_cached():
        with _ty_lock:
            if _ty["rugs"] is not None and time.time() - _ty["t"] <= 5:
                return _ty["rugs"]
            files = _ty["files"]
            seen = set()
            changed = _ty["rugs"] is None
            for f in os.listdir(D_RUGS):
                if not f.endswith(".json"): continue
                seen.add(f)
                p = os.path.join(D_RUGS, f)
                try:
                    st = os.stat(p); sig = (st.st_mtime_ns, st.st_size)
                except OSError:
                    continue
                c = files.get(f)
                if not c or c[0] != sig:
                    try:
                        with open(p, encoding="utf-8") as fh: r = json.load(fh)
                    except Exception:
                        continue
                    keep = not (r.get("dup_of") or r.get("split_into") or r.get("hidden") or r.get("obj") == "scene")
                    files[f] = (sig, r if keep else None)
                    changed = True
            for f in [x for x in files if x not in seen]:
                files.pop(f, None)
                changed = True
            if changed:
                _ty["rugs"] = {c[1]["id"]: c[1] for c in files.values() if c[1] is not None}
            _ty["t"] = time.time()
            return _ty["rugs"]

    def expected_of(cid):
        figures_by_concept()
        return figcache["exp"].get(cid, [])

    def type_photo(r, exp):
        ids = {e["id"] for e in exp}; mot = {e["motif"]: e["id"] for e in exp if e.get("motif")}
        found, prop = set(), set()
        for m in r.get("marks") or []:
            if m.get("status") == "rejected": continue
            e = m.get("scheme") if m.get("scheme") in ids else mot.get(m.get("motif") or "")
            if not e: continue
            (found if m.get("status") == "confirmed" else prop).add(e)
        wh = [r.get("w") or 0, r.get("h") or 0]
        return {"id": r["id"], "title": r.get("title") or r["id"], "src": (r.get("cat") or {}).get("src", ""), "w": wh[0], "h": wh[1],
                "kerimov": (r.get("cat") or {}).get("src", "").startswith("kerimov"), "found": sorted(found), "prop": sorted(prop - found),
                "n": len(r.get("marks") or []), "obj": obj_guess(r)[0], "school": r.get("school", ""), "museum": r.get("museum", ""), "inv": r.get("inv", "")}

    @app.get("/api/types")
    def api_types():
        """типы ковров (композиции): сколько элементов у Керимова, сколько фото этого типа, сколько элементов уже найдено"""
        figures_by_concept(); A = all_rugs_cached(); by = {}
        for r in A.values():
            c = r.get("composition")
            if c in BYID: by.setdefault(c, []).append(r)
        sug = {}
        for r in A.values():
            if r.get("composition") in BYID: continue
            g = comp_guess_text(r)
            if g: sug[g["id"]] = sug.get(g["id"], 0) + 1
        out = []
        for cid in set(figcache["exp"]) | set(by):
            if cid not in BYID: continue
            exp = figcache["exp"].get(cid, []); rs = by.get(cid, [])
            found = set(); prop = set(); best = 0; ker = 0
            for r in rs:
                tp = type_photo(r, exp); found |= set(tp["found"]); prop |= set(tp["prop"])
                best = max(best, tp["w"] * tp["h"]); ker += tp["kerimov"]
            d = BYID[cid]; v = figcache["vote"].get(cid) or {}
            reg = re.sub(r"[^a-z]", "", fold(d["az"]).replace("j", "c")) in NOT_COMP | {"gebele", "gabala", "kebele", "sirvan", "garabag", "gazah", "gence", "guba", "baki", "mugan", "tebriz"}
            out.append({"id": cid, "az": d["az"], "ru": d["ru"], "school": max(v, key=v.get) if v else "", "el": len(exp), "photos": len(rs), "region": reg,
                        "kerimov": ker, "found": len(found), "prop": len(prop - found), "best": int(best ** 0.5), "sug": sug.get(cid, 0)})
        out.sort(key=lambda t: (t["region"], -(t["el"] > 0 and t["photos"] > 0), -(t["el"] * min(t["photos"], 5)), t["az"]))
        return {"types": out}

    @app.get("/api/types/{cid}")
    def api_type(cid: str):
        if cid not in BYID: return JSONResponse({"error": "нет такого типа"}, 404)
        exp = expected_of(cid); A = all_rugs_cached()
        photos = [type_photo(r, exp) for r in A.values() if r.get("composition") == cid]
        photos.sort(key=lambda p: (-(p["w"] * p["h"]), p["id"]))
        sug = []
        for r in A.values():
            if r.get("composition") in BYID: continue
            g = comp_guess_text(r)
            if g and g["id"] == cid: sug.append({**type_photo(r, exp), "why": g["why"]})
        sug.sort(key=lambda p: -(p["w"] * p["h"]))
        els = []
        for e in exp:
            on = [p["id"] for p in photos if e["id"] in p["found"]]; pr = [p["id"] for p in photos if e["id"] in p["prop"]]
            d = BYID.get(e.get("motif") or "")
            els.append({**e, "az": d["az"] if d else "", "found_on": on, "prop_on": pr})
        d = BYID[cid]; v = figcache["vote"].get(cid) or {}
        return {"id": cid, "az": d["az"], "ru": d["ru"], "school": max(v, key=v.get) if v else "", "elements": els, "photos": photos[:300], "suggested": sug[:120]}

    fexp = {}

    @app.post("/api/rugs/{rid}/find_expected")
    def api_find_expected(rid: str, request: Request, body: dict = Body(default={})):
        """В фоне: найти на фото все элементы Керимова для типа этого ковра (масштаб подбирается сам). Найденное — предложения машины."""
        import rug_match
        r = load(rid); p = img_path(rid)
        if not r or not p: return JSONResponse({"error": "нет такого ковра"}, 404)
        cid = body.get("composition") or r.get("composition")
        if cid not in BYID: return JSONResponse({"error": "сначала укажите тип ковра — по нему берутся элементы Керимова"}, 400)
        st = fexp.get(rid)
        if st and st.get("running"): return st
        exp = expected_of(cid)
        have = {m.get("scheme") for m in r.get("marks") or [] if m.get("scheme")}
        todo = [e for e in exp if e["id"] not in have and (not body.get("only") or e["id"] in body["only"])]
        who = user(request)
        st = fexp[rid] = {"running": True, "done": 0, "total": 1, "stage": "подбираю масштаб", "added": 0, "error": "", "knots": 0}

        def run():
            try:
                a = cv2.imread(p)
                rq = rect_quad(r); rp = rect_path(rid, r) if rq else None; ra = cv2.imread(rp) if rp else None
                if ra is not None:
                    fw, bk = rect_boxmap(_mark_quad(r, rq), rid=rid, r=r)
                    img = ra; H, W = ra.shape[:2]
                else:
                    fw = bk = lambda bx: bx
                    img = a; H, W = a.shape[:2]
                P = {}
                for e in todo:
                    q = cv2.imread(os.path.join(D_OUT, e["id"] + ".png"), cv2.IMREAD_UNCHANGED)
                    if q is not None and q.shape[0] >= 3 and q.shape[1] >= 3: P[e["id"]] = q
                if not P: st.update(stage="у схем этого типа нет картинок (рисунки не закончены в студии)"); return
                sc_raw = scale_of(r, a.shape[1], a.shape[0])
                if ra is not None and sc_raw:
                    ref = sc_raw[2]; rb = fw(ref["box"])
                    rq_ref = cv2.imread(os.path.join(D_OUT, ref["scheme"] + ".png"), cv2.IMREAD_UNCHANGED)
                    if rq_ref is not None:
                        rkh, rkw = rq_ref.shape[:2]
                        if (ref.get("angle") or 0) in (90, 270): rkh, rkw = rkw, rkh
                        knots = rkw / max(1e-5, rb[2])
                    else:
                        knots = (a.shape[1] / sc_raw[0])
                else:
                    knots = (W / sc_raw[0]) if sc_raw else (r.get("knots") or None)
                prog = lambda i, n: st.update(done=i, total=n, stage="подбираю масштаб" if n > 1 and i < n else "ищу элементы")
                st.update(stage="ищу элементы" if knots else "подбираю масштаб по всем элементам")
                st["stage"] = "в очереди" if heavy_q["run"] else st["stage"]
                excl = [fw(bx) for bx in marks_boxes(load(rid) or r)]
                knots, res = heavy(lambda: rug_match.find_schemes_auto(img, P, knots=knots, exclude=excl, progress=prog), "элементы Керимова")
                st["knots"] = int(knots); now = int(time.time()); added = 0
                with _lock:
                    t = load(rid)
                    if not t: return
                    t["knots"] = int(knots)
                    byid = {e["id"]: e for e in exp}
                    for sid, cs in res.items():
                        cs = [c for c in cs if c.get("z", 0) >= 6]
                        if not cs: continue
                        e = byid[sid]; g = "k" + sid
                        for i, c in enumerate(cs):
                            cbox = bk(c["box"]) if ra is not None else c["box"]
                            if any(MS._iou(cbox, m["box"]) > 0.5 for m in t.get("marks") or []): continue
                            t.setdefault("marks", []).append({"id": f"m{now}{added}k", "box": cbox, "zone": "other", "motif": e.get("motif") if e.get("motif") in BYID else "",
                                "motif_text": "" if e.get("motif") in BYID else (e.get("name") or ""), "scheme": sid, "group": g,
                                "certainty": "sure" if c.get("z", 0) >= 8 else "maybe", "status": "proposed", "note": "", "angle": c["angle"], "flip": c["flip"],
                                "machine": "kerimov", "score": c["score"], "xfer": "", "by": "машина (элементы Керимова) → " + who, "at": now,
                                "confirmed_by": "", "confirmed_at": 0})
                            added += 1
                    t["updated"] = now; save(t)
                st.update(added=added, stage="готово", weak=sorted([[sid, round(cs[0]["z"], 1)] for sid, cs in res.items() if cs and cs[0].get("z", 0) < 6], key=lambda t: -t[1])[:8],
                          missing=len([1 for cs in res.values() if not cs]))
            except Exception as ex:
                st.update(error=str(ex)[:300], stage="ошибка")
            finally:
                st["running"] = False; _ty["t"] = 0
        threading.Thread(target=run, daemon=True).start()
        return st

    @app.get("/api/rugs/{rid}/find_expected")
    def api_find_expected_state(rid: str):
        return fexp.get(rid) or {"running": False, "stage": ""}

    @app.post("/api/rugs_set_comp")
    async def api_rugs_set_comp(request: Request):
        """поставить тип ковра (из рабочего листа: «да, это этот тип»)"""
        b = await request.json(); who = user(request); n = 0
        if b.get("composition") not in BYID: return JSONResponse({"error": "нет такого типа"}, 400)
        with _lock:
            for rid in b.get("ids") or []:
                r = load(rid)
                if not r: continue
                r["composition"] = b["composition"]; r["composition_by"] = who; r["updated"], r["updated_by"] = int(time.time()), who; save(r); n += 1
        _ty["t"] = 0
        return {"ok": True, "n": n}

    @app.post("/api/motif/label")
    async def api_motif_label(request: Request):
        """Человек ответил на находку: ✓ это он (на тот ковёр добавляется подтверждённая рамка) / ✗ не он (только запись в обучающий набор).
        undo — отменить свой ✓ (рамка убирается)."""
        b = await request.json(); who = user(request); rid = b.get("rug") or ""; now = int(time.time())
        try: box = [max(0.0, min(1.0, float(v))) for v in b.get("box")][:4]
        except Exception: return JSONResponse({"error": "нет рамки"}, 400)
        ok = bool(b.get("ok")); mid = ""
        with _lock:
            t = load(rid)
            if not t: return JSONResponse({"error": "нет такого ковра"}, 404)
            if b.get("undo"):
                t["marks"] = [x for x in t.get("marks", []) if x.get("id") != b["undo"]]
            if ok:
                mid = f"m{int(time.time() * 1000)}s"
                motif = b.get("motif") or ""
                nm = {"id": mid, "box": [round(v, 5) for v in box], "zone": b.get("zone") if b.get("zone") in ZONES else "other",
                      "motif": motif if motif in BYID else "", "motif_text": b.get("motif_text") or ("" if motif in BYID else motif),
                      "scheme": b.get("scheme") or "", "group": "g" + mid, "certainty": "sure", "status": "confirmed", "note": "",
                      "angle": 0, "flip": 0, "machine": "motif", "score": round(float(b.get("score") or 0), 3), "xfer": "",
                      "by": "поиск узора → " + who, "at": now, "confirmed_by": who, "confirmed_at": now, "found_from": b.get("q_rug", "")}
                t.setdefault("marks", []).append(nm)
            if ok or b.get("undo"):
                t["updated"], t["updated_by"] = now, who; save(t)
        MS.label_log({"key": b.get("key", ""), "q_rug": b.get("q_rug", ""), "q_mark": b.get("q_mark", ""), "rug": rid, "box": box,
                      "score": b.get("score"), "ok": ok, "undo": b.get("undo", ""), "mark": mid, "who": who,
                      "motif": b.get("motif", ""), "scheme": b.get("scheme", "")})
        return {"ok": True, "mark": mid}

    def _file_key(u):
        """один и тот же файл Wikimedia: страница commons.wikimedia.org/wiki/File:… (у маленькой копии и у оригинала она одна)"""
        u = urllib.parse.unquote(u or "")
        m = re.search(r"commons\.wikimedia\.org/wiki/(?:File|Файл):(.+)$", u, re.I)
        return re.sub(r"[\s_]+", "_", m.group(1)).strip().lower() if m else ""

    def dedupe_files():
        """v11.5: «Wikimedia» (уменьшенная копия ~800 px) и «Wikimedia (оригинал)» — один и тот же файл. Оставляем самый крупный,
        рамки маленькой копии переносим в него (фото то же — доли рамок те же), пустые поля паспорта дополняем, копию скрываем (dup_of)."""
        by = {}
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            r = load(f[:-5])
            if not r: continue
            k = _file_key(r.get("url"))
            if k: by.setdefault(k, []).append(r)
        n = 0
        for k, rs in by.items():
            if len(rs) < 2: continue
            def area(r):
                wh = img_size(r["id"], r) or [r.get("w") or 0, r.get("h") or 0]
                return (wh[0] * wh[1], (r.get("cat") or {}).get("src") == "commons")
            rs.sort(key=area, reverse=True)
            n += merge_dups(rs[0]["id"], [d["id"] for d in rs[1:]], "уменьшенной копии")
        return n

    def merge_dups(keep_id, dup_ids, why="копии", boxmap=None):
        """копии одного и того же снимка → в одну карточку: рамки копий переносятся (снимок тот же — доли рамок те же),
        пустые поля паспорта дополняются, связи «тот же ковёр» объединяются, копия скрывается (dup_of)"""
        n = 0
        with _lock:
            K = load(keep_id); changed = False
            if not K: return 0
            if K.get("dup_of"): K.pop("dup_of"); changed = True
            for did in dup_ids:
                D = load(did)
                if not D or D.get("dup_of") == K["id"] or did == K["id"]: continue
                for m in D.get("marks") or []:
                    if boxmap and did in boxmap:                    # другой кадр того же снимка (обрезан иначе) — рамки переводятся по совмещению
                        b2 = boxmap[did](m["box"])
                        if not b2: continue
                        m = {**m, "box": b2}
                    if not any(max(0, min(m["box"][0] + m["box"][2], x["box"][0] + x["box"][2]) - max(m["box"][0], x["box"][0])) *
                               max(0, min(m["box"][1] + m["box"][3], x["box"][1] + x["box"][3]) - max(m["box"][1], x["box"][1])) > 0.7 * m["box"][2] * m["box"][3]
                               for x in K.get("marks") or []):
                        K.setdefault("marks", []).append({**m, "note": (m.get("note") or "") + (" · " if m.get("note") else "") + f"перенесено с {why} " + D["id"]})
                for f2 in PASS_FIELDS:
                    if not K.get(f2) and D.get(f2): K[f2] = D[f2]
                have = {x.get("id") for x in K.get("same") or []} | {K["id"]}
                for x in D.get("same") or []:
                    if x.get("id") not in have and x.get("id") not in dup_ids: K.setdefault("same", []).append(x)
                for o, v in (D.get("same_ok") or {}).items():
                    if o != K["id"]: K.setdefault("same_ok", {}).setdefault(o, v)
                K["same"] = [x for x in K.get("same") or [] if x.get("id") != did]
                D["dup_of"] = K["id"]; D["updated"] = int(time.time()); save(D); changed = True; n += 1
            if changed: K["updated"] = int(time.time()); save(K)
        return n

    # ---- v11.21: один и тот же СНИМОК в разных размерах (ресайзы Wikimedia, копии музейных фото на Commons) — по «отпечатку» ----
    PH = os.path.join(DATA, "phash.json"); phs = {"running": False, "done": 0, "total": 0, "merged": 0, "groups": 0}

    def _phash(p):
        a = read_small(p, 256)
        if a is None: return None
        g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
        d = cv2.dct(cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA))[:8, :8].ravel()
        bits = d[1:] > np.median(d[1:])
        sat = float(cv2.cvtColor(a, cv2.COLOR_BGR2HSV)[..., 1].mean())            # насыщенность: ч/б скан книги ≈ 0–15
        return "%016x" % int("".join("1" if b else "0" for b in np.r_[False, bits]), 2), round(a.shape[1] / a.shape[0], 4), round(sat, 1)

    _sv = {}

    def _same_shot(a, b):
        """проверка пары: серые 64×64 совпадают почти полностью (корреляция ≥ 0.93)"""
        def v(rid):
            if rid not in _sv:
                im = read_small(img_path(rid), 256)
                x = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() if im is not None else None
                _sv[rid] = None if x is None else (x - x.mean()) / (np.linalg.norm(x - x.mean()) + 1e-6)
            return _sv[rid]
        x, y = v(a), v(b)
        return x is not None and y is not None and float(x @ y) >= 0.93

    def dedupe_phash(dry=False):
        """→ [[keep, dup, dup…]]: снимки с почти одинаковым отпечатком (≤ 6 из 64 бит) и пропорциями — одна фотография.
        Оставляем оригинал: не «Wikimedia» (уменьшенная копия) и фото крупнее; рамки копий переносятся в него."""
        try: cache = json.load(open(PH, encoding="utf-8"))
        except Exception: cache = {}
        R_ = {}
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            r = load(f[:-5])
            if not r or r.get("dup_of") or r.get("split_into"): continue
            p = img_path(r["id"])
            if not p: continue
            mt = int(os.path.getmtime(p)); c = cache.get(r["id"])
            if not c or c[2] != mt or len(c) < 4:
                h = _phash(p)
                if not h: continue
                cache[r["id"]] = c = [h[0], h[1], mt, h[2]]
            R_[r["id"]] = (r, int(c[0], 16), c[1])
        try: json.dump(cache, open(PH, "w", encoding="utf-8"))
        except Exception: pass
        ids = list(R_); H = np.array([R_[i][1] for i in ids], dtype=np.uint64)
        KB = {i: str((R_[i][0].get("cat") or {}).get("src", "")).startswith("kerimov") for i in ids}; AR = np.array([R_[i][2] for i in ids])
        par = list(range(len(ids)))
        def fd(a):
            while par[a] != a: par[a] = par[par[a]]; a = par[a]
            return a
        for i in range(len(ids)):
            x = np.bitwise_xor(H[i + 1:], H[i])
            d = np.array([bin(int(v)).count("1") for v in x]) if len(x) else np.array([])
            for j in np.where((d <= 5) & (np.abs(np.log(AR[i + 1:] / AR[i])) < 0.03))[0]:
                o = ids[i + 1 + int(j)]
                if KB[ids[i]] != KB[o]: continue          # книга (Керимов) и музейное фото — разные снимки, даже если похожи
                if _same_shot(ids[i], o): par[fd(i)] = fd(i + 1 + int(j))
        G = {}
        for i in range(len(ids)): G.setdefault(fd(i), []).append(ids[i])
        groups = []
        for g in G.values():
            if len(g) < 2: continue
            def rank(rid):
                r = R_[rid][0]; wh = img_size(rid, r) or [r.get("w") or 0, r.get("h") or 0]
                return ((r.get("cat") or {}).get("src") != "wikimedia", wh[0] * wh[1], len(r.get("marks") or []))   # оригинал (крупнее), рамки переносятся
            g.sort(key=rank, reverse=True); groups.append(g)
        if not dry:
            for g in groups: phs["merged"] += merge_dups(g[0], g[1:], "копии этого же снимка")
        phs["groups"] = len(groups)
        return groups

    def _phash_bg():
        if phs["running"]: return
        phs.update(running=True, merged=0)
        try:
            gs = heavy(lambda: dedupe_phash(), "одинаковые снимки")
            if phs["merged"]: print("dedupe_phash: копий одного снимка скрыто:", phs["merged"], "групп:", len(gs))
        except Exception as e: print("dedupe_phash:", e)
        finally: phs["running"] = False; _dcl["t"] = 0

    # ---- v11.22: листы книг/журналов: тот же ковёр, вырезанный со страницы дважды (каталог + «разделить фото») ----
    def _page_key(rid):
        m = re.match(r"^(.*?_p\d{3})(?:_|$)", rid) or re.match(r"^(.*?page_\d{3})(?:_|$)", rid)
        return m.group(1) if m else None

    def dedupe_pages():
        """в пределах одной страницы скана: фото, которые совмещаются по точкам (≥ 60, по всему кадру), — один и тот же ковёр;
        остаётся крупное фото (рамки других переводятся по совмещению), остальные скрываются (dup_of)"""
        import rug_match
        pages = {}
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            r = load(f[:-5])
            if not r or r.get("dup_of") or r.get("split_into") or r.get("hidden"): continue
            k = _page_key(r["id"])
            if k and img_path(r["id"]): pages.setdefault(k, []).append(r)
        merged = 0
        for k, rs in pages.items():
            if len(rs) < 2: continue
            im = {r["id"]: read_small(img_path(r["id"]), 1000) for r in rs}
            par = {r["id"]: r["id"] for r in rs}
            def fd(a):
                while par[a] != a: a = par[a]
                return a
            for i in range(len(rs)):
                for j in range(i + 1, len(rs)):
                    a, b = rs[i]["id"], rs[j]["id"]
                    if im[a] is None or im[b] is None or fd(a) == fd(b): continue
                    _, n = rug_match.align(im[a], im[b])
                    if n >= 60: par[fd(a)] = fd(b)
            G = {}
            for r in rs: G.setdefault(fd(r["id"]), []).append(r)
            for g in G.values():
                if len(g) < 2: continue
                # оставляем кадр, где сам ковёр снят крупнее всего (а не лист с полями): пиксели общей части в этом кадре
                def own(c):
                    tot = 0.0; ac = (c.get("w") or 1) * (c.get("h") or 1)
                    for o in g:
                        if o is c: continue
                        H, n = rug_match.align(im[o["id"]], im[c["id"]])
                        bx = rug_match.map_box(H, [0, 0, 1, 1])[0] if H is not None else None
                        tot += ac * (bx[2] * bx[3] if bx else 0)
                    return (tot, len(c.get("marks") or []))
                g.sort(key=own, reverse=True)
                keep = g[0]["id"]; bm = {}
                for d in g[1:]:
                    H, n = rug_match.align(im[d["id"]], im[keep])
                    if H is not None: bm[d["id"]] = (lambda H_: lambda box: rug_match.map_box(H_, box)[0])(H)
                merged += merge_dups(keep, [d["id"] for d in g[1:]], "другого кадра этой же страницы", bm)
        return merged

    # ---- v12.32: Керимов т. I пришёл двумя путями: каталог по страницам скана (kerimov_vol1_pNNN_k, с подписью из книги)
    # и вырезки из листов таблиц (k_tTTT_fFF, «табл. 231, фото 1 (стр. скана 350)»). Это одни и те же фото — склеиваем без человека.
    # Проверка 24.11 на 92 вырезках: у 67 один ковёр каталога на той же странице (±1) совмещается 300–5 100 точками, остальные ≤ 24.
    KT_STATE = {"run": False, "merged": 0, "checked": 0, "nopair": [], "t": 0}

    def dedupe_kt():
        import rug_match
        live = {}
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            rid = f[:-5]
            if not (rid.startswith("k_t") or rid.startswith("kerimov_vol1_p")): continue
            r = load(rid)
            if r and not (r.get("dup_of") or r.get("hidden") or r.get("split_into")) and img_path(rid): live[rid] = r
        byp = {}
        for rid in live:
            m = re.match(r"kerimov_vol1_p(\d+)_", rid)
            if m: byp.setdefault(int(m.group(1)), []).append(rid)
        ims = {}
        def im(rid):
            if rid not in ims: ims[rid] = read_small(img_path(rid), 1000)
            return ims[rid]
        merged, nopair, checked = 0, [], 0
        for rid, r in sorted(live.items()):
            if not rid.startswith("k_t"): continue
            m = re.search(r"скана (\d+)", r.get("title") or "")
            if not m: continue
            pg = int(m.group(1)); checked += 1
            cand = [c for p in (pg, pg - 1, pg + 1) for c in byp.get(p, [])]
            A = im(rid); sc = []
            for c in cand:
                B = im(c)
                if A is None or B is None: continue
                H, n = rug_match.align(A, B); sc.append((int(n), c, H))
            sc.sort(key=lambda x: -x[0])
            sec = sc[1][0] if len(sc) > 1 else 0
            if not sc or sc[0][0] < 300 or sc[0][0] < 5 * max(sec, 10):
                nopair.append({"id": rid, "page": pg, "best": [(n, c) for n, c, _ in sc[:2]]}); continue
            n, keep, H = sc[0]
            bm = {rid: (lambda H_: lambda box: rug_match.map_box(H_, box)[0])(H)} if H is not None else None
            if merge_dups(keep, [rid], "таблицы Керимова", bm):
                merged += 1
                ref = re.search(r"табл\. \d+, фото \d+", r.get("title") or "")
                with _lock:
                    K = load(keep)
                    if K:
                        refs = K.setdefault("book_refs", [])
                        if ref and ref.group(0) not in refs: refs.append(ref.group(0))
                        K.setdefault("merged_from", [])
                        if rid not in K["merged_from"]: K["merged_from"].append(rid)
                        save(K)
        KT_STATE.update(merged=KT_STATE["merged"] + merged, checked=checked, nopair=nopair, t=int(time.time()))
        return merged

    def _kt_bg():
        if KT_STATE["run"]: return
        KT_STATE["run"] = True
        try:
            n = heavy(dedupe_kt, "Керимов: таблицы = каталог")
            if n: print("dedupe_kt: склеено вырезок таблиц с каталогом:", n)
        except Exception as e: print("dedupe_kt:", e)
        finally: KT_STATE["run"] = False

    @app.get("/api/open/kt_dedupe")
    def api_kt_dedupe(run: int = 0):
        if run and not KT_STATE["run"]: threading.Thread(target=_kt_bg, daemon=True).start()
        return KT_STATE

    @app.post("/api/rugs_pages_dedupe")
    def api_rugs_pages_dedupe():
        def run():
            try:
                n = heavy(dedupe_pages, "листы: повторные кадры")
                if n: print("dedupe_pages: скрыто повторных кадров:", n)
            except Exception as e: print("dedupe_pages:", e)
        threading.Thread(target=run, daemon=True).start()
        return {"started": True}

    @app.post("/api/rugs_phash")
    def api_rugs_phash(body: dict = Body(default={})):
        """найти одинаковые снимки: dry=true — только показать группы (не склеивать)"""
        if body.get("dry"): return {"groups": heavy(lambda: dedupe_phash(True), "одинаковые снимки", True)}
        threading.Thread(target=_phash_bg, daemon=True).start()
        return phs

    @app.get("/api/rugs_phash")
    def api_rugs_phash_state(): return phs

    MUSF = [("azcm", ("ковра", "carpet museum", "xalça muzey", "xalca muzey", "azcarpet")), ("tiem", ("тюрк ве ислам", "türk ve islam", "turk ve islam", "turkish and islamic", "tiem")),
            ("hermitage", ("эрмитаж", "hermitage")), ("rem", ("этнограф", "ethnograph")), ("met", ("метрополитен", "metropolitan")),
            ("vam", ("виктори", "victoria and albert", "v&a")), ("orient", ("востока", "oriental art", "museum of oriental")), ("nam", ("искусств", "art museum", "incəsənət"))]

    def mus_family(r):
        src = (r.get("cat") or {}).get("src", "")
        if src == "azcarpetmuseum": return "azcm"
        if src in ("met", "vam"): return src
        t = (r.get("museum") or "").lower()
        return next((k for k, ws in MUSF if any(w in t for w in ws)), "")

    def inv_norm(v):
        v = re.sub(r"[\s\-–—./№]", "", (v or "").upper()).replace("УТ", "UT")
        v = re.sub(r"^(DDK|ДДК)(?=\d)", "", v)                     # v11.48: «DDK 508» (энциклопедия) = «508» (сайт музея)
        return v if re.search(r"\d", v) else ""

    def link_by_inv():
        """v11.7: ковёр из Керимова и фото музея с тем же инвентарным номером того же музея — один и тот же ковёр (двойник «по номеру»).
        v11.48: опорные источники — Керимов и книги-каталоги (src «book:…», напр. энциклопедия с номерами DDK музея ковра);
        связь ставится между записями разных источников."""
        A = {}
        for f in os.listdir(D_RUGS):
            if f.endswith(".json"):
                r = load(f[:-5])
                if r and not r.get("dup_of") and not r.get("split_into"): A[r["id"]] = r
        src = lambda r: (r.get("cat") or {}).get("src", "") or ""
        anchor = lambda r: src(r).startswith("kerimov") or src(r).startswith("book:")
        idx = {}
        for r in A.values():
            k = (mus_family(r), inv_norm(r.get("inv")))
            if k[0] and k[1]: idx.setdefault(k, []).append(r["id"])
        n = 0
        for r in A.values():
            if not anchor(r): continue
            k = (mus_family(r), inv_norm(r.get("inv")))
            for o in idx.get(k, []) if k[0] and k[1] else []:
                if o == r["id"] or src(A[o]) == src(r): continue
                with _lock:
                    for a, b in ((r["id"], o), (o, r["id"])):
                        t = load(a)
                        if not t: continue
                        same = t.setdefault("same", [])
                        x = next((x for x in same if x.get("id") == b), None)
                        if x is None: same.append({"id": b, "score": 999, "inv": True}); n += 1
                        elif not x.get("inv"): x["inv"] = True; x["score"] = max(x.get("score") or 0, 999)
                        else: continue
                        save(t)
        return n

    def _dedupe_bg():
        try:
            k = dedupe_files()
            if k: print("dedupe_files: скрыто уменьшенных копий:", k)
            time.sleep(60); _phash_bg()
            n = heavy(dedupe_pages, "листы: повторные кадры")
            if n: print("dedupe_pages: скрыто повторных кадров:", n)
            _kt_bg()
            k = link_by_inv()
            if k: print("link_by_inv: связано по инв. номеру:", k)
        except Exception as e: print("dedupe_files:", e)

    threading.Thread(target=_dedupe_bg, daemon=True).start()

    # ---- v11.6: машинная проверка «один и тот же ковёр» — совмещение фото пары по точкам (SIFT + гомография) ----
    # Одинаковые ковры (тот же узор, те же ошибки ткача) дают десятки–сотни совпавших точек; разные ковры одного типа — единицы.
    dchk = {"running": False, "done": 0, "total": 0, "stage": "", "error": "", "last": ""}

    CHK_VER = 2       # v11.18: совпавшие точки должны покрывать кадр, а не только цветовую шкалу / линейку музейного фото

    def dup_pairs(only_new=True):
        out = []; seen = set()
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            r = load(f[:-5])
            if not r or r.get("dup_of") or r.get("split_into"): continue
            for x in r.get("same") or []:
                o = x.get("id"); k = tuple(sorted((r["id"], o)))
                if not o or k in seen: continue
                seen.add(k)
                if only_new and ((r.get("same_chk") or {}).get(o) or {}).get("ver", 1) >= CHK_VER: continue   # v11.18: проверенные старым способом — перепроверить
                out.append(k)
        return out

    def dup_check_run(only_new=True, on_done=None):
        import rug_match
        if dchk["running"]: return False
        P = dup_pairs(only_new)
        dchk.update(running=True, done=0, total=len(P), stage="совмещаю фото пар", error="")

        def run():
            bad = 0; revoked = 0
            try:
                for a, b in P:
                    pa, pb = img_path(a), img_path(b)
                    A, B = (cv2.imread(pa) if pa else None), (cv2.imread(pb) if pb else None)
                    n = 0
                    if A is not None and B is not None:
                        try: _, n = heavy(lambda: rug_match.align(A, B), "проверка склеек")
                        except Exception: n = 0
                    del A, B; time.sleep(0.05)
                    v = "same" if n >= 60 else ("maybe" if n >= 20 else "diff")
                    bad += v == "diff"
                    with _lock:
                        for x, y in ((a, b), (b, a)):
                            r = load(x)
                            if r:
                                old = (r.get("same_chk") or {}).get(y) or {}
                                r.setdefault("same_chk", {})[y] = {"inl": int(n), "v": v, "at": int(time.time()), "ver": CHK_VER}
                                ok = (r.get("same_ok") or {}).get(y)
                                # «✓ тот же», поставленное, когда старая проверка говорила «точно тот же» (шкала/линейка MET), а новая говорит «разные», —
                                # снимаем; запись сохраняется в same_ok_revoked (можно вернуть), паспортные поля, взятые у этого «двойника», убираем
                                if v == "diff" and ok and ok.get("ok") and (old.get("v") == "same" or str(ok.get("by") or "").startswith("машина")):
                                    r.setdefault("same_ok_revoked", {})[y] = {**ok, "revoked_at": int(time.time())}; r["same_ok"].pop(y, None)
                                    for k, src in list((r.get("from_twin") or {}).items()):
                                        if src == y: r.pop(k, None); r["from_twin"].pop(k, None)
                                    revoked += 1
                                save(r)
                    dchk["done"] += 1; _dcl["t"] = 0
                dchk["last"] = f"проверено пар: {len(P)}, похоже, разные ковры: {bad}" + (f"; снято ошибочных «тот же»: {revoked // 2}" if revoked else "")
                if on_done: on_done(dchk["last"])
            except Exception as e:
                dchk["error"] = str(e)[:300]
            finally:
                dchk.update(running=False, stage="")
        threading.Thread(target=run, daemon=True).start()
        return True

    app.state.dup_check_run = dup_check_run; app.state.dup_pairs = dup_pairs

    # ---- v11.86: двойники быстрее (twins.py): кандидаты из разных источников → совмещение → авторешение по порогу с ответов людей → цепочки ----
    F_TW = os.path.join(DATA, "twin_pairs.json"); F_TWS = os.path.join(DATA, "twin_state.json")
    twins.MIN_SAME = int(os.environ.get("CPS_TW_MIN_SAME") or twins.MIN_SAME)     # тесты: на паре синтетических ковров
    twr = {"running": False, "done": 0, "total": 0, "t": 0, "err": "", "stage": ""}
    _twc = {"m": 0, "v": {}}

    def tw_load():
        try: m = os.path.getmtime(F_TW)
        except OSError: return {}
        if _twc["m"] != m:
            try:
                with open(F_TW, encoding="utf-8") as f: _twc["v"] = json.load(f)
            except (OSError, ValueError): _twc["v"] = {}
            _twc["m"] = m
        return _twc["v"]

    def tw_save(P):
        tmp = F_TW + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f: json.dump(P, f)
        os.replace(tmp, F_TW); _twc["m"] = 0

    def tw_state():
        try:
            with open(F_TWS, encoding="utf-8") as f: return json.load(f)
        except (OSError, ValueError): return {}

    def tw_nn():
        """соседи по отпечатку всего фото (Colab twin_embed_colab.py): DATA/twin_nn_v1.json, иначе models/twin_nn_v1.json → (nn, порог).
        v12.25: сначала models/twin_nn_v2.json — DINOv3-B по выпрямленному ковру (ночь 23–24.11: настоящий двойник среди 8 ближайших
        у 77 % против 63 % у прежнего DINOv2 по всему фото). На проверку совмещением берём только 3 ближайших с сходством ≥ 0,85
        и остальных до 8 с ≥ 0,90 — иначе пар 30 тысяч."""
        try:
            pv = os.path.join(DATA, "twin_nn_v2.json")                         # v12.29: свежие соседи с сервера (новые ковры тоже), иначе ночные 24.11
            j = json.load(open(pv if os.path.exists(pv) else os.path.join(HERE, "models", "twin_nn_v2.json"), encoding="utf-8")); out = {}
            for a, lst in (j.get("nn") or {}).items():
                keep = [[o, s] for k, (o, s) in enumerate(lst[:8]) if (k < 3 and s >= 0.85) or s >= 0.90]
                if keep: out[a] = keep
            return out, 0.90
        except (OSError, ValueError): pass
        for p in (os.path.join(DATA, "twin_nn_v1.json"), os.path.join(HERE, "models", "twin_nn_v1.json")):
            try:
                with open(p, encoding="utf-8") as f: j = json.load(f)
                return j.get("nn") or {}, float(j.get("thr") or 1.0)
            except (OSError, ValueError): continue
        return {}, 1.0

    def tw_alive(r):
        return bool(r) and not (r.get("dup_of") or r.get("hidden") or r.get("split_into") or r.get("multi")) and obj_guess(r)[0] == "carpet" \
            and r.get("frame") not in ("not_rug",)

    def tw_measure(a, b, ra, rb):
        import rug_match
        pa, pb = img_path(a), img_path(b)
        A, B = (cv2.imread(pa) if pa else None), (cv2.imread(pb) if pb else None)
        if A is None or B is None: return None
        try: H, n = heavy(lambda: rug_match.align(A, B), "двойники")
        except Exception: return {"n": 0, "cov": 0.0}
        qa, qb = ((ra.get("layout") or {}).get("quad") or None), ((rb.get("layout") or {}).get("quad") or None)
        return {"n": int(n), "cov": round(rug_match.quad_iou(H, qa, qb), 3)}

    TW_BULK_AT = {1795293048}

    def tw_rows(R, P):
        """ответы людей с измерениями — для порога"""
        rows = []
        for k, v in P.items():
            if "n" not in v: continue
            a, b = k.split("~", 1)
            if a not in R or b not in R: continue
            d = (R[a].get("same_ok") or {}).get(b)
            # v12.29: отметки пачкой (выбор многих ковров в студии) — не ответ по паре: пачка 21.11 (3 389 «разные», среди них одинаковые фото)
            # убрала порог совсем (thr=None, машина перестала ставить «тот же»). Без неё порог снова находится: 40 точек / перекрытие 0,7, 45 «тот же», 0 «разные»
            if d is not None and (d.get("bulk") or d.get("at") in TW_BULK_AT): continue
            if d is not None and twins.human(d): rows.append((v["n"], v.get("cov", 0), twins.decided(R[a], b), k))
        return rows

    def tw_apply(R, P, thr):
        """над порогом: ставим «тот же» (кроме контрольных); затем цепочки. → (поставлено, цепочкой same, цепочкой diff, противоречий, больших групп)"""
        n_auto = 0
        if thr:
            for k, v in P.items():
                a, b = k.split("~", 1)
                if a not in R or b not in R or twins.decided(R[a], b) is not None or not twins.over(v, thr): continue
                br = R[a].get("composition"), R[b].get("composition")
                if br[0] in BYID and br[1] in BYID and br[0] != br[1]: continue
                if twins.is_ctl(k): v["ctl"] = 1; continue
                same_set(a, b, True, False, f"машина: {v['n']} общих точек, перекрытие {v.get('cov', 0):.2f} (порог {thr['n']} / {thr['cov']})")
                v["auto"] = int(time.time()); n_auto += 1
                R[a], R[b] = load(a) or R[a], load(b) or R[b]
        ns, nd, cf, big = twins.closure(R)
        for a, b, g in ns:
            same_set(a, b, True, False, "по цепочке: " + " = ".join(g[:6]) + (" …" if len(g) > 6 else ""))
        for a, b, why in nd:
            same_set(a, b, False, False, f"по цепочке: {why[0]} ≠ {why[1]}")
        return n_auto, len(ns), len(nd), len(cf), len(big)

    def twins_run(only_new=True):
        if twr["running"]: return False
        twr.update(running=True, done=0, total=0, err="", stage="ищу кандидатов")

        def run():
            try:
                R = {}
                for f in os.listdir(D_RUGS):
                    if f.endswith(".json"):
                        r = load(f[:-5])
                        if tw_alive(r): R[r["id"]] = r
                P = tw_load(); P = {k: dict(v) for k, v in P.items()}
                nn, nthr = tw_nn(); C = twins.candidates(R, nn, lambda r: True, nthr)
                todo = []
                for k, why in C.items():
                    v = P.setdefault(k, {}); v["why"] = sorted(set(v.get("why") or []) | why)
                    if "n" not in v or v.get("ver") != twins.VER or not only_new: todo.append(k)
                def prio(k):                                                    # v11.87: сначала то, что пойдёт в /m (номер, каталог, размер), затем ответы людей (порог), затем соседи
                    w = P[k]["why"]; return (0 if ("inv" in w or "catalog" in w) else 1 if "size" in w else 2 if "calib" in w else 3, k)
                todo.sort(key=prio); twr.update(total=len(todo), stage="совмещаю фото пар")
                for i, k in enumerate(todo):
                    a, b = k.split("~", 1)
                    m = tw_measure(a, b, R[a], R[b])
                    if m is None: P[k].update(n=0, cov=0.0, noimg=1)
                    else: P[k].update(m); P[k].pop("noimg", None)
                    P[k].update(ver=twins.VER, t=int(time.time())); twr["done"] = i + 1
                    if (i + 1) % 25 == 0: tw_save(P)
                    time.sleep(0.02)
                twr["stage"] = "порог и цепочки"
                rk = tw_rows(R, P); rows = [x[:3] for x in rk]; thr = twins.calibrate(rows)
                n_auto, n_cs, n_cd, n_cf, n_big = tw_apply(R, P, thr)
                tw_save(P)
                st = {"t": int(time.time()), "thr": thr, "rows": len(rows), "rows_same": sum(1 for *_, x in rows if x == "same"), "pairs": len(P),
                      "auto": n_auto, "chain_same": n_cs, "chain_diff": n_cd, "conflicts": n_cf, "big_groups": n_big, "nn": bool(nn),
                      "suspects": twins.suspects([(k, n, c, x) for n, c, x, k in rk])}
                with open(F_TWS, "w", encoding="utf-8") as f: json.dump(st, f, ensure_ascii=False)
                twr["t"] = st["t"]
                try:
                    import events
                    events.add("Двойники: " + (f"поставлено машиной {n_auto}" if thr else "порог авторешения пока не найден") +
                               f", по цепочке {n_cs + n_cd}", f"проверено пар {len(todo)}; порог: " + (f"≥{thr['n']} точек и перекрытие ≥{thr['cov']} (над ним {thr['same']} подтверждённых, «разные» — {thr['bad']})" if thr else
                               f"на {len(rows)} ответах нет порога, где ошибок ≤1 % и подтверждённых ≥{twins.MIN_SAME}") + (f"; противоречий в цепочках: {n_cf}" if n_cf else ""),
                               link={"to": "rugs-dup"})
                except Exception: pass
            except Exception as e:
                twr["err"] = str(e)[:300]; print("twins:", e)
            finally: twr.update(running=False, stage=""); _ty["t"] = 0
        threading.Thread(target=run, daemon=True, name="twins").start()
        return True

    def school_refine(force=False):
        """v11.90: один раз уточнить «Губа-Ширван» / «Гянджа-Газах» до школы (Губа, Ширван, Баку, Гянджа, Газах):
        по слову в подписи / месте / заметке, по типу ковра (словарь), по подтверждённому двойнику. Только внутри той же группы; прежнее значение — в school_prev."""
        mark = os.path.join(DATA, "school_refine_v1.done")
        if os.path.exists(mark) and not force: return {"skip": True}
        R = {}
        for f in os.listdir(D_RUGS):
            if f.endswith(".json"):
                r = load(f[:-5])
                if r: R[r["id"]] = r
        st = {"text": 0, "type": 0, "twin": 0, "left": 0}
        def fine_of(r):
            g = r.get("school")
            sc, why = school_fine(r.get("title"), r.get("place"), (r.get("notes") or "")[:300])
            if sc and school_group(sc) == g: return sc, f"уточнено по слову «{why}» в подписи", "text"
            c = comp_school(r.get("composition") or "")
            if c and c != g and school_group(c) == g and c not in COARSE: return c, f"уточнено по типу ковра «{BYID[r['composition']]['az']}»", "type"
            return None
        todo = [r for r in R.values() if r.get("school") in ("guba-shirvan", "ganja-gazakh")]
        got = {}
        for r in todo:
            x = fine_of(r)
            if x: got[r["id"]] = x
        for r in todo:                                                          # двойник уже уточнён (или был точным) → то же
            if r["id"] in got: continue
            fs = {(got[o][0] if o in got else (R.get(o) or {}).get("school")) for o, v in (r.get("same_ok") or {}).items() if v and v.get("ok") and o in R}
            fs = {x for x in fs if x and x not in COARSE and school_group(x) == r["school"]}
            if len(fs) == 1: got[r["id"]] = (next(iter(fs)), "уточнено по двойнику", "twin")
        for rid, (sc, why, k) in got.items():
            with _lock:
                r = load(rid)
                if not r or r.get("school") not in ("guba-shirvan", "ganja-gazakh"): continue
                r["school_prev"] = r["school"]; r["school"] = sc; r["school_by"] = why; save(r)
            st[k] += 1
        st["left"] = len(todo) - len(got)
        open(mark, "w").write(json.dumps(st, ensure_ascii=False)); print("school refine:", st); _ty["t"] = 0
        return st

    def tw_reopen():
        """v11.89: раньше в карточке «двойники» были видны только первые 2 плитки, остальные записывались как «другой ковёр», хотя человек их не видел.
        Один раз: у таких пар снять непоказанный голос «diff» (и решение «разные», если оно держалось только на нём) — пары вернутся в очередь."""
        mark = os.path.join(DATA, "twins_reopen_v1.done")
        if os.path.exists(mark): return
        hid = {}                                                                # (ковёр, другой) → пользователи, у которых плитка была ниже первых двух
        try:
            with open(D_MICRO, encoding="utf-8") as f:
                for ln in f:
                    try: e = json.loads(ln)
                    except Exception: continue
                    if e.get("type") != "tw" or e.get("a") != "done": continue
                    ids = e.get("ids") or []; ok = set(e.get("same") or []) | set(e.get("similar") or [])
                    for o in ids[2:]:
                        if o not in ok: hid.setdefault((e["rid"], o), set()).add(e.get("u"))
        except FileNotFoundError: pass
        n = back = 0; P = None
        for (rid, o), users in hid.items():
            with _lock:
                r = load(rid)
                if not r: continue
                d = (r.get("micro") or {}).get("same", {}).get(o) or {}
                for u in users:
                    if (d.get(u) or {}).get("a") == "diff": d.pop(u); n += 1
                if d or o in (r.get("micro") or {}).get("same", {}): r["micro"]["same"][o] = d
                left = sum(y["w"] for y in d.values() if y["a"] == "diff")
                dec = (r.get("same_ok") or {}).get(o)
                undo = bool(dec) and not dec.get("ok") and not dec.get("similar") and str(dec.get("by") or "").startswith("/m:") and left < 2
                save(r)
            if undo: same_set(rid, o, None, False, ""); back += 1
            k = twins.key(rid, o)
            if P is None: P = {kk: dict(v) for kk, v in tw_load().items()}
            if k in P and P[k].get("ctl_ans") == "diff": P[k].pop("ctl_ans", None)
        if P is not None: tw_save(P)
        open(mark, "w").write(f"{n} голосов, {back} решений\n"); print(f"twins reopen: {n} голосов, {back} решений")
        _ty["t"] = 0

    # ---- v12.00: признаки края фото для модели кадра (frame_edge) — для всех ковров, не зависят от ответов людей
    edge_st = {"running": False, "done": 0, "skip": 0, "t": 0}

    def edge_run(limit=None):
        import frame_edge
        if edge_st["running"]: return edge_st
        edge_st.update(running=True, done=0, skip=0, t=int(time.time()))
        try:
            for f in sorted(os.listdir(D_RUGS)):
                if not f.endswith(".json"): continue
                rid = f[:-5]; r = load(rid)
                if not r: continue
                p = img_path(rid); e = r.get("auto_edge") or {}
                if e.get("v") == frame_edge.VER and (not p or os.path.getmtime(p) <= e.get("t", 0) + 1): continue
                v = frame_edge.features(p) if p else None
                if v is None: edge_st["skip"] += 1; continue
                with _lock:
                    r = load(rid)
                    if r: r["auto_edge"] = {"v": frame_edge.VER, "f": v, "t": int(time.time())}; save(r)
                edge_st["done"] += 1
                if limit and edge_st["done"] >= limit: break
                time.sleep(0.02)
        finally:
            edge_st["running"] = False
        print(f"frame edge: {edge_st['done']} посчитано, {edge_st['skip']} без картинки")
        return edge_st

    @app.post("/api/frame_edge_run")
    def api_frame_edge_run():
        threading.Thread(target=edge_run, daemon=True).start(); return {"ok": True}

    @app.get("/api/frame_edge")
    def api_frame_edge():
        return edge_st

    def _periodic_twins():
        try: __import__("health").gated(comp_cleanup, "comp_cleanup")()
        except Exception as e: print("comp cleanup:", e)
        try: __import__("health").gated(school_refine, "school_refine")()
        except Exception as e: print("school refine:", e)
        try: __import__("health").gated(tw_reopen, "tw_reopen")()
        except Exception as e: print("twins reopen:", e)
        try: __import__("health").gated(edge_run, "edge_run")()
        except Exception as e: print("frame edge:", e)
        time.sleep(600)
        while True:
            try: twins_run()
            except Exception as e: print("twins:", e)
            try: edge_run()
            except Exception as e: print("frame edge:", e)
            time.sleep(6 * 3600)
    if not os.environ.get("CPS_NO_SCHED"): threading.Thread(target=_periodic_twins, daemon=True, name="twins-periodic").start()

    @app.get("/api/twins")
    def api_twins():
        P = tw_load(); st = tw_state()
        meas = [v for v in P.values() if "n" in v]
        return {"state": twr, "last": st, "pairs": len(P), "measured": len(meas),
                "by_why": {w: sum(1 for v in P.values() if w in (v.get("why") or [])) for w in ("catalog", "size", "inv", "nn", "calib")},
                "auto": sum(1 for v in P.values() if v.get("auto")), "ctl": sum(1 for v in P.values() if v.get("ctl")),
                "ctl_answered": [v.get("ctl_ans") for v in P.values() if v.get("ctl") and v.get("ctl_ans")]}

    @app.post("/api/school_refine")
    def api_school_refine():
        """v11.90: уточнить Губа-Ширван / Гянджа-Газах до школы (повторно — тоже можно)"""
        return school_refine(force=True)

    @app.post("/api/twins_run")
    async def api_twins_run(request: Request):
        b = {}
        try: b = await request.json()
        except Exception: pass
        twins_run(only_new=not b.get("all")); return {"state": twr}

    @app.post("/api/corner_refine/upload")
    async def api_corner_refine_upload(request: Request):
        """v11.94: загрузить веса сети углов из Colab: файлы corner_refine_vN.pt и corner_refine_vN.json (multipart, поля pt и meta)"""
        if (getattr(request.state, "role", None) or "admin") not in ("admin", "editor"): return JSONResponse({"error": "только для редактора"}, status_code=403)
        form = await request.form()
        pt, mj = form.get("pt"), form.get("meta")
        if not pt or not mj: return JSONResponse({"error": "нужны оба файла: .pt и .json"}, status_code=400)
        try:
            meta = json.loads((await mj.read()).decode("utf-8"))
            import corner_refine
            info = corner_refine.install(await pt.read(), meta)
        except Exception as e: return JSONResponse({"error": str(e)[:300]}, status_code=400)
        return {"ok": True, "info": info}

    @app.post("/api/twins_nn")
    async def api_twins_nn(request: Request):
        """загрузить соседей по отпечаткам из Colab (twin_nn_v1.json) — затем проход двойников"""
        b = await request.json()
        if not isinstance(b.get("nn"), dict): return JSONResponse({"error": "нужен файл twin_nn_v1.json (поле nn)"}, status_code=400)
        with open(os.path.join(DATA, "twin_nn_v1.json"), "w", encoding="utf-8") as f: json.dump(b, f)
        twins_run(); return {"ok": True, "n": len(b["nn"]), "state": twr}

    # ---- v11.99: карточка /m «школа»: спор источников, «Губа-Ширван / Гянджа-Газах» без уточнения, школа не указана.
    # Один ковёр (группа снимков) — одна карточка на представителе (обложка → азербайджанский источник). Ответ человека — главное значение ковра.
    _schc = {"t": 0, "v": []}
    SCH_FINE = [k for k in SCHOOLS if k and k not in COARSE]

    def _sch_build():
        if time.time() - _schc["t"] < 120: return _schc["v"]
        R = {}
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            r = load(f[:-5])
            if not r or r.get("hidden") or r.get("dup_of") or r.get("split_into") or r.get("frame") in ("multi", "notrug", "part"): continue
            R[r["id"]] = r
        par = {i: i for i in R}
        def fd(i):
            while par[i] != i: par[i] = par[par[i]]; i = par[i]
            return i
        for i, r in R.items():
            for o in same_link(r):
                if o in R: par[fd(i)] = fd(o)
        G = {}
        for i in R: G.setdefault(fd(i), []).append(i)
        out = []
        for ids in G.values():
            rs = [R[i] for i in ids]
            if any(r.get("sch_keep") or r.get("sch_unk") for r in rs): continue
            vals = []
            for r in rs:
                v = r.get("school")
                if not v or (r.get("from_twin") or {}).get("school"): continue
                rank = 0 if by_kind(r.get("school_by")) == "human" else src_rank((r.get("cat") or {}).get("src", ""))
                vals.append((rank, v))
            rep = sorted(rs, key=lambda r: (not r.get("cover"), src_rank((r.get("cat") or {}).get("src", "")), r["id"]))[0]
            comp = next((r.get("composition") for r in rs if r.get("composition") in BYID), "")
            if not vals: kind, opts, pri = "none", SCH_FINE, 3 + 0.1 * src_rank((rep.get("cat") or {}).get("src", "")) - (0.5 if comp else 0)   # проще: тип известен, источник азербайджанский
            else:
                top = min(v[0] for v in vals); tv = sorted({v for k, v in vals if k == top})
                dis = any(not school_compat(a, b) for a in tv for b in tv)
                if dis: kind, opts, pri = "dispute", tv + [x for x in SCH_FINE if x not in tv], top * 0.1
                elif all(v in COARSE for v in tv) and not any(k == 0 and v not in COARSE for k, v in vals):
                    g = tv[0]; kind, opts, pri = "coarse", [x for x in SCH_FINE if school_group(x) == g], 2 - (0.5 if comp else 0)
                else: continue
            out.append({"rid": rep["id"], "kind": kind, "opts": opts, "pri": pri, "cur": rep.get("school", ""), "n": len(ids), "comp": comp,
                        "ids": ids, "vals": sorted(set(vals))})
        out.sort(key=lambda x: (x["pri"], x["rid"]))
        _schc.update(t=time.time(), v=out); return out

    def _sch_queue(me):
        out = []
        for x in _sch_build():
            r = load(x["rid"])
            if not r or me in ((r.get("micro") or {}).get("sch") or {}).get("s", {}): continue
            V = versions(x["rid"], set(x["ids"])).get("school") or {}
            cd = BYID.get(x["comp"]) or {}
            out.append({"type": "sch", "rid": x["rid"], "kind": x["kind"], "cur": x["cur"], "n": x["n"],
                        "opts": [{"v": o, "name": SCHOOLS.get(o, o), "grp": SCHOOL_GROUPS.get(school_group(o), "")} for o in x["opts"]],
                        "keep": SCHOOL_GROUPS.get(x["cur"], "") if x["kind"] == "coarse" else "",
                        "vers": [{"name": i["name"], "src": i["src"], "rank": i["rank"], "how": i["how"], "by": i["by"]} for i in V.get("items", []) if i["rank"] < 9],
                        "comp": ({"az": cd.get("az", ""), "ru": cd.get("ru", ""), "schools": [SCHOOLS.get(z, z) for z in cd.get("schools") or []]} if cd else None),
                        "src": (r.get("cat") or {}).get("src", "")})
            if len(out) >= 40: break
        return out

    _sch_bs_cache = {"t": 0.0, "v": []}
    _sch_t115_clf = {"mt": None, "clf": None}

    def _sch_t115_predict(r, batch_rugs):
        sug = (batch_rugs.get(r["id"]) or {}).get("school_suggest") or r.get("batch_school_suggest") or r.get("school_suggest")
        if isinstance(sug, dict) and (sug.get("probs") or sug.get("top3")):
            return sug
        mp = os.path.join(HERE, "models", "school_struct_v1.json")
        if not os.path.exists(mp):
            return None
        try:
            try:
                from cps import school_struct as _SS
            except ImportError:
                import school_struct as _SS
            mt = os.path.getmtime(mp)
            if _sch_t115_clf["mt"] != mt or _sch_t115_clf["clf"] is None:
                _sch_t115_clf["clf"] = _SS.SchoolStructClassifier.from_dict(json.load(open(mp, encoding="utf-8")))
                _sch_t115_clf["mt"] = mt
            clf = _sch_t115_clf["clf"]
            x = _SS.extract_structural_features(r, image_bgr=None, motif_vocab=clf.motif_vocab, emb=r.get("dinov3_emb"))
            need_dim = len(clf.scaler_mean_) if clf.scaler_mean_ is not None else len(x)
            if len(x) < need_dim:
                x = np.pad(x, (0, need_dim - len(x)))
            elif len(x) > need_dim:
                x = x[:need_dim]
            return clf.predict(x)
        except Exception:
            return None

    def _sch_baku_shirvan_build():
        if time.time() - _sch_bs_cache["t"] < 120:
            return _sch_bs_cache["v"]
        try:
            from cps import latif_next_actions as _LNA
        except ImportError:
            import latif_next_actions as _LNA
        batch_rugs = {}
        bp = os.path.join(DATA, "wave5_batch_suggestions.json")
        if os.path.exists(bp):
            try:
                raw = json.load(open(bp, encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("rugs"), dict):
                    batch_rugs = raw["rugs"]
            except Exception:
                pass
        out = []
        for fn in os.listdir(D_RUGS):
            if not fn.endswith(".json"): continue
            r = load(fn[:-5])
            if not r or r.get("hidden") or r.get("dup_of") or r.get("split_into") or r.get("frame") in ("multi", "notrug", "part"):
                continue
            if r.get("sch_keep") or r.get("sch_unk"):
                continue
            if by_kind(r.get("school_by")) == "human" and r.get("school") in ("baku", "shirvan"):
                continue
            sug = _sch_t115_predict(r, batch_rugs)
            if not sug:
                continue
            probs = dict(sug.get("probs") or {})
            for it in (sug.get("top3") or []):
                if isinstance(it, dict) and it.get("school") and it.get("p") is not None:
                    probs.setdefault(str(it["school"]), float(it["p"]))
            p_b = float(probs.get("baku") or 0.0)
            p_s = float(probs.get("shirvan") or 0.0)
            conflict = r.get("school") in ("baku", "shirvan") and sug.get("school") in ("baku", "shirvan") and sug.get("school") != r.get("school")
            if not (_LNA.is_baku_shirvan_ambiguous(sug) or conflict):
                continue
            margin = abs(p_b - p_s)
            out.append({
                "rid": r["id"],
                "cur": r.get("school", ""),
                "comp": r.get("composition") if r.get("composition") in BYID else "",
                "p_baku": round(p_b, 4),
                "p_shirvan": round(p_s, 4),
                "margin": round(margin, 4),
            })
        out.sort(key=lambda x: (x["margin"], -(x["p_baku"] + x["p_shirvan"]), x["rid"]))
        _sch_bs_cache.update(t=time.time(), v=out)
        return out

    def _sch_baku_shirvan_queue(me, by=None):
        """T-132: прицельная очередь ковров, где T-115 колеблется между `baku` и `shirvan`."""
        out = []
        for x in _sch_baku_shirvan_build():
            if by is not None and x["rid"] not in by:
                continue
            r = load(x["rid"])
            if not r or me in ((r.get("micro") or {}).get("sch") or {}).get("s", {}):
                continue
            V = versions(x["rid"], {x["rid"]}).get("school") or {}
            cd = BYID.get(x["comp"]) or {}
            opts_order = ["baku", "shirvan"] + [o for o in SCH_FINE if o not in ("baku", "shirvan")]
            out.append({
                "type": "sch",
                "rid": x["rid"],
                "kind": "dispute",
                "sch_focus": "baku_shirvan",
                "t115_probs": {"baku": x["p_baku"], "shirvan": x["p_shirvan"]},
                "cur": x["cur"],
                "n": 1,
                "opts": [{"v": o, "name": SCHOOLS.get(o, o), "grp": SCHOOL_GROUPS.get(school_group(o), "")} for o in opts_order],
                "keep": "",
                "vers": [{"name": i["name"], "src": i["src"], "rank": i["rank"], "how": i["how"], "by": i["by"]} for i in V.get("items", []) if i["rank"] < 9],
                "comp": ({"az": cd.get("az", ""), "ru": cd.get("ru", ""), "schools": [SCHOOLS.get(z, z) for z in cd.get("schools") or []]} if cd else None),
                "src": (r.get("cat") or {}).get("src", ""),
            })
            if len(out) >= 40:
                break
        return out

    def _sch_answer(me, role, rid, a, body, rec):
        """a: школа (ключ SCHOOLS) — так; keep — «не уточнить», оставить группу Керимова; unk — по фото не определить; skip — пропустить (без голоса)"""
        if a not in SCHOOLS and a not in ("keep", "unk", "skip") or a == "": return JSONResponse({"error": "ответ?"}, status_code=400)
        now = rec["t"]; w = 0 if a == "skip" else _wt(role); applied = None
        with _lock:
            r = load(rid)
            if not r: return JSONResponse({"error": "нет ковра"}, status_code=404)
            d = r.setdefault("micro", {}).setdefault("sch", {}).setdefault("s", {}); d[me] = {"a": a, "w": w, "t": now}
            tot = lambda v: sum(y["w"] for y in d.values() if y["a"] == v)
            if a in SCHOOLS and tot(a) >= 2:
                who = "/m: " + ", ".join(sorted(u for u, y in d.items() if y["a"] == a))
                if r.get("school") != a: hist_push(r, "school", who, now)
                r["school"] = a; r["school_by"] = who; (r.get("from_twin") or {}).pop("school", None); applied = "school"
            elif a == "keep" and tot("keep") >= 2: r["sch_keep"] = True; applied = "keep"
            elif a == "unk" and tot("unk") >= 2: r["sch_unk"] = True; applied = "unk"
            r["updated"] = now; save(r)
        _mlog(rec); _schc["t"] = 0; _sch_bs_cache["t"] = 0; _dcl["t"] = 0
        return {"ok": True, "applied": applied}

    def _tw_answer(me, role, rid, a, body, rec):
        """v11.86: «двойники ковра»: same — отмеченные плитки (тот же ковёр), diff — остальные показанные; skip — «не знаю» на всю карточку.
        Голоса пишутся туда же, где у прежней карточки пар (r.micro.same), решение — при весе ≥ 2."""
        now = rec["t"]; skip = a == "skip"; w = 0 if skip else _wt(role)
        ids = [os.path.basename(str(x)) for x in body.get("ids") or []]
        yes = {os.path.basename(str(x)) for x in body.get("same") or []}
        sim = {os.path.basename(str(x)) for x in body.get("similar") or []} - yes    # v11.88: ≈ очень похож, но другой ковёр
        if not ids: return JSONResponse({"error": "нет кандидатов"}, status_code=400)
        rec.update(same=sorted(yes), similar=sorted(sim), ids=ids); pairs = []; P = None; ctl = None
        with _lock:
            r = load(rid)
            if not r: return JSONResponse({"error": "нет ковра"}, status_code=404)
            M = r.setdefault("micro", {}).setdefault("same", {})
            for o in ids:
                v = "skip" if skip else ("same" if o in yes else "similar" if o in sim else "diff")
                d = M.setdefault(o, {}); d[me] = {"a": v, "w": w, "t": now}
                got = next((x for x in ("same", "similar", "diff") if sum(y["w"] for y in d.values() if y["a"] == x) >= 2), None)
                if got: pairs.append((o, got, ", ".join(sorted(u for u, y in d.items() if y["a"] == got))))
            r["updated"] = now; save(r)
        if not skip:                                                            # контрольные пары (над порогом, но не поставлены): ответ человека — мерило авторешения
            P0 = tw_load(); hit = [twins.key(rid, o) for o in ids if (P0.get(twins.key(rid, o)) or {}).get("ctl") and not P0[twins.key(rid, o)].get("ctl_ans")]
            if hit:
                P = {k: dict(v) for k, v in P0.items()}
                for k in hit:
                    o = k.split("~", 1)[1] if k.split("~", 1)[0] == rid else k.split("~", 1)[0]
                    P[k]["ctl_ans"] = "same" if o in yes else "similar" if o in sim else "diff"; ctl = (ctl is not False) and o in yes
                tw_save(P)
        for o, v, who in pairs: same_set(rid, o, v == "same", v == "similar", "/m: " + who)
        if pairs: rec["applied"] = ",".join(f"{o}:{v}" for o, v, _ in pairs); _tw_chain_soon()
        if ctl is not None: rec["tw_ctl"] = ctl                                 # здесь проверяется машина, а не человек: в ответ не отдаём
        _mlog(rec); _ty["t"] = 0
        return {"ok": True, "applied": rec.get("applied")}

    _twch = {"due": 0, "run": False}

    def _tw_chain_soon():
        """цепочки после ответов: через 20 с после последнего ответа (одна пачка — один пересчёт)"""
        _twch["due"] = time.time() + 20
        if _twch["run"]: return
        _twch["run"] = True
        def run():
            try:
                while time.time() < _twch["due"]: time.sleep(2)
                R = {}
                for f in os.listdir(D_RUGS):
                    if f.endswith(".json"):
                        r = load(f[:-5])
                        if tw_alive(r): R[r["id"]] = r
                tw_apply(R, tw_load(), None)
            except Exception as e: print("twins chain:", e)
            finally: _twch["run"] = False
        threading.Thread(target=run, daemon=True, name="twins-chain").start()

    def _tw_queue(me, by):
        """карточки «двойники этого ковра»: ковёр + до 8 кандидатов. Кандидаты: пары twin_pairs (точек ≥ 20 или общий номер / размер / группа каталога),
        контрольные (над порогом, не поставлены), старые пары каталога, где машина не уверена, и «новые дубли» по выпрямленным."""
        P = tw_load(); C = {}
        try: TS = json.load(open(os.path.join(HERE, "models", "twin_score_v1.json"), encoding="utf-8")).get("p") or {}   # v12.45: вероятность «тот же» по модели на ответах /m (CV AUC 0,948)
        except (OSError, ValueError): TS = {}

        def add(a, b, ev, force=False):
            x, y = by.get(a), by.get(b)
            if not x or not y or x["dead"] or y["dead"] or (not force and (b in x["sd"] or a in y["sd"])): return
            if me in x["mv"]["same"].get(b, []) or me in y["mv"]["same"].get(a, []): return
            if x["comp"] and y["comp"] and x["comp"] != y["comp"]: return
            if "p" not in ev and twins.key(a, b) in TS: ev = {**ev, "p": TS[twins.key(a, b)]}
            for p, q in ((a, b), (b, a)):
                o = C.setdefault(p, {})
                if q not in o or (ev.get("n") or 0) > (o[q].get("n") or 0): o[q] = ev
        for k, v in P.items():
            if v.get("auto") or "n" not in v: continue
            w = set(v.get("why") or []) - {"calib"}
            if not w: continue
            if v.get("ctl") or v["n"] >= 20 or (w & {"inv", "catalog"}) or ("size" in w and v["n"] >= 8):
                a, b = k.split("~", 1); add(a, b, {"n": v["n"], "cov": v.get("cov", 0), "why": sorted(w), **({"c": 1} if v.get("ctl") else {})})
        # v12.25: перепроверка пачки «разные» (21.11), где фото почти совпадают; и почти одинаковые по DINOv3 (≥ 0,95) — сразу, не дожидаясь совмещения
        try: RC = json.load(open(os.path.join(HERE, "models", "twin_recheck_v1.json"), encoding="utf-8")).get("pairs") or {}
        except (OSError, ValueError): RC = {}
        for k, v in RC.items():
            a, b = k.split("~", 1); x = by.get(a)
            if x and b in x["sd"] and b not in x["sy"]: add(a, b, {"n": v.get("n") or 0, "cov": v.get("cov") or 0, "why": ["recheck"], "re": 1}, force=True)
        for a, lst in tw_nn()[0].items():
            for o, s in lst[:3]:
                if s >= 0.95 and twins.key(a, o) not in P: add(a, o, {"n": 0, "s": s, "why": ["dv3"]})
        for x in by.values():
            for o in x["sm"]:
                ev = x["sev"].get(o) or {}
                add(x["id"], o, {"n": max(ev.get("inl") or 0, ev.get("sc") or 0), "why": ["catalog"]})
        for k, v in rp_load().items():
            if v.get("n", 0) >= RP_MAYBE and v.get("geo", 0) >= RP_GEO and "~" in k:
                a, b = k.split("~", 1); add(a, b, {"n": v["n"], "cov": v.get("geo", 0), "why": ["rect"]})
        out = []; used = set()
        def sc(e):                                                               # v12.45: сначала где модель считает «тот же» вероятнее; нет оценки — по числу точек как раньше
            if e.get("re"): return 1e6
            if e.get("p") is not None: return 1000 * e["p"] + min(e.get("n") or 0, 400) / 400
            return 1000 * min(0.9, max(e.get("n") or 0, 400 * ((e.get("s") or 0) - 0.9) / 0.05 if e.get("s") else 0) / 400)
        for a in sorted(C, key=lambda i: (-max(sc(e) for e in C[i].values()), -len(C[i]), i)):
            items = sorted(((b, e) for b, e in C[a].items() if (a, b) not in used), key=lambda t: -sc(t[1]))[:8]
            if not items: continue
            for b, _ in items: used.add((a, b)); used.add((b, a))
            out.append({"type": "tw", "rid": a, "items": [{"id": b, "title": by[b]["title"], "src": by[b]["src"], "n": e.get("n"), "why": e.get("why"), **({"c": 1} if e.get("c") else {}), **({"re": 1} if e.get("re") else {})}
                                                          for b, e in items], "src": by[a]["src"]})
        return out


    _dcl = {"t": 0, "v": None}

    @app.get("/api/rugs_dupcheck")
    def api_dupcheck_list(fresh: int = 0):
        """группы «один и тот же ковёр» для проверки: пары с машинной оценкой и ответом человека (кэш 15 с — окно опрашивает часто)"""
        if not fresh and _dcl["v"] and time.time() - _dcl["t"] < 15: return {**_dcl["v"], "state": dchk, "queue": heavy_q}
        A = {}
        for f in os.listdir(D_RUGS):
            if f.endswith(".json"):
                r = load(f[:-5])
                if r and not r.get("dup_of") and not r.get("split_into"): A[r["id"]] = r
        pairs = []; seen = set()
        for r in A.values():
            for x in r.get("same") or []:
                o = x.get("id")
                if o not in A: continue
                k = tuple(sorted((r["id"], o)))
                if k in seen: continue
                seen.add(k); ra, rb = A[k[0]], A[k[1]]
                ch = (ra.get("same_chk") or {}).get(k[1]); ok = (ra.get("same_ok") or {}).get(k[1])
                pairs.append({"a": k[0], "b": k[1], "chk": ch, "ok": ok, "score": x.get("score", 0),
                              "ta": ra.get("title") or k[0], "tb": rb.get("title") or k[1], "sa": (ra.get("cat") or {}).get("src", ""), "sb": (rb.get("cat") or {}).get("src", ""),
                              "wa": [ra.get("w") or 0, ra.get("h") or 0], "wb": [rb.get("w") or 0, rb.get("h") or 0]})
        _dcl.update(t=time.time(), v={"pairs": pairs})
        return {"pairs": pairs, "state": dchk, "queue": heavy_q}

    # ---- v11.18: фото из помещений с людьми (выставки, мастерские) — найти по лицам, человек решает, скрыть ли ----
    pplst = {"running": False, "done": 0, "total": 0, "found": 0, "error": ""}
    PPL_VER = 1
    _fd = {"m": None}

    def _faces(p):
        """лица на фото: [[x,y,w,h,score] в долях]. Детектор YuNet (OpenCV), фото уменьшено до 1280 px."""
        if _fd["m"] is None:
            _fd["m"] = cv2.FaceDetectorYN.create(os.path.join(HERE, "models", "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.82, 0.3, 50)
        a = read_small(p, 1280)
        if a is None: return []
        s = min(1.0, 1280.0 / max(a.shape[:2]))
        if s < 1: a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = a.shape[:2]; _fd["m"].setInputSize((w, h))
        _, f = _fd["m"].detect(a)
        out = []
        for r_ in (f if f is not None else []):
            x, y, fw, fh, sc = float(r_[0]), float(r_[1]), float(r_[2]), float(r_[3]), float(r_[-1])
            if fw * fh < 0.00004 * w * h: continue          # крошечные «лица» — узор ковра, а не человек
            out.append([round(x / w, 4), round(y / h, 4), round(fw / w, 4), round(fh / h, 4), round(sc, 3)])
        return out

    def people_run(all_=False):
        if pplst["running"]: return False
        ids = []
        for f in os.listdir(D_RUGS):
            if not f.endswith(".json"): continue
            r = load(f[:-5])
            if not r or r.get("dup_of") or r.get("split_into") or r.get("hidden"): continue
            if not all_ and (r.get("people") or {}).get("ver", 0) >= PPL_VER: continue
            ids.append(r["id"])
        pplst.update(running=True, done=0, total=len(ids), found=0, error="")

        def run():
            try:
                for rid in ids:
                    p = img_path(rid); fs = []
                    if p:
                        try: fs = heavy(lambda: _faces(p), "люди на фото")
                        except Exception as e: pplst["error"] = str(e)[:200]
                    with _lock:
                        r = load(rid)
                        if r: r["people"] = {"n": len(fs), "faces": fs[:12], "ver": PPL_VER, "at": int(time.time())}; save(r)
                    pplst["done"] += 1; pplst["found"] += bool(fs); time.sleep(0.02)
            finally:
                pplst["running"] = False
        threading.Thread(target=run, daemon=True).start()
        return True

    app.state.people_run = people_run
    threading.Thread(target=lambda: (time.sleep(90), __import__("health").gated(people_run, "people")()), daemon=True).start()   # непроверенные фото — в фоне после старта (≈0,1 с на фото)

    @app.get("/api/rugs_people")
    def api_people_state(): return pplst

    @app.post("/api/rugs_people")
    def api_people_run(body: dict = Body(default={})):
        """проверить фото на людей (в фоне): all=true — и уже проверенные"""
        people_run(bool(body.get("all")))
        return pplst

    @app.post("/api/rugs_hide")
    def api_rugs_hide(request: Request, body: dict = Body(default={})):
        """скрыть несколько фото сразу (ids, reason); reason="" — вернуть"""
        why = str(body.get("reason") if body.get("reason") is not None else "на фото люди / помещение")[:200]; n = 0
        with _lock:
            for rid in body.get("ids") or []:
                r = load(rid)
                if not r: continue
                r["hidden"] = why; r["updated"] = int(time.time()); save(r); n += 1
        return {"ok": True, "n": n}

    @app.post("/api/rugs_dupcheck")
    def api_dupcheck_run(body: dict = Body(default={})):
        """запустить машинную проверку (в фоне); all=true — перепроверить и уже проверенные; accept=true — ✓ у всех пар «точно тот же», без ответа человека"""
        if body.get("accept"):
            n = 0; who = "машина (совпало ≥60 точек) → " + (body.get("who") or "")
            with _lock:
                for f in os.listdir(D_RUGS):
                    if not f.endswith(".json"): continue
                    r = load(f[:-5])
                    if not r: continue
                    ch = False
                    for o, c in (r.get("same_chk") or {}).items():
                        if c.get("v") == "same" and o not in (r.get("same_ok") or {}):
                            r.setdefault("same_ok", {})[o] = {"ok": True, "by": who, "at": int(time.time())}; ch = True; n += 1
                    if ch: save(r)
            return {"ok": True, "n": n // 2}
        dup_check_run(only_new=not body.get("all"))
        return dchk

    app.state.invalidate_mission_cache = _invalidate_mission_cache
    app.state._rugs_internals = {
        "load": load,
        "save": save,
        "same_set": same_set,
        "rug_cache": _rug_cache,
        "mcounts": _mcounts,
        "mstats": _mstats,
        "fra_done": _fra_done,
        "micro_tail": _micro_tail,
        "mission_cache": _mission_cache,
        "invalidate_mission_cache": _invalidate_mission_cache,
    }
    threading.Thread(target=repair_parts, daemon=True).start()   # после того как определены img_path и остальное
    try: from . import recon as _recon
    except ImportError: import recon as _recon
    def _recon_rect(rid):                                        # T-157: выпрямление, к которому привязан проект реконструкции
        if not rect_path(rid): return None
        try:
            with open(os.path.join(D_RECT, os.path.basename(rid) + ".q.json"), encoding="utf-8") as f: return json.load(f)
        except (OSError, ValueError): return None
    def _recon_image(rid):                                       # T-158: пиксели того же rect для поиска линий
        p = rect_path(rid)
        return cv2.imread(p) if p else None
    try: from . import recon_schemes as _rs
    except ImportError: import recon_schemes as _rs
    _recon.install(app, DATA, load, _recon_rect, user, _recon_image,
                   _rs.Catalog(D_WORK, os.path.join(HERE, "pixel_schemes_bundle_v2.json")))
    try: from . import studio_extensions as _se
    except ImportError: import studio_extensions as _se
    _se.install_extensions(app, DATA, D_WORK, load_rug=load, d_rugs=D_RUGS, img_path_fn=img_path, rect_path_fn=rect_path)
