# health.py — v11.10: почему сервер падает. Без доступа к логам контейнера студия сама ведёт журнал:
#  • data/health/mem.log — каждые 10 с: память процесса (RSS), свободная память системы, что считается в очереди тяжёлых расчётов;
#  • data/health/faults.log — аварии на уровне C (OpenCV, torch): faulthandler пишет стек упавшего потока;
#  • при старте: если предыдущий запуск закончился не штатно — событие «Сервер перезапускался» с последней строкой mem.log
#    (если память была на пределе — почти наверняка система убила процесс из-за нехватки памяти).
import os, sys, time, threading, json, faulthandler

# v12.18: glibc по умолчанию подстраивает порог mmap вверх и держит освобождённые страницы (журнал 22.11: RSS 6,9 ГБ → 0,4 ГБ после malloc_trim).
# Фиксируем пороги: крупные блоки (≥256 КБ) сразу отдаются системе при освобождении.
try:
    _libc = __import__("ctypes").CDLL("libc.so.6"); _libc.mallopt(-3, 256 * 1024); _libc.mallopt(-1, 256 * 1024)   # M_MMAP_THRESHOLD, M_TRIM_THRESHOLD
except Exception: pass

_cfg = {}


def _rss_mb():
    try:
        with open("/proc/self/status") as f:
            for ln in f:
                if ln.startswith("VmRSS:"): return int(ln.split()[1]) // 1024
    except Exception: pass
    return 0


def _sys_mb():
    if sys.platform == "darwin":
        try:
            import psutil
            vm = psutil.virtual_memory()
            return vm.total >> 20, vm.available >> 20
        except Exception:
            return 0, 0
    try:
        d = {}
        with open("/proc/meminfo") as f:
            for ln in f:
                k, v = ln.split(":", 1); d[k] = int(v.split()[0]) // 1024
        return d.get("MemTotal", 0), d.get("MemAvailable", 0)
    except Exception: return 0, 0


def _cg_limit_mb():
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(p).read().strip()
            if v and v != "max" and int(v) < 1 << 50: return int(v) // (1 << 20)
        except Exception: pass
    return 0


def status():
    tot, av = _sys_mb()
    return {"rss_mb": _rss_mb(), "sys_total_mb": tot, "sys_avail_mb": av, "limit_mb": _cg_limit_mb(), "cpus": os.cpu_count(),
            "up_s": int(time.time() - _cfg.get("t0", time.time())), "last_crash": _cfg.get("last_crash")}


def install(app, data, heavy_q=None, events=None):
    d = os.path.join(data, "health"); os.makedirs(d, exist_ok=True)
    _cfg.update(t0=time.time(), d=d)
    try:
        ff = open(os.path.join(d, "faults.log"), "a"); faulthandler.enable(file=ff, all_threads=True)
    except Exception: pass
    run = os.path.join(d, "running.json"); mem = os.path.join(d, "mem.log")
    # предыдущий запуск не закрылся штатно → было падение
    if os.path.exists(run):
        try: prev = json.load(open(run))
        except Exception: prev = {}
        last = ""
        try:
            with open(mem, "rb") as f:
                f.seek(max(0, os.path.getsize(mem) - 600)); last = f.read().decode("utf-8", "ignore").strip().splitlines()[-1]
        except Exception: pass
        _cfg["last_crash"] = {"started": prev.get("started"), "last": last}
        try:                                                  # v11.14: подробности аварии — в файл, который уходит в бэкап (ветка cps-data) и доступен без доступа к серверу
            tail = open(mem, "rb").read()[-6000:].decode("utf-8", "ignore").strip().splitlines()[-30:] if os.path.exists(mem) else []
            ft = ""
            fp = os.path.join(d, "faults.log")
            if os.path.exists(fp): ft = open(fp, "rb").read()[-3000:].decode("utf-8", "ignore")
            json.dump({"noticed": time.strftime("%Y-%m-%d %H:%M:%S"), "prev": prev, "mem_tail": tail, "faults_tail": ft}, open(os.path.join(d, "crash.json"), "w"), ensure_ascii=False, indent=1)
        except Exception: pass
        if events:
            @app.on_event("startup")
            def _note():           # события подключаются позже — пишем, когда сервер уже поднялся
                try: events.add("Сервер перезапускался (упал)", "последняя запись о памяти перед падением: " + (last or "нет") + ". Если свободной памяти (avail) почти не оставалось — система убила процесс из-за нехватки памяти.", level="warn")
                except Exception: pass
    with open(run, "w", encoding="utf-8") as _f: json.dump({"started": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid()}, _f)

    @app.on_event("shutdown")
    def _bye():
        try: os.remove(run)
        except Exception: pass

    def _stacks():
        """v12.16: где сейчас стоят потоки (последние кадры) — чтобы по скачку памяти увидеть, какая задача её занимает"""
        import traceback
        names = {t_.ident: t_.name for t_ in threading.enumerate()}; out = {}
        for tid, fr in sys._current_frames().items():
            st = traceback.extract_stack(fr)[-6:]
            out[names.get(tid, str(tid))] = [f"{os.path.basename(x.filename)}:{x.lineno} {x.name}" for x in st]
        return out

    def loop():
        while True:
            try:
                tot, av = _sys_mb(); hq = heavy_q or {}
                line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} rss={_rss_mb()}MB avail={av}/{tot}MB limit={_cg_limit_mb()}MB heavy={hq.get("run") or "-"} wait={hq.get("wait", 0)}\n'
                with open(mem, "a") as f: f.write(line)
                r0 = _rss_mb()                                 # v12.16: вернуть системе освобождённую, но удерживаемую аллокатором память
                if r0 >= 1500 and time.time() - _cfg.get("trim_t", 0) > 20:
                    _cfg["trim_t"] = time.time()
                    try:
                        __import__("ctypes").CDLL("libc.so.6").malloc_trim(0); r1 = _rss_mb()
                        with open(mem, "a") as f: f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} malloc_trim: rss {r0}MB -> {r1}MB\n')
                    except Exception: pass
                r = _rss_mb()                                  # новый рекорд памяти (шаг 750 МБ, от 1,5 ГБ) — снимок для разбора
                if r >= 1500 and r >= _cfg.get("peak", 0) + 750:
                    _cfg["peak"] = r
                    try:
                        with open(mem, "rb") as f: f.seek(max(0, os.path.getsize(mem) - 3000)); t = f.read().decode("utf-8", "ignore").strip().splitlines()[-15:]
                        json.dump({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "rss_mb": r, "avail_mb": av, "heavy": hq.get("run") or "", "ui_heavy": hq.get("ui_run") or "", "up_s": int(time.time() - _cfg["t0"]),
                                   "threads": [t_.name for t_ in threading.enumerate()][:40], "mem_tail": t, "stacks": _stacks()}, open(os.path.join(d, "peak.json"), "w"), ensure_ascii=False, indent=1)
                    except Exception: pass
                if os.path.getsize(mem) > 2_000_000:            # хвост 1 МБ
                    with open(mem, "rb") as f: f.seek(-1_000_000, 2); tail = f.read()
                    with open(mem, "wb") as f: f.write(tail)
            except Exception: pass
            time.sleep(10)
    threading.Thread(target=loop, daemon=True).start()

    @app.get("/api/health")
    async def api_health():
        out = status()
        try:
            with open(mem, "rb") as f:
                f.seek(max(0, os.path.getsize(mem) - 3000)); out["mem_tail"] = f.read().decode("utf-8", "ignore").strip().splitlines()[-12:]
        except Exception: out["mem_tail"] = []
        try:
            fp = os.path.join(d, "faults.log")
            with open(fp, "rb") as f:
                f.seek(max(0, os.path.getsize(fp) - 4000)); out["faults_tail"] = f.read().decode("utf-8", "ignore")[-4000:]
        except Exception: out["faults_tail"] = ""
        return out


    @app.get("/api/open/health_log")
    async def api_open_health_log(lines: int = 600):
        """v12.12: журнал памяти и аварий (только чтение, по ключу): последние строки mem.log + faults.log + состояние"""
        out = status(); n = max(10, min(int(lines), 3000))
        try:
            with open(mem, "rb") as f:
                f.seek(max(0, os.path.getsize(mem) - 400000)); out["mem"] = f.read().decode("utf-8", "ignore").splitlines()[-n:]
        except Exception: out["mem"] = []
        try:
            fp = os.path.join(d, "faults.log")
            with open(fp, "rb") as f:
                f.seek(max(0, os.path.getsize(fp) - 8000)); out["faults"] = f.read().decode("utf-8", "ignore")[-8000:]
        except Exception: out["faults"] = ""
        try: out["peak"] = json.load(open(os.path.join(d, "peak.json"), encoding="utf-8"))
        except Exception: out["peak"] = None
        return out


# v12.13: тяжёлые фоновые задачи идут по одной и ждут, пока в системе хватит свободной памяти
# (журнал 22.11: рост до ~6 ГБ при 60 МБ свободных → система убивала процесс, после перезапуска всё повторялось)
_gate_lock = threading.Lock()
GATE_MIN_AVAIL_MB = int(os.environ.get("CPS_GATE_MIN_AVAIL", "3500"))
GATE_WAIT_S = 45 * 60


def memory_low():
    total, available = _sys_mb()
    # An unavailable macOS probe is not evidence of zero free memory.
    # Keep the existing Linux gate even on a failed /proc read.
    if sys.platform == "darwin" and total == 0:
        return False
    return available < GATE_MIN_AVAIL_MB


def gated(fn, name=""):
    """Обёртка тяжёлой задачи: один запуск за раз; перед стартом ждёт, пока MemAvailable ≥ порога (до 45 мин, потом пропуск)"""
    def run(*a, **k):
        t0 = time.time()
        with _gate_lock:
            while memory_low():
                if time.time() - t0 > GATE_WAIT_S: print("gate: пропуск", name or getattr(fn, "__name__", "?"), "— мало памяти"); return None
                time.sleep(20)
            return fn(*a, **k)
    return run
