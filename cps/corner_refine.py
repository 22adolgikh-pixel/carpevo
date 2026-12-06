# corner_refine.py — уточнение углов ковра сетью, обученной на правках людей в /m (v11.57).
#
# Обучение — tools/colab/corner_refine_colab.py (метки — tools/corners/make_labels.py из резервной копии студии).
# Сеть смотрит на окно фото вокруг угла и говорит, куда его сдвинуть; ступени окна берутся из .json весов (v5: 50 / 30 / 16 / 8 / 4 / 2 %; v4: 24 / 12 / 6 / 3 %).
# Стартовые углы — углы модели по картинке (vlm_quad), иначе find_quad. Все четыре угла приводятся зеркалом к «левому верхнему».
# Веса — DATA или models/corner_refine_v2.pt (запасные — v1), сервер сам качает их с Диска (TorchScript; нужен только torch, он в образе есть ради cnn.py) и corner_refine_v1.json (замеры).
# Нет torch или весов — available() = False, карточки углов работают как раньше.
import json, os, threading
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("CPS_DATA") or os.path.join(HERE, "data")
# веса лежат на Диске (carpet-dna/models, доступ «по ссылке»); сервер скачивает их сам в DATA при первом обращении
# v11.78: v2 (15.11, 610 ковров). Файл v2 на Диске должен быть открыт «по ссылке»; пока его нет — работает v1 (если уже скачан или доступен).
DRIVES = {7: {"pt": "1xdi9V5ji65URj6gsH1mFgEOjIcUAEoJJ", "json": "1lLl22LQ0TtTk5TQgCA51zob5bTh0wtT0"},   # v12.83: v7 (06.12, 1 524 в обучении, 2 019 меток)
          5: {"pt": "1DDCUh-R7_6dC9SR0S3LWRCrmC31_hfPU", "json": "16omxlzwwLLjE0r-4OJTHzG8aAIpiuaRk"},   # v12.01: v5 (21.11, 986 ковров в обучении; окна до 50 %, старт из рамки фото)
          4: {"pt": "1UZClNDLRwGwKIoF4lZTuWd3CAY1gi1RL", "json": "1WNzINrCxPfVEcA7o2TbMKCAdVfKBK1oV"},   # v11.95: v4 (19.11, 886 ковров в обучении, 1 201 метка в наборе)
          3: {"pt": "1Np4KD3-NfaCn6gkGPgminSOlCK3-PefS", "json": "1-kzO7jZoc3W5kdo4o2D5UZQVsJmEvpex"},   # v11.83: v3 (16.11, 610 ковров в обучении)
          2: {"pt": "1WFHexCSUZgnAGKza3Bu-_325-zdXOJQC", "json": "10kmffekFWnX6zqqfg5XnsPi7eFDdd3BH"},
          1: {"pt": "1Rj5r3nPzqGe5qMamkKzyimVkqzj_yW9H", "json": "1-G5e0UXSIz_Ohy2-Z7LwXEnw9BLtl8L1"}}
DRIVE = DRIVES[1]
VERSION = 5          # версия загруженных весов (меняется при загрузке: 2, а если v2 недоступна — 1)


def _path():
    for v in (8, 7, 6, 5, 4, 3, 2, 1):                                                 # v11.94: v4+ — загружаются из студии («Загрузить» → «веса углов»)
        for p in (os.path.join(DATA, f"corner_refine_v{v}.pt"), os.path.join(HERE, "models", f"corner_refine_v{v}.pt")):
            if os.path.exists(p): return p
    return None


def fetch(force=False):
    """скачать веса с Диска в DATA (нужен доступ «по ссылке»): сначала v2, при неудаче v1; после успеха сеть перечитывается"""
    from rugs import drive_fetch
    for v in (5, 4, 3, 2, 1):
        dst = os.path.join(DATA, f"corner_refine_v{v}.pt")
        if os.path.exists(dst) and not force: return True
        try:
            drive_fetch(DRIVES[v]["pt"], dst + ".part"); os.replace(dst + ".part", dst)
            try: drive_fetch(DRIVES[v]["json"], dst[:-3] + ".json")
            except Exception: pass
            _S["tried"] = False; _S["net"] = None; _S["err"] = ""
            return True
        except Exception as e:
            _S["err"] = f"v{v}: " + str(e)[:200]
    return False
FLIP = [(1, 1), (-1, 1), (-1, -1), (1, -1)]      # ЛВ, ПВ, ПН, ЛН
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
_lock = threading.Lock(); _S = {"net": None, "tried": False, "meta": None, "err": ""}


def _load():
    if _S["tried"]: return _S["net"]
    with _lock:
        if _S["tried"]: return _S["net"]
        _S["tried"] = True
        try:
            import torch
            P = _path()
            if (P is None or "_v5" not in P) and fetch(): P = _path()      # v11.95: пока v4 нет на сервере — один раз пробуем скачать с Диска (нужен доступ «по ссылке»)
            if P:
                torch.set_num_threads(2)
                _S["net"] = torch.jit.load(P, map_location="cpu").eval()
                global VERSION; VERSION = int(os.path.basename(P).split("_v")[-1].split(".")[0])
                try: _S["meta"] = json.load(open(P[:-3] + ".json", encoding="utf-8"))
                except (OSError, ValueError): _S["meta"] = {}
        except Exception as e:
            _S["net"] = None; _S["err"] = _S["err"] or str(e)[:200]
    return _S["net"]


def available(): return _load() is not None


def info():
    _load(); m = _S["meta"] or {}
    return {"ok": _S["net"] is not None, **{k: m.get(k) for k in ("ver", "trained", "n_train", "n_test", "test")}} if _S["net"] is not None else {"ok": False, "error": _S["err"]}


def _window(a, cx, cy, half, k, W, mag):
    h, w = a.shape[:2]; hp = half * max(h, w); sx, sy = FLIP[k]
    M = np.array([[sx * 2 * hp / W, 0, cx * w - sx * hp], [0, sy * 2 * hp / W, cy * h - sy * hp]], np.float32)
    return cv2.warpAffine(a, M, (W, W), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=mag)


def refine(img, quad):
    """img — BGR (любой размер), quad — 4 угла в долях кадра (ЛВ, ПВ, ПН, ЛН) → уточнённые 4 угла или None"""
    net = _load()
    if net is None or img is None or not quad or len(quad) != 4: return None
    import torch
    m = _S["meta"] or {}; W = int(m.get("W", 128)); L0 = int(m.get("long", 1024)); mag = tuple(m.get("mag", (255, 0, 255)))
    a = img; k0 = L0 / max(a.shape[:2])
    if k0 < 1: a = cv2.resize(a, None, fx=k0, fy=k0, interpolation=cv2.INTER_AREA)
    h, w = a.shape[:2]; L = max(h, w); q = [[float(x), float(y)] for x, y in quad]
    with torch.no_grad():
        for half in m.get("halves", (0.12, 0.06, 0.03)):
            b = np.stack([((_window(a, q[k][0], q[k][1], half, k, W, mag)[:, :, ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1) for k in range(4)])
            o = net(torch.from_numpy(np.ascontiguousarray(b))).numpy()
            for k in range(4):
                sx, sy = FLIP[k]; d = np.clip(o[k], -1, 1)
                q[k][0] += sx * float(d[0]) * half * L / w; q[k][1] += sy * float(d[1]) * half * L / h
    return [[round(min(1.6, max(-0.6, x)), 5), round(min(1.6, max(-0.6, y)), 5)] for x, y in q]


def install(pt_bytes, meta):
    """v11.94: веса из Colab (corner_refine_vN.pt + .json) загружены из студии → проверить, что сеть грузится и считает, и подключить"""
    import torch, io
    v = int(meta.get("ver") or 0)
    if v < 4: raise ValueError("нужна версия 4 или новее (в .json поле ver)")
    net = torch.jit.load(io.BytesIO(pt_bytes), map_location="cpu").eval()
    W = int(meta.get("W", 128))
    with torch.no_grad(): out = net(torch.zeros(4, 3, W, W))
    if tuple(out.shape) != (4, 2): raise ValueError(f"сеть отвечает не так: {tuple(out.shape)}")
    dst = os.path.join(DATA, f"corner_refine_v{v}.pt")
    open(dst + ".part", "wb").write(pt_bytes); os.replace(dst + ".part", dst)
    json.dump(meta, open(dst[:-3] + ".json", "w", encoding="utf-8"), ensure_ascii=False)
    with _lock: _S["tried"] = False; _S["net"] = None; _S["err"] = ""
    _load(); return info()


# v12.65: согласие при вариантах (TTA) — признак надёжности углов для автоприёма. Фото зеркалится (по ширине, высоте, обоим),
# чуть уменьшается и стартует со сдвинутых углов; если все варианты сходятся в одну точку — сеть уверена.
_PERM = {"h": [1, 0, 3, 2], "v": [3, 2, 1, 0], "hv": [2, 3, 0, 1]}


def _mir(q, f):
    p = _PERM[f]; return [[1 - q[i][0] if "h" in f else q[i][0], 1 - q[i][1] if "v" in f else q[i][1]] for i in p]


def tta(img, quad, jit=0.015):
    """→ {"base": углы, "vars": {имя: углы}, "spread": [по углам, доля меньшей стороны], "smax"} или None"""
    if img is None or not quad or len(quad) != 4: return None
    base = refine(img, quad)
    if not base: return None
    h, w = img.shape[:2]; V = {}
    for f in ("h", "v", "hv"):
        a = img[:, ::-1] if f == "h" else img[::-1] if f == "v" else img[::-1, ::-1]
        r = refine(np.ascontiguousarray(a), _mir(quad, f))
        if r: V[f] = _mir(r, f)                       # та же перестановка и отражение возвращают углы на место
    cx = sum(p[0] for p in quad) / 4; cy = sum(p[1] for p in quad) / 4
    for nm, s in (("in", -1), ("out", 1)):            # старт со сдвинутых углов (внутрь / наружу от центра)
        q = [[x + s * jit * np.sign(x - cx), y + s * jit * np.sign(y - cy)] for x, y in quad]
        r = refine(img, q)
        if r: V[nm] = r
    sm = cv2.resize(img, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA)
    if max(img.shape[:2]) * 0.7 < (_S["meta"] or {}).get("long", 1024):  # уменьшение меняет картинку только если фото меньше 1024/0,7
        r = refine(sm, quad)
        if r: V["small"] = r
    P = lambda q: np.array([[x * w, y * h] for x, y in q], float)
    B = P(base); sides = [np.linalg.norm(B[i] - B[(i + 1) % 4]) for i in range(4)]; sh = max(1.0, min(sides))
    sp = [0.0] * 4
    for q in V.values():
        d = np.linalg.norm(P(q) - B, axis=1) / sh
        sp = [max(a, float(b)) for a, b in zip(sp, d)]
    return {"base": base, "vars": V, "spread": [round(x, 5) for x in sp], "smax": round(max(sp), 5), "short_px": round(sh, 1)}
