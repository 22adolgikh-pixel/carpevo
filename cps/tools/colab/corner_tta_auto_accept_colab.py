# corner_tta_auto_accept_colab.py — калибровка порога TTA-согласия corner_refine v5 (>= 98% точности)
# и массовый прогон всех невыпрямленных целых ковров для автовыпрямления (rect).
#
# Только чтение /api/open/... — на боевой сервер ничего не пишет.
# Требует:
#   - env CPS_KEY (read-only ключ наблюдателя)
#   - /content/frame_v2.json (модель кадра v3.1 из cps/models/frame_v2.json)
#
# Выход в /content:
#   - corner_auto_accept_candidates.json (калибровка + все кандидаты с quad, smax, tier)
#   - corner_auto_accept_pass_sheet.jpg (24 случайных ковра из Tier A: raw+quad | rect)
#   - corner_auto_accept_border_sheet.jpg (18 пограничных/отклонённых ковров: raw+quad | rect)
import io
import json
import math
import os
import random
import subprocess
import time
import urllib.parse
import urllib.request
import zipfile
import cv2
import numpy as np
import torch

URL = os.environ.get("CPS_URL", "https://studio.carpets.wiki").rstrip("/")
KEY = os.environ.get("CPS_KEY", "").strip()
if "key=" in KEY:
    KEY = urllib.parse.parse_qs(urllib.parse.urlparse(KEY).query).get("key", [""])[0] or KEY.split("key=")[-1]
assert KEY, "задайте CPS_KEY"

N_CAL = int(os.environ.get("CTTA_CAL_N", "400"))
P_WHOLE_MIN = float(os.environ.get("CTTA_P_WHOLE", "0.90"))
OUT = "/content"
T0 = time.time()

# Веса corner_refine v5 (публичные ссылки из cps/corner_refine.py)
V5_PT_ID = "1DDCUh-R7_6dC9SR0S3LWRCrmC31_hfPU"
V5_JSON_ID = "16omxlzwwLLjE0r-4OJTHzG8aAIpiuaRk"
PT_PATH = "/content/corner_refine_v5.pt"
META_PATH = "/content/corner_refine_v5.json"

FLIP = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
PERM = {"h": [1, 0, 3, 2], "v": [3, 2, 1, 0], "hv": [2, 3, 0, 1]}
RECT_OK = ("confirmed", "accepted", "edited")


def log(*a):
    print("[%4.0fs]" % (time.time() - T0), *a, flush=True)


def api_get(path, timeout=600):
    sep = "&" if "?" in path else "?"
    url = f"{URL}{path}{sep}key={urllib.parse.quote(KEY)}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


# ---------- 1. Скачиваем веса corner_refine v5 ----------
if not (os.path.exists(PT_PATH) and os.path.exists(META_PATH)):
    log("качаю веса corner_refine v5 с Google Drive…")
    subprocess.run(["pip", "-q", "install", "gdown"], check=True)
    import gdown
    if not os.path.exists(PT_PATH):
        gdown.download(id=V5_PT_ID, output=PT_PATH, quiet=False)
    if not os.path.exists(META_PATH):
        gdown.download(id=V5_JSON_ID, output=META_PATH, quiet=False)

META = json.load(open(META_PATH, encoding="utf-8"))
W_NET = int(META.get("W", 128))
L0 = int(META.get("long", 1024))
MAG = tuple(META.get("mag", (255, 0, 255)))
HALVES = tuple(META.get("halves", (0.50, 0.30, 0.16, 0.08, 0.04, 0.02)))

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NET = torch.jit.load(PT_PATH, map_location=DEV).eval()
try:
    with torch.inference_mode():
        _ = NET(torch.zeros(4, 3, W_NET, W_NET, device=DEV))
except Exception as e:
    log("CUDA TorchScript fallback -> cpu:", str(e)[:120])
    DEV = "cpu"
    NET = torch.jit.load(PT_PATH, map_location="cpu").eval()
log(f"corner_refine v{META.get('ver', 5)} загружен на {DEV}; W={W_NET}, L0={L0}, halves={HALVES}")


def _window(a, cx, cy, half, k):
    h, w = a.shape[:2]
    hp = half * max(h, w)
    sx, sy = FLIP[k]
    M = np.array([[sx * 2 * hp / W_NET, 0, cx * w - sx * hp], [0, sy * 2 * hp / W_NET, cy * h - sy * hp]], np.float32)
    return cv2.warpAffine(a, M, (W_NET, W_NET), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=MAG)


def _mir(q, f):
    p = PERM[f]
    return [[1.0 - q[i][0] if "h" in f else q[i][0], 1.0 - q[i][1] if "v" in f else q[i][1]] for i in p]


def _prep_img(img):
    k0 = L0 / max(img.shape[:2])
    return cv2.resize(img, None, fx=k0, fy=k0, interpolation=cv2.INTER_AREA) if k0 < 1 else img


def tta_batched(img, quad, jit=0.015):
    """Точный аналог cps/corner_refine.py:tta(), но все 6-7 TTA-вариантов считаются одним батчем на каждом шаге half."""
    if img is None or not quad or len(quad) != 4:
        return None
    h0, w0 = img.shape[:2]
    a_base = _prep_img(img)
    variants = [("base", a_base, [[float(x), float(y)] for x, y in quad])]
    for f in ("h", "v", "hv"):
        a = a_base[:, ::-1] if f == "h" else a_base[::-1] if f == "v" else a_base[::-1, ::-1]
        variants.append((f, np.ascontiguousarray(a), _mir(quad, f)))
    cx = sum(p[0] for p in quad) / 4.0
    cy = sum(p[1] for p in quad) / 4.0
    for nm, s in (("in", -1.0), ("out", 1.0)):
        q = [[float(x + s * jit * np.sign(x - cx)), float(y + s * jit * np.sign(y - cy))] for x, y in quad]
        variants.append((nm, a_base, q))
    if max(h0, w0) * 0.7 < L0:
        sm = cv2.resize(img, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA)
        variants.append(("small", _prep_img(sm), [[float(x), float(y)] for x, y in quad]))

    qs = [v[2] for v in variants]
    imgs_v = [v[1] for v in variants]

    with torch.inference_mode():
        for half in HALVES:
            crops = []
            for a, q in zip(imgs_v, qs):
                for k in range(4):
                    c = _window(a, q[k][0], q[k][1], half, k)[:, :, ::-1].astype(np.float32) / 255.0
                    crops.append(((c - MEAN) / STD).transpose(2, 0, 1))
            batch = torch.from_numpy(np.ascontiguousarray(np.stack(crops))).to(DEV)
            out = NET(batch).float().cpu().numpy().reshape(len(variants), 4, 2)
            for vi, (a, q) in enumerate(zip(imgs_v, qs)):
                h, w = a.shape[:2]
                L = max(h, w)
                for k in range(4):
                    sx, sy = FLIP[k]
                    d = np.clip(out[vi, k], -1.0, 1.0)
                    q[k][0] += sx * float(d[0]) * half * L / w
                    q[k][1] += sy * float(d[1]) * half * L / h

    def clamp_q(q):
        return [[round(min(1.6, max(-0.6, x)), 5), round(min(1.6, max(-0.6, y)), 5)] for x, y in q]

    base = clamp_q(qs[0])
    V = {}
    for (nm, _, _), q in zip(variants[1:], qs[1:]):
        qc = clamp_q(q)
        V[nm] = _mir(qc, nm) if nm in ("h", "v", "hv") else qc

    P = lambda q: np.array([[x * w0, y * h0] for x, y in q], np.float64)
    B = P(base)
    sides = [np.linalg.norm(B[i] - B[(i + 1) % 4]) for i in range(4)]
    sh = max(1.0, min(sides))
    sp = [0.0] * 4
    for q in V.values():
        d = np.linalg.norm(P(q) - B, axis=1) / sh
        sp = [max(a, float(b)) for a, b in zip(sp, d)]
    return {"base": base, "spread": [round(x, 5) for x in sp], "smax": round(max(sp), 5), "short_px": round(sh, 1), "nv": len(V)}


def quad_sanity(q, h, w):
    """Геометрическая проверка адекватности четырёхугольника."""
    pts = np.array([[p[0] * w, p[1] * h] for p in q], np.float64)
    # 1. Выпуклость и правильный порядок (по часовой стрелке в экранных координатах: cross > 0)
    cross = []
    for i in range(4):
        v1 = pts[(i + 1) % 4] - pts[i]
        v2 = pts[(i + 2) % 4] - pts[(i + 1) % 4]
        cross.append(v1[0] * v2[1] - v1[1] * v2[0])
    if not (all(c > 0 for c in cross) or all(c < 0 for c in cross)):
        return False, "non_convex"
    # 2. Площадь относительно кадра
    area = 0.5 * abs(sum(q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1] for i in range(4)))
    if area < 0.12:
        return False, f"tiny_area_{area:.2f}"
    # 3. Углы не слишком далеко за кадром
    if any(p[0] < -0.15 or p[0] > 1.15 or p[1] < -0.15 or p[1] > 1.15 for p in q):
        return False, "out_of_frame"
    # 4. Углы не вырождены (внутренние углы 45..135 deg)
    for i in range(4):
        a = pts[(i - 1) % 4] - pts[i]
        b = pts[(i + 1) % 4] - pts[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 20 or nb < 20:
            return False, "short_side"
        cos_t = np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)
        ang = math.degrees(math.acos(cos_t))
        if ang < 40 or ang > 140:
            return False, f"bad_angle_{ang:.0f}"
    return True, "ok"


def rectify_preview(img, q, side=420):
    h, w = img.shape[:2]
    src = np.array([[p[0] * w, p[1] * h] for p in q], np.float32)
    w_top = np.linalg.norm(src[1] - src[0])
    w_bot = np.linalg.norm(src[2] - src[3])
    h_lft = np.linalg.norm(src[3] - src[0])
    h_rgt = np.linalg.norm(src[2] - src[1])
    W = max(10.0, 0.5 * (w_top + w_bot))
    H = max(10.0, 0.5 * (h_lft + h_rgt))
    # Портретная ориентация если шире более чем на 5%
    if W > 1.05 * H:
        src = np.roll(src, 1, axis=0)
        W, H = H, W
    sc = side / max(W, H)
    dw, dh = max(16, int(round(W * sc))), max(16, int(round(H * sc)))
    dst = np.array([[0, 0], [dw, 0], [dw, dh], [0, dh]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (dw, dh), flags=cv2.INTER_AREA)


# ---------- 2. Загружаем карточки и предсказания кадра frame_v2.json ----------
F2 = json.load(open("/content/frame_v2.json", encoding="utf-8"))
F2_P = F2.get("p") or {}
F2_AUTO_P = float(F2.get("auto_p", 0.965))
log(f"frame_v2.json загружен: {len(F2_P)} ковров, auto_p={F2_AUTO_P}")

log("качаю cards.zip?live=1 …")
zb = api_get("/api/open/cards.zip?live=1", timeout=600)
Z = zipfile.ZipFile(io.BytesIO(zb))
RUGS = {}
for nm in Z.namelist():
    if nm.startswith("rugs/") and nm.endswith(".json"):
        r = json.loads(Z.read(nm))
        if not (r.get("hidden") or r.get("dup_of") or r.get("split_into")):
            RUGS[r["id"]] = r
log("живых карточек:", len(RUGS))


def start_quad(r):
    a = r.get("auto") or {}
    q = (a.get("vlm_quad") or {}).get("quad") or a.get("quad")
    if q and len(q) == 4:
        return q, ("vlm" if (a.get("vlm_quad") or {}).get("quad") else "auto")
    # Старт от рамки фото (v5 обучена с окнами до 50% со стартом из рамки фото)
    return [[0.06, 0.06], [0.94, 0.06], [0.94, 0.94], [0.06, 0.94]], "frame"


# Калибровочный набор: подтверждённые людьми углы (quad_status == 'confirmed')
cal_ids = []
for rid, r in RUGS.items():
    L = r.get("layout") or {}
    a = r.get("auto") or {}
    if L.get("quad_status") == "confirmed" and L.get("quad") and len(L["quad"]) == 4 and ((a.get("vlm_quad") or {}).get("quad") or a.get("quad")):
        cal_ids.append(rid)
cal_ids.sort()
random.Random(12).shuffle(cal_ids)
cal_ids = cal_ids[:N_CAL] if N_CAL > 0 else cal_ids
log(f"Калибровка: {len(cal_ids)} случайных ковров с подтверждёнными углами")

# Кандидаты без подтверждённых углов:
# 1) frame == 'whole' (подтверждён человеком)
# 2) frame == 'none' и frame_v2 p_whole >= P_WHOLE_MIN (отдельно помечаем >= 0.965)
cand_ids = []
cand_meta = {}
for rid, r in sorted(RUGS.items()):
    L = r.get("layout") or {}
    qs = L.get("quad_status") or "none"
    if qs in RECT_OK:
        continue
    fr = r.get("frame") or "none"
    p_vec = F2_P.get(rid)
    p_whole = float(p_vec[0]) if p_vec else 0.0
    if fr == "whole":
        src_fr = "human_whole"
    elif fr == "none" and p_whole >= F2_AUTO_P:
        src_fr = "auto_whole_965"
    elif fr == "none" and p_whole >= P_WHOLE_MIN:
        src_fr = "auto_whole_90"
    else:
        continue
    cand_ids.append(rid)
    cand_meta[rid] = {"frame": fr, "p_whole": round(p_whole, 4), "frame_src": src_fr}

from collections import Counter
log("Кандидаты на выпрямление:", len(cand_ids), dict(Counter(v["frame_src"] for v in cand_meta.values())))


def fetch_raw_batch(ids_batch):
    ids_q = urllib.parse.quote(",".join(ids_batch), safe=",")
    zb2 = api_get(f"/api/open/files.zip?kind=raw&ids={ids_q}&limit=500", timeout=600)
    z2 = zipfile.ZipFile(io.BytesIO(zb2))
    out = {}
    for nm in z2.namelist():
        if nm.startswith("raw/") and nm.endswith(".jpg"):
            out[nm[4:-4]] = z2.read(nm)
    return out


# ---------- 3. Этап 1: Калибровка TTA на подтверждённых углах ----------
log("=== ЭТАП 1: Калибровка corner_tta ===")
cal_out = {}
BATCH = 80
for i in range(0, len(cal_ids), BATCH):
    part = cal_ids[i : i + BATCH]
    raws = fetch_raw_batch(part)
    for rid in part:
        jb = raws.get(rid)
        if not jb:
            continue
        im = cv2.imdecode(np.frombuffer(jb, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        k0 = 1400.0 / max(im.shape[:2])
        if k0 < 1:
            im = cv2.resize(im, None, fx=k0, fy=k0, interpolation=cv2.INTER_AREA)
        r = RUGS[rid]
        hq = r["layout"]["quad"]
        q0, qsrc = start_quad(r)
        t = tta_batched(im, q0)
        if not t:
            continue
        h, w = im.shape[:2]
        B = np.array([[x * w, y * h] for x, y in t["base"]], np.float64)
        H = np.array([[x * w, y * h] for x, y in hq], np.float64)
        e = np.linalg.norm(B - H, axis=1) / t["short_px"]
        ok_san, san_why = quad_sanity(t["base"], h, w)
        cal_out[rid] = {
            "err": [round(float(x), 5) for x in e],
            "emax": round(float(e.max()), 5),
            "spread": t["spread"],
            "smax": t["smax"],
            "nv": t["nv"],
            "qsrc": qsrc,
            "sanity": ok_san,
        }
    log(f"  калибровка {min(i + BATCH, len(cal_ids))}/{len(cal_ids)} (готово {len(cal_out)})")


def cal_summary(out_dict):
    R = [v for v in out_dict.values() if v["sanity"]]
    y1 = np.array([v["emax"] > 0.01 for v in R])
    y2 = np.array([v["emax"] > 0.02 for v in R])
    s = np.array([v["smax"] for v in R])

    def auc(y, sc):
        pos, neg = sc[y], sc[~y]
        if not len(pos) or not len(neg):
            return None
        return round(float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))), 4)

    rows = []
    for th in (0.002, 0.003, 0.004, 0.005, 0.006, 0.0075, 0.01, 0.015, 0.02, 0.03):
        m = s <= th
        k = int(m.sum())
        rows.append({
            "spread_le_pct": round(th * 100, 2),
            "accepted": k,
            "share": round(k / max(1, len(R)), 3),
            "ok1_pct": round(float((~y1[m]).mean()) * 100, 2) if k else None,
            "bad1_pct": round(float(y1[m].mean()) * 100, 2) if k else None,
            "ok2_pct": round(float((~y2[m]).mean()) * 100, 2) if k else None,
            "bad2_pct": round(float(y2[m].mean()) * 100, 2) if k else None,
        })
    return {
        "n": len(R),
        "ok1_all_pct": round(float((~y1).mean()) * 100, 2),
        "bad1_all_pct": round(float(y1.mean()) * 100, 2),
        "ok2_all_pct": round(float((~y2).mean()) * 100, 2),
        "bad2_all_pct": round(float(y2.mean()) * 100, 2),
        "auc_smax_vs_bad1": auc(y1, s),
        "auc_smax_vs_bad2": auc(y2, s),
        "by_threshold": rows,
    }


CAL_SUM = cal_summary(cal_out)
print("\n=== КАЛИБРОВКА corner_tta (подтверждённые углы, n=%d) ===" % CAL_SUM["n"])
print(f"Все: <=1% {CAL_SUM['ok1_all_pct']}% (bad1={CAL_SUM['bad1_all_pct']}%) | <=2% {CAL_SUM['ok2_all_pct']}% (bad2={CAL_SUM['bad2_all_pct']}%) | AUC(bad1)={CAL_SUM['auc_smax_vs_bad1']} AUC(bad2)={CAL_SUM['auc_smax_vs_bad2']}")
print(f"{'smax <= %':>10s} | {'acc':>5s} | {'share':>6s} | {'ok<=1%':>7s} | {'bad>1%':>7s} | {'ok<=2%':>7s} | {'bad>2%':>7s}")
for row in CAL_SUM["by_threshold"]:
    print(f"{row['spread_le_pct']:10.2f} | {row['accepted']:5d} | {row['share']*100:5.1f}% | {str(row['ok1_pct']):>7s} | {str(row['bad1_pct']):>7s} | {str(row['ok2_pct']):>7s} | {str(row['bad2_pct']):>7s}")

# Автоподбор строгого порога T_98 (где ok<=2% >= 98% и ok<=1% >= 95% с минимум 30 коврами, либо максимально строгий)
# Отдельно фиксируем порог T_98_strict (ok<=1% >= 98%) и T_98_2pct (ok<=2% >= 98%)
T_98_1PCT = None
T_98_2PCT = None
for row in CAL_SUM["by_threshold"]:
    if row["accepted"] >= 20 and row["ok1_pct"] is not None and row["ok1_pct"] >= 98.0:
        T_98_1PCT = row["spread_le_pct"] / 100.0
    if row["accepted"] >= 20 and row["ok2_pct"] is not None and row["ok2_pct"] >= 98.0:
        T_98_2PCT = row["spread_le_pct"] / 100.0
# Фоллбэк на разумный порог если ok1>=98% достигнут только при самых малых
T_STRICT = T_98_1PCT if T_98_1PCT is not None else 0.004
T_MODERATE = T_98_2PCT if T_98_2PCT is not None else 0.010
log(f"Подобранные пороги: T_98_1pct={T_98_1PCT} (используем {T_STRICT:.4f}), T_98_2pct={T_98_2PCT} (используем {T_MODERATE:.4f})")

# ---------- 4. Этап 2: Массовый прогон ВСЕХ кандидатов без подтверждённых углов ----------
log("=== ЭТАП 2: Массовый прогон невыпрямленных целых ковров ===")
cands_out = []
raw_cache_pass = {}
raw_cache_border = {}

for i in range(0, len(cand_ids), BATCH):
    part = cand_ids[i : i + BATCH]
    raws = fetch_raw_batch(part)
    for rid in part:
        jb = raws.get(rid)
        if not jb:
            continue
        im = cv2.imdecode(np.frombuffer(jb, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        k0 = 1400.0 / max(im.shape[:2])
        im_s = cv2.resize(im, None, fx=k0, fy=k0, interpolation=cv2.INTER_AREA) if k0 < 1 else im
        r = RUGS[rid]
        q0, qsrc = start_quad(r)
        t = tta_batched(im_s, q0)
        if not t:
            continue
        h, w = im_s.shape[:2]
        ok_san, san_why = quad_sanity(t["base"], h, w)
        cm = cand_meta[rid]
        is_whole_98 = cm["frame_src"] in ("human_whole", "auto_whole_965")

        if ok_san and is_whole_98 and t["smax"] <= T_STRICT:
            tier = "A_auto_98_1pct"
        elif ok_san and is_whole_98 and t["smax"] <= T_MODERATE:
            tier = "B_auto_98_2pct"
        elif ok_san and t["smax"] <= T_MODERATE:
            tier = "C_whole90_good_tta"
        else:
            tier = "D_manual"

        rec = {
            "id": rid,
            "tier": tier,
            "frame_src": cm["frame_src"],
            "p_whole": cm["p_whole"],
            "qsrc": qsrc,
            "smax": t["smax"],
            "spread": t["spread"],
            "sanity": ok_san,
            "sanity_why": san_why,
            "quad": t["base"],
        }
        cands_out.append(rec)
        # Сохраняем превью в памяти для контактных листов (ограниченный буфер)
        if tier in ("A_auto_98_1pct", "B_auto_98_2pct") and len(raw_cache_pass) < 60:
            raw_cache_pass[rid] = (im_s, rec)
        elif tier == "D_manual" and len(raw_cache_border) < 60:
            raw_cache_border[rid] = (im_s, rec)
    log(f"  кандидаты {min(i + BATCH, len(cand_ids))}/{len(cand_ids)} (посчитано {len(cands_out)})")

tier_counts = Counter(x["tier"] for x in cands_out)
by_src_tier = {}
for src in ("human_whole", "auto_whole_965", "auto_whole_90"):
    by_src_tier[src] = dict(Counter(x["tier"] for x in cands_out if x["frame_src"] == src))

print("\n=== ИТОГ ПО КАНДИДАТАМ (всего прогнано: %d) ===" % len(cands_out))
print("По тирам:", dict(tier_counts))
for src, cnt in by_src_tier.items():
    print(f"  {src:16s}: {cnt}")


# ---------- 5. Контактные листы для визуальной проверки ----------
def build_sheet(items_list, out_path, cols_n=3):
    if not items_list:
        return
    TILE = 340
    pairs = []
    for im, rec in items_list:
        h, w = im.shape[:2]
        # Левая плитка: raw + зелёный quad
        vis = im.copy()
        pts = np.array([[p[0] * w, p[1] * h] for p in rec["quad"]], np.int32)
        col = (0, 220, 0) if rec["tier"].startswith(("A_", "B_")) else (0, 80, 255)
        cv2.polylines(vis, [pts], True, col, max(2, int(max(h, w) / 250)))
        for p in pts:
            cv2.circle(vis, tuple(p), max(4, int(max(h, w) / 140)), (0, 255, 255), -1)

        def fit(img_in, text):
            sc = TILE / max(img_in.shape[:2])
            t = cv2.resize(img_in, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            pt = (TILE - t.shape[0]) // 2
            pb = TILE - t.shape[0] - pt
            pl = (TILE - t.shape[1]) // 2
            pr = TILE - t.shape[1] - pl
            t = cv2.copyMakeBorder(t, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(22, 22, 22))
            cv2.putText(t, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(t, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            return t

        left = fit(vis, f"{rec['id'][:18]} {rec['qsrc']} smax={rec['smax']*100:.2f}%")
        try:
            rect_im = rectify_preview(im, rec["quad"], TILE)
        except Exception:
            rect_im = np.full((TILE, TILE, 3), 40, np.uint8)
        right = fit(rect_im, f"{rec['tier'][:12]} p={rec['p_whole']:.3f}")
        pairs.append(np.hstack([left, right]))

    while len(pairs) % cols_n:
        pairs.append(np.full_like(pairs[0], 22))
    grid = np.vstack([np.hstack(pairs[i : i + cols_n]) for i in range(0, len(pairs), cols_n)])
    cv2.imwrite(out_path, grid, [cv2.IMWRITE_JPEG_QUALITY, 86])


# Выбираем 18 случайных из Tier A (и если <18 — добираем из Tier B)
pass_items = [v for v in raw_cache_pass.values() if v[1]["tier"] == "A_auto_98_1pct"]
if len(pass_items) < 18:
    pass_items += [v for v in raw_cache_pass.values() if v[1]["tier"] == "B_auto_98_2pct"]
random.Random(7).shuffle(pass_items)
build_sheet(pass_items[:18], os.path.join(OUT, "corner_auto_accept_pass_sheet.jpg"), cols_n=3)

# Пограничные / отклонённые: 9 самых близких к порогу из D_manual + 9 самых плохих
border_all = sorted(raw_cache_border.values(), key=lambda v: v[1]["smax"])
border_pick = border_all[:9] + border_all[-9:] if len(border_all) > 18 else border_all
build_sheet(border_pick[:18], os.path.join(OUT, "corner_auto_accept_border_sheet.jpg"), cols_n=3)

# ---------- 6. Сохраняем JSON ----------
res_json = {
    "model_ver": META.get("ver", 5),
    "frame_auto_p": F2_AUTO_P,
    "p_whole_min": P_WHOLE_MIN,
    "thresholds": {"T_98_1pct": T_98_1PCT, "T_98_2pct": T_98_2PCT, "used_strict": T_STRICT, "used_moderate": T_MODERATE},
    "calibration": CAL_SUM,
    "candidates_summary": {"total": len(cands_out), "by_tier": dict(tier_counts), "by_frame_src": by_src_tier},
    "candidates": cands_out,
}
with open(os.path.join(OUT, "corner_auto_accept_candidates.json"), "w", encoding="utf-8") as f:
    json.dump(res_json, f, ensure_ascii=False, indent=1)
log("готово: corner_auto_accept_candidates.json, pass_sheet.jpg, border_sheet.jpg")
