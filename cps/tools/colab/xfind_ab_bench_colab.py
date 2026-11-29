# xfind_ab_bench_colab.py — A/B-бенчмарк кросс-поиска элементов между коврами (xfind / elem_eval) на Colab T4.
#
# Сравниваем 5 конфигураций на одном и том же пуле из ~480 ковров (все ковры с названными элементами + дистракторы,
# включая ~100 новых автовыпрямленных ковров Tier A из corner_auto_accept_candidates.json):
#   M0_prod_raw_dinov3s   : точный прод (raw, DINOv3-S, grid 640, PCA 128, 1 orient, oval 112)
#   M1_rect_dinov3s       : rect (4 угла) + DINOv3-S (grid 640, PCA 128, 1 orient, oval 112)
#   M2_rect_dinov3s_sym4  : rect + DINOv3-S (grid 768, PCA 128, sym4, multi-tpl step1, oval 112)
#   M3_rect_dinov3b_224   : rect + DINOv3-B/16 (grid 768, PCA 256, sym4, multi-tpl step1, oval 224)
#   M4_rect_dinov3b_siglip: M3 + Google SigLIP 2 ансамбль на Шаге 2 переранжирования овалов
#
# Метрики (строгие, leave-one-rug-out, исключая свой ковёр и его двойники):
#   - box@1 / box@5 / box@10: верное МЕСТО (IoU >= 0.25 или центр внутри подтверждённой рамки той же метки)
#   - rug@1 / rug@5 / rug@10: верный КОВЁР (содержит подтверждённый элемент той же метки)
#   - MRR (box и rug), а также Step-1 recall@NR (доля запросов, где верный ковёр вообще попал в кандидаты Шага 1)
#
# Только чтение /api/open/... — на сервер НИЧЕГО не загружается!
import io
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile
import cv2
import numpy as np
import torch
import torch.nn.functional as F

URL = os.environ.get("CPS_URL", "https://studio.carpets.wiki").rstrip("/")
KEY = os.environ.get("CPS_KEY", "").strip()
if "key=" in KEY:
    KEY = urllib.parse.parse_qs(urllib.parse.urlparse(KEY).query).get("key", [""])[0] or KEY.split("key=")[-1]
assert KEY, "задайте CPS_KEY"

POOL_SIZE = int(os.environ.get("XF_POOL", "480"))
NR = int(os.environ.get("XF_NR", "60"))
TOPK = 10
SCALES = (0.6, 0.78, 1.0, 1.28, 1.6)
BETA = 0.5
QW = 0.6
OUT = "/content"
T0 = time.time()


def log(*a):
    print("[%5.0fs]" % (time.time() - T0), *a, flush=True)


def api_get(path, timeout=600):
    sep = "&" if "?" in path else "?"
    url = f"{URL}{path}{sep}key={urllib.parse.quote(KEY)}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


try:
    import timm
    from safetensors.torch import load_file
except ImportError:
    subprocess.run(["pip", "-q", "install", "timm", "safetensors"], check=True)
    import timm
    from safetensors.torch import load_file

DEV = "cuda" if torch.cuda.is_available() else "cpu"
log("устройство:", DEV)

MU = np.array([0.485, 0.456, 0.406], np.float32)
SD = np.array([0.229, 0.224, 0.225], np.float32)


def rect_boxmap(q):
    U = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    Q = np.float32(q)
    Hf = cv2.getPerspectiveTransform(Q, U)
    Hb = cv2.getPerspectiveTransform(U, Q)

    def mk(Hm):
        def f(b):
            P = np.float32([[b[0], b[1]], [b[0] + b[2], b[1]], [b[0] + b[2], b[1] + b[3]], [b[0], b[1] + b[3]]]).reshape(-1, 1, 2)
            T = cv2.perspectiveTransform(P, Hm).reshape(-1, 2)
            x0, y0 = np.clip(T.min(0), 0, 1)
            x1, y1 = np.clip(T.max(0), 0, 1)
            return [round(float(x0), 5), round(float(y0), 5), round(float(x1 - x0), 5), round(float(y1 - y0), 5)]
        return f

    return mk(Hf), mk(Hb)


def rectify_from_quad(img, q, side=1400):
    h, w = img.shape[:2]
    src = np.array([[p[0] * w, p[1] * h] for p in q], np.float32)
    W = max(16.0, 0.5 * (np.linalg.norm(src[1] - src[0]) + np.linalg.norm(src[2] - src[3])))
    H = max(16.0, 0.5 * (np.linalg.norm(src[3] - src[0]) + np.linalg.norm(src[2] - src[1])))
    if W > 1.05 * H:
        src = np.roll(src, 1, axis=0)
        W, H = H, W
    sc = side / max(W, H)
    dw, dh = max(32, int(round(W * sc))), max(32, int(round(H * sc)))
    dst = np.array([[0, 0], [dw, 0], [dw, dh], [0, dh]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (dw, dh), flags=cv2.INTER_AREA)


def label_of(m):
    mo = m.get("motif") or ""
    if mo:
        return mo
    t = (m.get("motif_text") or "").strip().lower()
    if t:
        return "n:" + t
    sc = (m.get("scheme") or "").strip()
    if sc:
        return "s:" + sc
    return ""


def iou(a, b):
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def box_match(cand_b, gt_b):
    if iou(cand_b, gt_b) >= 0.25:
        return True
    cx, cy = cand_b[0] + cand_b[2] / 2, cand_b[1] + cand_b[3] / 2
    gx, gy = gt_b[0] + gt_b[2] / 2, gt_b[1] + gt_b[3] / 2
    return (gt_b[0] <= cx <= gt_b[0] + gt_b[2] and gt_b[1] <= cy <= gt_b[1] + gt_b[3]) and (
        cand_b[0] <= gx <= cand_b[0] + cand_b[2] and cand_b[1] <= gy <= cand_b[1] + cand_b[3]
    )


def crop_oval(a, box, S=112, ctx=0.15):
    h, w = a.shape[:2]
    x, y, bw, bh = box
    cx, cy = (x + bw / 2) * w, (y + bh / 2) * h
    side = max(bw * w, bh * h) * (1 + 2 * ctx)
    if side < 4:
        side = 4.0
    M = np.array([[side / S, 0, cx - side / 2], [0, side / S, cy - side / 2]], np.float32)
    c = cv2.warpAffine(a, M, (S, S), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    m = np.zeros((S, S), np.uint8)
    cv2.ellipse(m, (S // 2, S // 2), (max(2, int(round(bw * w / side * S / 2))), max(2, int(round(bh * h / side * S / 2)))), 0, 0, 360, 255, -1)
    return np.where(m[:, :, None] > 0, c, np.uint8(127))


def prep_dino(c):
    return ((np.ascontiguousarray(c)[:, :, ::-1].astype(np.float32) / 255.0 - MU) / SD).transpose(2, 0, 1)


def prep_siglip(c):
    # SigLIP / SigLIP2 mean=0.5, std=0.5
    return ((np.ascontiguousarray(c)[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)


def jit(b):
    x, y, w, h = b
    cx, cy = x + w / 2, y + h / 2
    out = []
    for sc, dx, dy in ((1, 0, 0), (1, -0.25, 0), (1, 0.25, 0), (1, 0, -0.25), (1, 0, 0.25), (0.8, 0, 0), (1.25, 0, 0)):
        ww, hh = w * sc, h * sc
        out.append([max(0.0, cx + dx * w - ww / 2), max(0.0, cy + dy * h - hh / 2), min(1.0, ww), min(1.0, hh)])
    return out


# ---------- 1. Загружаем карточки, манифест и наших кандидатов Tier A ----------
log("качаю cards.zip?live=1 и manifest?live=1 …")
zb = api_get("/api/open/cards.zip?live=1")
Z = zipfile.ZipFile(io.BytesIO(zb))
RUGS = {}
for nm in Z.namelist():
    if nm.startswith("rugs/") and nm.endswith(".json"):
        r = json.loads(Z.read(nm))
        if not (r.get("hidden") or r.get("dup_of") or r.get("split_into")):
            RUGS[r["id"]] = r

mf = json.loads(api_get("/api/open/manifest?live=1"))
MF = {x["id"]: x for x in mf["rugs"]}
log(f"живых карточек: {len(RUGS)}")

# Наши новые автовыпрямленные ковры Tier A из прошлого шага (если загружен файл)
TIER_A_QUADS = {}
if os.path.exists("/content/corner_auto_accept_candidates.json"):
    ca = json.load(open("/content/corner_auto_accept_candidates.json", encoding="utf-8"))
    for c in ca.get("candidates") or []:
        if c["tier"] == "A_auto_98_1pct" and c["id"] in RUGS:
            TIER_A_QUADS[c["id"]] = c["quad"]
log(f"загружено новых автовыпрямленных Tier A: {len(TIER_A_QUADS)}")


def twins_of(r):
    s = set()
    for x in r.get("same") or []:
        i = x.get("id") if isinstance(x, dict) else x
        if i and ((r.get("same_ok") or {}).get(i) or {}).get("ok") is not False:
            s.add(i)
    for i, v in (r.get("same_ok") or {}).items():
        if (v or {}).get("ok"):
            s.add(i)
    if r.get("dup_of"):
        s.add(r["dup_of"])
    if r.get("same_group"):
        s |= {k for k, t in RUGS.items() if t.get("same_group") == r["same_group"]}
    return s


# Находим все ковры с подтверждёнными названными элементами и готовым raw+rect
def has_raw_rect(rid):
    t = (MF.get(rid) or {}).get("t") or {}
    q = ((RUGS.get(rid) or {}).get("layout") or {}).get("quad")
    return bool(t.get("raw") and t.get("rect") and q and len(q) == 4)


# Собираем GT: для каждого ковра и каждой метки — список подтверждённых рамок (в raw-координатах)
GT_RAW = {}      # rid -> {lab: [box, ...]}
QUERIES = []     # [{rid, g, lab, boxes_raw, n}]
named_rugs = set()
for rid, r in sorted(RUGS.items()):
    if not has_raw_rect(rid):
        continue
    G_m = {}
    for m in r.get("marks") or []:
        if m.get("status") == "confirmed" and isinstance(m.get("box"), list) and len(m["box"]) == 4:
            G_m.setdefault(m.get("group") or m["id"], []).append(m)
    for g, ms in G_m.items():
        lm = next((m for m in ms if label_of(m)), None)
        lab = label_of(lm) if lm else ""
        if not lab:
            continue
        named_rugs.add(rid)
        GT_RAW.setdefault(rid, {}).setdefault(lab, []).extend([m["box"] for m in ms])
        med = float(np.median([m["box"][2] * m["box"][3] for m in ms]))
        ms.sort(key=lambda m: (bool(m.get("machine")), abs(math.log(max(1e-9, m["box"][2] * m["box"][3]) / max(1e-9, med)))))
        QUERIES.append({"rid": rid, "g": g, "lab": lab, "boxes_raw": [m["box"] for m in ms[:4]], "n": len(ms)})

# Оставляем только запросы, у которых есть хотя бы 1 НЕ-двойник ковёр с той же меткой
valid_queries = []
for u in QUERIES:
    ex = twins_of(RUGS[u["rid"]]) | {u["rid"]}
    has_target = any(rid not in ex and u["lab"] in labs for rid, labs in GT_RAW.items())
    if has_target:
        valid_queries.append(u)
QUERIES = valid_queries
log(f"валидных названных запросов: {len(QUERIES)} ({len({u['lab'] for u in QUERIES})} меток) на {len(named_rugs)} коврах")

# Формируем пул из POOL_SIZE ковров:
# 1) все named_rugs (~80-100 шт)
# 2) до 100 новых автовыпрямленных Tier A (без размеченных меток!)
# 3) остаток до POOL_SIZE — случайные подтверждённые rect-ковры без меток
rng = random.Random(42)
tier_a_pool = [rid for rid in sorted(TIER_A_QUADS) if rid not in named_rugs and not RUGS[rid].get("marks")]
rng.shuffle(tier_a_pool)
tier_a_pick = tier_a_pool[:100]

other_rect = [rid for rid in sorted(RUGS) if rid not in named_rugs and rid not in set(tier_a_pick) and has_raw_rect(rid)]
rng.shuffle(other_rect)
need_other = max(0, POOL_SIZE - len(named_rugs) - len(tier_a_pick))
other_pick = other_rect[:need_other]

POOL_PROD_RECT = sorted(named_rugs | set(other_pick))
POOL_TIER_A = sorted(tier_a_pick)
POOL_ALL = sorted(set(POOL_PROD_RECT) | set(POOL_TIER_A))
log(f"Пул поиска: всего {len(POOL_ALL)} (названных={len(named_rugs)}, продовых дистракторов={len(other_pick)}, новых Tier A={len(POOL_TIER_A)})")

# ---------- 2. Скачиваем картинки в локальный кэш /content/xf_imgs ----------
DIR_RAW = "/content/xf_imgs/raw"
DIR_RECT = "/content/xf_imgs/rect"
os.makedirs(DIR_RAW, exist_ok=True)
os.makedirs(DIR_RECT, exist_ok=True)

log("качаю raw+rect для продовых ковров пула…")
BATCH = 60
for i in range(0, len(POOL_PROD_RECT), BATCH):
    part = POOL_PROD_RECT[i : i + BATCH]
    ids_q = urllib.parse.quote(",".join(part), safe=",")
    zb2 = api_get(f"/api/open/files.zip?kind=raw,rect&ids={ids_q}&limit=500")
    with zipfile.ZipFile(io.BytesIO(zb2)) as z2:
        for nm in z2.namelist():
            if not nm.endswith(".jpg") or "/" not in nm:
                continue
            kind, fn = nm.split("/", 1)
            rid = fn[:-4]
            if kind == "raw":
                open(os.path.join(DIR_RAW, rid + ".jpg"), "wb").write(z2.read(nm))
            elif kind == "rect":
                open(os.path.join(DIR_RECT, rid + ".jpg"), "wb").write(z2.read(nm))
    if (i // BATCH) % 3 == 0 or i + BATCH >= len(POOL_PROD_RECT):
        log(f"  продовые {min(i + BATCH, len(POOL_PROD_RECT))}/{len(POOL_PROD_RECT)}")

if POOL_TIER_A:
    log(f"качаю raw для {len(POOL_TIER_A)} новых ковров Tier A и строю им rect по нашим quad…")
    for i in range(0, len(POOL_TIER_A), BATCH):
        part = POOL_TIER_A[i : i + BATCH]
        ids_q = urllib.parse.quote(",".join(part), safe=",")
        zb2 = api_get(f"/api/open/files.zip?kind=raw&ids={ids_q}&limit=500")
        with zipfile.ZipFile(io.BytesIO(zb2)) as z2:
            for nm in z2.namelist():
                if nm.startswith("raw/") and nm.endswith(".jpg"):
                    rid = nm[4:-4]
                    jb = z2.read(nm)
                    open(os.path.join(DIR_RAW, rid + ".jpg"), "wb").write(jb)
                    im = cv2.imdecode(np.frombuffer(jb, np.uint8), cv2.IMREAD_COLOR)
                    if im is not None and rid in TIER_A_QUADS:
                        rc = rectify_from_quad(im, TIER_A_QUADS[rid], side=1400)
                        cv2.imwrite(os.path.join(DIR_RECT, rid + ".jpg"), rc, [cv2.IMWRITE_JPEG_QUALITY, 90])

# Фильтруем пул только по коврам с обеими картинками и исключаем редкий rot90-конфликт у названных
IMG_CACHE = {"raw": {}, "rect": {}}


def get_img(kind, rid, side=1400):
    c = IMG_CACHE[kind].get(rid)
    if c is None:
        p = os.path.join(DIR_RAW if kind == "raw" else DIR_RECT, rid + ".jpg")
        a = cv2.imread(p)
        if a is None:
            return None
        k = 1400.0 / max(a.shape[:2])
        if k < 1:
            a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        IMG_CACHE[kind][rid] = a
        c = a
    if side < 1400:
        k = side / max(c.shape[:2])
        return cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else c
    return c


POOL_VALID = []
for rid in POOL_ALL:
    if os.path.exists(os.path.join(DIR_RAW, rid + ".jpg")) and os.path.exists(os.path.join(DIR_RECT, rid + ".jpg")):
        POOL_VALID.append(rid)

# Строим GT_RECT и отфильтровываем редкие rot90-ковры из запросов (для 100% честного raw vs rect)
GT_RECT = {}
ROT90_SET = set()
for rid in named_rugs:
    if rid not in set(POOL_VALID):
        continue
    a_raw = get_img("raw", rid)
    a_rect = get_img("rect", rid)
    rh, rw = a_raw.shape[:2]
    eh, ew = a_rect.shape[:2]
    if (rw > rh * 1.08 and eh > ew * 1.08) or (rh > rw * 1.08 and ew > eh * 1.08):
        ROT90_SET.add(rid)
    q = (RUGS[rid].get("layout") or {}).get("quad")
    fw, _ = rect_boxmap(q)
    for lab, bs in GT_RAW.get(rid, {}).items():
        GT_RECT.setdefault(rid, {})[lab] = [fw(b) for b in bs]

# Подготовим boxes_rect для запросов
clean_queries = []
for u in QUERIES:
    if u["rid"] not in set(POOL_VALID) or u["rid"] in ROT90_SET:
        continue
    q = (RUGS[u["rid"]].get("layout") or {}).get("quad")
    fw, _ = rect_boxmap(q)
    u["boxes_rect"] = [fw(b) for b in u["boxes_raw"]]
    ex = twins_of(RUGS[u["rid"]]) | {u["rid"]} | ROT90_SET
    if any(rid not in ex and u["lab"] in labs for rid, labs in GT_RAW.items() if rid in set(POOL_VALID)):
        clean_queries.append(u)
QUERIES = clean_queries
log(f"Итоговый чистый пул: {len(POOL_VALID)} ковров (rot90 исключено из запросов: {len(ROT90_SET)}), запросов: {len(QUERIES)}")

# ---------- 3. Скачиваем веса DINOv3-S и DINOv3-B прямо с сервера студии ----------
WF_S = "/content/dinov3_s.safetensors"
WF_B = "/content/dinov3_b.safetensors"
if not os.path.exists(WF_S):
    log("качаю /api/open/wfile/dinov3_s …")
    open(WF_S, "wb").write(api_get("/api/open/wfile/dinov3_s"))
if not os.path.exists(WF_B):
    log("качаю /api/open/wfile/dinov3_b …")
    open(WF_B, "wb").write(api_get("/api/open/wfile/dinov3_b"))


def load_dino(kind_m):
    name = "vit_small_patch16_dinov3.lvd1689m" if kind_m == "s" else "vit_base_patch16_dinov3.lvd1689m"
    wf = WF_S if kind_m == "s" else WF_B
    net = timm.create_model(name, pretrained=False, num_classes=0, dynamic_img_size=True)
    net.load_state_dict(load_file(wf))
    net = net.eval().to(DEV).half() if DEV == "cuda" else net.eval()
    return net


# ---------- 4. Общие примитивы Шага 1 и Шага 2 ----------
@torch.no_grad()
def build_grids(net, img_kind, long_side, pca_dim):
    np_tok = net.num_prefix_tokens
    G = {}
    for rid in POOL_VALID:
        a = get_img(img_kind, rid, 1200)
        h, w = a.shape[:2]
        k = long_side / max(h, w)
        W, H = max(16, int(round(w * k / 16)) * 16), max(16, int(round(h * k / 16)) * 16)
        x = ((cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0 - MU) / SD).transpose(2, 0, 1)[None]
        t = torch.from_numpy(np.ascontiguousarray(x)).to(DEV)
        f = net.forward_features(t.half() if DEV == "cuda" else t)[0, np_tok:].float()
        G[rid] = f.reshape(H // 16, W // 16, -1)
    S_ = torch.cat([g.reshape(-1, g.shape[-1])[::7] for g in G.values()])
    mu = S_.mean(0)
    _, _, V = torch.linalg.svd(S_ - mu, full_matrices=False)
    PM = V[:pca_dim].T
    G = {k: ((g - mu) @ PM).permute(2, 0, 1).contiguous() for k, g in G.items()}
    GM = {k: g.mean((1, 2)) for k, g in G.items()}
    SH = {}
    for k, g in G.items():
        SH.setdefault(tuple(g.shape[1:]), []).append(k)
    SHT = {sh: (ids, torch.stack([G[i] for i in ids]), torch.stack([GM[i] for i in ids])) for sh, ids in SH.items()}
    return G, GM, SHT


def wfeat(g, gm, sh, sw):
    C, gh, gw = g.shape
    ny, nx = gh - sh + 1, gw - sw + 1
    ht, wl = max(1, sh // 2), max(1, sw // 2)
    hb, wr = max(1, sh - ht), max(1, sw - wl)
    oy, ox = min(ht, sh - hb), min(wl, sw - wr)
    P = [F.avg_pool2d(g[None], (sh, sw), 1)[0, :, :ny, :nx] - BETA * gm[:, None, None]]
    for hh, ww, dy, dx in ((ht, wl, 0, 0), (ht, wr, 0, ox), (hb, wl, oy, 0), (hb, wr, oy, ox)):
        P.append(QW * (F.avg_pool2d(g[None], (hh, ww), 1)[0, :, dy : dy + ny, dx : dx + nx] - BETA * gm[:, None, None]))
    return F.normalize(torch.cat(P, 0).permute(1, 2, 0), dim=-1)


def qvec(g, gm, b):
    C, gh, gw = g.shape
    x, y, w, h = b
    x0 = max(0, min(gw - 1, int(math.floor(x * gw + 0.25))))
    y0 = max(0, min(gh - 1, int(math.floor(y * gh + 0.25))))
    x1 = max(x0 + 1, min(gw, int(math.ceil((x + w) * gw - 0.25))))
    y1 = max(y0 + 1, min(gh, int(math.ceil((y + h) * gh - 0.25))))
    return wfeat(g[:, y0:y1, x0:x1], gm, y1 - y0, x1 - x0)[0, 0]


def q_sym4(q, D):
    """4 симметрии четвертей [whole, TL, TR, BL, BR]: id, flip_h, flip_v, rot180."""
    p = q.reshape(5, D)
    perms = ((0, 1, 2, 3, 4), (0, 2, 1, 4, 3), (0, 3, 4, 1, 2), (0, 4, 3, 2, 1))
    return [p[list(pr)].reshape(-1) for pr in perms]


def best_all_multi(SHT, qs_list, rw, rh, D, chunk=96):
    """qs_list: список векторов запроса [5D] — берём max по всем векторам (мульти-образец + sym4) и всем масштабам."""
    Q_mat = torch.stack([q.reshape(5, D) for q in qs_list])  # (M, 5, D)
    out = {}
    for (gh, gw), (ids, T, GMs) in SHT.items():
        bmax = torch.full((len(ids),), -9.0, device=T.device)
        for k in SCALES:
            sw = max(1, min(gw, int(round(rw * gw * k))))
            sh = max(1, min(gh, int(round(rh * gh * k))))
            ny, nx = gh - sh + 1, gw - sw + 1
            ht, wl = max(1, sh // 2), max(1, sw // 2)
            hb, wr = max(1, sh - ht), max(1, sw - wl)
            oy, ox = min(ht, sh - hb), min(wl, sw - wr)
            for c0 in range(0, len(ids), chunk):
                t = T[c0 : c0 + chunk]
                gm = GMs[c0 : c0 + chunk][:, :, None, None]
                parts = [(F.avg_pool2d(t, (sh, sw), 1)[:, :, :ny, :nx] - BETA * gm, 1.0)]
                for hh, ww, dy, dx in ((ht, wl, 0, 0), (ht, wr, 0, ox), (hb, wl, oy, 0), (hb, wr, oy, ox)):
                    parts.append((F.avg_pool2d(t, (hh, ww), 1)[:, :, dy : dy + ny, dx : dx + nx] - BETA * gm, QW))
                # dot: (N, M, ny, nx)
                dot = sum(w * torch.einsum("ndyx,md->nmyx", P, Q_mat[:, i, :]) for i, (P, w) in enumerate(parts))
                n2 = sum((w * w) * (P * P).sum(1) for P, w in parts)  # (N, ny, nx)
                sc = (dot / torch.sqrt(n2.clamp_min(1e-12))[:, None, :, :]).flatten(1).max(1).values
                bmax[c0 : c0 + chunk] = torch.maximum(bmax[c0 : c0 + chunk], sc)
        for i, v in zip(ids, bmax.tolist()):
            out[i] = v
    return out


def windows_multi(g, gm, qs_list, rw, rh, per=3):
    C, gh, gw = g.shape
    Q_mat = torch.stack(qs_list).T  # (5D, M)
    cand = []
    for k in SCALES:
        sw = max(1, min(gw, int(round(rw * gw * k))))
        sh = max(1, min(gh, int(round(rh * gh * k))))
        wf = wfeat(g, gm, sh, sw)  # (ny, nx, 5D)
        sc = (wf @ Q_mat).max(-1).values.flatten()
        n = min(12, sc.numel())
        v, ix = torch.topk(sc, n)
        nx = gw - sw + 1
        for vv, ii in zip(v.tolist(), ix.tolist()):
            yy, xx = divmod(ii, nx)
            cand.append((vv, [xx / gw, yy / gh, sw / gw, sh / gh]))
    cand.sort(key=lambda c: -c[0])
    out = []
    for s, b in cand:
        if all(iou(b, o[1]) < 0.3 for o in out):
            out.append((s, b))
        if len(out) >= per:
            break
    return out


@torch.no_grad()
def emb_dino(net, crops, batch=256):
    np_tok = net.num_prefix_tokens
    out = []
    for i in range(0, len(crops), batch):
        x = torch.from_numpy(np.stack([prep_dino(c) for c in crops[i : i + batch]])).to(DEV)
        f = net.forward_features(x.half() if DEV == "cuda" else x).float()
        out.append(F.normalize(torch.cat([f[:, 0], f[:, np_tok:].mean(1)], 1), dim=1))
    return torch.cat(out, 0) if out else torch.zeros((0, 768), device=DEV)


def eval_config(name, net, img_kind, long_side, pca_dim, oval_size, use_sym4=False, multi_tpl=False, save_s2_cands=False):
    t_s = time.time()
    log(f"--- [{name}] строю сетки ({img_kind}, long={long_side}, D={pca_dim}) ---")
    G, GM, SHT = build_grids(net, img_kind, long_side, pca_dim)
    gt_map = GT_RAW if img_kind == "raw" else GT_RECT

    s1_rug_hit = 0
    r1 = r5 = r10 = 0
    b1 = b5 = b10 = 0
    mrr_r = []
    mrr_b = []
    saved_for_siglip = []
    new_discoveries = []

    for qi, u in enumerate(QUERIES):
        boxes = u["boxes_raw"] if img_kind == "raw" else u["boxes_rect"]
        g0, gm0 = G[u["rid"]], GM[u["rid"]]
        tpl_boxes = boxes[:3] if multi_tpl else boxes[:1]
        qs = []
        for b in tpl_boxes:
            qv = qvec(g0, gm0, b)
            qs.extend(q_sym4(qv, pca_dim) if use_sym4 else [qv])
        rw = float(np.median([b[2] for b in boxes]))
        rh = float(np.median([b[3] for b in boxes]))
        ex = twins_of(RUGS[u["rid"]]) | {u["rid"]} | ROT90_SET

        best = best_all_multi(SHT, qs, rw, rh, pca_dim)
        order = [rid for rid, _ in sorted(best.items(), key=lambda t: -t[1]) if rid not in ex][:NR]

        # Step-1 recall@NR
        if any(u["lab"] in gt_map.get(rid, {}) for rid in order):
            s1_rug_hit += 1

        # Step-2 oval rerank
        a0 = get_img(img_kind, u["rid"])
        q_crops = []
        for b in boxes[:4]:
            c = crop_oval(a0, b, S=oval_size)
            for fl in (0, 1):
                cf = c[:, ::-1] if fl else c
                for rot in range(4):
                    q_crops.append(np.ascontiguousarray(np.rot90(cf, rot)))
        QV = emb_dino(net, q_crops)

        # Собираем все окна-кандидаты одним большим батчем на запрос (гораздо быстрее на GPU!)
        cand_meta = []
        cand_crops = []
        for rid in order:
            ws = windows_multi(G[rid], GM[rid], qs, rw, rh, per=3)
            if not ws:
                continue
            a = get_img(img_kind, rid)
            bs = [j for _, b in ws for j in jit(b)]
            for b in bs:
                cand_meta.append((rid, b, best[rid]))
                cand_crops.append(crop_oval(a, b, S=oval_size))

        if not cand_crops:
            continue
        CV = emb_dino(net, cand_crops)
        scs = (CV @ QV.T).max(1).values.cpu().numpy()

        # Лучший бокс на каждый ковёр
        best_per_rug = {}
        for idx_c, (rid, b, s1v) in enumerate(cand_meta):
            sc = float(scs[idx_c])
            if rid not in best_per_rug or sc > best_per_rug[rid]["s"]:
                best_per_rug[rid] = {"rid": rid, "box": b, "s": sc, "s1": float(s1v), "idx_c": idx_c}
        ranked = sorted(best_per_rug.values(), key=lambda t: -t["s"])

        # Метрики (строго по размеченным коврам, а также на всём пуле как в проде!)
        # 1) Общий замер по всему пулу (как 28% / 56% в xfind_night_colab.py)
        def eval_rank(lst):
            rh_ = [u["lab"] in gt_map.get(x["rid"], {}) for x in lst]
            bh_ = [any(box_match(x["box"], gb) for gb in gt_map.get(x["rid"], {}).get(u["lab"], [])) for x in lst]
            return rh_, bh_

        rh_, bh_ = eval_rank(ranked[:TOPK])
        if any(rh_[:1]): r1 += 1
        if any(rh_[:5]): r5 += 1
        if any(rh_[:10]): r10 += 1
        if any(bh_[:1]): b1 += 1
        if any(bh_[:5]): b5 += 1
        if any(bh_[:10]): b10 += 1
        mrr_r.append(next((1.0 / (i + 1) for i, ok in enumerate(rh_) if ok), 0.0))
        mrr_b.append(next((1.0 / (i + 1) for i, ok in enumerate(bh_) if ok), 0.0))

        if save_s2_cands:
            # Сохраняем топ-20 ковров (лучший бокс на ковёр) для переранжирования SigLIP2 (M4)
            saved_for_siglip.append({
                "u": u,
                "boxes": boxes[:4],
                "top20": [{k: x[k] for k in ("rid", "box", "s", "s1")} for x in ranked[:20]],
            })
            # Собираем уверенные находки на НЕразмеченных коврах (особенно наших новых Tier A!)
            for x in ranked[:5]:
                if x["rid"] not in named_rugs and x["s"] >= 0.80:
                    new_discoveries.append({
                        "q_rid": u["rid"], "q_box": boxes[0], "lab": u["lab"],
                        "t_rid": x["rid"], "t_box": x["box"], "s": round(x["s"], 4),
                        "is_tier_a": x["rid"] in TIER_A_QUADS,
                    })

        if (qi + 1) % 40 == 0 or (qi + 1) == len(QUERIES):
            log(f"  [{name}] {qi + 1}/{len(QUERIES)} ({time.time() - t_s:.0f}s)")

    n = max(1, len(QUERIES))
    res = {
        "name": name,
        "n_queries": len(QUERIES),
        "n_pool": len(POOL_VALID),
        "sec": round(time.time() - t_s, 1),
        "s1_recall_at_NR": round(s1_rug_hit / n, 3),
        "rug_at_1": round(r1 / n, 3),
        "rug_at_5": round(r5 / n, 3),
        "rug_at_10": round(r10 / n, 3),
        "box_at_1": round(b1 / n, 3),
        "box_at_5": round(b5 / n, 3),
        "box_at_10": round(b10 / n, 3),
        "mrr_rug": round(float(np.mean(mrr_r)), 3),
        "mrr_box": round(float(np.mean(mrr_b)), 3),
    }
    log(f"==> [{name}] box@1={res['box_at_1']:.3f} box@5={res['box_at_5']:.3f} box@10={res['box_at_10']:.3f} | "
        f"rug@1={res['rug_at_1']:.3f} rug@5={res['rug_at_5']:.3f} | s1@{NR}={res['s1_recall_at_NR']:.3f} | {res['sec']}s")
    return res, saved_for_siglip, new_discoveries


# ---------- 5. Запускаем M0, M1, M2 (DINOv3-S) ----------
RESULTS = []
net_s = load_dino("s")
r0, _, _ = eval_config("M0_prod_raw_dinov3s", net_s, "raw", 640, 128, 112, use_sym4=False, multi_tpl=False)
RESULTS.append(r0)
r1, _, _ = eval_config("M1_rect_dinov3s", net_s, "rect", 640, 128, 112, use_sym4=False, multi_tpl=False)
RESULTS.append(r1)
r2, _, _ = eval_config("M2_rect_dinov3s_sym4", net_s, "rect", 768, 128, 112, use_sym4=True, multi_tpl=True)
RESULTS.append(r2)
del net_s
torch.cuda.empty_cache()

# ---------- 6. Запускаем M3 (DINOv3-B/16, 768px, PCA 256, oval 224) ----------
net_b = load_dino("b")
r3, saved_m3, discoveries_m3 = eval_config("M3_rect_dinov3b_224", net_b, "rect", 768, 256, 224, use_sym4=True, multi_tpl=True, save_s2_cands=True)
RESULTS.append(r3)
del net_b
torch.cuda.empty_cache()

# ---------- 7. Запускаем M4 (Google SigLIP 2 переранжирование топ-20 от M3) ----------
log("--- [M4_rect_dinov3b_siglip2] загружаю Google SigLIP 2 ---")
siglip_model_name = None
net_sig = None
SIG_SIZE = 224
for cand_name, sz in (
    ("vit_base_patch16_siglip_224.v2_webli", 224),
    ("vit_base_patch16_siglip_256.v2_webli", 256),
    ("vit_base_patch16_siglip_224", 224),
):
    try:
        net_sig = timm.create_model(cand_name, pretrained=True, num_classes=0).eval().to(DEV)
        if DEV == "cuda":
            net_sig = net_sig.half()
        siglip_model_name = cand_name
        SIG_SIZE = sz
        log(f"загружен SigLIP: {cand_name} (size={sz})")
        break
    except Exception as e:
        log(f"  не удалось загрузить {cand_name}: {str(e)[:100]}")

if net_sig is not None and saved_m3:
    t_s = time.time()

    @torch.no_grad()
    def emb_sig(crops, batch=128):
        out = []
        for i in range(0, len(crops), batch):
            x = torch.from_numpy(np.stack([prep_siglip(c) for c in crops[i : i + batch]])).to(DEV)
            v = net_sig(x.half() if DEV == "cuda" else x).float()
            out.append(F.normalize(v, dim=1))
        return torch.cat(out, 0)

    # Считаем SigLIP-сходство для всех топ-20 пар от M3
    sig_scored = []
    for item in saved_m3:
        u = item["u"]
        a0 = get_img("rect", u["rid"])
        q_crops = []
        for b in item["boxes"]:
            c = crop_oval(a0, b, S=SIG_SIZE)
            for fl in (0, 1):
                cf = c[:, ::-1] if fl else c
                for rot in range(4):
                    q_crops.append(np.ascontiguousarray(np.rot90(cf, rot)))
        QV = emb_sig(q_crops)
        c_crops = [crop_oval(get_img("rect", x["rid"]), x["box"], S=SIG_SIZE) for x in item["top20"]]
        CV = emb_sig(c_crops)
        s_sig = (CV @ QV.T).max(1).values.cpu().numpy()
        rows = []
        for x, sv in zip(item["top20"], s_sig):
            rows.append({**x, "s_sig": float(sv)})
        sig_scored.append((u, rows))

    # Проверяем чистый SigLIP2 (alpha=0) и ансамбли alpha*DINOv3-B + (1-alpha)*SigLIP2
    for alpha, tag in ((0.0, "M4a_siglip2_solo_rerank"), (0.5, "M4b_ens_50_50"), (0.7, "M4c_ens_70_30"), (0.8, "M4d_ens_80_20")):
        r1 = r5 = r10 = b1 = b5 = b10 = 0
        mrr_r, mrr_b = [], []
        for u, rows in sig_scored:
            ranked = sorted(rows, key=lambda x: -(alpha * x["s"] + (1.0 - alpha) * x["s_sig"]))
            rh_ = [u["lab"] in GT_RECT.get(x["rid"], {}) for x in ranked[:TOPK]]
            bh_ = [any(box_match(x["box"], gb) for gb in GT_RECT.get(x["rid"], {}).get(u["lab"], [])) for x in ranked[:TOPK]]
            if any(rh_[:1]): r1 += 1
            if any(rh_[:5]): r5 += 1
            if any(rh_[:10]): r10 += 1
            if any(bh_[:1]): b1 += 1
            if any(bh_[:5]): b5 += 1
            if any(bh_[:10]): b10 += 1
            mrr_r.append(next((1.0 / (i + 1) for i, ok in enumerate(rh_) if ok), 0.0))
            mrr_b.append(next((1.0 / (i + 1) for i, ok in enumerate(bh_) if ok), 0.0))
        n = max(1, len(sig_scored))
        res_m4 = {
            "name": f"{tag} ({siglip_model_name})",
            "n_queries": len(sig_scored),
            "n_pool": len(POOL_VALID),
            "sec": round(time.time() - t_s, 1),
            "s1_recall_at_NR": r3["s1_recall_at_NR"],
            "rug_at_1": round(r1 / n, 3),
            "rug_at_5": round(r5 / n, 3),
            "rug_at_10": round(r10 / n, 3),
            "box_at_1": round(b1 / n, 3),
            "box_at_5": round(b5 / n, 3),
            "box_at_10": round(b10 / n, 3),
            "mrr_rug": round(float(np.mean(mrr_r)), 3),
            "mrr_box": round(float(np.mean(mrr_b)), 3),
        }
        RESULTS.append(res_m4)
        log(f"==> [{tag}] box@1={res_m4['box_at_1']:.3f} box@5={res_m4['box_at_5']:.3f} box@10={res_m4['box_at_10']:.3f} | "
            f"rug@1={res_m4['rug_at_1']:.3f} rug@5={res_m4['rug_at_5']:.3f}")

# ---------- 8. Визуальный лист новых находок на неразмеченных (включая Tier A!) коврах ----------
discoveries_m3.sort(key=lambda d: (-int(d["is_tier_a"]), -d["s"]))
# Берём разнообразные (не более 2 на одну метку, до 18 пар)
picked_disc = []
seen_lab = {}
seen_pair = set()
for d in discoveries_m3:
    if seen_lab.get(d["lab"], 0) >= 2 or (d["q_rid"], d["t_rid"]) in seen_pair:
        continue
    seen_lab[d["lab"]] = seen_lab.get(d["lab"], 0) + 1
    seen_pair.add((d["q_rid"], d["t_rid"]))
    picked_disc.append(d)
    if len(picked_disc) >= 18:
        break

if picked_disc:
    TILE = 260
    pairs = []
    for d in picked_disc:
        qa = get_img("rect", d["q_rid"])
        ta = get_img("rect", d["t_rid"])
        qc = crop_oval(qa, d["q_box"], S=TILE)
        tc = crop_oval(ta, d["t_box"], S=TILE)
        # Также миниатюра целевого ковра с рамкой находки
        th, tw = ta.shape[:2]
        tvis = ta.copy()
        x, y, bw, bh = d["t_box"]
        cv2.rectangle(tvis, (int(x * tw), int(y * th)), (int((x + bw) * tw), int((y + bh) * th)), (0, 230, 0), max(3, int(max(th, tw) / 220)))
        sc = TILE / max(th, tw)
        tm = cv2.resize(tvis, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        pt = (TILE - tm.shape[0]) // 2
        pl = (TILE - tm.shape[1]) // 2
        tm = cv2.copyMakeBorder(tm, pt, TILE - tm.shape[0] - pt, pl, TILE - tm.shape[1] - pl, cv2.BORDER_CONSTANT, value=(22, 22, 22))
        tag_a = "TIER-A" if d["is_tier_a"] else "RECT"
        cv2.putText(qc, f"Q: {d['lab'][:20]}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(qc, f"Q: {d['lab'][:20]}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(tc, f"s={d['s']:.3f} [{tag_a}]", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(tc, f"s={d['s']:.3f} [{tag_a}]", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 120), 1, cv2.LINE_AA)
        cv2.putText(tm, d["t_rid"][:20], (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        pairs.append(np.hstack([qc, tc, tm]))
    while len(pairs) % 2:
        pairs.append(np.full_like(pairs[0], 22))
    grid = np.vstack([np.hstack(pairs[i : i + 2]) for i in range(0, len(pairs), 2)])
    cv2.imwrite(os.path.join(OUT, "xfind_new_discoveries_sheet.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 86])

print("\n=== СВОДНАЯ ТАБЛИЦА A/B КРОСС-ПОИСКА (n=%d запросов, пул=%d ковров) ===" % (len(QUERIES), len(POOL_VALID)))
print(f"{'Конфигурация':36s} | {'s1@NR':>6s} | {'box@1':>6s} | {'box@5':>6s} | {'box@10':>6s} | {'rug@1':>6s} | {'rug@5':>6s} | {'MRR_b':>6s}")
for r in RESULTS:
    print(f"{r['name'][:36]:36s} | {r['s1_recall_at_NR']:6.3f} | {r['box_at_1']:6.3f} | {r['box_at_5']:6.3f} | {r['box_at_10']:6.3f} | {r['rug_at_1']:6.3f} | {r['rug_at_5']:6.3f} | {r['mrr_box']:6.3f}")

with open(os.path.join(OUT, "xfind_ab_results.json"), "w", encoding="utf-8") as f:
    json.dump({"pool": len(POOL_VALID), "tier_a_in_pool": len(POOL_TIER_A), "nr": NR, "results": RESULTS, "top_discoveries": picked_disc}, f, ensure_ascii=False, indent=1)
log("готово: /content/xfind_ab_results.json и /content/xfind_new_discoveries_sheet.jpg")
