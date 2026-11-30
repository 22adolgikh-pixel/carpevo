# xfind_full_catalog_shortlist_colab.py — Полнокаталожный Шаг 1 на ВСЕХ неразмеченных выпрямленных коврах (~2 900 шт.):
#   - ВСЕ неразмеченные подтверждённые prod rect (~1 950 ковров)
#   - ВСЕ неразмеченные новые автовыпрямленные Tier A (~361) + Tier B (~520) из corner_auto_accept_candidates.json
#
# Улучшение против пилота:
#   - Мульти-эталоны: для каждого словарного орнамента (~26 имён) отбираем до 3 визуально РАЗНЫХ эталонов
#     (жадный отбор по DINOv3-S овалу: max sim к уже взятым < 0.86), чтобы ловить разные школы одного имени!
#   - Для каждого визуального эталона отбираем топ-12 кандидатов из всего каталога (~2 900 ковров),
#     дедуплицируем по паре (lab, t_rid) и пакуем в /content/xfind_full_shortlist.zip для Gemini 3.8 Flash Batch API.
#
# Только чтение /api/open/... — на боевой сервер НИЧЕГО не пишет!
import io
import json
import math
import os
import subprocess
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

MAX_REFS_PER_LAB = int(os.environ.get("XF_MAX_REFS", "3"))
DIV_THR = float(os.environ.get("XF_DIV_THR", "0.86"))
TOP_PER_REF = int(os.environ.get("XF_TOP_PER_REF", "12"))
MAX_PAIRS_TOTAL = int(os.environ.get("XF_MAX_PAIRS", "600"))
NR_S2 = 45
SCALES = (0.6, 0.78, 1.0, 1.28, 1.6)
BETA = 0.5
QW = 0.6
LONG = 640
D = 128
OUT = "/content"
T0 = time.time()


def log(*a):
    print("[%4.0fs]" % (time.time() - T0), *a, flush=True)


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
MU = np.array([0.485, 0.456, 0.406], np.float32)
SD = np.array([0.229, 0.224, 0.225], np.float32)
log("устройство:", DEV)


def rect_boxmap(q):
    U = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    Q = np.float32(q)
    Hf = cv2.getPerspectiveTransform(Q, U)

    def fwd(b):
        P = np.float32([[b[0], b[1]], [b[0] + b[2], b[1]], [b[0] + b[2], b[1] + b[3]], [b[0], b[1] + b[3]]]).reshape(-1, 1, 2)
        T = cv2.perspectiveTransform(P, Hf).reshape(-1, 2)
        x0, y0 = np.clip(T.min(0), 0, 1)
        x1, y1 = np.clip(T.max(0), 0, 1)
        return [round(float(x0), 5), round(float(y0), 5), round(float(x1 - x0), 5), round(float(y1 - y0), 5)]

    return fwd


def rectify_from_quad(img, q, side=1200):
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
    used_q = [[round(float(p[0] / w), 5), round(float(p[1] / h), 5)] for p in src]
    return cv2.warpPerspective(img, M, (dw, dh), flags=cv2.INTER_AREA), used_q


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


def iou(a, b):
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def jit(b):
    x, y, w, h = b
    cx, cy = x + w / 2, y + h / 2
    out = []
    for sc, dx, dy in ((1, 0, 0), (1, -0.25, 0), (1, 0.25, 0), (1, 0, -0.25), (1, 0, 0.25), (0.8, 0, 0), (1.25, 0, 0)):
        ww, hh = w * sc, h * sc
        out.append([max(0.0, cx + dx * w - ww / 2), max(0.0, cy + dy * h - hh / 2), min(1.0, ww), min(1.0, hh)])
    return out


# ---------- 1. Загружаем карточки, манифест и Tier A + Tier B ----------
log("качаю cards.zip?live=1 и manifest?live=1 …")
Z = zipfile.ZipFile(io.BytesIO(api_get("/api/open/cards.zip?live=1")))
RUGS = {}
for nm in Z.namelist():
    if nm.startswith("rugs/") and nm.endswith(".json"):
        r = json.loads(Z.read(nm))
        if not (r.get("hidden") or r.get("dup_of") or r.get("split_into")):
            RUGS[r["id"]] = r
mf = json.loads(api_get("/api/open/manifest?live=1"))
MF = {x["id"]: x for x in mf["rugs"]}

ca = json.load(open("/content/corner_auto_accept_candidates.json", encoding="utf-8"))
TIER_QUADS = {}
TIER_TAG = {}
for c in ca.get("candidates") or []:
    rid = c["id"]
    if c["tier"] in ("A_auto_98_1pct", "B_auto_98_2pct") and rid in RUGS and not RUGS[rid].get("marks"):
        TIER_QUADS[rid] = c["quad"]
        TIER_TAG[rid] = "tier_a" if c["tier"] == "A_auto_98_1pct" else "tier_b"

# ВСЕ неразмеченные подтверждённые prod rect ковры
PROD_UNLABELED = []
for rid, r in sorted(RUGS.items()):
    if rid in TIER_QUADS or r.get("marks"):
        continue
    t = (MF.get(rid) or {}).get("t") or {}
    q = (r.get("layout") or {}).get("quad")
    if t.get("rect") and q and len(q) == 4:
        PROD_UNLABELED.append(rid)
TIER_UNLABELED = sorted(TIER_QUADS.keys())
log(f"Полный неразмеченный пул: {len(PROD_UNLABELED)} prod_rect + {sum(v=='tier_a' for v in TIER_TAG.values())} tier_a + {sum(v=='tier_b' for v in TIER_TAG.values())} tier_b = {len(PROD_UNLABELED) + len(TIER_UNLABELED)} ковров")

# Собираем ВСЕ подтверждённые группы словарных орнаментов (motif != '') для мульти-эталонного отбора
by_lab = {}
for rid, r in sorted(RUGS.items()):
    t = (MF.get(rid) or {}).get("t") or {}
    q = (r.get("layout") or {}).get("quad")
    if not (t.get("rect") and q and len(q) == 4):
        continue
    G_m = {}
    for m in r.get("marks") or []:
        if m.get("status") == "confirmed" and isinstance(m.get("box"), list) and len(m["box"]) == 4:
            G_m.setdefault(m.get("group") or m["id"], []).append(m)
    for g, ms in G_m.items():
        lm = next((m for m in ms if m.get("motif")), None)
        lab = (lm.get("motif") or "") if lm else ""
        if not lab:
            continue
        ms_s = sorted(ms, key=lambda m: (bool(m.get("machine")), -m["box"][2] * m["box"][3]))
        b0 = ms_s[0]["box"]
        area = b0[2] * b0[3]
        if area < 0.0015 or area > 0.20:
            continue
        prio = (0 if not ms_s[0].get("machine") else 1, -len(ms), -area)
        by_lab.setdefault(lab, []).append((prio, {"lab": lab, "rid": rid, "g": g, "boxes_raw": [m["box"] for m in ms_s[:4]], "n": len(ms)}))

# Загружаем модель DINOv3-S заранее (нужна и для отбора разнообразных мульти-эталонов!)
WF_S = "/content/dinov3_s.safetensors"
if not os.path.exists(WF_S):
    open(WF_S, "wb").write(api_get("/api/open/wfile/dinov3_s"))
net_s = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=False, num_classes=0, dynamic_img_size=True)
net_s.load_state_dict(load_file(WF_S))
net_s = net_s.eval().to(DEV).half() if DEV == "cuda" else net_s.eval()
NP_S = net_s.num_prefix_tokens


@torch.no_grad()
def emb_dino(crops, batch=256):
    out = []
    for i in range(0, len(crops), batch):
        x = torch.from_numpy(np.stack([prep_dino(c) for c in crops[i : i + batch]])).to(DEV)
        f = net_s.forward_features(x.half() if DEV == "cuda" else x).float()
        out.append(F.normalize(torch.cat([f[:, 0], f[:, NP_S:].mean(1)], 1), dim=1))
    return torch.cat(out, 0) if out else torch.zeros((0, 768), device=DEV)


# ---------- 2. Скачиваем эталонные ковры и выбираем до 3 визуально РАЗНЫХ эталонов на орнамент ----------
all_ref_rids = sorted({x[1]["rid"] for lst in by_lab.values() for x in lst})
log(f"качаю rect+raw для {len(all_ref_rids)} ковров с эталонами (для отбора мульти-эталонов)…")
DIR_RECT = "/content/xf_full_rect"
os.makedirs(DIR_RECT, exist_ok=True)
RAW_SHAPES = {}
for i in range(0, len(all_ref_rids), 60):
    part = all_ref_rids[i : i + 60]
    ids_q = urllib.parse.quote(",".join(part), safe=",")
    zb = api_get(f"/api/open/files.zip?kind=rect,raw&ids={ids_q}&limit=500")
    with zipfile.ZipFile(io.BytesIO(zb)) as z2:
        for nm in z2.namelist():
            if nm.startswith("rect/") and nm.endswith(".jpg"):
                rid = nm[5:-4]
                im = cv2.imdecode(np.frombuffer(z2.read(nm), np.uint8), cv2.IMREAD_COLOR)
                if im is not None:
                    k = 1200.0 / max(im.shape[:2])
                    if k < 1:
                        im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                    cv2.imwrite(os.path.join(DIR_RECT, rid + ".jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
            elif nm.startswith("raw/") and nm.endswith(".jpg"):
                im = cv2.imdecode(np.frombuffer(z2.read(nm), np.uint8), cv2.IMREAD_COLOR)
                if im is not None:
                    RAW_SHAPES[nm[4:-4]] = im.shape[:2]


def read_rect(rid):
    return cv2.imread(os.path.join(DIR_RECT, rid + ".jpg"))


REF_QUERIES = []
for lab in sorted(by_lab.keys(), key=lambda l: (-len(by_lab[l]), l)):
    cands = sorted(by_lab[lab], key=lambda x: x[0])
    picked = []
    picked_embs = []   # список тензоров (8, 768)
    used_rids = set()
    for _, u in cands:
        rid = u["rid"]
        if rid in used_rids:
            continue
        im = read_rect(rid)
        if im is None:
            continue
        rh, rw = RAW_SHAPES.get(rid, (1, 1))
        eh, ew = im.shape[:2]
        if (rw > rh * 1.08 and eh > ew * 1.08) or (rh > rw * 1.08 and ew > eh * 1.08):
            continue
        fw = rect_boxmap(RUGS[rid]["layout"]["quad"])
        u["boxes_rect"] = [fw(b) for b in u["boxes_raw"]]
        c = crop_oval(im, u["boxes_rect"][0], S=112)
        rot_crops = [np.ascontiguousarray(np.rot90(c[:, ::-1] if f else c, r)) for f in (0, 1) for r in range(4)]
        e8 = emb_dino(rot_crops)  # (8, 768)
        if picked_embs:
            max_sim = max(float((e8 @ pe.T).max().item()) for pe in picked_embs)
            if max_sim >= DIV_THR:
                continue  # слишком похож на уже выбранный эталон этого орнамента
        u["ref_idx"] = len(picked) + 1
        picked.append(u)
        picked_embs.append(e8)
        used_rids.add(rid)
        if len(picked) >= MAX_REFS_PER_LAB:
            break
    REF_QUERIES.extend(picked)

log(f"отобрано {len(REF_QUERIES)} визуально разнообразных эталонов по {len({q['lab'] for q in REF_QUERIES})} орнаментам (порог cos<{DIV_THR})")

# ---------- 3. Скачиваем ВСЕ ~2 900 неразмеченных ковров на локальный диск /content/xf_full_rect ----------
USED_QUAD = {}
RUG_SRC = {}

log(f"качаю готовые prod rect ({len(PROD_UNLABELED)} шт.)…")
for i in range(0, len(PROD_UNLABELED), 120):
    part = PROD_UNLABELED[i : i + 120]
    ids_q = urllib.parse.quote(",".join(part), safe=",")
    try:
        zb = api_get(f"/api/open/files.zip?kind=rect&ids={ids_q}&limit=500")
    except Exception as e:
        log("  ошибка пачки prod:", str(e)[:120])
        continue
    with zipfile.ZipFile(io.BytesIO(zb)) as z2:
        for nm in z2.namelist():
            if nm.startswith("rect/") and nm.endswith(".jpg"):
                rid = nm[5:-4]
                im = cv2.imdecode(np.frombuffer(z2.read(nm), np.uint8), cv2.IMREAD_COLOR)
                if im is not None:
                    k = 1200.0 / max(im.shape[:2])
                    if k < 1:
                        im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                    cv2.imwrite(os.path.join(DIR_RECT, rid + ".jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 86])
                    USED_QUAD[rid] = RUGS[rid]["layout"]["quad"]
                    RUG_SRC[rid] = "prod_rect"
    if (i // 120) % 4 == 0 or i + 120 >= len(PROD_UNLABELED):
        log(f"  prod rect {min(i + 120, len(PROD_UNLABELED))}/{len(PROD_UNLABELED)}")

log(f"качаю raw и выпрямляю Tier A + B ({len(TIER_UNLABELED)} шт.)…")
for i in range(0, len(TIER_UNLABELED), 80):
    part = TIER_UNLABELED[i : i + 80]
    ids_q = urllib.parse.quote(",".join(part), safe=",")
    try:
        zb = api_get(f"/api/open/files.zip?kind=raw&ids={ids_q}&limit=500")
    except Exception as e:
        log("  ошибка пачки tier:", str(e)[:120])
        continue
    with zipfile.ZipFile(io.BytesIO(zb)) as z2:
        for nm in z2.namelist():
            if nm.startswith("raw/") and nm.endswith(".jpg"):
                rid = nm[4:-4]
                im = cv2.imdecode(np.frombuffer(z2.read(nm), np.uint8), cv2.IMREAD_COLOR)
                if im is not None and rid in TIER_QUADS:
                    rc, uq = rectify_from_quad(im, TIER_QUADS[rid], side=1200)
                    cv2.imwrite(os.path.join(DIR_RECT, rid + ".jpg"), rc, [cv2.IMWRITE_JPEG_QUALITY, 86])
                    USED_QUAD[rid] = uq
                    RUG_SRC[rid] = TIER_TAG[rid]
    if (i // 80) % 3 == 0 or i + 80 >= len(TIER_UNLABELED):
        log(f"  Tier A+B {min(i + 80, len(TIER_UNLABELED))}/{len(TIER_UNLABELED)}")

search_rids = sorted(RUG_SRC.keys())
all_grid_rids = sorted(set(search_rids) | {u["rid"] for u in REF_QUERIES})
n_prod = sum(1 for r in search_rids if RUG_SRC[r] == "prod_rect")
n_ta = sum(1 for r in search_rids if RUG_SRC[r] == "tier_a")
n_tb = sum(1 for r in search_rids if RUG_SRC[r] == "tier_b")
log(f"готово к поиску: {len(search_rids)} ковров (prod_rect={n_prod}, tier_a={n_ta}, tier_b={n_tb})")

# ---------- 4. Строим сетки DINOv3-S (640px, PCA 128) для всего каталога ----------
log(f"строю сетки DINOv3-S для {len(all_grid_rids)} ковров…")
with torch.no_grad():
    G = {}
    for idx_g, rid in enumerate(all_grid_rids):
        a = read_rect(rid)
        if a is None:
            continue
        h, w = a.shape[:2]
        k = LONG / max(h, w)
        W, H = max(16, int(round(w * k / 16)) * 16), max(16, int(round(h * k / 16)) * 16)
        x = ((cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0 - MU) / SD).transpose(2, 0, 1)[None]
        t = torch.from_numpy(np.ascontiguousarray(x)).to(DEV)
        f = net_s.forward_features(t.half() if DEV == "cuda" else t)[0, NP_S:].float()
        G[rid] = f.reshape(H // 16, W // 16, -1).cpu()
        if (idx_g + 1) % 600 == 0:
            log(f"  сетки {idx_g + 1}/{len(all_grid_rids)}")

    # PCA на подвыборке (на GPU, затем храним сжатые (128, gh, gw) на GPU)
    sample_rids = list(G.keys())[:: max(1, len(G) // 500)][:500]
    S_ = torch.cat([G[k].reshape(-1, G[k].shape[-1])[::11] for k in sample_rids]).to(DEV)
    mu = S_.mean(0)
    _, _, V = torch.linalg.svd(S_ - mu, full_matrices=False)
    PM = V[:D].T
    mu_c, PM_c = mu.cpu(), PM.cpu()
    G = {k: ((g - mu_c) @ PM_c).permute(2, 0, 1).contiguous().to(DEV) for k, g in G.items()}
    GM = {k: g.mean((1, 2)) for k, g in G.items()}
    SH = {}
    for k in search_rids:
        if k in G:
            SH.setdefault(tuple(G[k].shape[1:]), []).append(k)
    SHT = {sh: (ids, torch.stack([G[i] for i in ids]), torch.stack([GM[i] for i in ids])) for sh, ids in SH.items()}
log(f"сетки готовы: {len(G)} ковров, {len(SHT)} форм")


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


def best_all(q, rw, rh, chunk=96):
    qs = q.reshape(5, D)
    out = {}
    for (gh, gw), (ids, T, GMs) in SHT.items():
        bmax = torch.full((len(ids),), -9.0, device=T.device)
        for k in SCALES:
            sw, sh = max(1, min(gw, int(round(rw * gw * k)))), max(1, min(gh, int(round(rh * gh * k))))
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
                dot = sum(w * torch.einsum("ndyx,d->nyx", P, qs[i]) for i, (P, w) in enumerate(parts))
                n2 = sum((w * w) * (P * P).sum(1) for P, w in parts)
                sc = (dot / torch.sqrt(n2.clamp_min(1e-12))).flatten(1).max(1).values
                bmax[c0 : c0 + chunk] = torch.maximum(bmax[c0 : c0 + chunk], sc)
        for i, v in zip(ids, bmax.tolist()):
            out[i] = v
    return out


def windows(g, gm, q, rw, rh, per=3):
    C, gh, gw = g.shape
    cand = []
    for k in SCALES:
        sw, sh = max(1, min(gw, int(round(rw * gw * k)))), max(1, min(gh, int(round(rh * gh * k))))
        sc = (wfeat(g, gm, sh, sw) @ q).flatten()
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


# ---------- 5. Отбираем топ-12 на каждый визуальный эталон и дедуплицируем по (lab, t_rid) ----------
log(f"отбираю топ-{TOP_PER_REF} ковров из {len(search_rids)} для каждого из {len(REF_QUERIES)} эталонов…")
# pair_map[(lab, t_rid)] = best candidate dict (если 2 разных эталона одного lab нашли один и тот же ковёр — берём с большим s_dino)
pair_map = {}

for qi, u in enumerate(REF_QUERIES):
    boxes = u["boxes_rect"]
    q = qvec(G[u["rid"]], GM[u["rid"]], boxes[0])
    rw, rh = float(np.median([b[2] for b in boxes])), float(np.median([b[3] for b in boxes]))
    best = best_all(q, rw, rh)
    order = [rid for rid, _ in sorted(best.items(), key=lambda t: -t[1])][:NR_S2]

    a0 = read_rect(u["rid"])
    q_crops = []
    for b in boxes[:4]:
        c = crop_oval(a0, b, S=112)
        for fl in (0, 1):
            cf = c[:, ::-1] if fl else c
            for rot in range(4):
                q_crops.append(np.ascontiguousarray(np.rot90(cf, rot)))
    QV = emb_dino(q_crops)

    cand_meta, cand_crops = [], []
    for rid in order:
        ws = windows(G[rid], GM[rid], q, rw, rh, per=3)
        if not ws:
            continue
        a = read_rect(rid)
        if a is None:
            continue
        for _, b0 in ws:
            for b in jit(b0):
                cand_meta.append((rid, b, best[rid]))
                cand_crops.append(crop_oval(a, b, S=112))
    CV = emb_dino(cand_crops)
    scs = (CV @ QV.T).max(1).values.cpu().numpy()

    best_per_rug = {}
    for idx_c, (rid, b, s1v) in enumerate(cand_meta):
        sc = float(scs[idx_c])
        if rid not in best_per_rug or sc > best_per_rug[rid]["s_dino"]:
            best_per_rug[rid] = {
                "lab": u["lab"],
                "ref_idx": u["ref_idx"],
                "q_rid": u["rid"],
                "q_g": u["g"],
                "q_box": boxes[0],
                "t_rid": rid,
                "src": RUG_SRC[rid],
                "quad": USED_QUAD[rid],
                "dino_box": [round(v, 5) for v in b],
                "s_dino": round(sc, 4),
                "s1": round(float(s1v), 4),
            }
    top_k = sorted(best_per_rug.values(), key=lambda t: -t["s_dino"])[:TOP_PER_REF]
    for c in top_k:
        pk = (c["lab"], c["t_rid"])
        if pk not in pair_map or c["s_dino"] > pair_map[pk]["s_dino"]:
            pair_map[pk] = c
    if (qi + 1) % 10 == 0 or (qi + 1) == len(REF_QUERIES):
        log(f"  эталоны {qi + 1}/{len(REF_QUERIES)} (уникальных пар: {len(pair_map)})")

# Сортируем все пары по s_dino и берём до MAX_PAIRS_TOTAL (гарантируя минимум топ-6 на каждый орнамент)
all_pairs = sorted(pair_map.values(), key=lambda x: -x["s_dino"])
if len(all_pairs) > MAX_PAIRS_TOTAL:
    by_l = {}
    for p in all_pairs:
        by_l.setdefault(p["lab"], []).append(p)
    picked = []
    picked_keys = set()
    # Сначала минимум по 8 лучших на каждый орнамент
    for lab, lst in sorted(by_l.items()):
        for p in lst[:8]:
            picked.append(p)
            picked_keys.add((p["lab"], p["t_rid"]))
    # Остаток до MAX_PAIRS_TOTAL — лучшие по s_dino глобально
    for p in all_pairs:
        if len(picked) >= MAX_PAIRS_TOTAL:
            break
        pk = (p["lab"], p["t_rid"])
        if pk not in picked_keys:
            picked.append(p)
            picked_keys.add(pk)
    PAIRS = picked
else:
    PAIRS = all_pairs

need_save_rids = sorted({p["q_rid"] for p in PAIRS} | {p["t_rid"] for p in PAIRS})
log(f"Итого к отправке в Gemini Batch API: {len(PAIRS)} уникальных пар ({len({p['lab'] for p in PAIRS})} орнаментов, {len(need_save_rids)} уникальных картинок)")

# ---------- 6. Пакуем компактный zip ----------
zip_path = os.path.join(OUT, "xfind_full_shortlist.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zout:
    zout.writestr("shortlist.json", json.dumps({
        "n_pool": len(search_rids),
        "n_prod_rect": n_prod,
        "n_tier_a": n_ta,
        "n_tier_b": n_tb,
        "n_motifs": len({p["lab"] for p in PAIRS}),
        "n_refs": len(REF_QUERIES),
        "n_pairs": len(PAIRS),
        "pairs": PAIRS,
    }, ensure_ascii=False, indent=1))
    for rid in need_save_rids:
        im = read_rect(rid)
        if im is None:
            continue
        k = 1024.0 / max(im.shape[:2])
        if k < 1:
            im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        _, jb = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 84])
        zout.writestr(f"rect/{rid}.jpg", jb.tobytes())

log(f"готово: {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB, {len(need_save_rids)} картинок)")
