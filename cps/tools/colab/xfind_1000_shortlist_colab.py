# xfind_1000_shortlist_colab.py — Шаг 1 прогона по 1 000 неразмеченных выпрямленных ковров:
#   - 361 новый автовыпрямленный ковёр Tier A (выпрямляем по quad из corner_auto_accept_candidates.json)
#   - 639 случайных неразмеченных ковров из подтверждённых prod rect (готовые /api/open/files.zip?kind=rect)
# Для ВСЕХ словарных орнаментов (без s:/n:, ~25-28 уникальных имён) отбираем через DINOv3-S (640px + oval 112px)
# топ-10 кандидатов из 1 000 ковров и пакуем компактный /content/xfind_1000_shortlist.zip
# для локального прогона gemini-3.8-flash (box_2d) и интерактивного HTML-ревьюера.
#
# Только чтение /api/open/... — на сервер НИЧЕГО не пишет!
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
import torch.nn.functional as F

URL = os.environ.get("CPS_URL", "https://studio.carpets.wiki").rstrip("/")
KEY = os.environ.get("CPS_KEY", "").strip()
if "key=" in KEY:
    KEY = urllib.parse.parse_qs(urllib.parse.urlparse(KEY).query).get("key", [""])[0] or KEY.split("key=")[-1]
assert KEY, "задайте CPS_KEY"

TARGET_POOL = int(os.environ.get("X1000_POOL", "1000"))
TOP_RUGS = int(os.environ.get("X1000_TOPK", "10"))
NR_S2 = 35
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
    rotated = False
    if W > 1.05 * H:
        src = np.roll(src, 1, axis=0)
        W, H = H, W
        rotated = True
    sc = side / max(W, H)
    dw, dh = max(32, int(round(W * sc))), max(32, int(round(H * sc)))
    dst = np.array([[0, 0], [dw, 0], [dw, dh], [0, dh]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    # Сохраняем итоговый quad (с учётом поворота если был) для точного обратного перевода box -> raw!
    used_q = [[round(float(p[0] / w), 5), round(float(p[1] / h), 5)] for p in src]
    return cv2.warpPerspective(img, M, (dw, dh), flags=cv2.INTER_AREA), used_q, rotated


def label_of(m):
    mo = m.get("motif") or ""
    if mo:
        return mo
    return ""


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


# ---------- 1. Загружаем карточки, манифест и Tier A ----------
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
TIER_A = {c["id"]: c["quad"] for c in ca.get("candidates") or [] if c["tier"] == "A_auto_98_1pct" and c["id"] in RUGS and not RUGS[c["id"]].get("marks")}
log(f"неразмеченных Tier A: {len(TIER_A)}")

# Отбираем ВСЕ уникальные словарные орнаменты (motif из словаря, без общих s:/n:)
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
        lm = next((m for m in ms if label_of(m)), None)
        lab = label_of(lm) if lm else ""
        if not lab:
            continue
        ms_s = sorted(ms, key=lambda m: (bool(m.get("machine")), -m["box"][2] * m["box"][3]))
        b0 = ms_s[0]["box"]
        area = b0[2] * b0[3]
        if area < 0.0015 or area > 0.20:
            continue
        prio = (0 if not ms_s[0].get("machine") else 1, -len(ms), -area)
        by_lab.setdefault(lab, []).append((prio, {"lab": lab, "rid": rid, "g": g, "boxes_raw": [m["box"] for m in ms_s[:4]], "n": len(ms)}))

REF_QUERIES = []
for lab in sorted(by_lab.keys(), key=lambda l: (-len(by_lab[l]), l)):
    cands = sorted(by_lab[lab], key=lambda x: x[0])
    REF_QUERIES.append(cands[0][1])
log(f"всего словарных орнаментов: {len(REF_QUERIES)}: {[q['lab'] for q in REF_QUERIES]}")

# Формируем пул ровно TARGET_POOL=1000 неразмеченных ковров:
# все Tier A (361) + добираем до 1000 случайными неразмеченными из prod rect (с подтверждёнными углами)
rng = random.Random(2026)
prod_unlabeled = []
for rid, r in sorted(RUGS.items()):
    if rid in TIER_A or r.get("marks"):
        continue
    t = (MF.get(rid) or {}).get("t") or {}
    q = (r.get("layout") or {}).get("quad")
    if t.get("rect") and q and len(q) == 4:
        prod_unlabeled.append(rid)
rng.shuffle(prod_unlabeled)
need_prod = max(0, TARGET_POOL - len(TIER_A))
PROD_PICK = sorted(prod_unlabeled[:need_prod])
TIER_PICK = sorted(TIER_A.keys())
log(f"Пул поиска: {len(TIER_PICK)} Tier A + {len(PROD_PICK)} prod rect = {len(TIER_PICK) + len(PROD_PICK)} неразмеченных ковров")

# ---------- 2. Скачиваем картинки ----------
RECT_IMGS = {}
USED_QUAD = {}    # rid -> quad в координатах raw (для обратного перевода box -> raw!)
RUG_SRC = {}      # rid -> 'tier_a' | 'prod_rect'
RAW_SHAPES = {}

ref_rids = sorted({q["rid"] for q in REF_QUERIES})
log(f"качаю rect+raw для {len(ref_rids)} эталонных ковров…")
ids_q = urllib.parse.quote(",".join(ref_rids), safe=",")
zb_ref = api_get(f"/api/open/files.zip?kind=rect,raw&ids={ids_q}&limit=500")
with zipfile.ZipFile(io.BytesIO(zb_ref)) as z2:
    for nm in z2.namelist():
        if nm.startswith("rect/") and nm.endswith(".jpg"):
            im = cv2.imdecode(np.frombuffer(z2.read(nm), np.uint8), cv2.IMREAD_COLOR)
            if im is not None:
                k = 1200.0 / max(im.shape[:2])
                RECT_IMGS[nm[5:-4]] = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im
        elif nm.startswith("raw/") and nm.endswith(".jpg"):
            im = cv2.imdecode(np.frombuffer(z2.read(nm), np.uint8), cv2.IMREAD_COLOR)
            if im is not None:
                RAW_SHAPES[nm[4:-4]] = im.shape[:2]

clean_refs = []
for u in REF_QUERIES:
    rid = u["rid"]
    if rid not in RECT_IMGS:
        continue
    rh, rw = RAW_SHAPES.get(rid, (1, 1))
    eh, ew = RECT_IMGS[rid].shape[:2]
    if (rw > rh * 1.08 and eh > ew * 1.08) or (rh > rw * 1.08 and ew > eh * 1.08):
        continue
    fw = rect_boxmap(RUGS[rid]["layout"]["quad"])
    u["boxes_rect"] = [fw(b) for b in u["boxes_raw"]]
    clean_refs.append(u)
REF_QUERIES = clean_refs
log(f"чистых эталонов: {len(REF_QUERIES)}")

# Качаем готовые prod rect (быстро, они уже выпрямлены!)
log(f"качаю готовые rect для {len(PROD_PICK)} продовых неразмеченных ковров…")
BATCH_R = 100
for i in range(0, len(PROD_PICK), BATCH_R):
    part = PROD_PICK[i : i + BATCH_R]
    ids_q = urllib.parse.quote(",".join(part), safe=",")
    zb2 = api_get(f"/api/open/files.zip?kind=rect&ids={ids_q}&limit=500")
    with zipfile.ZipFile(io.BytesIO(zb2)) as z2:
        for nm in z2.namelist():
            if nm.startswith("rect/") and nm.endswith(".jpg"):
                rid = nm[5:-4]
                im = cv2.imdecode(np.frombuffer(z2.read(nm), np.uint8), cv2.IMREAD_COLOR)
                if im is not None:
                    k = 1200.0 / max(im.shape[:2])
                    RECT_IMGS[rid] = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im
                    USED_QUAD[rid] = RUGS[rid]["layout"]["quad"]
                    RUG_SRC[rid] = "prod_rect"
    log(f"  prod rect {min(i + BATCH_R, len(PROD_PICK))}/{len(PROD_PICK)}")

# Качаем raw для Tier A и выпрямляем по нашим quad
log(f"качаю raw для {len(TIER_PICK)} ковров Tier A и выпрямляю в rect…")
BATCH_T = 70
for i in range(0, len(TIER_PICK), BATCH_T):
    part = TIER_PICK[i : i + BATCH_T]
    ids_q = urllib.parse.quote(",".join(part), safe=",")
    zb2 = api_get(f"/api/open/files.zip?kind=raw&ids={ids_q}&limit=500")
    with zipfile.ZipFile(io.BytesIO(zb2)) as z2:
        for nm in z2.namelist():
            if nm.startswith("raw/") and nm.endswith(".jpg"):
                rid = nm[4:-4]
                im = cv2.imdecode(np.frombuffer(z2.read(nm), np.uint8), cv2.IMREAD_COLOR)
                if im is not None and rid in TIER_A:
                    rc, uq, _ = rectify_from_quad(im, TIER_A[rid], side=1200)
                    RECT_IMGS[rid] = rc
                    USED_QUAD[rid] = uq
                    RUG_SRC[rid] = "tier_a"
    log(f"  Tier A {min(i + BATCH_T, len(TIER_PICK))}/{len(TIER_PICK)}")

search_rids = sorted(rid for rid in set(PROD_PICK) | set(TIER_PICK) if rid in RECT_IMGS)
all_grid_rids = sorted(set(search_rids) | {u["rid"] for u in REF_QUERIES})
log(f"готово к поиску: {len(search_rids)} неразмеченных ковров (Tier A={sum(1 for r in search_rids if RUG_SRC[r]=='tier_a')}, prod_rect={sum(1 for r in search_rids if RUG_SRC[r]=='prod_rect')})")

# ---------- 3. DINOv3-S сетки на 1000 коврах + отбор топ-10 на каждый орнамент ----------
WF_S = "/content/dinov3_s.safetensors"
if not os.path.exists(WF_S):
    open(WF_S, "wb").write(api_get("/api/open/wfile/dinov3_s"))
net_s = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=False, num_classes=0, dynamic_img_size=True)
net_s.load_state_dict(load_file(WF_S))
net_s = net_s.eval().to(DEV).half() if DEV == "cuda" else net_s.eval()
NP_S = net_s.num_prefix_tokens

log(f"строю сетки DINOv3-S (640px, PCA 128) для {len(all_grid_rids)} ковров…")
with torch.no_grad():
    G = {}
    for idx_g, rid in enumerate(all_grid_rids):
        a = RECT_IMGS[rid]
        h, w = a.shape[:2]
        k = LONG / max(h, w)
        W, H = max(16, int(round(w * k / 16)) * 16), max(16, int(round(h * k / 16)) * 16)
        x = ((cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0 - MU) / SD).transpose(2, 0, 1)[None]
        t = torch.from_numpy(np.ascontiguousarray(x)).to(DEV)
        f = net_s.forward_features(t.half() if DEV == "cuda" else t)[0, NP_S:].float()
        G[rid] = f.reshape(H // 16, W // 16, -1)
    S_ = torch.cat([g.reshape(-1, g.shape[-1])[::11] for g in list(G.values())[:600]])
    mu = S_.mean(0)
    _, _, V = torch.linalg.svd(S_ - mu, full_matrices=False)
    PM = V[:D].T
    G = {k: ((g - mu) @ PM).permute(2, 0, 1).contiguous() for k, g in G.items()}
    GM = {k: g.mean((1, 2)) for k, g in G.items()}
    SH = {}
    for k in search_rids:
        SH.setdefault(tuple(G[k].shape[1:]), []).append(k)
    SHT = {sh: (ids, torch.stack([G[i] for i in ids]), torch.stack([GM[i] for i in ids])) for sh, ids in SH.items()}
log(f"сетки построены ({len(SHT)} форм)")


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


@torch.no_grad()
def emb_dino(crops, batch=256):
    out = []
    for i in range(0, len(crops), batch):
        x = torch.from_numpy(np.stack([prep_dino(c) for c in crops[i : i + batch]])).to(DEV)
        f = net_s.forward_features(x.half() if DEV == "cuda" else x).float()
        out.append(F.normalize(torch.cat([f[:, 0], f[:, NP_S:].mean(1)], 1), dim=1))
    return torch.cat(out, 0) if out else torch.zeros((0, 768), device=DEV)


log(f"отбираю топ-{TOP_RUGS} ковров из {len(search_rids)} для каждого из {len(REF_QUERIES)} орнаментов…")
SHORTLIST = []
need_save_rids = set()

for u in REF_QUERIES:
    boxes = u["boxes_rect"]
    q = qvec(G[u["rid"]], GM[u["rid"]], boxes[0])
    rw, rh = float(np.median([b[2] for b in boxes])), float(np.median([b[3] for b in boxes]))
    best = best_all(q, rw, rh)
    order = [rid for rid, _ in sorted(best.items(), key=lambda t: -t[1])][:NR_S2]

    a0 = RECT_IMGS[u["rid"]]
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
        a = RECT_IMGS[rid]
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
                "rid": rid,
                "src": RUG_SRC[rid],
                "quad": USED_QUAD[rid],
                "dino_box": [round(v, 5) for v in b],
                "s_dino": round(sc, 4),
                "s1": round(float(s1v), 4),
            }
    top_k = sorted(best_per_rug.values(), key=lambda t: -t["s_dino"])[:TOP_RUGS]
    SHORTLIST.append({"lab": u["lab"], "q_rid": u["rid"], "q_g": u["g"], "q_box": boxes[0], "q_box_raw": u["boxes_raw"][0], "candidates": top_k})
    need_save_rids.add(u["rid"])
    for c in top_k:
        need_save_rids.add(c["rid"])
    log(f"  {u['lab']:18s} -> top1={top_k[0]['rid']} [{top_k[0]['src']}] (s_dino={top_k[0]['s_dino']:.3f})")

# ---------- 4. Пакуем компактный zip (shortlist.json + rect 1024px) ----------
zip_path = os.path.join(OUT, "xfind_1000_shortlist.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zout:
    zout.writestr("shortlist.json", json.dumps({
        "n_pool": len(search_rids),
        "n_tier_a": sum(1 for r in search_rids if RUG_SRC[r] == "tier_a"),
        "n_prod_rect": sum(1 for r in search_rids if RUG_SRC[r] == "prod_rect"),
        "n_motifs": len(SHORTLIST),
        "top_k": TOP_RUGS,
        "shortlist": SHORTLIST,
    }, ensure_ascii=False, indent=1))
    for rid in sorted(need_save_rids):
        im = RECT_IMGS[rid]
        k = 1024.0 / max(im.shape[:2])
        if k < 1:
            im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        _, jb = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 86])
        zout.writestr(f"rect/{rid}.jpg", jb.tobytes())

log(f"готово: {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB, {len(need_save_rids)} уникальных картинок)")
