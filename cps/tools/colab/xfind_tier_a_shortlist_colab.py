# xfind_tier_a_shortlist_colab.py — Шаг 1 сквозного пилота:
# Для 20 различных названных орнаментов словаря (по 1 лучшему эталону на орнамент)
# отбираем через DINOv3-S топ-5 кандидатов среди ВСЕХ 393 новых автовыпрямленных ковров Tier A
# (из corner_auto_accept_candidates.json) и упаковываем компактный zip для локальной локализации
# через gemini-3.8-flash (native box_2d).
#
# Только чтение /api/open/... — на сервер ничего не записывает.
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

MAX_MOTIFS = int(os.environ.get("PILOT_MOTIFS", "20"))
TOP_RUGS = int(os.environ.get("PILOT_TOPK", "5"))
NR_S2 = 25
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


# ---------- 1. Карточки, манифест и все 393 Tier A ковров ----------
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
log(f"новых неразмеченных ковров Tier A: {len(TIER_A)}")

# Отбираем по 1 лучшему, чёткому эталону на каждый уникальный названный орнамент (до MAX_MOTIFS)
# Предпочитаем ручные подтверждённые рамки адекватного размера (площадь 0.002 .. 0.12) на неповёрнутых rect-коврах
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
        if area < 0.0015 or area > 0.18:
            continue
        # Приоритет: конкретные словарные орнаменты (без s: и n:) с >= 2 подтверждениями, ручные
        prio = (
            0 if (not lab.startswith(("s:", "n:"))) else 1,
            0 if not ms_s[0].get("machine") else 1,
            -len(ms),
            -area,
        )
        by_lab.setdefault(lab, []).append((prio, {"lab": lab, "rid": rid, "g": g, "boxes_raw": [m["box"] for m in ms_s[:4]], "n": len(ms)}))

REF_QUERIES = []
# Сначала конкретные словарные, потом остальные, до MAX_MOTIFS
lab_order = sorted(by_lab.keys(), key=lambda l: (0 if not l.startswith(("s:", "n:")) else 1, -len(by_lab[l]), l))
for lab in lab_order:
    cands = sorted(by_lab[lab], key=lambda x: x[0])
    REF_QUERIES.append(cands[0][1])
    if len(REF_QUERIES) >= MAX_MOTIFS:
        break
log(f"отобрано {len(REF_QUERIES)} уникальных орнаментов: {[q['lab'] for q in REF_QUERIES]}")

# ---------- 2. Скачиваем rect эталонов и raw всех 393 Tier A (и выпрямляем их по quad!) ----------
ref_rids = sorted({q["rid"] for q in REF_QUERIES})
tier_rids = sorted(TIER_A.keys())
RECT_IMGS = {}
RAW_SHAPES = {}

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

# Переводим рамки эталонов в rect-координаты (отсеивая редкий rot90)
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
log(f"чистых эталонов (без rot90): {len(REF_QUERIES)}")

log(f"качаю raw для {len(tier_rids)} новых ковров Tier A и выпрямляю в rect по quad…")
BATCH = 70
for i in range(0, len(tier_rids), BATCH):
    part = tier_rids[i : i + BATCH]
    ids_q = urllib.parse.quote(",".join(part), safe=",")
    zb2 = api_get(f"/api/open/files.zip?kind=raw&ids={ids_q}&limit=500")
    with zipfile.ZipFile(io.BytesIO(zb2)) as z2:
        for nm in z2.namelist():
            if nm.startswith("raw/") and nm.endswith(".jpg"):
                rid = nm[4:-4]
                im = cv2.imdecode(np.frombuffer(z2.read(nm), np.uint8), cv2.IMREAD_COLOR)
                if im is not None and rid in TIER_A:
                    RECT_IMGS[rid] = rectify_from_quad(im, TIER_A[rid], side=1200)
    log(f"  Tier A {min(i + BATCH, len(tier_rids))}/{len(tier_rids)}")

tier_valid = [rid for rid in tier_rids if rid in RECT_IMGS]
all_valid = sorted(set(tier_valid) | {u["rid"] for u in REF_QUERIES})
log(f"выпрямлено Tier A: {len(tier_valid)}, всего в сетке DINOv3-S: {len(all_valid)}")

# ---------- 3. DINOv3-S сетки на rect + быстрый отбор топ-5 Tier A на каждый орнамент ----------
WF_S = "/content/dinov3_s.safetensors"
if not os.path.exists(WF_S):
    open(WF_S, "wb").write(api_get("/api/open/wfile/dinov3_s"))
net_s = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=False, num_classes=0, dynamic_img_size=True)
net_s.load_state_dict(load_file(WF_S))
net_s = net_s.eval().to(DEV).half() if DEV == "cuda" else net_s.eval()
NP_S = net_s.num_prefix_tokens

log("строю сетки DINOv3-S (640px, PCA 128) на rect…")
with torch.no_grad():
    G = {}
    for rid in all_valid:
        a = RECT_IMGS[rid]
        h, w = a.shape[:2]
        k = LONG / max(h, w)
        W, H = max(16, int(round(w * k / 16)) * 16), max(16, int(round(h * k / 16)) * 16)
        x = ((cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0 - MU) / SD).transpose(2, 0, 1)[None]
        t = torch.from_numpy(np.ascontiguousarray(x)).to(DEV)
        f = net_s.forward_features(t.half() if DEV == "cuda" else t)[0, NP_S:].float()
        G[rid] = f.reshape(H // 16, W // 16, -1)
    S_ = torch.cat([g.reshape(-1, g.shape[-1])[::7] for g in G.values()])
    mu = S_.mean(0)
    _, _, V = torch.linalg.svd(S_ - mu, full_matrices=False)
    PM = V[:D].T
    G = {k: ((g - mu) @ PM).permute(2, 0, 1).contiguous() for k, g in G.items()}
    GM = {k: g.mean((1, 2)) for k, g in G.items()}
    SH = {}
    for k in tier_valid:
        SH.setdefault(tuple(G[k].shape[1:]), []).append(k)
    SHT = {sh: (ids, torch.stack([G[i] for i in ids]), torch.stack([GM[i] for i in ids])) for sh, ids in SH.items()}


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


log(f"отбираю топ-{TOP_RUGS} Tier A ковров для каждого из {len(REF_QUERIES)} орнаментов…")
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
            best_per_rug[rid] = {"rid": rid, "dino_box": [round(v, 5) for v in b], "s_dino": round(sc, 4), "s1": round(float(s1v), 4)}
    top_k = sorted(best_per_rug.values(), key=lambda t: -t["s_dino"])[:TOP_RUGS]
    SHORTLIST.append({"lab": u["lab"], "q_rid": u["rid"], "q_box": boxes[0], "candidates": top_k})
    need_save_rids.add(u["rid"])
    for c in top_k:
        need_save_rids.add(c["rid"])
    log(f"  {u['lab']:18s} -> top1={top_k[0]['rid']} (s_dino={top_k[0]['s_dino']:.3f})")

# ---------- 4. Пакуем компактный zip (только нужные rect 1024px + shortlist.json) ----------
zip_path = os.path.join(OUT, "xfind_tier_a_shortlist.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zout:
    zout.writestr("shortlist.json", json.dumps({
        "n_tier_a_pool": len(tier_valid),
        "n_motifs": len(SHORTLIST),
        "top_k": TOP_RUGS,
        "shortlist": SHORTLIST,
    }, ensure_ascii=False, indent=1))
    for rid in sorted(need_save_rids):
        im = RECT_IMGS[rid]
        k = 1024.0 / max(im.shape[:2])
        if k < 1:
            im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        _, jb = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])
        zout.writestr(f"rect/{rid}.jpg", jb.tobytes())

log(f"готово: {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB, {len(need_save_rids)} картинок)")
