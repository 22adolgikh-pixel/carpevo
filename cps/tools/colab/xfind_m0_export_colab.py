# xfind_m0_export_colab.py — быстрый прогон базового M0 (DINOv3-S 112px) + Google SigLIP 2
# на пуле из 480 ковров (включая 100 новых автовыпрямленных Tier A) и экспорт компактного
# архива /content/xfind_m0_top10_bundle.zip для локального переранжирования через Gemini VLM.
#
# Только чтение /api/open/... — на сервер НИЧЕГО не загружается!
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

POOL_SIZE = int(os.environ.get("XF_POOL", "480"))
NR = int(os.environ.get("XF_NR", "60"))
TOPK = 10
SCALES = (0.6, 0.78, 1.0, 1.28, 1.6)
BETA = 0.5
QW = 0.6
LONG = 640
D = 128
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
MU = np.array([0.485, 0.456, 0.406], np.float32)
SD = np.array([0.229, 0.224, 0.225], np.float32)
log("устройство:", DEV)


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


def crop_oval(a, box, S=112, ctx=0.15, mask_oval=True):
    h, w = a.shape[:2]
    x, y, bw, bh = box
    cx, cy = (x + bw / 2) * w, (y + bh / 2) * h
    side = max(bw * w, bh * h) * (1 + 2 * ctx)
    if side < 4:
        side = 4.0
    M = np.array([[side / S, 0, cx - side / 2], [0, side / S, cy - side / 2]], np.float32)
    c = cv2.warpAffine(a, M, (S, S), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    if mask_oval:
        m = np.zeros((S, S), np.uint8)
        cv2.ellipse(m, (S // 2, S // 2), (max(2, int(round(bw * w / side * S / 2))), max(2, int(round(bh * h / side * S / 2)))), 0, 0, 360, 255, -1)
        c = np.where(m[:, :, None] > 0, c, np.uint8(127))
    return c


def prep_dino(c):
    return ((np.ascontiguousarray(c)[:, :, ::-1].astype(np.float32) / 255.0 - MU) / SD).transpose(2, 0, 1)


def prep_siglip(c):
    return ((np.ascontiguousarray(c)[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)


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

TIER_A_QUADS = {}
if os.path.exists("/content/corner_auto_accept_candidates.json"):
    ca = json.load(open("/content/corner_auto_accept_candidates.json", encoding="utf-8"))
    for c in ca.get("candidates") or []:
        if c["tier"] == "A_auto_98_1pct" and c["id"] in RUGS:
            TIER_A_QUADS[c["id"]] = c["quad"]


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


def has_raw_rect(rid):
    t = (MF.get(rid) or {}).get("t") or {}
    q = ((RUGS.get(rid) or {}).get("layout") or {}).get("quad")
    return bool(t.get("raw") and t.get("rect") and q and len(q) == 4)


GT_RAW = {}
QUERIES = []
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

rng = random.Random(42)
tier_a_pool = [rid for rid in sorted(TIER_A_QUADS) if rid not in named_rugs and not RUGS[rid].get("marks")]
rng.shuffle(tier_a_pool)
tier_a_pick = tier_a_pool[:100]

other_rect = [rid for rid in sorted(RUGS) if rid not in named_rugs and rid not in set(tier_a_pick) and has_raw_rect(rid)]
rng.shuffle(other_rect)
other_pick = other_rect[: max(0, POOL_SIZE - len(named_rugs) - len(tier_a_pick))]
POOL_ALL = sorted(named_rugs | set(other_pick) | set(tier_a_pick))
log(f"Пул: {len(POOL_ALL)} (названных={len(named_rugs)}, продовых={len(other_pick)}, Tier A={len(tier_a_pick)})")

# Качаем только raw (и для Tier A строим rect для красивой визуализации в discovery-листе; для M0 используется raw!)
DIR_RAW = "/content/xf_raw"
os.makedirs(DIR_RAW, exist_ok=True)
BATCH = 60
for i in range(0, len(POOL_ALL), BATCH):
    part = POOL_ALL[i : i + BATCH]
    ids_q = urllib.parse.quote(",".join(part), safe=",")
    zb2 = api_get(f"/api/open/files.zip?kind=raw&ids={ids_q}&limit=500")
    with zipfile.ZipFile(io.BytesIO(zb2)) as z2:
        for nm in z2.namelist():
            if nm.startswith("raw/") and nm.endswith(".jpg"):
                open(os.path.join(DIR_RAW, nm[4:-4] + ".jpg"), "wb").write(z2.read(nm))
log("raw-фото скачаны")

IMG_CACHE = {}


def get_img(rid, side=1400):
    c = IMG_CACHE.get(rid)
    if c is None:
        a = cv2.imread(os.path.join(DIR_RAW, rid + ".jpg"))
        if a is None:
            return None
        k = 1400.0 / max(a.shape[:2])
        if k < 1:
            a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        IMG_CACHE[rid] = a
        c = a
    if side < 1400:
        k = side / max(c.shape[:2])
        return cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else c
    return c


POOL_VALID = [rid for rid in POOL_ALL if os.path.exists(os.path.join(DIR_RAW, rid + ".jpg"))]
POOL_SET = set(POOL_VALID)

# Исключаем rot90 как в предыдущем бенчмарке (чтобы цифры M0 совпадали 1-в-1!)
# Быстрая проверка по layout.quad (если W > 1.05*H)
ROT90_SET = set()
for rid in named_rugs:
    if rid not in POOL_SET:
        continue
    a = get_img(rid)
    q = (RUGS[rid].get("layout") or {}).get("quad")
    if a is None or not q:
        continue
    h, w = a.shape[:2]
    src = np.array([[p[0] * w, p[1] * h] for p in q], np.float32)
    W = 0.5 * (np.linalg.norm(src[1] - src[0]) + np.linalg.norm(src[2] - src[3]))
    H = 0.5 * (np.linalg.norm(src[3] - src[0]) + np.linalg.norm(src[2] - src[1]))
    if W > 1.08 * H:
        ROT90_SET.add(rid)

clean_q = []
for u in QUERIES:
    if u["rid"] not in POOL_SET or u["rid"] in ROT90_SET:
        continue
    ex = twins_of(RUGS[u["rid"]]) | {u["rid"]} | ROT90_SET
    if any(rid not in ex and u["lab"] in labs for rid, labs in GT_RAW.items() if rid in POOL_SET):
        clean_q.append(u)
QUERIES = clean_q
log(f"Валидных запросов: {len(QUERIES)} (rot90 исключено: {len(ROT90_SET)})")

# ---------- 2. DINOv3-S (M0) ----------
WF_S = "/content/dinov3_s.safetensors"
if not os.path.exists(WF_S):
    open(WF_S, "wb").write(api_get("/api/open/wfile/dinov3_s"))
net_s = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=False, num_classes=0, dynamic_img_size=True)
net_s.load_state_dict(load_file(WF_S))
net_s = net_s.eval().to(DEV).half() if DEV == "cuda" else net_s.eval()
NP_S = net_s.num_prefix_tokens

log("строю сетки DINOv3-S (640px, PCA 128)…")
with torch.no_grad():
    G = {}
    for rid in POOL_VALID:
        a = get_img(rid, 1200)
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
    for k, g in G.items():
        SH.setdefault(tuple(g.shape[1:]), []).append(k)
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


log("гоню M0 (DINOv3-S 112px)…")
M0_ITEMS = []
DISCOVERIES = []
for qi, u in enumerate(QUERIES):
    boxes = u["boxes_raw"]
    q = qvec(G[u["rid"]], GM[u["rid"]], boxes[0])
    rw, rh = float(np.median([b[2] for b in boxes])), float(np.median([b[3] for b in boxes]))
    ex = twins_of(RUGS[u["rid"]]) | {u["rid"]} | ROT90_SET
    best = best_all(q, rw, rh)
    order = [rid for rid, _ in sorted(best.items(), key=lambda t: -t[1]) if rid not in ex][:NR]

    a0 = get_img(u["rid"])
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
        a = get_img(rid)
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
            best_per_rug[rid] = {"rid": rid, "box": [round(v, 5) for v in b], "s_dino": round(sc, 4), "s1": round(float(s1v), 4)}
    top10 = sorted(best_per_rug.values(), key=lambda t: -t["s_dino"])[:TOPK]
    for x in top10:
        x["rug_hit"] = bool(u["lab"] in GT_RAW.get(x["rid"], {}))
        x["box_hit"] = bool(any(box_match(x["box"], gb) for gb in GT_RAW.get(x["rid"], {}).get(u["lab"], [])))
        x["is_tier_a"] = bool(x["rid"] in TIER_A_QUADS)
        if x["rid"] not in named_rugs and x["s_dino"] >= 0.80:
            DISCOVERIES.append({"q_rid": u["rid"], "q_box": boxes[0], "lab": u["lab"], "t_rid": x["rid"], "t_box": x["box"], "s_dino": x["s_dino"], "is_tier_a": x["is_tier_a"]})
    M0_ITEMS.append({"qi": qi, "rid": u["rid"], "g": u["g"], "lab": u["lab"], "boxes": boxes[:4], "top10": top10})
    if (qi + 1) % 40 == 0 or (qi + 1) == len(QUERIES):
        log(f"  M0 {qi + 1}/{len(QUERIES)}")

del net_s, G, GM, SHT
torch.cuda.empty_cache()

# ---------- 3. Google SigLIP 2 переранжирование поверх M0 top-10 ----------
log("загружаю Google SigLIP 2 (vit_base_patch16_siglip_224.v2_webli)…")
net_sig = timm.create_model("vit_base_patch16_siglip_224.v2_webli", pretrained=True, num_classes=0).eval().to(DEV)
if DEV == "cuda":
    net_sig = net_sig.half()


@torch.no_grad()
def emb_sig(crops, batch=128):
    out = []
    for i in range(0, len(crops), batch):
        x = torch.from_numpy(np.stack([prep_siglip(c) for c in crops[i : i + batch]])).to(DEV)
        v = net_sig(x.half() if DEV == "cuda" else x).float()
        out.append(F.normalize(v, dim=1))
    return torch.cat(out, 0)


for it in M0_ITEMS:
    a0 = get_img(it["rid"])
    q_crops = []
    for b in it["boxes"]:
        c = crop_oval(a0, b, S=224)
        for fl in (0, 1):
            cf = c[:, ::-1] if fl else c
            for rot in range(4):
                q_crops.append(np.ascontiguousarray(np.rot90(cf, rot)))
    QV = emb_sig(q_crops)
    c_crops = [crop_oval(get_img(x["rid"]), x["box"], S=224) for x in it["top10"]]
    CV = emb_sig(c_crops)
    s_sig = (CV @ QV.T).max(1).values.cpu().numpy()
    for x, sv in zip(it["top10"], s_sig):
        x["s_sig"] = round(float(sv), 4)


def score_ranking(items, key_fn):
    n = max(1, len(items))
    r1 = r5 = r10 = b1 = b5 = b10 = 0
    mrr_b = []
    for it in items:
        rk = sorted(it["top10"], key=key_fn, reverse=True)
        rh = [x["rug_hit"] for x in rk]
        bh = [x["box_hit"] for x in rk]
        if any(rh[:1]): r1 += 1
        if any(rh[:5]): r5 += 1
        if any(rh[:10]): r10 += 1
        if any(bh[:1]): b1 += 1
        if any(bh[:5]): b5 += 1
        if any(bh[:10]): b10 += 1
        mrr_b.append(next((1.0 / (i + 1) for i, ok in enumerate(bh) if ok), 0.0))
    return {"box@1": round(b1 / n, 3), "box@5": round(b5 / n, 3), "box@10": round(b10 / n, 3),
            "rug@1": round(r1 / n, 3), "rug@5": round(r5 / n, 3), "MRR_b": round(float(np.mean(mrr_b)), 3)}


sig_summary = {}
for tag, fn in (
    ("M0_dino3s_solo", lambda x: x["s_dino"]),
    ("M0_siglip2_solo", lambda x: x["s_sig"]),
    ("M0_ens_50_50", lambda x: 0.5 * x["s_dino"] + 0.5 * x["s_sig"]),
    ("M0_ens_70_30", lambda x: 0.7 * x["s_dino"] + 0.3 * x["s_sig"]),
    ("M0_ens_80_20", lambda x: 0.8 * x["s_dino"] + 0.2 * x["s_sig"]),
):
    sig_summary[tag] = score_ranking(M0_ITEMS, fn)
    log(f"  {tag:18s}: {sig_summary[tag]}")

# ---------- 4. Упаковываем готовые композитные листы (для Gemini VLM) + discovery-пары в zip ----------
log("собираю xfind_m0_top10_bundle.zip для локального Gemini VLM…")


def make_query_sheet(it):
    """Один лист на запрос: сверху QUERY (овал + широкий контекст), снизу 2×5 пронумерованных кандидатов #1..#10 (овалы 200px)."""
    T = 200
    a0 = get_img(it["rid"])
    q_oval = crop_oval(a0, it["boxes"][0], S=T, ctx=0.15, mask_oval=True)
    q_ctx = crop_oval(a0, it["boxes"][0], S=T, ctx=0.45, mask_oval=False)
    # Рисуем зелёную рамку внутри контекстного кропа
    m_px = int(T * 0.45 / (1 + 2 * 0.45))
    cv2.rectangle(q_ctx, (m_px, m_px), (T - m_px, T - m_px), (0, 230, 0), 2)

    def label_tile(im, txt, bg=(25, 25, 25), fg=(255, 255, 255)):
        bar = np.full((26, im.shape[1], 3), bg, np.uint8)
        cv2.putText(bar, txt, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, fg, 1, cv2.LINE_AA)
        return np.vstack([bar, im])

    top_row = np.full((T + 26, 5 * T, 3), 30, np.uint8)
    t_qo = label_tile(q_oval, "QUERY (OVAL)", bg=(15, 70, 15))
    t_qc = label_tile(q_ctx, "QUERY (CONTEXT)", bg=(15, 70, 15))
    top_row[:, 0:T] = t_qo
    top_row[:, T + 10 : 2 * T + 10] = t_qc
    cv2.putText(top_row, f"Compare QUERY motif vs candidates #1..#10", (2 * T + 30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 235, 235), 2, cv2.LINE_AA)
    cv2.putText(top_row, f"Ignore color swaps; match ornament SHAPE & STRUCTURE", (2 * T + 30, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 220, 180), 1, cv2.LINE_AA)

    cells = []
    for k, x in enumerate(it["top10"], 1):
        ca = get_img(x["rid"])
        co = crop_oval(ca, x["box"], S=T, ctx=0.15, mask_oval=True)
        cells.append(label_tile(co, f"#{k}", bg=(40, 40, 60), fg=(255, 235, 120)))
    while len(cells) < 10:
        cells.append(np.full((T + 26, T, 3), 30, np.uint8))
    r1 = np.hstack(cells[:5])
    r2 = np.hstack(cells[5:10])
    sep = np.full((8, 5 * T, 3), 180, np.uint8)
    return np.vstack([top_row, sep, r1, r2])


# Отбираем до 40 разнообразных discovery-пар на неразмеченных коврах (в приоритете Tier A)
DISCOVERIES.sort(key=lambda d: (-int(d["is_tier_a"]), -d["s_dino"]))
picked_disc = []
seen_lab = {}
seen_pair = set()
for d in DISCOVERIES:
    if seen_lab.get(d["lab"], 0) >= 5 or (d["q_rid"], d["t_rid"]) in seen_pair:
        continue
    seen_lab[d["lab"]] = seen_lab.get(d["lab"], 0) + 1
    seen_pair.add((d["q_rid"], d["t_rid"]))
    picked_disc.append(d)
    if len(picked_disc) >= 40:
        break

bundle_path = os.path.join(OUT, "xfind_m0_top10_bundle.zip")
with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as zout:
    zout.writestr("meta.json", json.dumps({
        "n_queries": len(M0_ITEMS),
        "n_pool": len(POOL_VALID),
        "nr": NR,
        "siglip_summary": sig_summary,
        "items": M0_ITEMS,
        "discoveries": picked_disc,
    }, ensure_ascii=False, indent=1))
    for it in M0_ITEMS:
        sh = make_query_sheet(it)
        _, jb = cv2.imencode(".jpg", sh, [cv2.IMWRITE_JPEG_QUALITY, 85])
        zout.writestr(f"sheets/q_{it['qi']:03d}.jpg", jb.tobytes())
    # Пары для строгой попарной VLM-проверки на новых неразмеченных коврах
    for di, d in enumerate(picked_disc):
        qa = get_img(d["q_rid"])
        ta = get_img(d["t_rid"])
        T = 240
        qo = crop_oval(qa, d["q_box"], S=T, ctx=0.15, mask_oval=True)
        qc = crop_oval(qa, d["q_box"], S=T, ctx=0.40, mask_oval=False)
        to = crop_oval(ta, d["t_box"], S=T, ctx=0.15, mask_oval=True)
        tc = crop_oval(ta, d["t_box"], S=T, ctx=0.40, mask_oval=False)
        bar_q = np.full((26, 2 * T, 3), (20, 65, 20), np.uint8)
        cv2.putText(bar_q, "LEFT: QUERY ORNAMENT (oval + context)", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        bar_t = np.full((26, 2 * T, 3), (20, 45, 75), np.uint8)
        cv2.putText(bar_t, "RIGHT: CANDIDATE ON OTHER RUG (oval + context)", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        left_p = np.vstack([bar_q, np.hstack([qo, qc])])
        right_p = np.vstack([bar_t, np.hstack([to, tc])])
        sep = np.full((left_p.shape[0], 10, 3), 200, np.uint8)
        pair_img = np.hstack([left_p, sep, right_p])
        _, jb = cv2.imencode(".jpg", pair_img, [cv2.IMWRITE_JPEG_QUALITY, 86])
        zout.writestr(f"disc/pair_{di:02d}.jpg", jb.tobytes())

log(f"готово: {bundle_path} ({os.path.getsize(bundle_path) / 1e6:.1f} MB), discoveries={len(picked_disc)}")
