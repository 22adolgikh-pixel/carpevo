# rect_vs_raw_eval_colab.py — A/B-проверка гипотезы выпрямления ковров:
#   raw (исходное фото без выпрямления) vs rect (4 угла, гомография) vs mesh (выпрямленный край, лоскут Кунса).
#
# Тест A (rep_eval): поиск повторов узоров внутри ковра (rug_match.find_repeats v2, 1 и 3 образца).
# Тест B (elem_eval): узнавание названий узоров между коврами (dinov3_elem, овальная вырезка, 8 поворотов: top-1/3/6 + AUC).
# Тест C (без узоров): визуальный контактный лист raw | rect | mesh для 9 контрастных ковров без размеченных узоров.
#
# Только чтение /api/open/... — на сервер ничего не пишет.
import io
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
import zipfile
import cv2
import numpy as np

sys.path.insert(0, "/content")
import rug_match

URL = os.environ.get("CPS_URL", "https://studio.carpets.wiki").rstrip("/")
KEY = os.environ.get("CPS_KEY", "").strip()
if "key=" in KEY:
    KEY = urllib.parse.parse_qs(urllib.parse.urlparse(KEY).query).get("key", [""])[0] or KEY.split("key=")[-1]
assert KEY, "задайте CPS_KEY"

MAX_REP_GROUPS = int(os.environ.get("RR_MAX_GROUPS", "80"))
OUT = "/content"
T0 = time.time()


def log(*a):
    print("[%4.0fs]" % (time.time() - T0), *a, flush=True)


def api_get(path, timeout=600):
    sep = "&" if "?" in path else "?"
    url = f"{URL}{path}{sep}key={urllib.parse.quote(KEY)}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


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


def quad_skew(q, raw_shape):
    """Оценка геометрического искажения исходного фото:
    - corner_dev: максимальное отклонение угла quad от прямоугольного bounding box (в долях диагонали)
    - tilt_deg: средний наклон сторон от горизонтали/вертикали (в градусах)
    - bg_share: доля кадра, занятая фоном вне quad (1 - area(quad))
    """
    h, w = raw_shape[:2]
    pts = np.array([[p[0] * w, p[1] * h] for p in q], np.float64)
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    diag = math.hypot(bw, bh)
    # Расстояние каждого угла до ближайшего угла bbox
    bbox = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
    cdev = max(float(np.min(np.linalg.norm(bbox - p, axis=1))) / diag for p in pts)
    # Углы сторон относительно ближайшей оси (0 или 90 deg)
    angs = []
    for i in range(4):
        d = pts[(i + 1) % 4] - pts[i]
        a = abs(math.degrees(math.atan2(d[1], d[0]))) % 90.0
        angs.append(min(a, 90.0 - a))
    tilt = float(max(angs))
    area = 0.5 * abs(sum(q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1] for i in range(4)))
    return {"cdev": round(cdev, 4), "tilt": round(tilt, 2), "bg": round(max(0.0, 1.0 - area), 3)}


def is_rotated_mismatch(raw_img, rect_img):
    """True если rect повернут на 90° относительно raw (landscape <-> portrait)."""
    rh, rw = raw_img.shape[:2]
    eh, ew = rect_img.shape[:2]
    return (rw > rh * 1.08 and eh > ew * 1.08) or (rh > rw * 1.08 and ew > eh * 1.08)


def edge_fix_of(r):
    L = (r or {}).get("layout") or {}
    e = L.get("edge") or L.get("edge_fix")
    return e if isinstance(e, dict) and e else None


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


# ---------- 1. Загружаем карточки и манифест ----------
log("качаю cards.zip?live=1 …")
zb = api_get("/api/open/cards.zip?live=1", timeout=600)
Z = zipfile.ZipFile(io.BytesIO(zb))
RUGS = {}
for n in Z.namelist():
    if n.startswith("rugs/") and n.endswith(".json"):
        r = json.loads(Z.read(n))
        RUGS[r["id"]] = r
log("живых карточек:", len(RUGS))

log("качаю manifest?live=1 …")
mf = json.loads(api_get("/api/open/manifest?live=1", timeout=120))
MF = {x["id"]: x for x in mf["rugs"]}

RECT_OK = ("confirmed", "auto", "human", "ok", "accepted")


def has_all_kinds(rid):
    m = MF.get(rid) or {}
    t = m.get("t") or {}
    r = RUGS.get(rid) or {}
    L = r.get("layout") or {}
    q = L.get("quad")
    return bool(t.get("raw") and t.get("rect") and t.get("mesh") and q and len(q) == 4)


# ---------- 2. Отбираем выборки A (rep_eval), B (elem_eval), C (без узоров) ----------
# Set A: группы >= 3 подтверждённых рамок (1-в-1 логика _rep_eval_groups)
rep_groups = []
for rid, r in RUGS.items():
    if r.get("hidden") or not has_all_kinds(rid):
        continue
    G = {}
    for m in r.get("marks") or []:
        if m.get("status") == "confirmed" and isinstance(m.get("box"), list) and len(m["box"]) == 4:
            G.setdefault(m.get("group") or m["id"], []).append(m)
    for g, ms in G.items():
        if len(ms) >= 3:
            ms.sort(key=lambda m: (bool(m.get("machine")), m["id"]))
            rep_groups.append((rid, g, ms))
rep_groups.sort(key=lambda t: (t[0], t[2][0]["id"]))
if len(rep_groups) > MAX_REP_GROUPS:
    step = len(rep_groups) / float(MAX_REP_GROUPS)
    rep_groups = [rep_groups[int(i * step)] for i in range(MAX_REP_GROUPS)]
log(f"Set A (rep_eval): {len(rep_groups)} групп на {len({t[0] for t in rep_groups})} коврах")

# Set B: подтверждённые названные группы элементов (1-в-1 логика elem_name.units)
elem_units = []
for rid, r in RUGS.items():
    if r.get("hidden") or not has_all_kinds(rid):
        continue
    G = {}
    for m in r.get("marks") or []:
        if m.get("status") == "confirmed" and isinstance(m.get("box"), list) and len(m["box"]) == 4:
            G.setdefault(m.get("group") or m["id"], []).append(m)
    for g, ms in G.items():
        ms.sort(key=lambda m: (bool(m.get("by") == "machine" or m.get("auto") or m.get("machine")), -m["box"][2] * m["box"][3]))
        lm = next((m for m in ms if label_of(m)), None)
        lab = label_of(lm) if lm else ""
        if lab:
            elem_units.append({"rid": rid, "g": g, "box": ms[0]["box"], "lab": lab, "n": len(ms)})
log(f"Set B (elem_eval): {len(elem_units)} названных групп ({len({u['lab'] for u in elem_units})} уникальных меток) на {len({u['rid'] for u in elem_units})} коврах")

# Set C: ковры БЕЗ размеченных узоров (с готовыми raw/rect/mesh) для визуального сравнения
unlabeled_cands = []
for rid, r in RUGS.items():
    if r.get("hidden") or not has_all_kinds(rid):
        continue
    if r.get("marks"):
        continue
    q = (r.get("layout") or {}).get("quad")
    # грубая оценка перекоса по нормализованным координатам
    pts = np.array(q, np.float64)
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    diag = math.hypot(max(1e-4, x1 - x0), max(1e-4, y1 - y0))
    bbox = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    cdev = max(float(np.min(np.linalg.norm(bbox - p, axis=1))) / diag for p in pts)
    area = 0.5 * abs(sum(q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1] for i in range(4)))
    unlabeled_cands.append((rid, cdev, 1.0 - area, bool(edge_fix_of(r))))

unlabeled_cands.sort(key=lambda x: x[1])
# 3 ровных, 3 средних/с правкой края, 3 сильно перекошенных
n_u = len(unlabeled_cands)
c_straight = [x[0] for x in unlabeled_cands[:3]]
c_edge = [x[0] for x in unlabeled_cands if x[3]][:3]
if len(c_edge) < 3:
    c_edge += [x[0] for x in unlabeled_cands[n_u // 2 : n_u // 2 + 6] if x[0] not in c_straight and x[0] not in c_edge][: 3 - len(c_edge)]
c_skewed = [x[0] for x in unlabeled_cands[-10:][::-1] if x[0] not in c_straight and x[0] not in c_edge][:3]
unlabeled_ids = c_straight + c_edge + c_skewed
log(f"Set C (без узоров, визуальный тест): {len(unlabeled_ids)} ковров ({unlabeled_ids})")

# ---------- 3. Скачиваем картинки (raw, rect, mesh) пачками ----------
need_ids = sorted({t[0] for t in rep_groups} | {u["rid"] for u in elem_units} | set(unlabeled_ids))
log(f"качаю raw/rect/mesh для {len(need_ids)} уникальных ковров…")
IMGS = {rid: {} for rid in need_ids}
BATCH = 60
for i in range(0, len(need_ids), BATCH):
    part = need_ids[i : i + BATCH]
    ids_q = urllib.parse.quote(",".join(part), safe=",")
    zb2 = api_get(f"/api/open/files.zip?kind=raw,rect,mesh&ids={ids_q}&limit=500", timeout=600)
    z2 = zipfile.ZipFile(io.BytesIO(zb2))
    for nm in z2.namelist():
        if not nm.endswith(".jpg") or "/" not in nm:
            continue
        kind, fn = nm.split("/", 1)
        rid = fn[:-4]
        if rid in IMGS and kind in ("raw", "rect", "mesh"):
            IMGS[rid][kind] = z2.read(nm)
    log(f"  пачка {i + len(part)}/{len(need_ids)}")

ok_imgs = sum(1 for rid in need_ids if len(IMGS[rid]) == 3)
log(f"полный комплект raw+rect+mesh скачан для {ok_imgs}/{len(need_ids)} ковров")

# Предвычисляем геометрию и флаг rot90 для каждого ковра
GEO = {}
for rid in need_ids:
    if len(IMGS[rid]) < 3:
        continue
    raw_im = cv2.imdecode(np.frombuffer(IMGS[rid]["raw"], np.uint8), cv2.IMREAD_COLOR)
    rect_im = cv2.imdecode(np.frombuffer(IMGS[rid]["rect"], np.uint8), cv2.IMREAD_COLOR)
    if raw_im is None or rect_im is None:
        continue
    q = (RUGS[rid].get("layout") or {}).get("quad")
    sk = quad_skew(q, raw_im.shape)
    sk["rot90"] = is_rotated_mismatch(raw_im, rect_im)
    sk["edge_fix"] = bool(edge_fix_of(RUGS[rid]))
    GEO[rid] = sk

rot_cnt = sum(1 for g in GEO.values() if g["rot90"])
skew_med = float(np.median([g["cdev"] for g in GEO.values()])) if GEO else 0.0
log(f"геометрия посчитана: {len(GEO)} ковров, rot90={rot_cnt}, медиана cdev={skew_med:.4f}")


def decode_img(rid, kind):
    return cv2.imdecode(np.frombuffer(IMGS[rid][kind], np.uint8), cv2.IMREAD_COLOR)


# ---------- 4. Тест A: Поиск повторов внутри ковра (rep_eval) ----------
log("=== ТЕСТ A: rep_eval (raw vs rect vs mesh) ===")
rep_rows = []
for idx, (rid, g, ms) in enumerate(rep_groups):
    if rid not in GEO:
        continue
    r = RUGS[rid]
    q = (r.get("layout") or {}).get("quad")
    fw, _ = rect_boxmap(q)
    hand = [not m.get("machine") for m in ms]
    row = {"rug": rid, "g": g, "n": len(ms), "geo": GEO[rid]}

    for kind in ("raw", "rect", "mesh"):
        img = decode_img(rid, kind)
        if img is None:
            continue
        B = [m["box"] for m in ms] if kind == "raw" else [fw(m["box"]) for m in ms]
        # Защита от вырожденных рамок
        if any(b[2] <= 1e-4 or b[3] <= 1e-4 for b in B):
            continue
        for mode, nt in (("one", 1), ("three", 3)):
            if len(B) <= nt:
                continue
            tg = B[nt:]
            th = hand[nt:]
            t0 = time.time()
            c = rug_match.find_repeats(img, B[0], [], boxes=B[:nt], limit=60, algo="v2")
            dt = time.time() - t0

            def inside(x, b):
                cx, cy = x[0] + x[2] / 2, x[1] + x[3] / 2
                return b[0] <= cx <= b[0] + b[2] and b[1] <= cy <= b[1] + b[3]

            got = [any(inside(x["box"], b) for x in c) for b in tg]
            row[f"{kind}_{mode}"] = {
                "hit": int(sum(got)),
                "tg": int(len(tg)),
                "hand_hit": int(sum(gv for gv, hv in zip(got, th) if hv)),
                "hand_tg": int(sum(th)),
                "ret": int(len(c)),
                "extra": int(sum(1 for x in c if not any(inside(x["box"], b) for b in tg))),
                "sec": round(dt, 2),
            }
    rep_rows.append(row)
    if (idx + 1) % 10 == 0 or (idx + 1) == len(rep_groups):
        log(f"  rep_eval {idx + 1}/{len(rep_groups)}")


def summarize_rep(rows, filt=None):
    sub = [x for x in rows if (filt(x) if filt else True)]
    out = {"groups": len(sub)}
    for mode in ("one", "three"):
        for kind in ("raw", "rect", "mesh"):
            R_ = [x[f"{kind}_{mode}"] for x in sub if f"{kind}_{mode}" in x]
            if not R_:
                continue
            hit = sum(v["hit"] for v in R_)
            tg = sum(v["tg"] for v in R_)
            hh = sum(v["hand_hit"] for v in R_)
            ht = sum(v["hand_tg"] for v in R_)
            ex = sum(v["extra"] for v in R_)
            secs = sorted(v["sec"] for v in R_)
            out[f"{kind}_{mode}"] = {
                "groups": len(R_),
                "found": f"{hit}/{tg}",
                "recall": round(hit / max(1, tg), 3),
                "hand_recall": round(hh / max(1, ht), 3),
                "hand_tg": ht,
                "extra": ex,
                "prec_proxy": round(hit / max(1, hit + ex), 3),
                "sec_med": secs[len(secs) // 2],
                "sec_tot": round(sum(secs), 1),
            }
    return out


# Важно: для raw честное сравнение — без rot90-конфликта (где рамка записана через неповёрнутый quad на повёрнутом rect)
rep_summary = {
    "all": summarize_rep(rep_rows),
    "no_rot90": summarize_rep(rep_rows, lambda x: not x["geo"]["rot90"]),
    "low_skew_no_rot": summarize_rep(rep_rows, lambda x: not x["geo"]["rot90"] and x["geo"]["cdev"] < 0.025 and x["geo"]["tilt"] < 1.5),
    "high_skew_no_rot": summarize_rep(rep_rows, lambda x: not x["geo"]["rot90"] and (x["geo"]["cdev"] >= 0.025 or x["geo"]["tilt"] >= 1.5)),
    "has_edge_fix_no_rot": summarize_rep(rep_rows, lambda x: not x["geo"]["rot90"] and x["geo"]["edge_fix"]),
}

print("\n=== ТЕСТ A: Поиск повторов внутри ковра (rep_eval, find_repeats v2) ===")
for bucket, sm in rep_summary.items():
    print(f"\n[{bucket}] (groups={sm['groups']})")
    for mode in ("one", "three"):
        for kind in ("raw", "rect", "mesh"):
            v = sm.get(f"{kind}_{mode}")
            if v:
                print(f"  {mode:5s} {kind:4s}: recall={v['recall']:.3f} ({v['found']}) | hand={v['hand_recall']:.3f} (n={v['hand_tg']}) | extra={v['extra']:4d} (prec~{v['prec_proxy']:.3f}) | med={v['sec_med']:.2f}s")


# ---------- 5. Тест B: Узнавание узоров между коврами (elem_eval, DINOv3 + овал) ----------
log("=== ТЕСТ B: elem_eval (DINOv3 + овал: raw vs rect vs mesh) ===")
import torch

# Качаем точные продовые веса dinov3_elem.pt с Google Drive (как в cps/element_embed.py)
DINOV3_ID = "1O7MGlYcgyGDhAIiqGNZvaQHJjccjmVu1"
PT_PATH = "/content/dinov3_elem.pt"
if not os.path.exists(PT_PATH):
    log("скачиваю продовые веса dinov3_elem.pt с Google Drive…")
    import subprocess
    subprocess.run(["pip", "-q", "install", "gdown"], check=True)
    import gdown
    gdown.download(id=DINOV3_ID, output=PT_PATH, quiet=False)

dev = "cuda" if torch.cuda.is_available() else "cpu"
net = torch.jit.load(PT_PATH, map_location=dev).eval()
try:
    with torch.inference_mode():
        _ = net(torch.zeros(1, 3, 112, 112, device=dev))
except Exception as e:
    log("CUDA TorchScript fallback -> cpu:", str(e)[:120])
    dev = "cpu"
    net = torch.jit.load(PT_PATH, map_location="cpu").eval()
log("загружен dinov3_elem.pt на", dev)

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
S_CROP, CTX = 112, 0.15


def small1400(img):
    k = 1400.0 / max(img.shape[:2])
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img


def crop_oval(a, box):
    h, w = a.shape[:2]
    x, y, bw, bh = box
    cx, cy = (x + bw / 2) * w, (y + bh / 2) * h
    side = max(bw * w, bh * h) * (1 + 2 * CTX)
    if side < 2:
        side = 2.0
    M = np.array([[side / S_CROP, 0, cx - side / 2], [0, side / S_CROP, cy - side / 2]], np.float32)
    c = cv2.warpAffine(a, M, (S_CROP, S_CROP), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    m = np.zeros((S_CROP, S_CROP), np.uint8)
    cv2.ellipse(m, (S_CROP // 2, S_CROP // 2), (max(2, int(round(bw * w / side * S_CROP / 2))), max(2, int(round(bh * h / side * S_CROP / 2)))), 0, 0, 360, 255, -1)
    return np.where(m[:, :, None] > 0, c, np.uint8(127))


def prep(c):
    return ((np.ascontiguousarray(c)[:, :, ::-1].astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)


def embed_batch(crops_list):
    out = []
    with torch.inference_mode():
        for i in range(0, len(crops_list), 128):
            t = torch.from_numpy(np.ascontiguousarray(np.stack(crops_list[i : i + 128]))).to(dev)
            v = net(t).float().cpu().numpy()
            v /= (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
            out.append(v)
    return np.concatenate(out, axis=0)


# Фильтруем юниты, у которых есть геометрия и все 3 картинки
valid_units = [u for u in elem_units if u["rid"] in GEO]
by_rid = {}
for i, u in enumerate(valid_units):
    by_rid.setdefault(u["rid"], []).append((i, u))


def compute_V8(kind):
    all_arr = []
    idx_map = []
    for rid, us in by_rid.items():
        img = decode_img(rid, kind)
        if img is None:
            continue
        img = small1400(img)
        q = (RUGS[rid].get("layout") or {}).get("quad")
        fw, _ = rect_boxmap(q)
        for idx, u in us:
            b = u["box"] if kind == "raw" else fw(u["box"])
            c = crop_oval(img, b)
            for f in (0, 1):
                cf = c[:, ::-1] if f else c
                for rot in range(4):
                    all_arr.append(prep(np.rot90(cf, rot)))
            idx_map.append(idx)
    embs = embed_batch(all_arr).reshape(len(idx_map), 8, -1)
    V8 = np.zeros((len(valid_units), 8, embs.shape[2]), np.float32)
    for pos, idx in enumerate(idx_map):
        V8[idx] = embs[pos]
    return V8


def eval_elem(V8, units, subset_mask=None):
    # Leave-one-rug-out: top-1/3/6 (только для меток, встречающихся на >= 2 разных коврах)
    lab_rugs = {}
    for u in units:
        lab_rugs.setdefault(u["lab"], set()).add(u["rid"])
    A0 = V8[:, 0, :]
    n = hit1 = hit3 = hit6 = 0
    pos_s, neg_s = [], []
    for i, u in enumerate(units):
        if subset_mask is not None and not subset_mask[i]:
            continue
        if len(lab_rugs.get(u["lab"], set())) < 2:
            continue
        sims = (A0 @ V8[i].T).max(1)
        best = {}
        for j, o in enumerate(units):
            if o["rid"] == u["rid"]:
                continue
            s = float(sims[j])
            if o["lab"] == u["lab"]:
                pos_s.append(s)
            else:
                neg_s.append(s)
            if o["lab"] not in best or s > best[o["lab"]]:
                best[o["lab"]] = s
        ranked = [k for k, _ in sorted(best.items(), key=lambda kv: -kv[1])]
        n += 1
        if u["lab"] in ranked[:1]:
            hit1 += 1
        if u["lab"] in ranked[:3]:
            hit3 += 1
        if u["lab"] in ranked[:6]:
            hit6 += 1
    # Быстрый ROC-AUC по парам (pos_s vs neg_s)
    auc = 0.0
    if pos_s and neg_s:
        ps = np.asarray(pos_s, np.float64)
        ns = np.sort(np.asarray(neg_s, np.float64))
        lo = np.searchsorted(ns, ps, side="left")
        hi = np.searchsorted(ns, ps, side="right")
        auc = float(((lo + 0.5 * (hi - lo)) / len(ns)).mean())
    return {
        "n": n,
        "top1": round(hit1 / max(1, n), 3),
        "top3": round(hit3 / max(1, n), 3),
        "top6": round(hit6 / max(1, n), 3),
        "auc": round(auc, 4),
        "pos_mean": round(float(np.mean(pos_s)), 4) if pos_s else 0.0,
        "neg_mean": round(float(np.mean(neg_s)), 4) if neg_s else 0.0,
    }


elem_results = {}
V8_by_kind = {}
for kind in ("raw", "rect", "mesh"):
    V8 = compute_V8(kind)
    V8_by_kind[kind] = V8
    m_all = [True] * len(valid_units)
    m_norot = [not GEO[u["rid"]]["rot90"] for u in valid_units]
    m_low = [not GEO[u["rid"]]["rot90"] and GEO[u["rid"]]["cdev"] < 0.025 and GEO[u["rid"]]["tilt"] < 1.5 for u in valid_units]
    m_high = [not GEO[u["rid"]]["rot90"] and (GEO[u["rid"]]["cdev"] >= 0.025 or GEO[u["rid"]]["tilt"] >= 1.5) for u in valid_units]
    elem_results[kind] = {
        "all": eval_elem(V8, valid_units, m_all),
        "no_rot90": eval_elem(V8, valid_units, m_norot),
        "low_skew_no_rot": eval_elem(V8, valid_units, m_low),
        "high_skew_no_rot": eval_elem(V8, valid_units, m_high),
    }

print("\n=== ТЕСТ B: Узнавание узоров между коврами (elem_eval, dinov3_elem + овал) ===")
for bucket in ("all", "no_rot90", "low_skew_no_rot", "high_skew_no_rot"):
    print(f"\n[{bucket}]")
    for kind in ("raw", "rect", "mesh"):
        v = elem_results[kind][bucket]
        print(f"  {kind:4s} (n={v['n']:3d}): top1={v['top1']:.3f} | top3={v['top3']:.3f} | top6={v['top6']:.3f} | AUC={v['auc']:.4f} (pos={v['pos_mean']:.3f}, neg={v['neg_mean']:.3f})")


# ---------- 6. Тест C: Визуальная склейка ковров БЕЗ узоров (raw | rect | mesh) ----------
log("=== ТЕСТ C: Визуальный лист ковров без узоров (raw | rect | mesh) ===")
rows_img = []
unlabeled_meta = []
TILE = 360
for rid in unlabeled_ids:
    if rid not in GEO:
        continue
    g = GEO[rid]
    unlabeled_meta.append({"id": rid, **g})
    cols = []
    for kind in ("raw", "rect", "mesh"):
        im = decode_img(rid, kind)
        s = TILE / max(im.shape[:2])
        t = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        pad_t = (TILE - t.shape[0]) // 2
        pad_b = TILE - t.shape[0] - pad_t
        pad_l = (TILE - t.shape[1]) // 2
        pad_r = TILE - t.shape[1] - pad_l
        t = cv2.copyMakeBorder(t, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        lbl = f"{kind.upper()}  {rid[:18]}" if kind == "raw" else f"{kind.upper()}  cdev={g['cdev']:.3f} tilt={g['tilt']:.1f}d"
        cv2.putText(t, lbl, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(t, lbl, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 230, 120), 1, cv2.LINE_AA)
        cols.append(t)
    rows_img.append(np.hstack(cols))

if rows_img:
    sheet = np.vstack(rows_img)
    cv2.imwrite(os.path.join(OUT, "rect_vs_raw_unlabeled_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])

out_json = {
    "n_live": len(RUGS),
    "n_eval_rugs": len(GEO),
    "rot90_count": rot_cnt,
    "rep_eval": rep_summary,
    "elem_eval": elem_results,
    "unlabeled_sheet_rugs": unlabeled_meta,
    "rep_rows": rep_rows,
}
with open(os.path.join(OUT, "rect_vs_raw_eval.json"), "w", encoding="utf-8") as f:
    json.dump(out_json, f, ensure_ascii=False, indent=1)
log("готово: /content/rect_vs_raw_eval.json и /content/rect_vs_raw_unlabeled_sheet.jpg")
