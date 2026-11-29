# gemini_box_loc_bench.py — тест прямой локализации орнаментов (native box_2d) через Gemini 2.5 Flash и Pro.
#
# Берёт из read-only API:
#   - 15 позитивных пар (эталонный орнамент с ковра A -> выпрямленный rect ковра B с тем же орнаментом)
#   - 5 негативных пар (эталонный орнамент с ковра A -> выпрямленный rect ковра C без этого орнамента)
# Считает строгие метрики попадания и центрирования (IoU >= 0.3 / 0.5, mean IoU, center offset %, Recall, Precision, F1, Negative Rejection)
# и собирает контактные листы (зелёный = ручные рамки человека, красный = Gemini box_2d).
#
# Работает 100% локально на Mac (stdlib + numpy + Pillow), GPU Colab не нужен.
import base64
import concurrent.futures
import io
import json
import math
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENV_PATH = os.path.join(ROOT, ".env")
OUT_DIR = os.path.join(ROOT, "eval_out")
os.makedirs(OUT_DIR, exist_ok=True)
BASE_URL = "https://studio.carpets.wiki"


def load_keys():
    cps_key = ""
    gem_key = ""
    with open(ENV_PATH, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                kn = k.strip().replace("export ", "").strip()
                val = v.strip().strip("\"'")
                if kn == "CPS_KEY":
                    cps_key = val
                elif kn in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                    gem_key = val
            elif not cps_key:
                cps_key = line.strip("\"'")
    assert cps_key and gem_key, "нужны CPS_KEY и GEMINI_API_KEY в .env"
    return cps_key, gem_key


CPS_KEY, GEM_KEY = load_keys()


def api_get(path, timeout=300):
    sep = "&" if "?" in path else "?"
    url = f"{BASE_URL}{path}{sep}key={urllib.parse.quote(CPS_KEY)}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def homography_4pt(src, dst):
    """Точный 3x3 perspective transform (аналог cv2.getPerspectiveTransform) на чистом numpy."""
    A = []
    b = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b.append(v)
    h = np.linalg.solve(np.array(A, np.float64), np.array(b, np.float64))
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], np.float64)


def rect_boxmap_np(q):
    U = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    H = homography_4pt(q, U)

    def fwd(box):
        x, y, w, h = box
        pts = np.array([[x, y, 1], [x + w, y, 1], [x + w, y + h, 1], [x, y + h, 1]], np.float64).T
        t = H @ pts
        t = t[:2] / np.clip(t[2:3], 1e-9, None)
        x0, y0 = float(np.clip(t[0].min(), 0, 1)), float(np.clip(t[1].min(), 0, 1))
        x1, y1 = float(np.clip(t[0].max(), 0, 1)), float(np.clip(t[1].max(), 0, 1))
        return [round(x0, 5), round(y0, 5), round(x1 - x0, 5), round(y1 - y0, 5)]

    return fwd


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


def twins_of(r, rugs):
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
        s |= {k for k, t in rugs.items() if t.get("same_group") == r["same_group"]}
    return s


def iou(a, b):
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def center_dist_norm(a, b):
    """Расстояние между центрами двух рамок в долях размера GT-рамки b."""
    ax, ay = a[0] + a[2] / 2, a[1] + a[3] / 2
    bx, by = b[0] + b[2] / 2, b[1] + b[3] / 2
    sz = max(1e-5, math.sqrt(b[2] * b[3]))
    return math.hypot(ax - bx, ay - by) / sz


def img_to_jpeg(im, max_side=1024, quality=88):
    w, h = im.size
    if max(w, h) > max_side:
        sc = max_side / max(w, h)
        im = im.resize((max(16, int(round(w * sc))), max(16, int(round(h * sc)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def make_query_ref_image(im_rect, box):
    """Создаёт понятное эталонное изображение орнамента: слева плотная вырезка, справа широкий контекст с зелёной рамкой."""
    W, H = im_rect.size
    x, y, bw, bh = box
    cx, cy = (x + bw / 2) * W, (y + bh / 2) * H
    # Плотная вырезка (+10% поля)
    pad1 = 0.10
    s1w, s1h = bw * W * (1 + 2 * pad1), bh * H * (1 + 2 * pad1)
    c1 = im_rect.crop((max(0, int(cx - s1w / 2)), max(0, int(cy - s1h / 2)), min(W, int(cx + s1w / 2)), min(H, int(cy + s1h / 2))))
    # Широкий контекст (+60% поля, рисуем зелёную рамку ровно по box)
    pad2 = 0.60
    x0_2, y0_2 = max(0, int(cx - bw * W * (0.5 + pad2))), max(0, int(cy - bh * H * (0.5 + pad2)))
    x1_2, y1_2 = min(W, int(cx + bw * W * (0.5 + pad2))), min(H, int(cy + bh * H * (0.5 + pad2)))
    c2 = im_rect.crop((x0_2, y0_2, x1_2, y1_2)).copy()
    d2 = ImageDraw.Draw(c2)
    bx0, by0 = int(x * W) - x0_2, int(y * H) - y0_2
    bx1, by1 = int((x + bw) * W) - x0_2, int((y + bh) * H) - y0_2
    d2.rectangle([bx0, by0, bx1, by1], outline=(0, 235, 0), width=max(2, int(min(c2.size) / 60)))

    T = 280
    def fit(im, title):
        im2 = im.copy()
        im2.thumbnail((T, T), Image.LANCZOS)
        out = Image.new("RGB", (T, T + 26), (25, 25, 25))
        out.paste(im2, ((T - im2.size[0]) // 2, 26 + (T - im2.size[1]) // 2))
        dr = ImageDraw.Draw(out)
        dr.text((8, 6), title, fill=(130, 255, 140))
        return out

    L = fit(c1, "REFERENCE MOTIF (TIGHT)")
    R = fit(c2, "REFERENCE IN CONTEXT (GREEN BOX)")
    comb = Image.new("RGB", (2 * T + 10, T + 26), (180, 180, 180))
    comb.paste(L, (0, 0))
    comb.paste(R, (T + 10, 0))
    return comb


PROMPT = """You are an expert in traditional Azerbaijani and Caucasian carpet ornaments.
You are given TWO images:
- IMAGE 1: A REFERENCE carpet ornament (tight crop on the left, and its exact green bounding box in carpet context on the right).
- IMAGE 2: A full rectified TARGET carpet.

TASK:
Find ALL clearly visible instances of the EXACT SAME traditional ornament/motif in IMAGE 2, and return tight, well-centered bounding boxes around each instance.

STRICT RULES:
1. Ignore color swaps (e.g., red on blue vs blue on red, dark vs light), 90/180/270-degree rotations, and mirror flips.
2. Focus strictly on the GEOMETRIC STRUCTURE and MOTIF IDENTITY. Do NOT detect different ornaments that only share similar colors or general Caucasian style.
3. If the reference ornament does NOT appear on IMAGE 2 at all, set "present": false and return an empty list "detections": [].
4. Each bounding box MUST be tightly fitted and centered around ONE discrete instance of the motif (matching the exact scope shown by the green box in IMAGE 1 — not half a motif, not two merged motifs).
5. Use Gemini normalized coordinates box_2d = [ymin, xmin, ymax, xmax] as integers in [0, 1000] referring ONLY to IMAGE 2. Return up to 16 highest-confidence detections.

Return ONLY valid JSON:
{
  "present": true/false,
  "detections": [
    {"box_2d": [ymin, xmin, ymax, xmax], "conf": 92}
  ],
  "reason": "short 6-12 word explanation"
}"""


def call_gemini_detect(model, ref_jpg, target_jpg, retries=3):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={urllib.parse.quote(GEM_KEY)}"
    payload = {
        "contents": [{
            "parts": [
                {"text": PROMPT},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(ref_jpg).decode("ascii")}},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(target_jpg).decode("ascii")}},
            ]
        }],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        },
    }
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(retries):
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                resp = json.loads(r.read().decode("utf-8"))
            txt = resp["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(txt)
        except urllib.error.HTTPError as e:
            err = e.read().decode("utf-8", errors="ignore")[:250]
            if e.code in (429, 500, 503) and attempt < retries - 1:
                time.sleep(3.0 * (attempt + 1))
                continue
            return {"_error": f"HTTP {e.code}: {err}"}
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2.0 * (attempt + 1))
                continue
            return {"_error": str(e)[:200]}
    return {"_error": "max_retries"}


def eval_pair_detections(dets, gt_boxes, iou_thr=0.30):
    """Жадное сопоставление предсказанных рамок [x,y,w,h] с GT-рамками по IoU."""
    used = set()
    hits = 0
    matched_ious = []
    matched_cdists = []
    for d in sorted(dets, key=lambda x: -x["conf"]):
        best_j, best_i = -1, 0.0
        for j, gb in enumerate(gt_boxes):
            if j in used:
                continue
            v = iou(d["box"], gb)
            if v > best_i:
                best_i, best_j = v, j
        if best_j >= 0 and best_i >= iou_thr:
            used.add(best_j)
            hits += 1
            matched_ious.append(best_i)
            matched_cdists.append(center_dist_norm(d["box"], gt_boxes[best_j]))
    return hits, len(dets), len(gt_boxes), matched_ious, matched_cdists


def render_sheet(results, imgs_rect, out_path, model_name):
    T = 420
    rows = []
    for r in results:
        ref_im = make_query_ref_image(imgs_rect[r["q_rid"]], r["q_box"])
        # Масштабируем ref_im по высоте T
        rw, rh = ref_im.size
        ref_r = ref_im.resize((int(rw * T / rh), T), Image.LANCZOS)

        targ = imgs_rect[r["t_rid"]].copy()
        tw, th = targ.size
        dr = ImageDraw.Draw(targ)
        # Зелёные = ручные GT
        for gb in r["gt_boxes"]:
            x0, y0, x1, y1 = int(gb[0] * tw), int(gb[1] * th), int((gb[0] + gb[2]) * tw), int((gb[1] + gb[3]) * th)
            dr.rectangle([x0, y0, x1, y1], outline=(0, 230, 0), width=max(3, int(max(tw, th) / 260)))
        # Красные = Gemini box_2d
        for d in r["dets"]:
            b = d["box"]
            x0, y0, x1, y1 = int(b[0] * tw), int(b[1] * th), int((b[0] + b[2]) * tw), int((b[1] + b[3]) * th)
            dr.rectangle([x0, y0, x1, y1], outline=(255, 45, 45), width=max(3, int(max(tw, th) / 260)))
            dr.text((x0 + 3, max(0, y0 - 14)), f"{d['conf']}%", fill=(255, 230, 60))

        targ.thumbnail((T, T), Image.LANCZOS)
        tbox = Image.new("RGB", (T, T), (24, 24, 24))
        tbox.paste(targ, ((T - targ.size[0]) // 2, (T - targ.size[1]) // 2))

        row_w = ref_r.size[0] + 10 + T
        canvas = Image.new("RGB", (row_w, T + 34), (20, 20, 20))
        canvas.paste(ref_r, (0, 34))
        canvas.paste(tbox, (ref_r.size[0] + 10, 34))
        hdr = ImageDraw.Draw(canvas)
        kind_s = "POS" if r["is_pos"] else "NEG"
        col = (120, 245, 140) if (r["is_pos"] and r["hits30"] > 0) or (not r["is_pos"] and len(r["dets"]) == 0) else (255, 120, 100)
        hdr.text(
            (8, 8),
            f"[{kind_s}] {r['lab']} | {r['q_rid'][:14]} -> {r['t_rid'][:14]} | GT={len(r['gt_boxes'])} Pred={len(r['dets'])} Hit@0.3={r['hits30']} IoU={r['mean_iou']:.2f} | {r['reason'][:55]}",
            fill=col,
        )
        rows.append(canvas)

    cols = 2
    w0, h0 = rows[0].size
    while len(rows) % cols:
        rows.append(Image.new("RGB", (w0, h0), (20, 20, 20)))
    grid = Image.new("RGB", (w0 * cols + 12, h0 * (len(rows) // cols) + 8 * (len(rows) // cols)), (10, 10, 10))
    for i, im in enumerate(rows):
        rr, cc = divmod(i, cols)
        grid.paste(im, (cc * (w0 + 12), rr * (h0 + 8)))
    grid.save(out_path, quality=86)


def main():
    t0 = time.time()
    print("Загружаю cards.zip?live=1 и manifest?live=1 …", flush=True)
    Z = zipfile.ZipFile(io.BytesIO(api_get("/api/open/cards.zip?live=1")))
    RUGS = {}
    for nm in Z.namelist():
        if nm.startswith("rugs/") and nm.endswith(".json"):
            r = json.loads(Z.read(nm))
            if not (r.get("hidden") or r.get("dup_of") or r.get("split_into")):
                RUGS[r["id"]] = r
    mf = json.loads(api_get("/api/open/manifest?live=1"))
    MF = {x["id"]: x for x in mf["rugs"]}

    # Собираем ковры с подтверждёнными названными элементами и готовым rect (исключая rot90)
    by_lab = {}       # lab -> [(rid, [boxes_raw], ref_box_raw)]
    rug_labs = {}     # rid -> set(labs)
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
            by_lab.setdefault(lab, []).append((rid, [m["box"] for m in ms], ms_s[0]["box"]))
            rug_labs.setdefault(rid, set()).add(lab)

    # Отбираем 15 разнообразных позитивных пар (предпочитаем разные метки и 2..12 экземпляров на целевом ковре)
    rng = random.Random(42)
    pos_pairs = []
    used_targets = set()
    labs_multi = [lab for lab, lst in sorted(by_lab.items()) if len({x[0] for x in lst}) >= 2]
    rng.shuffle(labs_multi)
    # Проход 1: по 1 паре на метку; Проход 2: добираем до 15 пар
    for pass_i in range(3):
        for lab in labs_multi:
            if len(pos_pairs) >= 15:
                break
            cands = by_lab[lab]
            rng.shuffle(cands)
            found = False
            for q_rid, q_bs, q_ref in cands:
                ex = twins_of(RUGS[q_rid], RUGS) | {q_rid}
                for t_rid, t_bs, _ in cands:
                    if t_rid in ex or (pass_i == 0 and t_rid in used_targets):
                        continue
                    if (q_rid, t_rid, lab) in {(p["q_rid"], p["t_rid"], p["lab"]) for p in pos_pairs}:
                        continue
                    if not (1 <= len(t_bs) <= 14):
                        continue
                    pos_pairs.append({"is_pos": True, "lab": lab, "q_rid": q_rid, "q_box_raw": q_ref, "t_rid": t_rid, "gt_boxes_raw": t_bs})
                    used_targets.add(t_rid)
                    found = True
                    break
                if found:
                    break

    # Отбираем 5 негативных пар (целевой ковёр имеет другие названные элементы, но НЕ lab)
    neg_pairs = []
    all_named_rids = sorted(rug_labs.keys())
    for p in pos_pairs[:5]:
        ex = twins_of(RUGS[p["q_rid"]], RUGS) | {p["q_rid"], p["t_rid"]}
        neg_cands = [rid for rid in all_named_rids if rid not in ex and p["lab"] not in rug_labs[rid]]
        rng.shuffle(neg_cands)
        if neg_cands:
            neg_pairs.append({"is_pos": False, "lab": p["lab"], "q_rid": p["q_rid"], "q_box_raw": p["q_box_raw"], "t_rid": neg_cands[0], "gt_boxes_raw": []})

    PAIRS = pos_pairs + neg_pairs
    need_rids = sorted({p["q_rid"] for p in PAIRS} | {p["t_rid"] for p in PAIRS})
    print(f"Отобрано пар: {len(pos_pairs)} позитивных ({len({p['lab'] for p in pos_pairs})} меток) + {len(neg_pairs)} негативных | качаю rect для {len(need_rids)} ковров…", flush=True)

    ids_q = urllib.parse.quote(",".join(need_rids), safe=",")
    zb2 = api_get(f"/api/open/files.zip?kind=rect,raw&ids={ids_q}&limit=500")
    IMGS_RECT = {}
    RAW_SHAPES = {}
    with zipfile.ZipFile(io.BytesIO(zb2)) as z2:
        for nm in z2.namelist():
            if nm.startswith("rect/") and nm.endswith(".jpg"):
                IMGS_RECT[nm[5:-4]] = Image.open(io.BytesIO(z2.read(nm))).convert("RGB")
            elif nm.startswith("raw/") and nm.endswith(".jpg"):
                RAW_SHAPES[nm[4:-4]] = Image.open(io.BytesIO(z2.read(nm))).size

    # Исключаем редкий rot90 и переводим рамки в rect-координаты
    clean_pairs = []
    for p in PAIRS:
        if p["q_rid"] not in IMGS_RECT or p["t_rid"] not in IMGS_RECT:
            continue
        def is_rot(rid):
            rw, rh = RAW_SHAPES.get(rid, (1, 1))
            ew, eh = IMGS_RECT[rid].size
            return (rw > rh * 1.08 and eh > ew * 1.08) or (rh > rw * 1.08 and ew > eh * 1.08)
        if is_rot(p["q_rid"]) or is_rot(p["t_rid"]):
            continue
        fw_q = rect_boxmap_np(RUGS[p["q_rid"]]["layout"]["quad"])
        fw_t = rect_boxmap_np(RUGS[p["t_rid"]]["layout"]["quad"])
        p["q_box"] = fw_q(p["q_box_raw"])
        p["gt_boxes"] = [fw_t(b) for b in p["gt_boxes_raw"]]
        p["ref_jpg"] = img_to_jpeg(make_query_ref_image(IMGS_RECT[p["q_rid"]], p["q_box"]), max_side=640)
        p["target_jpg"] = img_to_jpeg(IMGS_RECT[p["t_rid"]], max_side=1024)
        clean_pairs.append(p)
    PAIRS = clean_pairs
    print(f"Чистых пар для теста: {len(PAIRS)} (POS={sum(p['is_pos'] for p in PAIRS)}, NEG={sum(not p['is_pos'] for p in PAIRS)})", flush=True)

    MODELS = ["gemini-3.8-flash", "gemini-3.1-pro-preview"]
    all_summary = {}

    for model in MODELS:
        print(f"\n=== Тестирую {model} на {len(PAIRS)} парах ===", flush=True)
        tm0 = time.time()

        def run_one(idx):
            p = PAIRS[idx]
            resp = call_gemini_detect(model, p["ref_jpg"], p["target_jpg"])
            return idx, resp

        results = [None] * len(PAIRS)
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            for idx, resp in ex.map(run_one, range(len(PAIRS))):
                p = PAIRS[idx]
                dets = []
                if "_error" not in resp:
                    for d in resp.get("detections") or []:
                        b2 = d.get("box_2d")
                        if isinstance(b2, list) and len(b2) == 4:
                            y0, x0, y1, x1 = [max(0.0, min(1.0, float(v) / 1000.0)) for v in b2]
                            if x1 > x0 + 0.01 and y1 > y0 + 0.01:
                                dets.append({"box": [x0, y0, x1 - x0, y1 - y0], "conf": int(d.get("conf", 80))})
                h30, n_pred, n_gt, ious30, cdists30 = eval_pair_detections(dets, p["gt_boxes"], 0.30)
                h50, _, _, _, _ = eval_pair_detections(dets, p["gt_boxes"], 0.50)
                results[idx] = {
                    "is_pos": p["is_pos"],
                    "lab": p["lab"],
                    "q_rid": p["q_rid"],
                    "t_rid": p["t_rid"],
                    "q_box": p["q_box"],
                    "gt_boxes": p["gt_boxes"],
                    "dets": dets,
                    "present": bool(resp.get("present", bool(dets))) if "_error" not in resp else False,
                    "reason": str(resp.get("reason", resp.get("_error", "")))[:120],
                    "hits30": h30,
                    "hits50": h50,
                    "n_pred": n_pred,
                    "n_gt": n_gt,
                    "mean_iou": round(float(np.mean(ious30)), 3) if ious30 else 0.0,
                    "mean_cdist": round(float(np.mean(cdists30)), 3) if cdists30 else 0.0,
                    "ious30": ious30,
                    "cdists30": cdists30,
                    "error": resp.get("_error", ""),
                }

        pos_r = [r for r in results if r["is_pos"]]
        neg_r = [r for r in results if not r["is_pos"]]
        tot_h30 = sum(r["hits30"] for r in pos_r)
        tot_h50 = sum(r["hits50"] for r in pos_r)
        tot_pred_pos = sum(r["n_pred"] for r in pos_r)
        tot_pred_all = sum(r["n_pred"] for r in results)
        tot_gt = sum(r["n_gt"] for r in pos_r)
        all_ious = [v for r in pos_r for v in r["ious30"]]
        all_cds = [v for r in pos_r for v in r["cdists30"]]
        pos_rug_hit = sum(1 for r in pos_r if r["hits30"] > 0)
        neg_clean = sum(1 for r in neg_r if r["n_pred"] == 0)

        rec30 = tot_h30 / max(1, tot_gt)
        prec30_pos = tot_h30 / max(1, tot_pred_pos)
        prec30_all = tot_h30 / max(1, tot_pred_all)
        f1_30 = 2 * rec30 * prec30_all / max(1e-9, rec30 + prec30_all)
        rec50 = tot_h50 / max(1, tot_gt)

        sm = {
            "model": model,
            "sec": round(time.time() - tm0, 1),
            "pos_rugs_with_hit30": f"{pos_rug_hit}/{len(pos_r)} ({pos_rug_hit/max(1,len(pos_r))*100:.1f}%)",
            "neg_rugs_clean_reject": f"{neg_clean}/{len(neg_r)} ({neg_clean/max(1,len(neg_r))*100:.1f}%)",
            "gt_boxes": tot_gt,
            "pred_boxes_all": tot_pred_all,
            "hits_iou30": tot_h30,
            "hits_iou50": tot_h50,
            "recall_iou30": round(rec30, 3),
            "recall_iou50": round(rec50, 3),
            "precision_all_iou30": round(prec30_all, 3),
            "precision_pos_iou30": round(prec30_pos, 3),
            "f1_iou30": round(f1_30, 3),
            "mean_iou_matched": round(float(np.mean(all_ious)), 3) if all_ious else 0.0,
            "mean_center_err_ratio": round(float(np.mean(all_cds)), 3) if all_cds else 0.0,
            "errors": sum(1 for r in results if r["error"]),
        }
        all_summary[model] = {"summary": sm, "pairs": [{k: v for k, v in r.items() if k not in ("ious30", "cdists30")} for r in results]}
        print(json.dumps(sm, ensure_ascii=False, indent=2), flush=True)

        tag = "flash" if "flash" in model else "pro"
        render_sheet(results, IMGS_RECT, os.path.join(OUT_DIR, f"gemini_box_loc_{tag}_sheet.jpg"), model)

    with open(os.path.join(OUT_DIR, "gemini_box_loc_results.json"), "w", encoding="utf-8") as f:
        json.dump(all_summary, f, ensure_ascii=False, indent=1)
    print(f"\nГотово за {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
