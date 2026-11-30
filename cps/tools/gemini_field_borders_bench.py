# gemini_field_borders_bench.py — A/B-тест «Единого паспорта ковра» через gemini-3.8-flash (локально, 0 GPU Colab):
#   1. Граница поля (field_box) против ручной разметки человека layout.field (15 сложных hand + 15 cand + 10 nofield)
#   2. Классификация «есть кайма / нет каймы» (has_border vs nofield)
#   3. Внешняя граница главной каймы (main_border_outer_box) + число полос каймы + техника и композиция
#   4. Zero-shot локализация ключевых дискретных элементов (medallion, main_border_motif, field_motif, spandrel)
#
# Только чтение /api/open/... — на боевой сервер ничего не записывает.
import base64
import concurrent.futures
import io
import json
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
MODEL = os.environ.get("FIELD_MODEL", "gemini-3.8-flash")
WORKERS = int(os.environ.get("FIELD_WORKERS", "8"))
BASE_URL = "https://studio.carpets.wiki"
os.makedirs(OUT_DIR, exist_ok=True)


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


PROMPT = """You are an expert in traditional Azerbaijani and Caucasian carpet structure.
You are given ONE rectified carpet image (the carpet fills almost the entire image frame).

TASK — Return a complete structural analysis in strict JSON:
1. "has_border": true if the carpet has a frame/border surrounding a central field (including main border and/or guard stripes around all 4 sides); false if it is a borderless flatweave/kilim/palas, purely horizontal/vertical stripes without a surrounding frame, or an all-over pattern with no border framing.
2. "field_box": if has_border is true, the exact inner rectangle [ymin, xmin, ymax, xmax] (integers 0..1000) of the CENTRAL FIELD — placed strictly along the INNER boundary where the innermost guard stripe ends and the central field begins (do NOT include inner guard stripes inside field_box; do include corner spandrels/lachaks inside field_box). If has_border is false, return null.
3. "main_border_outer_box": if has_border is true, the rectangle [ymin, xmin, ymax, xmax] (0..1000) enclosing the MAIN (widest) border band on its outer edge (excluding thin outer guard stripes if present, or near the carpet edge if no outer guard exists). If has_border is false, return null.
4. "border_stripes": integer count of concentric border bands on one side (e.g. 1 main border + 2 minor guards = 3; 0 if has_border is false).
5. "technique": one of ["pile", "kilim", "sumakh", "verni", "shadda", "other"].
6. "composition": one of ["medallion", "allover", "prayer_mihrab", "pictorial", "striped", "niche", "other"].
7. "key_elements": up to 5 cleanest, well-centered discrete ornament instances on this carpet (1 best example per distinct ornament type), each with:
   - "role": one of ["medallion", "spandrel", "field_motif", "main_border_motif", "guard_motif"]
   - "box_2d": [ymin, xmin, ymax, xmax] (0..1000), tightly centered around ONE single discrete motif.

Return ONLY valid JSON:
{
  "has_border": true,
  "field_box": [180, 210, 820, 790],
  "main_border_outer_box": [60, 70, 940, 930],
  "border_stripes": 3,
  "technique": "pile",
  "composition": "medallion",
  "key_elements": [
    {"role": "medallion", "box_2d": [320, 350, 520, 650]},
    {"role": "main_border_motif", "box_2d": [75, 420, 145, 510]}
  ],
  "note": "short 5-10 word structural summary"
}"""


def img_to_jpeg(im, max_side=1024, quality=86):
    w, h = im.size
    if max(w, h) > max_side:
        sc = max_side / max(w, h)
        im = im.resize((max(16, int(round(w * sc))), max(16, int(round(h * sc)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def call_gemini(img_jpg, retries=3):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={urllib.parse.quote(GEM_KEY)}"
    payload = {
        "contents": [{
            "parts": [
                {"text": PROMPT},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(img_jpg).decode("ascii")}},
            ]
        }],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(retries):
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                resp = json.loads(r.read().decode("utf-8"))
            txt = resp["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(txt), resp.get("usageMetadata") or {}
        except urllib.error.HTTPError as e:
            err = e.read().decode("utf-8", errors="ignore")[:220]
            if e.code in (429, 500, 503) and attempt < retries - 1:
                time.sleep(3.0 * (attempt + 1))
                continue
            return {"_error": f"HTTP {e.code}: {err}"}, {}
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2.0 * (attempt + 1))
                continue
            return {"_error": str(e)[:180]}, {}
    return {"_error": "max_retries"}, {}


def human_field_box(F):
    """[x0, y0, x1, y1] в долях 0..1 из layout.field (как _field_box в cps/rugs.py)."""
    cv, W, H = F["curves"], float(F["w"]), float(F["h"])
    av = lambda k: float(np.median(cv[k]))
    return [av("left") / W, av("top") / H, 1.0 - av("right") / W, 1.0 - av("bot") / H]


def box_iou_xyxy(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (ua + ub - inter + 1e-9)


def render_field_sheet(rows, imgs, out_path):
    """Сетка всех 40 ковров: ЗЕЛЁНЫЙ = ручное поле человека, КРАСНЫЙ = Gemini field_box, ГОЛУБОЙ = внешняя граница главной каймы."""
    T = 360
    tiles = []
    for r in rows:
        im = imgs[r["rid"]].copy()
        w, h = im.size
        dr = ImageDraw.Draw(im)
        lw = max(3, int(max(w, h) / 220))
        # Внешняя граница главной каймы (голубой)
        if r.get("pred_mb_outer"):
            x0, y0, x1, y1 = r["pred_mb_outer"]
            dr.rectangle([int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)], outline=(70, 210, 255), width=max(2, lw - 1))
        # Поле человека (зелёный)
        if r.get("gt_field"):
            x0, y0, x1, y1 = r["gt_field"]
            dr.rectangle([int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)], outline=(0, 235, 0), width=lw + 1)
        # Поле Gemini (красный)
        if r.get("pred_field"):
            x0, y0, x1, y1 = r["pred_field"]
            dr.rectangle([int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)], outline=(255, 45, 45), width=lw)

        im.thumbnail((T, T - 42), Image.LANCZOS)
        c = Image.new("RGB", (T, T), (20, 20, 20))
        c.paste(im, ((T - im.size[0]) // 2, 42 + (T - 42 - im.size[1]) // 2))
        hdr = ImageDraw.Draw(c)
        if r["gt_has_border"]:
            ok = r["pred_has_border"] and r["max_err_pct"] is not None and r["max_err_pct"] <= 3.0
            col = (110, 245, 130) if ok else (255, 130, 110)
            l1 = f"[{r['gt_src']}] {r['rid'][:18]} IoU={r['iou']:.3f} max={r['max_err_pct']:.1f}%" if r["pred_has_border"] else f"[{r['gt_src']}] {r['rid'][:18]} MISS(nofield)"
        else:
            ok = not r["pred_has_border"]
            col = (110, 245, 130) if ok else (255, 130, 110)
            l1 = f"[nofield] {r['rid'][:18]} -> {'OK nofield' if ok else 'FP border!'}"
        l2 = f"{r['technique']} | {r['composition']} | stripes={r['border_stripes']} | elems={len(r['key_elements'])}"
        hdr.text((6, 4), l1, fill=col)
        hdr.text((6, 22), l2, fill=(195, 205, 220))
        tiles.append(c)

    cols = 5
    while len(tiles) % cols:
        tiles.append(Image.new("RGB", (T, T), (20, 20, 20)))
    nrows = len(tiles) // cols
    grid = Image.new("RGB", (cols * T + (cols - 1) * 6, nrows * T + (nrows - 1) * 6), (10, 10, 10))
    for i, t in enumerate(tiles):
        rr, cc = divmod(i, cols)
        grid.paste(t, (cc * (T + 6), rr * (T + 6)))
    grid.save(out_path, quality=85)


def render_elements_sheet(rows, imgs, out_path):
    """12 ковров с zero-shot разбором ключевых элементов (жёлтый=medallion, маджента=main_border, голубой=field_motif, оранж=spandrel)."""
    ROLE_COL = {
        "medallion": (255, 230, 50),
        "main_border_motif": (255, 70, 220),
        "field_motif": (60, 230, 255),
        "spandrel": (255, 150, 40),
        "guard_motif": (120, 255, 120),
    }
    pick = [r for r in rows if r["gt_has_border"] and len(r["key_elements"]) >= 2][:12]
    T = 400
    tiles = []
    for r in pick:
        im = imgs[r["rid"]].copy()
        w, h = im.size
        dr = ImageDraw.Draw(im)
        lw = max(3, int(max(w, h) / 220))
        for el in r["key_elements"]:
            b = el["box"]
            col = ROLE_COL.get(el["role"], (255, 255, 255))
            x0, y0, x1, y1 = int(b[0] * w), int(b[1] * h), int(b[2] * w), int(b[3] * h)
            dr.rectangle([x0, y0, x1, y1], outline=col, width=lw)
            dr.text((x0 + 3, max(0, y0 - 14)), el["role"][:10], fill=col)
        im.thumbnail((T, T - 34), Image.LANCZOS)
        c = Image.new("RGB", (T, T), (20, 20, 20))
        c.paste(im, ((T - im.size[0]) // 2, 34 + (T - 34 - im.size[1]) // 2))
        ImageDraw.Draw(c).text((6, 6), f"{r['rid'][:20]} ({r['technique']}, {r['composition']})", fill=(230, 235, 245))
        tiles.append(c)
    cols = 4
    while len(tiles) % cols:
        tiles.append(Image.new("RGB", (T, T), (20, 20, 20)))
    nrows = len(tiles) // cols
    grid = Image.new("RGB", (cols * T + (cols - 1) * 6, nrows * T + (nrows - 1) * 6), (10, 10, 10))
    for i, t in enumerate(tiles):
        rr, cc = divmod(i, cols)
        grid.paste(t, (cc * (T + 6), rr * (T + 6)))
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

    hand_rids, cand_rids, nofield_rids = [], [], []
    for rid, r in sorted(RUGS.items()):
        t = (MF.get(rid) or {}).get("t") or {}
        if not t.get("rect"):
            continue
        F = (r.get("layout") or {}).get("field") or {}
        if F.get("curves") and F.get("w") and F.get("h"):
            src = F.get("src", "")
            if src in ("hand", "hand2"):
                hand_rids.append(rid)
            elif src.startswith("cand"):
                cand_rids.append(rid)
        elif F.get("none") == "nofield":
            nofield_rids.append(rid)

    rng = random.Random(42)
    rng.shuffle(hand_rids)
    rng.shuffle(cand_rids)
    rng.shuffle(nofield_rids)

    pick = [(rid, "hand") for rid in hand_rids[:15]] + [(rid, "cand") for rid in cand_rids[:15]] + [(rid, "nofield") for rid in nofield_rids[:10]]
    need_rids = [rid for rid, _ in pick]
    print(f"Выборка: 15 hand + 15 cand + 10 nofield = {len(pick)} ковров | качаю rect…", flush=True)

    # Примечание: layout.field в студии строится по mesh/rect, качаем rect (и mesh если есть, проверим на rect!)
    ids_q = urllib.parse.quote(",".join(need_rids), safe=",")
    zb2 = api_get(f"/api/open/files.zip?kind=rect&ids={ids_q}&limit=500")
    IMGS = {}
    with zipfile.ZipFile(io.BytesIO(zb2)) as z2:
        for nm in z2.namelist():
            if nm.startswith("rect/") and nm.endswith(".jpg"):
                IMGS[nm[5:-4]] = Image.open(io.BytesIO(z2.read(nm))).convert("RGB")

    tasks = []
    for rid, bucket in pick:
        if rid not in IMGS:
            continue
        F = (RUGS[rid].get("layout") or {}).get("field") or {}
        gt_has = bucket != "nofield"
        gt_box = human_field_box(F) if gt_has else None
        tasks.append({
            "rid": rid,
            "bucket": bucket,
            "gt_src": F.get("src", "nofield") if gt_has else "nofield",
            "gt_has_border": gt_has,
            "gt_field": gt_box,
            "jpg": img_to_jpeg(IMGS[rid], max_side=1024),
        })

    print(f"Запускаю {MODEL} на {len(tasks)} коврах ({WORKERS} потоков)…", flush=True)
    tot_in = tot_out = tot_think = errs = 0
    results = [None] * len(tasks)

    def run_one(i):
        resp, usage = call_gemini(tasks[i]["jpg"])
        return i, resp, usage

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for i, resp, usage in ex.map(run_one, range(len(tasks))):
            tk = tasks[i]
            tot_in += int(usage.get("promptTokenCount", 0))
            tot_out += int(usage.get("candidatesTokenCount", 0))
            tot_think += int(usage.get("thoughtsTokenCount", 0))

            def parse_box(b2):
                if isinstance(b2, list) and len(b2) == 4:
                    y0, x0, y1, x1 = [max(0.0, min(1.0, float(v) / 1000.0)) for v in b2]
                    if x1 > x0 + 0.02 and y1 > y0 + 0.02:
                        return [round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5)]
                return None

            if "_error" in resp:
                errs += 1
                pred_has = False
                pred_f = pred_mb = None
                stripes = 0
                tech = comp = "error"
                elems = []
                note = resp["_error"][:100]
            else:
                pred_has = bool(resp.get("has_border", False))
                pred_f = parse_box(resp.get("field_box")) if pred_has else None
                if pred_has and pred_f is None:
                    pred_has = False
                pred_mb = parse_box(resp.get("main_border_outer_box")) if pred_has else None
                stripes = int(resp.get("border_stripes") or 0)
                tech = str(resp.get("technique") or "other")
                comp = str(resp.get("composition") or "other")
                elems = []
                for el in resp.get("key_elements") or []:
                    b = parse_box(el.get("box_2d"))
                    if b:
                        elems.append({"role": str(el.get("role") or "motif"), "box": b})
                note = str(resp.get("note") or "")[:120]

            iou_v = mean_err = max_err = None
            side_errs = None
            if tk["gt_has_border"] and pred_has and pred_f:
                gb = tk["gt_field"]
                iou_v = round(box_iou_xyxy(pred_f, gb), 4)
                # Ошибки по 4 сторонам (left, top, right, bot) в % ширины/высоты
                se = [abs(pred_f[0] - gb[0]) * 100, abs(pred_f[1] - gb[1]) * 100, abs(pred_f[2] - gb[2]) * 100, abs(pred_f[3] - gb[3]) * 100]
                side_errs = [round(x, 2) for x in se]
                mean_err = round(float(np.mean(se)), 2)
                max_err = round(float(np.max(se)), 2)

            results[i] = {
                "rid": tk["rid"],
                "bucket": tk["bucket"],
                "gt_src": tk["gt_src"],
                "gt_has_border": tk["gt_has_border"],
                "gt_field": tk["gt_field"],
                "pred_has_border": pred_has,
                "pred_field": pred_f,
                "pred_mb_outer": pred_mb,
                "border_stripes": stripes,
                "technique": tech,
                "composition": comp,
                "key_elements": elems,
                "note": note,
                "iou": iou_v,
                "side_errs_pct": side_errs,
                "mean_err_pct": mean_err,
                "max_err_pct": max_err,
            }

    # ---------- Метрики ----------
    tp = sum(1 for r in results if r["gt_has_border"] and r["pred_has_border"])
    fn = sum(1 for r in results if r["gt_has_border"] and not r["pred_has_border"])
    tn = sum(1 for r in results if not r["gt_has_border"] and not r["pred_has_border"])
    fp = sum(1 for r in results if not r["gt_has_border"] and r["pred_has_border"])

    def loc_stats(sub):
        ok = [r for r in sub if r["iou"] is not None]
        n_tot = len(sub)
        return {
            "n": n_tot,
            "detected": len(ok),
            "mean_iou": round(float(np.mean([r["iou"] for r in ok])), 4) if ok else 0.0,
            "median_iou": round(float(np.median([r["iou"] for r in ok])), 4) if ok else 0.0,
            "mean_side_err_pct": round(float(np.mean([r["mean_err_pct"] for r in ok])), 2) if ok else None,
            "median_max_err_pct": round(float(np.median([r["max_err_pct"] for r in ok])), 2) if ok else None,
            "all4_le_1pct": f"{sum(r['max_err_pct'] <= 1.0 for r in ok)}/{n_tot}",
            "all4_le_2pct": f"{sum(r['max_err_pct'] <= 2.0 for r in ok)}/{n_tot}",
            "all4_le_3pct": f"{sum(r['max_err_pct'] <= 3.0 for r in ok)}/{n_tot}",
            "all4_le_5pct": f"{sum(r['max_err_pct'] <= 5.0 for r in ok)}/{n_tot}",
            "iou_ge_090": f"{sum(r['iou'] >= 0.90 for r in ok)}/{n_tot}",
            "iou_ge_085": f"{sum(r['iou'] >= 0.85 for r in ok)}/{n_tot}",
        }

    bill_out = tot_out + tot_think
    cost_std = tot_in / 1e6 * 0.75 + bill_out / 1e6 * 3.75
    cost_batch = cost_std * 0.5

    summary = {
        "model": MODEL,
        "sec": round(time.time() - t0, 1),
        "n_total": len(results),
        "errors": errs,
        "has_border_clf": {
            "accuracy": round((tp + tn) / max(1, len(results)), 3),
            "tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "nofield_reject": f"{tn}/{tn + fp} ({tn / max(1, tn + fp) * 100:.1f}%)",
        },
        "field_loc_all_bordered": loc_stats([r for r in results if r["gt_has_border"]]),
        "field_loc_hand_hard": loc_stats([r for r in results if r["bucket"] == "hand"]),
        "field_loc_cand_std": loc_stats([r for r in results if r["bucket"] == "cand"]),
        "total_key_elements_extracted": sum(len(r["key_elements"]) for r in results),
        "tokens": {"input": tot_in, "output": tot_out, "thinking": tot_think, "billable_out": bill_out},
        "cost_usd_standard": round(cost_std, 4),
        "cost_usd_batch": round(cost_batch, 4),
        "est_cost_2800_rugs_batch": round(cost_batch / max(1, len(results)) * 2800, 2),
    }

    print("\n=== ИТОГ ТЕСТА «ПОЛЕ + КАЙМЫ + ПАСПОРТ КОВРА» ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    sfx = os.environ.get("FIELD_SUFFIX", "")
    render_field_sheet(results, IMGS, os.path.join(OUT_DIR, f"gemini_field_borders_sheet{sfx}.jpg"))
    render_elements_sheet(results, IMGS, os.path.join(OUT_DIR, f"gemini_field_elements_sheet{sfx}.jpg"))
    with open(os.path.join(OUT_DIR, f"gemini_field_borders_results{sfx}.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": results}, f, ensure_ascii=False, indent=1)
    print(f"Готово за {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
