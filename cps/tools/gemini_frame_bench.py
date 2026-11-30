# gemini_frame_bench.py — Пилот №3: классификация кадра (whole / cropped / detail / not_rug / multi)
# через gemini-3.8-flash на сбалансированной выборке N=50 с человеческим эталоном (frame_by == "micro").
# Локальный запуск (0 GPU Colab), только чтение /api/open/...
import base64
import concurrent.futures
import io
import json
import os
import random
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENV_PATH = os.path.join(ROOT, ".env")
OUT_DIR = os.path.join(ROOT, "eval_out")
MODEL = os.environ.get("FRAME_MODEL", "gemini-3.8-flash")
WORKERS = int(os.environ.get("FRAME_WORKERS", "8"))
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


def api_get(path, timeout=180):
    sep = "&" if "?" in path else "?"
    url = f"{BASE_URL}{path}{sep}key={urllib.parse.quote(CPS_KEY)}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


PROMPT = """You are an archivist curating a database of traditional Azerbaijani and Caucasian carpets.
Classify this raw image into EXACTLY ONE of the following 5 frame categories using STRICT geometric criteria:

1. "whole": A SINGLE flat rectangular carpet where ALL 4 corners and ALL 4 outer borders/edges are 100% visible inside the photo (NOT cut off by the image border, NOT folded/rolled, NOT hidden behind furniture). May be photographed at a perspective angle on a floor or wall. If even ONE corner or outer border edge is clipped by the image frame, classify as "cropped", NOT "whole".
2. "cropped": A single carpet where ANY corner or outer edge is clipped/cut off by the photo border, or partially folded/covered, while still showing a large portion of the carpet (not a tight macro detail).
3. "detail": A close-up / macro shot focusing on a small portion or fragment of a carpet (e.g., one medallion, weave texture, or torn fragment) where the overall carpet layout is not shown.
4. "multi": Multiple distinct carpets shown together in the same photo (e.g. a pile/stack, several rugs side-by-side, or a multi-panel collage).
5. "not_rug": Not a flat rectangular carpet (e.g., saddlebag/khorjin, mafrash/chuval/bag, horse cover, shaped medallion/cushion, embroidery garment, loom without finished rug, book text, B&W schematic drawing, museum label, building/person).

Return ONLY valid JSON:
{
  "label": "whole",
  "confidence": 0.96,
  "reason": "short 5-12 word explanation"
}"""


def img_to_jpeg(im, max_side=896, quality=84):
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
            with urllib.request.urlopen(req, timeout=90) as r:
                resp = json.loads(r.read().decode("utf-8"))
            txt = resp["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(txt), resp.get("usageMetadata") or {}
        except Exception as e:
            if attempt == retries - 1:
                return {"label": "error", "confidence": 0.0, "reason": str(e)[:120]}, {}
            time.sleep(1.5 * (attempt + 1))


def make_sheet(items, out_path):
    # Показываем все несовпадения первыми, затем примеры совпадений (до 24 карточек)
    mismatches = [x for x in items if x["pred"] != x["gt"]]
    matches = [x for x in items if x["pred"] == x["gt"]]
    show = mismatches + matches[: max(0, 24 - len(mismatches))]
    show = show[:24]
    if not show:
        return
    cols = 4
    rows = (len(show) + cols - 1) // cols
    cw, ch = 260, 270
    canvas = Image.new("RGB", (cols * cw, rows * ch), (22, 22, 26))
    dr = ImageDraw.Draw(canvas)
    for i, it in enumerate(show):
        r, c = divmod(i, cols)
        x0, y0 = c * cw, r * ch
        im = it["_im"].copy()
        im.thumbnail((cw - 20, ch - 55), Image.LANCZOS)
        canvas.paste(im, (x0 + (cw - im.width) // 2, y0 + 10 + (ch - 55 - im.height) // 2))
        ok = it["pred"] == it["gt"]
        col = (80, 220, 120) if ok else (255, 85, 85)
        dr.rectangle([x0 + 2, y0 + 2, x0 + cw - 3, y0 + ch - 3], outline=col, width=2 if ok else 3)
        dr.text((x0 + 8, y0 + ch - 40), f"{it['rid'][:28]}", fill=(210, 210, 215))
        dr.text((x0 + 8, y0 + ch - 23), f"GT:{it['gt']} | GEM:{it['pred']} ({it['conf']:.2f})", fill=col)
    canvas.save(out_path, quality=90)


def main():
    raw_zip = api_get("/api/open/cards.zip")
    z = zipfile.ZipFile(io.BytesIO(raw_zip))
    by_cls = {"whole": [], "cropped": [], "detail": [], "not_rug": [], "multi": []}
    for n in z.namelist():
        if not n.startswith("rugs/"):
            continue
        rid = n[5:-5]
        c = json.loads(z.read(n))
        if c.get("hidden") or c.get("dup_of"):
            continue
        if c.get("frame_by") != "micro":
            continue
        fr = c.get("frame") or ""
        if fr in by_cls:
            by_cls[fr].append(rid)

    rng = random.Random(42)
    sample = []
    quotas = [("whole", 15), ("cropped", 12), ("detail", 10), ("not_rug", 10), ("multi", 3)]
    for cls, k in quotas:
        pool = list(by_cls[cls])
        rng.shuffle(pool)
        for rid in pool[:k]:
            sample.append((rid, cls))

    print(f"Выборка N={len(sample)}: " + ", ".join(f"{c}={min(k, len(by_cls[c]))}" for c, k in quotas))

    def fetch_one(item):
        rid, gt = item
        raw = api_get(f"/api/open/file/raw/{urllib.parse.quote(rid)}.jpg")
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        return {"rid": rid, "gt": gt, "_im": im, "_jpg": img_to_jpeg(im)}

    loaded = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(fetch_one, sample):
            loaded.append(res)

    t0 = time.time()
    in_tok = out_tok = 0

    def eval_one(it):
        res, usage = call_gemini(it["_jpg"])
        return it, res, usage

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for it, res, usage in ex.map(eval_one, loaded):
            in_tok += int(usage.get("promptTokenCount") or 0)
            out_tok += int(usage.get("candidatesTokenCount") or 0) + int(usage.get("thoughtsTokenCount") or 0)
            results.append({
                "rid": it["rid"],
                "gt": it["gt"],
                "pred": res.get("label") or "error",
                "conf": float(res.get("confidence") or 0.0),
                "reason": res.get("reason") or "",
                "_im": it["_im"],
            })

    dt = time.time() - t0
    cost_std = (in_tok * 0.75 + out_tok * 3.75) / 1_000_000
    cost_batch = cost_std * 0.5

    n = len(results)
    acc5 = sum(1 for r in results if r["pred"] == r["gt"]) / n
    bin_ok = sum(1 for r in results if (r["pred"] == "whole") == (r["gt"] == "whole")) / n
    whole_preds = [r for r in results if r["pred"] == "whole"]
    whole_prec = sum(1 for r in whole_preds if r["gt"] == "whole") / len(whole_preds) if whole_preds else 0.0
    hi_whole = [r for r in whole_preds if r["conf"] >= 0.90]
    hi_prec = sum(1 for r in hi_whole if r["gt"] == "whole") / len(hi_whole) if hi_whole else 0.0
    whole_gt = [r for r in results if r["gt"] == "whole"]
    whole_rec = sum(1 for r in whole_gt if r["pred"] == "whole") / len(whole_gt) if whole_gt else 0.0

    cm = Counter((r["gt"], r["pred"]) for r in results)
    print(f"Готово за {dt:.1f}с | 5-class acc: {acc5:.1%} | binary whole/not_whole: {bin_ok:.1%}")
    print(f"whole prec={whole_prec:.1%} ({len(whole_preds)}), conf>=0.90 prec={hi_prec:.1%} ({len(hi_whole)}), recall={whole_rec:.1%}")
    print(f"Токены: in={in_tok:,}, out+think={out_tok:,} | стоимость: ${cost_std:.3f} Std / ${cost_batch:.3f} Batch")
    print("Confusion (gt -> pred):", dict(cm))

    make_sheet(results, os.path.join(OUT_DIR, "gemini_frame_sheet.jpg"))
    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    with open(os.path.join(OUT_DIR, "gemini_frame_results.json"), "w", encoding="utf-8") as f:
        json.dump({
            "model": MODEL,
            "n": n,
            "acc_5class": round(acc5, 4),
            "acc_binary_whole": round(bin_ok, 4),
            "whole_precision": round(whole_prec, 4),
            "whole_precision_conf90": round(hi_prec, 4),
            "whole_recall": round(whole_rec, 4),
            "elapsed_sec": round(dt, 1),
            "cost_std_usd": round(cost_std, 4),
            "cost_batch_usd": round(cost_batch, 4),
            "confusion": {f"{k[0]}->{k[1]}": v for k, v in cm.items()},
            "results": clean,
        }, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
