# gemini_twin_arbitrate.py — Арбитраж спорных двойников (один и тот же физический ковёр vs похожие)
# из /api/open/twin_data (suspects + серая зона SIFT/DINO) через gemini-3.7-flash.
# Локально на Mac (0 GPU Colab), только чтение /api/open/...
import base64
import concurrent.futures
import io
import json
import os
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENV_PATH = os.path.join(ROOT, ".env")
OUT_DIR = os.path.join(ROOT, "eval_out")
MODEL = os.environ.get("TWIN_MODEL", "gemini-3.7-flash")
N_TARGET = int(os.environ.get("TWIN_N", "50"))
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
                if kn in ("CPS_KEY", "CPS_UP_KEY"):
                    cps_key = val
                elif kn in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                    gem_key = val
            elif not cps_key:
                cps_key = line.strip("\"'")
    assert cps_key and gem_key, "нужны CPS_KEY/CPS_UP_KEY и GEMINI_API_KEY в .env"
    return cps_key, gem_key


CPS_KEY, GEM_KEY = load_keys()


def api_get(path, timeout=180):
    sep = "&" if "?" in path else "?"
    url = f"{BASE_URL}{path}{sep}key={urllib.parse.quote(CPS_KEY)}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def img_to_jpeg(im, max_side=768, quality=84):
    w, h = im.size
    if max(w, h) > max_side:
        sc = max_side / max(w, h)
        im = im.resize((max(16, int(round(w * sc))), max(16, int(round(h * sc)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


PROMPT = """You are a museum carpet conservator and forensic art authenticator.
You are given TWO carpet images (Image 1 and Image 2).
Determine whether they depict the EXACT SAME physical carpet (photographed under different lighting, camera angle, B&W book scan vs color photo, or slightly different crop/restoration) OR two DIFFERENT carpets that merely share the same traditional design/composition.

Look closely at:
- Exact number of motif repeats in the main border and field
- Asymmetric weaver quirks, crooked lines, specific wear/stains/repairs, exact corner solutions
- Relative proportions of border width to central field

Return ONLY valid JSON:
{
  "verdict": "same_physical_rug" | "different_rugs" | "uncertain",
  "confidence": 0.94,
  "reason": "1-2 sentences citing specific matching or differing details"
}"""


def call_gemini(j1, j2, retries=3):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={urllib.parse.quote(GEM_KEY)}"
    payload = {
        "contents": [{
            "parts": [
                {"text": PROMPT},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(j1).decode("ascii")}},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(j2).decode("ascii")}},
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
                return {"verdict": "error", "confidence": 0.0, "reason": str(e)[:120]}, {}
            time.sleep(1.5 * (attempt + 1))


def main():
    t0 = time.time()
    td = json.loads(api_get("/api/open/twin_data").decode("utf-8"))
    suspects = (td.get("state") or {}).get("suspects") or []
    pairs_dict = td.get("pairs") or {}

    picked = []
    seen = set()
    for s in suspects:
        k = s.get("k")
        if k and "~" in k and k not in seen:
            seen.add(k)
            picked.append({"key": k, "src": "suspect", "n": s.get("n"), "cov": s.get("cov")})

    # Добираем из серой зоны pairs_dict (если меньше N_TARGET)
    if len(picked) < N_TARGET:
        gray = []
        for k, v in pairs_dict.items():
            if k in seen or "~" not in k or not isinstance(v, dict):
                continue
            s = float(v.get("s") or v.get("sim") or 0.0)
            if 0.65 <= s <= 0.90:
                gray.append((abs(s - 0.78), k, v))
        gray.sort(key=lambda x: x[0])
        for _, k, v in gray[: N_TARGET - len(picked)]:
            seen.add(k)
            picked.append({"key": k, "src": "gray", "n": v.get("n"), "cov": v.get("cov")})

    picked = picked[:N_TARGET]
    need_rids = sorted({rid for p in picked for rid in p["key"].split("~")})
    print(f"Отобрано пар для арбитража: {len(picked)} (уникальных ковров: {len(need_rids)}). Качаю rect/raw…", flush=True)

    imgs = {}
    for kind in ("rect", "raw"):
        missing = [rid for rid in need_rids if rid not in imgs]
        if not missing:
            break
        for i in range(0, len(missing), 30):
            q_ids = urllib.parse.quote(",".join(missing[i:i + 30]), safe=",")
            z = zipfile.ZipFile(io.BytesIO(api_get(f"/api/open/files.zip?kind={kind}&ids={q_ids}", timeout=300)))
            for nm in z.namelist():
                if not nm.endswith(".jpg"):
                    continue
                rid = os.path.basename(nm)[:-4]
                if rid.endswith("_rect"):
                    rid = rid[:-5]
                try:
                    im = Image.open(io.BytesIO(z.read(nm))).convert("RGB")
                    imgs[rid] = (im, img_to_jpeg(im))
                except Exception:
                    pass

    tasks = [p for p in picked if p["key"].split("~")[0] in imgs and p["key"].split("~")[1] in imgs]
    print(f"Готово картинок для {len(tasks)} пар. Запускаю {MODEL}…", flush=True)

    tot_in = tot_out = tot_think = 0
    results = []

    def run_one(tk):
        r1, r2 = tk["key"].split("~")
        res, usage = call_gemini(imgs[r1][1], imgs[r2][1])
        return tk, r1, r2, res, usage

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for tk, r1, r2, res, usage in ex.map(run_one, tasks):
            tot_in += int(usage.get("promptTokenCount") or 0)
            tot_out += int(usage.get("candidatesTokenCount") or 0)
            tot_think += int(usage.get("thoughtsTokenCount") or 0)
            results.append({
                "key": tk["key"], "rid1": r1, "rid2": r2,
                "src": tk["src"], "n_sift": tk.get("n"), "cov": tk.get("cov"),
                "verdict": res.get("verdict") or "error",
                "confidence": float(res.get("confidence") or 0.0),
                "reason": res.get("reason") or "",
            })

    cost_std = tot_in / 1e6 * 0.75 + (tot_out + tot_think) / 1e6 * 3.75
    vc = Counter(r["verdict"] for r in results)
    print(f"Готово за {time.time()-t0:.1f}s | вердикты: {dict(vc)} | стоимость: ${cost_std:.4f} Std", flush=True)

    # Сводный визуальный лист (до 20 пар)
    show = results[:20]
    if show:
        cw, ch = 560, 220
        canvas = Image.new("RGB", (cw, ch * len(show)), (20, 20, 24))
        dr = ImageDraw.Draw(canvas)
        for i, r in enumerate(show):
            y0 = i * ch
            im1, im2 = imgs[r["rid1"]][0].copy(), imgs[r["rid2"]][0].copy()
            im1.thumbnail((250, 175), Image.LANCZOS)
            im2.thumbnail((250, 175), Image.LANCZOS)
            canvas.paste(im1, (15 + (250 - im1.width) // 2, y0 + 34 + (175 - im1.height) // 2))
            canvas.paste(im2, (290 + (250 - im2.width) // 2, y0 + 34 + (175 - im2.height) // 2))
            col = (95, 235, 135) if r["verdict"] == "same_physical_rug" else ((255, 100, 100) if r["verdict"] == "different_rugs" else (255, 200, 80))
            dr.text((15, y0 + 8), f"{r['verdict']} ({r['confidence']:.2f}) | n={r['n_sift']} cov={r['cov']} | {r['rid1'][:16]} vs {r['rid2'][:16]}", fill=col)
            dr.line([(0, y0 + ch - 1), (cw, y0 + ch - 1)], fill=(60, 60, 70), width=1)
        canvas.save(os.path.join(OUT_DIR, "twin_arbitrate_sheet.jpg"), quality=88)

    with open(os.path.join(OUT_DIR, "twin_arbitrate_results.json"), "w", encoding="utf-8") as f:
        json.dump({
            "model": MODEL, "n": len(results), "verdicts": dict(vc),
            "cost_std_usd": round(cost_std, 4), "results": results,
        }, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
