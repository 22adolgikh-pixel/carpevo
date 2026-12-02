# gemini_xsame_conflicts.py — Арбитраж 34 спорных пар /api/open/xsame_conflicts через gemini-3.7-flash.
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
MODEL = os.environ.get("XSAME_MODEL", "gemini-3.7-flash")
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


def crop_mark(im, box):
    W, H = im.size
    x, y, w, h = box
    pad = 0.25
    x0 = max(0, int((x - w * pad) * W))
    y0 = max(0, int((y - h * pad) * H))
    x1 = min(W, int((x + w * (1 + pad)) * W))
    y1 = min(H, int((y + h * (1 + pad)) * H))
    c = im.crop((x0, y0, max(x0 + 8, x1), max(y0 + 8, y1))).copy()
    dr = ImageDraw.Draw(c)
    rx0, ry0 = int(x * W) - x0, int(y * H) - y0
    rx1, ry1 = int((x + w) * W) - x0, int((y + h) * H) - y0
    dr.rectangle([rx0, ry0, rx1, ry1], outline=(0, 235, 0), width=max(2, int(min(c.size) / 60)))
    return c


def img_to_jpeg(im, max_side=448, quality=86):
    w, h = im.size
    if max(w, h) > max_side:
        sc = max_side / max(w, h)
        im = im.resize((max(16, int(round(w * sc))), max(16, int(round(h * sc)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def call_gemini(jpg1, jpg2, name_a, name_b, motif1, motif2, retries=3):
    prompt = f"""You are an expert in traditional Azerbaijani and Caucasian carpet ornaments.
You are given TWO carpet element crops (each motif is highlighted with a green box and slight surrounding context).
- Image 1 is currently labeled "{motif1 or '?'}"
- Image 2 is currently labeled "{motif2 or '?'}"
There is a naming conflict in the database between "{name_a}" and "{name_b}".

TASK:
1. "same_motif": true if Image 1 and Image 2 depict the EXACT SAME ornament type (ignoring color inversion, weaving style, or 90-degree rotation); false if they are genuinely different motifs.
2. "verdict": one of ["same_both_a", "same_both_b", "different_motifs", "unclear"] — if same_motif is true, pick whether both are "{name_a}" or "{name_b}".
3. "confidence": float 0..1.
4. "reason": concise 1-sentence visual comparison.

Return ONLY valid JSON:
{{"same_motif": false, "verdict": "different_motifs", "confidence": 0.92, "reason": "..."}}"""

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={urllib.parse.quote(GEM_KEY)}"
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(jpg1).decode("ascii")}},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(jpg2).decode("ascii")}},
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
                return {"same_motif": None, "verdict": "error", "confidence": 0.0, "reason": str(e)[:120]}, {}
            time.sleep(1.5 * (attempt + 1))


def main():
    t0 = time.time()
    conf = json.loads(api_get("/api/open/xsame_conflicts").decode("utf-8"))
    pairs = conf.get("pairs") or []
    print(f"Получено конфликтов: {len(pairs)}. Загружаю cards.zip…", flush=True)

    cz = zipfile.ZipFile(io.BytesIO(api_get("/api/open/cards.zip?live=1")))
    cards = {}
    for nm in cz.namelist():
        if nm.startswith("rugs/") and nm.endswith(".json"):
            c = json.loads(cz.read(nm))
            cards[c.get("id") or nm[5:-5]] = c

    parsed_pairs = []
    need_rids = set()
    for p in pairs:
        left, right = p["key"].split("~")
        rid1, gid1 = left.rsplit("|", 1)
        rid2, gid2 = right.rsplit("|", 1)
        g1 = gid1.rsplit("_", 1)[0]
        g2 = gid2.rsplit("_", 1)[0]
        m1 = next((m for m in (cards.get(rid1, {}).get("marks") or []) if gid1 in (m.get("group"), m.get("id"), m.get("g")) or g1 in (m.get("group"), m.get("id"), m.get("g"))), None)
        m2 = next((m for m in (cards.get(rid2, {}).get("marks") or []) if gid2 in (m.get("group"), m.get("id"), m.get("g")) or g2 in (m.get("group"), m.get("id"), m.get("g"))), None)
        if not m1 or not m2:
            continue
        need_rids.add(rid1)
        need_rids.add(rid2)
        parsed_pairs.append({
            "key": p["key"],
            "names": p.get("names") or [],
            "rid1": rid1, "gid1": gid1, "box1": m1["box"], "motif1": m1.get("motif") or "",
            "rid2": rid2, "gid2": gid2, "box2": m2["box"], "motif2": m2.get("motif") or "",
        })

    print(f"Валидных пар: {len(parsed_pairs)} (уникальных ковров: {len(need_rids)}). Качаю raw…", flush=True)
    imgs = {}
    rids = sorted(need_rids)
    for i in range(0, len(rids), 30):
        q_ids = urllib.parse.quote(",".join(rids[i:i + 30]), safe=",")
        z = zipfile.ZipFile(io.BytesIO(api_get(f"/api/open/files.zip?kind=raw&ids={q_ids}", timeout=300)))
        for nm in z.namelist():
            if nm.endswith(".jpg"):
                rid = os.path.basename(nm)[:-4]
                imgs[rid] = Image.open(io.BytesIO(z.read(nm))).convert("RGB")

    tasks = []
    for p in parsed_pairs:
        if p["rid1"] not in imgs or p["rid2"] not in imgs:
            continue
        c1 = crop_mark(imgs[p["rid1"]], p["box1"])
        c2 = crop_mark(imgs[p["rid2"]], p["box2"])
        p["_c1"] = c1
        p["_c2"] = c2
        p["_j1"] = img_to_jpeg(c1)
        p["_j2"] = img_to_jpeg(c2)
        tasks.append(p)

    print(f"Запускаю {MODEL} на {len(tasks)} парах…", flush=True)
    tot_in = tot_out = tot_think = 0
    results = []

    def run_one(tk):
        na = tk["names"][0] if len(tk["names"]) > 0 else ""
        nb = tk["names"][1] if len(tk["names"]) > 1 else ""
        res, usage = call_gemini(tk["_j1"], tk["_j2"], na, nb, tk["motif1"], tk["motif2"])
        return tk, res, usage

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for tk, res, usage in ex.map(run_one, tasks):
            tot_in += int(usage.get("promptTokenCount") or 0)
            tot_out += int(usage.get("candidatesTokenCount") or 0)
            tot_think += int(usage.get("thoughtsTokenCount") or 0)
            results.append({
                "key": tk["key"],
                "names": tk["names"],
                "motif1": tk["motif1"],
                "motif2": tk["motif2"],
                "same_motif": res.get("same_motif"),
                "verdict": res.get("verdict"),
                "confidence": float(res.get("confidence") or 0.0),
                "reason": res.get("reason") or "",
                "_c1": tk["_c1"],
                "_c2": tk["_c2"],
            })

    cost_std = tot_in / 1e6 * 0.75 + (tot_out + tot_think) / 1e6 * 3.75
    vc = Counter(r["verdict"] for r in results)
    print(f"Готово за {time.time()-t0:.1f}s | вердикты: {dict(vc)} | стоимость: ${cost_std:.4f} Std", flush=True)

    # Визуальный лист до 20 пар
    show = results[:20]
    cw, ch = 520, 175
    canvas = Image.new("RGB", (cw, ch * len(show)), (22, 22, 26))
    dr = ImageDraw.Draw(canvas)
    for i, r in enumerate(show):
        y0 = i * ch
        c1, c2 = r["_c1"].copy(), r["_c2"].copy()
        c1.thumbnail((160, 130), Image.LANCZOS)
        c2.thumbnail((160, 130), Image.LANCZOS)
        canvas.paste(c1, (15 + (160 - c1.width) // 2, y0 + 34 + (130 - c1.height) // 2))
        canvas.paste(c2, (200 + (160 - c2.width) // 2, y0 + 34 + (130 - c2.height) // 2))
        col = (255, 110, 110) if r["verdict"] == "different_motifs" else (100, 235, 135)
        dr.text((15, y0 + 8), f"{r['motif1']} vs {r['motif2']} -> {r['verdict']} ({r['confidence']:.2f})", fill=col)
        dr.line([(0, y0 + ch - 1), (cw, y0 + ch - 1)], fill=(60, 60, 70), width=1)
    canvas.save(os.path.join(OUT_DIR, "xsame_conflicts_sheet.jpg"), quality=88)

    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    with open(os.path.join(OUT_DIR, "xsame_conflicts_results.json"), "w", encoding="utf-8") as f:
        json.dump({
            "model": MODEL, "n": len(clean), "verdicts": dict(vc),
            "cost_std_usd": round(cost_std, 4), "results": clean,
        }, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
