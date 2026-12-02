# gemini_frame_triage_batch.py — Массовый триаж неразмеченных кадров каталога (2 383 фото)
# через gemini-3.7-flash Batch API (−50%, ~$2.5–3.0).
# Отделяет whole / cropped / detail / multi / not_rug для очистки очереди и дообучения frame v3.1.
import base64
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
CACHE_DIR = os.path.join(OUT_DIR, "frame_raw_cache")
MODEL = os.environ.get("FRAME_MODEL", "gemini-3.7-flash")
BASE_URL = "https://studio.carpets.wiki"
os.makedirs(CACHE_DIR, exist_ok=True)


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


def api_get(path, timeout=300):
    sep = "&" if "?" in path else "?"
    url = f"{BASE_URL}{path}{sep}key={urllib.parse.quote(CPS_KEY)}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


PROMPT = """You are an archivist curating a database of traditional Azerbaijani and Caucasian carpets.
Classify this raw image into EXACTLY ONE of the following 5 frame categories using STRICT geometric criteria:

1. "whole": A SINGLE flat rectangular carpet where ALL 4 corners and ALL 4 outer borders/edges are 100% visible inside the image (NOT cut off by the image border, NOT folded/rolled, NOT hidden behind furniture). May be photographed at a perspective angle on a floor or wall. If even ONE corner or outer border edge is clipped by the image frame, classify as "cropped", NOT "whole".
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


def img_to_jpeg(im, max_side=768, quality=82):
    w, h = im.size
    if max(w, h) > max_side:
        sc = max_side / max(w, h)
        im = im.resize((max(16, int(round(w * sc))), max(16, int(round(h * sc)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def select_unlabeled_rids(t0):
    print(f"[{time.time()-t0:5.1f}s] Загружаю cards.zip?live=1…", flush=True)
    cz = zipfile.ZipFile(io.BytesIO(api_get("/api/open/cards.zip?live=1")))
    rids = []
    for nm in sorted(cz.namelist()):
        if not nm.startswith("rugs/"):
            continue
        c = json.loads(cz.read(nm))
        if c.get("hidden") or c.get("dup_of") or c.get("split_into"):
            continue
        if c.get("frame_by") in ("micro", "hand"):
            continue
        rids.append(c.get("id") or nm[5:-5])
    print(f"[{time.time()-t0:5.1f}s] Неразмеченных живых фото: {len(rids)}", flush=True)
    return rids


def fetch_raws(rids, t0):
    missing = [rid for rid in rids if not os.path.exists(os.path.join(CACHE_DIR, f"{rid}.jpg"))]
    print(f"[{time.time()-t0:5.1f}s] Кэш raw: готово {len(rids)-len(missing)}/{len(rids)}, докачиваю {len(missing)}…", flush=True)
    chunk = 35
    for i in range(0, len(missing), chunk):
        part = missing[i:i + chunk]
        q_ids = urllib.parse.quote(",".join(part), safe=",")
        raw = api_get(f"/api/open/files.zip?kind=raw&ids={q_ids}", timeout=300)
        z = zipfile.ZipFile(io.BytesIO(raw))
        for nm in z.namelist():
            if not nm.endswith(".jpg"):
                continue
            rid = os.path.basename(nm)[:-4]
            try:
                im = Image.open(io.BytesIO(z.read(nm))).convert("RGB")
                jb = img_to_jpeg(im, max_side=768, quality=82)
                with open(os.path.join(CACHE_DIR, f"{rid}.jpg"), "wb") as f:
                    f.write(jb)
            except Exception:
                pass
        print(f"[{time.time()-t0:5.1f}s]   скачано {min(i + chunk, len(missing))}/{len(missing)}", flush=True)
    ok = [rid for rid in rids if os.path.exists(os.path.join(CACHE_DIR, f"{rid}.jpg"))]
    print(f"[{time.time()-t0:5.1f}s] Доступно локально raw-файлов: {len(ok)}/{len(rids)}", flush=True)
    return ok


def run_batch(rids, t0):
    jsonl_path = os.path.join(OUT_DIR, "_frame_triage_in.jsonl")
    print(f"[{time.time()-t0:5.1f}s] Формирую JSONL ({len(rids)} запросов) для {MODEL} Batch API…", flush=True)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rid in rids:
            with open(os.path.join(CACHE_DIR, f"{rid}.jpg"), "rb") as imf:
                b64 = base64.b64encode(imf.read()).decode("ascii")
            req_body = {
                "contents": [{
                    "parts": [
                        {"text": PROMPT},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                    ]
                }],
                "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
            }
            f.write(json.dumps({"key": rid, "request": req_body}, separators=(",", ":")) + "\n")

    fsize = os.path.getsize(jsonl_path)
    print(f"[{time.time()-t0:5.1f}s] Загружаю JSONL ({fsize / 1e6:.1f} MB) в Gemini Files API…", flush=True)
    init_url = f"https://generativelanguage.googleapis.com/upload/v1beta/files?key={urllib.parse.quote(GEM_KEY)}"
    init_req = urllib.request.Request(
        init_url,
        data=json.dumps({"file": {"display_name": "carpets_frame_triage.jsonl"}}).encode("utf-8"),
        headers={
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(fsize),
            "X-Goog-Upload-Header-Content-Type": "application/jsonl",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(init_req, timeout=120) as r:
        upload_url = r.headers.get("x-goog-upload-url") or r.headers.get("X-Goog-Upload-URL")
    assert upload_url, "no x-goog-upload-url"

    with open(jsonl_path, "rb") as f:
        up_data = f.read()
    up_req = urllib.request.Request(
        upload_url,
        data=up_data,
        headers={
            "Content-Length": str(fsize),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
            "Content-Type": "application/jsonl",
        },
        method="POST",
    )
    with urllib.request.urlopen(up_req, timeout=600) as r:
        up_resp = json.loads(r.read().decode("utf-8"))
    file_name = (up_resp.get("file") or up_resp).get("name")
    assert file_name, f"upload failed: {up_resp}"
    print(f"[{time.time()-t0:5.1f}s] Файл загружен: {file_name}. Создаю Batch job…", flush=True)

    batch_url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:batchGenerateContent?key={urllib.parse.quote(GEM_KEY)}"
    b_req = urllib.request.Request(
        batch_url,
        data=json.dumps({
            "batch": {
                "display_name": f"carpets_frame_triage_{len(rids)}",
                "input_config": {"file_name": file_name},
            }
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(b_req, timeout=120) as r:
        job = json.loads(r.read().decode("utf-8"))
    job_name = job.get("name")
    assert job_name, f"batch create failed: {job}"
    print(f"[{time.time()-t0:5.1f}s] Batch job создан: {job_name}. Жду выполнения…", flush=True)

    poll_url = f"https://generativelanguage.googleapis.com/v1beta/{job_name}?key={urllib.parse.quote(GEM_KEY)}"
    last_log = ""
    while True:
        with urllib.request.urlopen(poll_url, timeout=60) as r:
            st = json.loads(r.read().decode("utf-8"))
        meta = st.get("metadata") or {}
        state = meta.get("state") or st.get("state") or ("DONE" if st.get("done") else "RUNNING")
        stats = meta.get("batchStats") or {}
        msg = f"{state} {stats}"
        if msg != last_log:
            print(f"[{time.time()-t0:5.1f}s] Batch {msg}", flush=True)
            last_log = msg
        if st.get("done") or state in ("JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"):
            break
        time.sleep(20)

    if state in ("JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED") or "error" in st:
        raise RuntimeError(f"Batch failed: {st.get('error') or state}")

    resp_obj = st.get("response") or {}
    out_file = resp_obj.get("responsesFile") or (st.get("metadata") or {}).get("output", {}).get("responsesFile")
    assert out_file, f"no responsesFile: {json.dumps(st)[:400]}"
    dl_url = f"https://generativelanguage.googleapis.com/download/v1beta/{out_file}:download?alt=media&key={urllib.parse.quote(GEM_KEY)}"
    print(f"[{time.time()-t0:5.1f}s] Скачиваю ответы Batch API: {out_file}…", flush=True)
    with urllib.request.urlopen(dl_url, timeout=300) as r:
        return r.read().decode("utf-8").splitlines()


def make_sheet(rows, out_path):
    classes = ["whole", "cropped", "detail", "multi", "not_rug"]
    cols = 6
    cw, ch = 200, 230
    canvas = Image.new("RGB", (cols * cw, len(classes) * ch), (20, 20, 24))
    dr = ImageDraw.Draw(canvas)
    rng = random.Random(7)
    colors = {"whole": (90, 230, 130), "cropped": (255, 200, 70), "detail": (90, 190, 255), "multi": (210, 120, 255), "not_rug": (255, 85, 85)}
    for r_i, cls in enumerate(classes):
        sub = [x for x in rows if x.get("label") == cls]
        rng.shuffle(sub)
        y0 = r_i * ch
        for c_i, it in enumerate(sub[:cols]):
            x0 = c_i * cw
            im = Image.open(os.path.join(CACHE_DIR, f"{it['rid']}.jpg")).convert("RGB")
            im.thumbnail((cw - 14, ch - 42), Image.LANCZOS)
            canvas.paste(im, (x0 + (cw - im.width) // 2, y0 + 8 + (ch - 42 - im.height) // 2))
            dr.text((x0 + 6, y0 + ch - 30), it["rid"][:22], fill=(220, 220, 225))
            dr.text((x0 + 6, y0 + ch - 16), f"{cls} ({it.get('confidence', 0):.2f})", fill=colors.get(cls, (220, 220, 220)))
    canvas.save(out_path, quality=88)


def make_html_reviewer(rows, out_path):
    # Включаем все multi + not_rug + detail + сэмпл cropped (чтобы быстро просмотреть спорные/брак)
    pick = [x for x in rows if x.get("label") in ("multi", "not_rug", "detail")]
    rng = random.Random(42)
    cropped = [x for x in rows if x.get("label") == "cropped"]
    rng.shuffle(cropped)
    pick += cropped[:60]
    cards = []
    for it in pick[:300]:
        im = Image.open(os.path.join(CACHE_DIR, f"{it['rid']}.jpg")).convert("RGB")
        im.thumbnail((420, 420), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=78)
        cards.append({
            "rid": it["rid"],
            "label": it.get("label"),
            "conf": round(float(it.get("confidence") or 0), 2),
            "reason": it.get("reason", ""),
            "img": base64.b64encode(buf.getvalue()).decode("ascii"),
        })
    html_code = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<title>Триаж кадров (multi / not_rug / detail / cropped, {len(cards)} шт)</title>
<style>
body{{font-family:-apple-system,sans-serif;background:#141418;color:#eee;margin:0;padding:18px}}
.bar{{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px}}
button{{padding:6px 12px;border:0;border-radius:6px;background:#2a2a36;color:#eee;cursor:pointer}}
button.on{{background:#4a67ff}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px}}
.card{{background:#1c1c24;padding:10px;border-radius:8px}}
.card img{{width:100%;height:200px;object-fit:contain;background:#0d0d10;border-radius:4px}}
.muted{{color:#aaa;font-size:12px}}
</style></head><body>
<h2>Триаж неразмеченных кадров (Gemini 3.7 Flash Batch)</h2>
<div class="bar">
  <button class="on" onclick="f('all',this)">Все ({len(cards)})</button>
  <button onclick="f('not_rug',this)">not_rug</button>
  <button onclick="f('multi',this)">multi</button>
  <button onclick="f('detail',this)">detail</button>
  <button onclick="f('cropped',this)">cropped</button>
</div>
<div id="grid" class="grid"></div>
<script>
const CARDS={json.dumps(cards, ensure_ascii=False)};
function f(cls,btn){{
  document.querySelectorAll('.bar button').forEach(b=>b.className='');
  if(btn)btn.className='on';
  const arr=cls==='all'?CARDS:CARDS.filter(c=>c.label===cls);
  document.getElementById('grid').innerHTML=arr.map(c=>`
    <div class="card">
      <img src="data:image/jpeg;base64,${{c.img}}">
      <div><b>${{c.label}}</b> (${{c.conf}})</div>
      <div class="muted"><code>${{c.rid}}</code><br>${{c.reason}}</div>
    </div>`).join('');
}}
f('all');
</script></body></html>"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_code)


def main():
    t0 = time.time()
    rids = select_unlabeled_rids(t0)
    rids = fetch_raws(rids, t0)
    raw_lines = run_batch(rids, t0)

    rows = []
    tot_in = tot_out = tot_think = errs = 0
    for ln in raw_lines:
        if not ln.strip():
            continue
        obj = json.loads(ln)
        rid = obj.get("key") or ""
        resp = obj.get("response") or {}
        usage = resp.get("usageMetadata") or {}
        tot_in += int(usage.get("promptTokenCount") or 0)
        tot_out += int(usage.get("candidatesTokenCount") or 0)
        tot_think += int(usage.get("thoughtsTokenCount") or 0)
        try:
            txt = resp["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(txt)
            parsed["rid"] = rid
            rows.append(parsed)
        except Exception as e:
            errs += 1
            rows.append({"rid": rid, "label": "error", "confidence": 0.0, "reason": str(e)[:120]})

    bill_out = tot_out + tot_think
    cost_batch = (tot_in / 1e6 * 0.75 + bill_out / 1e6 * 3.75) * 0.5
    ok_rows = [r for r in rows if r.get("label") != "error"]
    counts = Counter(r.get("label") for r in ok_rows)

    summary = {
        "model": MODEL,
        "n_requested": len(rids),
        "n_ok": len(ok_rows),
        "errors": errs,
        "counts": dict(counts),
        "tokens": {"in": tot_in, "out": tot_out, "think": tot_think},
        "cost_batch_usd": round(cost_batch, 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print("\n=== ИТОГ ТРИАЖА КАДРОВ (BATCH API) ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    with open(os.path.join(OUT_DIR, "frame_triage_results.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=1)
    make_sheet(ok_rows, os.path.join(OUT_DIR, "frame_triage_sheet.jpg"))
    make_html_reviewer(ok_rows, os.path.join(OUT_DIR, "frame_triage_review.html"))
    print(f"[{time.time()-t0:5.1f}s] Сохранены frame_triage_results.json, sheet.jpg и review.html!", flush=True)


if __name__ == "__main__":
    main()
