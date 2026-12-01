# gemini_field_wave1_batch.py — Волна 1 (500 выпрямленных ковров без разметки поля) через gemini-3.7-flash Batch API (−50%).
# Собирает «Единый паспорт ковра» (has_border, field_box, main_border_outer_box, border_stripes, technique, composition, key_elements)
# для быстрого ревью человеком и обучения локальной нейросети field_net (Teacher -> Student).
# Только чтение /api/open/... (ничего не пишет на продовый сервер).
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
WAVE_TAG = os.environ.get("WAVE_TAG", "wave1")
EXCLUDE_JSON = os.environ.get("EXCLUDE_JSON", "")
CACHE_DIR = os.path.join(OUT_DIR, "wave1_rect_cache")
MODEL = os.environ.get("WAVE1_MODEL", "gemini-3.7-flash")
N_TARGET = int(os.environ.get("WAVE1_N", "500"))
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


def img_to_jpeg(im, max_side=896, quality=84):
    w, h = im.size
    if max(w, h) > max_side:
        sc = max_side / max(w, h)
        im = im.resize((max(16, int(round(w * sc))), max(16, int(round(h * sc)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def select_wave1_rugs(n_target, t0):
    print(f"[{time.time()-t0:5.1f}s] Загружаю cards.zip?live=1 и manifest?live=1…", flush=True)
    cz = zipfile.ZipFile(io.BytesIO(api_get("/api/open/cards.zip?live=1")))
    man = json.loads(api_get("/api/open/manifest?live=1").decode("utf-8"))
    has_rect = {m["id"] for m in (man.get("rugs") or []) if (m.get("t") or {}).get("rect")}

    excl = set()
    if EXCLUDE_JSON and os.path.exists(EXCLUDE_JSON):
        ex_d = json.load(open(EXCLUDE_JSON, encoding="utf-8"))
        excl = {r.get("rid") for r in (ex_d.get("rows") or []) if r.get("rid") and not r.get("error")}
        print(f"[{time.time()-t0:5.1f}s] Исключаю {len(excl)} ковров из {EXCLUDE_JSON}", flush=True)

    pool = []
    for name in cz.namelist():
        if not name.startswith("rugs/"):
            continue
        rid = name[5:-5]
        if rid not in has_rect or rid in excl:
            continue
        c = json.loads(cz.read(name))
        if c.get("hidden") or c.get("dup_of") or c.get("split_into"):
            continue
        F = (c.get("layout") or {}).get("field") or {}
        if (F.get("curves") and F.get("w") and F.get("h")) or F.get("none") == "nofield":
            continue
        pool.append((rid, c.get("school") or "other", c.get("comp") or c.get("composition") or ""))

    rng = random.Random(2026)
    rng.shuffle(pool)
    # Стратифицированный round-robin по школам для максимального разнообразия
    by_sch = {}
    for item in pool:
        by_sch.setdefault(item[1], []).append(item)
    chosen = []
    keys = sorted(by_sch.keys())
    while len(chosen) < min(n_target, len(pool)):
        progressed = False
        for k in keys:
            if by_sch[k]:
                chosen.append(by_sch[k].pop())
                progressed = True
                if len(chosen) >= n_target:
                    break
        if not progressed:
            break
    print(f"[{time.time()-t0:5.1f}s] Кандидатов без поля с rect: {len(pool)} -> отобрано для Волны 1: {len(chosen)}", flush=True)
    return [x[0] for x in chosen]


def fetch_rects(rids, t0):
    missing = [rid for rid in rids if not os.path.exists(os.path.join(CACHE_DIR, f"{rid}.jpg"))]
    print(f"[{time.time()-t0:5.1f}s] Кэш rect: готово {len(rids) - len(missing)}/{len(rids)}, докачиваю {len(missing)}…", flush=True)
    chunk = 80
    for i in range(0, len(missing), chunk):
        part = missing[i:i + chunk]
        q_ids = urllib.parse.quote(",".join(part), safe=",")
        raw = api_get(f"/api/open/files.zip?kind=rect&ids={q_ids}", timeout=300)
        z = zipfile.ZipFile(io.BytesIO(raw))
        for nm in z.namelist():
            if not nm.endswith(".jpg"):
                continue
            rid = os.path.basename(nm)[:-4]
            if rid.endswith("_rect"):
                rid = rid[:-5]
            # В files.zip имена обычно rect/<rid>.jpg
            im = Image.open(io.BytesIO(z.read(nm))).convert("RGB")
            jb = img_to_jpeg(im, max_side=896, quality=85)
            with open(os.path.join(CACHE_DIR, f"{rid}.jpg"), "wb") as f:
                f.write(jb)
        print(f"[{time.time()-t0:5.1f}s]   скачано {min(i + chunk, len(missing))}/{len(missing)}", flush=True)
    ok = [rid for rid in rids if os.path.exists(os.path.join(CACHE_DIR, f"{rid}.jpg"))]
    print(f"[{time.time()-t0:5.1f}s] Доступно локально rect-файлов: {len(ok)}/{len(rids)}", flush=True)
    return ok


def run_batch(rids, t0):
    jsonl_path = os.path.join(OUT_DIR, f"_field_{WAVE_TAG}_in.jsonl")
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
        data=json.dumps({"file": {"display_name": "carpets_field_wave1.jsonl"}}).encode("utf-8"),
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
                "display_name": f"carpets_field_wave1_{len(rids)}",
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
        raw_lines = r.read().decode("utf-8").splitlines()
    return raw_lines


def draw_overlay(im, row):
    out = im.copy()
    dr = ImageDraw.Draw(out)
    w, h = out.size
    if row.get("has_border") and row.get("field_box"):
        ymin, xmin, ymax, xmax = row["field_box"]
        dr.rectangle([xmin * w / 1000, ymin * h / 1000, xmax * w / 1000, ymax * h / 1000], outline=(255, 50, 50), width=3)
        if row.get("main_border_outer_box"):
            y0, x0, y1, x1 = row["main_border_outer_box"]
            dr.rectangle([x0 * w / 1000, y0 * h / 1000, x1 * w / 1000, y1 * h / 1000], outline=(60, 220, 255), width=2)
    else:
        dr.rectangle([4, 4, w - 5, h - 5], outline=(255, 165, 0), width=4)
    return out


def make_sample_sheet(rows, out_path):
    rng = random.Random(7)
    pick = list(rows)
    rng.shuffle(pick)
    show = pick[:30]
    cols, rows_n = 6, 5
    cw, ch = 220, 270
    canvas = Image.new("RGB", (cols * cw, rows_n * ch), (20, 20, 24))
    dr = ImageDraw.Draw(canvas)
    for i, r in enumerate(show):
        rr, cc = divmod(i, cols)
        x0, y0 = cc * cw, rr * ch
        im = Image.open(os.path.join(CACHE_DIR, f"{r['rid']}.jpg")).convert("RGB")
        im = draw_overlay(im, r)
        im.thumbnail((cw - 14, ch - 42), Image.LANCZOS)
        canvas.paste(im, (x0 + (cw - im.width) // 2, y0 + 8 + (ch - 42 - im.height) // 2))
        tag = f"B:{r.get('border_stripes', 0)} {r.get('technique','')[:4]}" if r.get("has_border") else "NO_BORDER"
        dr.text((x0 + 6, y0 + ch - 30), r["rid"][:24], fill=(220, 220, 225))
        dr.text((x0 + 6, y0 + ch - 16), tag, fill=(90, 230, 140) if r.get("has_border") else (255, 180, 60))
    canvas.save(out_path, quality=88)


def make_html_reviewer(rows, out_path):
    # Делаем лёгкий интерактивный ревьюер для первых 150 карточек (или всех, но с компактным 360px JPEG)
    cards = []
    for r in rows[:200]:
        im = Image.open(os.path.join(CACHE_DIR, f"{r['rid']}.jpg")).convert("RGB")
        im.thumbnail((420, 420), Image.LANCZOS)
        im = draw_overlay(im, r)
        b64 = base64.b64encode(img_to_jpeg(im, max_side=420, quality=80)).decode("ascii")
        cards.append({
            "rid": r["rid"],
            "has_border": bool(r.get("has_border")),
            "stripes": r.get("border_stripes", 0),
            "tech": r.get("technique", ""),
            "comp": r.get("composition", ""),
            "n_elem": len(r.get("key_elements") or []),
            "note": r.get("note", ""),
            "img": b64,
        })
    html_code = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<title>Волна 1: Паспорт ковра ({len(cards)} карточек на проверку)</title>
<style>
body{{font-family:-apple-system,sans-serif;background:#141418;color:#eee;margin:0;padding:18px}}
.bar{{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:14px;background:#1e1e26;padding:12px 16px;border-radius:10px}}
.wrap{{display:flex;gap:24px;align-items:flex-start;background:#1b1b22;padding:18px;border-radius:12px}}
.wrap img{{max-height:580px;border-radius:6px;background:#0d0d10}}
button{{padding:8px 14px;border:0;border-radius:6px;cursor:pointer;font-weight:600}}
.ok{{background:#22863a;color:#fff}} .mid{{background:#b08800;color:#fff}} .bad{{background:#cb2431;color:#fff}} .nav{{background:#343444;color:#fff}}
.muted{{color:#aaa;font-size:13px}}
</style></head><body>
<div class="bar">
  <strong>Волна 1 · Поле (красный) + Главная кайма (голубой)</strong>
  <span id="pos" class="muted"></span>
  <span id="stat" class="muted"></span>
  <button class="nav" onclick="go(-1)">←</button>
  <button class="nav" onclick="go(1)">→</button>
  <button class="ok" onclick="vote('ok')">1 · Точно</button>
  <button class="mid" onclick="vote('tweak')">2 · Чуть сдвинуть</button>
  <button class="bad" onclick="vote('bad')">3 · Мимо</button>
  <button class="nav" onclick="exp()">Скачать JSON</button>
</div>
<div id="view"></div>
<script>
const CARDS={json.dumps(cards, ensure_ascii=False)};
let idx=0;
const VOTES=JSON.parse(localStorage.getItem('wave1_field_v1')||'{{}}');
function render(){{
  const c=CARDS[idx]; if(!c)return;
  const v=VOTES[c.rid]||'—';
  document.getElementById('pos').textContent=(idx+1)+' / '+CARDS.length+' | вердикт: '+v;
  const cnt={{ok:0,tweak:0,bad:0}}; Object.values(VOTES).forEach(x=>cnt[x]=(cnt[x]||0)+1);
  document.getElementById('stat').textContent=`✓${{cnt.ok}} ~${{cnt.tweak}} ✗${{cnt.bad}}`;
  document.getElementById('view').innerHTML=`<div class="wrap">
    <img src="data:image/jpeg;base64,${{c.img}}">
    <div>
      <h3><code>${{c.rid}}</code></h3>
      <p><b>Кайма:</b> ${{c.has_border ? 'ДА ('+c.stripes+' полос)' : 'НЕТ (NO_BORDER)'}}</p>
      <p><b>Техника / композиция:</b> ${{c.tech}} · ${{c.comp}}</p>
      <p><b>Zero-shot элементов:</b> ${{c.n_elem}}</p>
      <p class="muted">${{c.note}}</p>
    </div>
  </div>`;
}}
function go(d){{idx=(idx+d+CARDS.length)%CARDS.length;render();}}
function vote(v){{VOTES[CARDS[idx].rid]=v;localStorage.setItem('wave1_field_v1',JSON.stringify(VOTES));go(1);}}
function exp(){{const a=document.createElement('a');a.href='data:application/json,'+encodeURIComponent(JSON.stringify(VOTES,null,2));a.download='wave1_field_votes.json';a.click();}}
document.addEventListener('keydown',e=>{{if(e.key==='1')vote('ok');else if(e.key==='2')vote('tweak');else if(e.key==='3')vote('bad');else if(e.key==='ArrowRight')go(1);else if(e.key==='ArrowLeft')go(-1);}});
render();
</script></body></html>"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_code)


def main():
    t0 = time.time()
    rids = select_wave1_rugs(N_TARGET, t0)
    rids = fetch_rects(rids, t0)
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
            rows.append({"rid": rid, "error": str(e)[:120], "has_border": None})

    bill_out = tot_out + tot_think
    cost_batch = (tot_in / 1e6 * 0.75 + bill_out / 1e6 * 3.75) * 0.5
    ok_rows = [r for r in rows if not r.get("error")]
    n_border = sum(1 for r in ok_rows if r.get("has_border") and r.get("field_box"))
    n_noborder = sum(1 for r in ok_rows if r.get("has_border") is False)
    n_elems = sum(len(r.get("key_elements") or []) for r in ok_rows)
    techs = Counter(r.get("technique") for r in ok_rows)
    comps = Counter(r.get("composition") for r in ok_rows)

    summary = {
        "model": MODEL,
        "n_requested": len(rids),
        "n_ok": len(ok_rows),
        "errors": errs,
        "n_with_field_box": n_border,
        "n_no_border": n_noborder,
        "total_key_elements": n_elems,
        "techniques": dict(techs),
        "compositions": dict(comps),
        "tokens": {"in": tot_in, "out": tot_out, "think": tot_think},
        "cost_batch_usd": round(cost_batch, 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"\n=== ИТОГ {WAVE_TAG.upper()} ({len(rids)} КОВРОВ, BATCH API) ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    with open(os.path.join(OUT_DIR, f"field_{WAVE_TAG}_results.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=1)
    make_sample_sheet(ok_rows, os.path.join(OUT_DIR, f"field_{WAVE_TAG}_sample_sheet.jpg"))
    make_html_reviewer(ok_rows, os.path.join(OUT_DIR, f"field_{WAVE_TAG}_review.html"))
    print(f"[{time.time()-t0:5.1f}s] Сохранены field_{WAVE_TAG}_results.json, sample_sheet.jpg и review.html!", flush=True)


if __name__ == "__main__":
    main()
