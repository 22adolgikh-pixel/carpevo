# gemini_kerimov_batch.py — Масштабный поиск реальных примеров для ~265 названных схем Л. Керимова
# через gemini-3.7-flash Batch API (−50%, ~$4.0–4.5).
# Каждая схема сопоставляется с 3..6 выпрямленными коврами её точной композиции из legend_book.csv.
import base64
import csv
import io
import json
import os
import time
import urllib.parse
import urllib.request
import zipfile
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENV_PATH = os.path.join(ROOT, ".env")
OUT_DIR = os.path.join(ROOT, "eval_out")
RUG_CACHE = os.path.join(OUT_DIR, "kerimov_rug_cache")
MODEL = os.environ.get("KERIMOV_MODEL", "gemini-3.7-flash")
MAX_RUGS_PER_SCHEME = int(os.environ.get("KERIMOV_MAX_RUGS", "5"))
BASE_URL = "https://studio.carpets.wiki"
os.makedirs(RUG_CACHE, exist_ok=True)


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


CARPET_TO_COMP = {
    "пиребедиль": "pirebedil",
    "фахралы": "faxrali",
    "биджо": "bico",
    "кобыстан": "qobustan",
    "хилаафшан": "xileafshan",
    "хила-бута": "xilebuta",
    "карагашлы": "qaraqashli",
    "зейва": "zeyve",
    "лампа": "lampa",
    "чичи": "qollu-chichi",
    "мараза": "mereze-carpet",
    "шихлы": "shixli",
    "алпан": "alpan",
    "челеби": "chelebi",
    "касымушагы": "qasimushagi",
    "борчалы": "borchali",
    "афшан": "afshan",
    "гянджа": "gence-carpet",
    "шамахы": "shamaxi",
    "сураханы": "suraxani",
    "агджабади": "agacli",
    "каракоюнлу": "qaraqoyunlu",
    "нахичевань": "naxchivan",
    "казах": "qazax",
}


def img_to_jpeg(im, max_side=896, quality=84):
    w, h = im.size
    if max(w, h) > max_side:
        sc = max_side / max(w, h)
        im = im.resize((max(16, int(round(w * sc))), max(16, int(round(h * sc)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def load_schemes_and_pairs(t0):
    meta = json.load(open(os.path.join(OUT_DIR, "cards_meta_cache.json"), encoding="utf-8"))
    by_comp = {}
    for rid, v in meta.items():
        if v.get("has_quad") and v.get("comp"):
            by_comp.setdefault(v["comp"], []).append(rid)
    for k in by_comp:
        by_comp[k].sort()

    bm = json.load(open(os.path.join(ROOT, "cps/tools/kerimov_fix/book_map.json"), encoding="utf-8"))["pages"]
    rev = {}
    for pg_str, info in bm.items():
        if info.get("drop"):
            continue
        bt = info.get("book_table")
        if bt is None:
            continue
        inv_f = {int(bf): int(cf) for cf, bf in (info.get("figs") or {}).items()}
        rev.setdefault(int(bt), []).append((int(pg_str), inv_f))

    leg = list(csv.DictReader(open(os.path.join(ROOT, "cps/tools/kerimov_fix/legend_book.csv"), encoding="utf-8")))
    schemes = []
    for r in leg:
        bt, bf = int(r["table"]), int(r["fig"])
        if bt not in rev:
            continue
        nm = (r.get("name") or "").strip()
        if not nm or nm == "?":
            continue
        cp = (r.get("carpet") or "").lower()
        comps = [comp for kw, comp in CARPET_TO_COMP.items() if kw in cp and len(by_comp.get(comp, [])) >= 3]
        if not comps:
            continue
        schemes.append({
            "code": f"t{bt:03d}_f{bf:02d}",
            "table": bt,
            "fig": bf,
            "comp": comps[0],
            "name": nm,
            "translation": (r.get("translation") or "").strip(),
            "carpet": (r.get("carpet") or "").strip(),
            "note": (r.get("note") or "").strip(),
            "rugs": by_comp[comps[0]][:MAX_RUGS_PER_SCHEME],
        })

    print(f"[{time.time()-t0:5.1f}s] Отобрано схем: {len(schemes)}. Вырезаю ч/б сканы…", flush=True)
    sheet_cache, scan_cache = {}, {}
    scheme_crops = {}
    for sc in schemes:
        bt, bf = sc["table"], sc["fig"]
        for pg, inv_f in rev[bt]:
            if pg not in sheet_cache:
                sheet_cache[pg] = json.loads(api_get(f"/api/open/ksheet/{pg}.json").decode("utf-8"))
            sh = sheet_cache[pg]
            cps_fig = inv_f.get(bf, bf)
            box = next((b for b in (sh.get("boxes") or []) if int(b.get("fig") or -1) == cps_fig), None)
            if box is None:
                continue
            if pg not in scan_cache:
                scan_cache[pg] = Image.open(io.BytesIO(api_get(f"/api/open/kscan/{pg}.jpg"))).convert("RGB")
            im = scan_cache[pg]
            pad = 12
            crop = im.crop((
                max(0, int(box["x"]) - pad),
                max(0, int(box["y"]) - pad),
                min(im.width, int(box["x"] + box["w"]) + pad),
                min(im.height, int(box["y"] + box["h"]) + pad),
            ))
            scheme_crops[sc["code"]] = (crop, base64.b64encode(img_to_jpeg(crop, max_side=560, quality=88)).decode("ascii"))
            break

    schemes = [s for s in schemes if s["code"] in scheme_crops]
    need_rids = sorted({rid for s in schemes for rid in s["rugs"]})
    print(f"[{time.time()-t0:5.1f}s] Схем со сканом: {len(schemes)}, уникальных ковров: {len(need_rids)}", flush=True)
    return schemes, scheme_crops, need_rids


def fetch_rugs(rids, t0):
    missing = [rid for rid in rids if not os.path.exists(os.path.join(RUG_CACHE, f"{rid}.jpg"))]
    print(f"[{time.time()-t0:5.1f}s] Кэш rect ковров: готово {len(rids)-len(missing)}/{len(rids)}, докачиваю {len(missing)}…", flush=True)
    chunk = 35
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
            im = Image.open(io.BytesIO(z.read(nm))).convert("RGB")
            with open(os.path.join(RUG_CACHE, f"{rid}.jpg"), "wb") as f:
                f.write(img_to_jpeg(im, max_side=896, quality=84))
    ok = {rid for rid in rids if os.path.exists(os.path.join(RUG_CACHE, f"{rid}.jpg"))}
    print(f"[{time.time()-t0:5.1f}s] Локально готово ковров: {len(ok)}/{len(rids)}", flush=True)
    return ok


def build_prompt(sc):
    desc = f'"{sc["name"]}"'
    if sc["translation"]:
        desc += f' ("{sc["translation"]}")'
    if sc["carpet"]:
        desc += f', associated with "{sc["carpet"]}" carpets'
    if sc["note"]:
        desc += f'. Note: {sc["note"]}'
    return f"""You are an expert in traditional Azerbaijani and Caucasian carpet ornaments.
Image 1 is a black-and-white schematic drawing from Latif Kerimov's catalog: ornament {desc}.
Note: schematic drawings show pure motif geometry without color and often smooth or regularize hand-woven stepped diagonals; in real carpets, colors vary widely (may be inverted light-on-dark or dark-on-light) and the motif may be stretched, mirrored, or rotated 90 degrees.

Image 2 is a real woven carpet (rectified).
TASK:
1. Carefully inspect Image 2 (central field, medallions, spandrels, main border, and guard stripes) to see if THIS SPECIFIC ornament from Image 1 appears in Image 2.
2. Be strict: only mark "found": true if the structural geometry genuinely matches Image 1 (do not mark generic geometric similarity if the motif structure differs).
3. If found, return up to 5 cleanest, well-centered bounding boxes [ymin, xmin, ymax, xmax] (integers 0..1000) tightly framing ONE individual motif occurrence each.
4. Specify "where": one of ["field", "main_border", "guard_stripe", "medallion", "spandrel", "none"].

Return ONLY valid JSON:
{{
  "found": true,
  "confidence": 0.85,
  "where": "field",
  "boxes": [[210, 320, 340, 450]],
  "reason": "short 1-sentence explanation"
}}"""


def run_batch(tasks, scheme_crops, t0):
    jsonl_path = os.path.join(OUT_DIR, "_kerimov_batch_in.jsonl")
    print(f"[{time.time()-t0:5.1f}s] Формирую JSONL ({len(tasks)} пар) для {MODEL} Batch API…", flush=True)
    rug_b64_cache = {}
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for idx, tk in enumerate(tasks):
            rid = tk["rid"]
            if rid not in rug_b64_cache:
                with open(os.path.join(RUG_CACHE, f"{rid}.jpg"), "rb") as imf:
                    rug_b64_cache[rid] = base64.b64encode(imf.read()).decode("ascii")
            sc_b64 = scheme_crops[tk["code"]][1]
            req_body = {
                "contents": [{
                    "parts": [
                        {"text": tk["prompt"]},
                        {"inline_data": {"mime_type": "image/jpeg", "data": sc_b64}},
                        {"inline_data": {"mime_type": "image/jpeg", "data": rug_b64_cache[rid]}},
                    ]
                }],
                "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
            }
            f.write(json.dumps({"key": f"k_{idx}", "request": req_body}, separators=(",", ":")) + "\n")

    fsize = os.path.getsize(jsonl_path)
    print(f"[{time.time()-t0:5.1f}s] Загружаю JSONL ({fsize / 1e6:.1f} MB) в Gemini Files API…", flush=True)
    init_url = f"https://generativelanguage.googleapis.com/upload/v1beta/files?key={urllib.parse.quote(GEM_KEY)}"
    init_req = urllib.request.Request(
        init_url,
        data=json.dumps({"file": {"display_name": "carpets_kerimov_batch.jsonl"}}).encode("utf-8"),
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
                "display_name": f"carpets_kerimov_batch_{len(tasks)}",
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


def make_sheet(hits, scheme_crops, out_path):
    # До 1 лучшего хита на уникальный код схемы (чтобы показать 20 разных новых орнаментов)
    best_by_code = {}
    for h in hits:
        if h["code"] not in best_by_code:
            best_by_code[h["code"]] = h
    show = list(best_by_code.values())[:20]
    if not show:
        return
    cw, ch = 880, 240
    canvas = Image.new("RGB", (cw, ch * len(show)), (22, 22, 26))
    dr = ImageDraw.Draw(canvas)
    for i, it in enumerate(show):
        y0 = i * ch
        sc_im = scheme_crops[it["code"]][0].copy()
        sc_im.thumbnail((220, 195), Image.LANCZOS)
        canvas.paste(sc_im, (15 + (220 - sc_im.width) // 2, y0 + 32 + (195 - sc_im.height) // 2))

        rg_im = Image.open(os.path.join(RUG_CACHE, f"{it['rid']}.jpg")).convert("RGB")
        rg_orig = rg_im.copy()
        rg_im.thumbnail((300, 200), Image.LANCZOS)
        rx = 260 + (300 - rg_im.width) // 2
        ry = y0 + 30 + (200 - rg_im.height) // 2
        canvas.paste(rg_im, (rx, ry))
        for bx in it["boxes"]:
            ymin, xmin, ymax, xmax = bx
            dr.rectangle([
                rx + xmin * rg_im.width / 1000.0,
                ry + ymin * rg_im.height / 1000.0,
                rx + xmax * rg_im.width / 1000.0,
                ry + ymax * rg_im.height / 1000.0,
            ], outline=(255, 70, 70), width=3)

        b0 = it["boxes"][0]
        rw, rh = rg_orig.size
        crop = rg_orig.crop((
            max(0, int(b0[1] * rw / 1000.0) - 8),
            max(0, int(b0[0] * rh / 1000.0) - 8),
            min(rw, int(b0[3] * rw / 1000.0) + 8),
            min(rh, int(b0[2] * rh / 1000.0) + 8),
        ))
        crop.thumbnail((240, 195), Image.LANCZOS)
        canvas.paste(crop, (595 + (240 - crop.width) // 2, y0 + 32 + (195 - crop.height) // 2))
        dr.text((15, y0 + 8), f"{it['code']} [{it['comp']}] -> {it['rid'][:30]} conf={it['confidence']:.2f} n={len(it['boxes'])}", fill=(240, 240, 240))
        dr.line([(0, y0 + ch - 1), (cw, y0 + ch - 1)], fill=(60, 60, 70), width=1)
    canvas.save(out_path, quality=88)


def make_html_reviewer(hits, scheme_crops, out_path):
    cards = []
    for it in hits[:150]:
        sc_b64 = scheme_crops[it["code"]][1]
        rg_im = Image.open(os.path.join(RUG_CACHE, f"{it['rid']}.jpg")).convert("RGB")
        rg_orig = rg_im.copy()
        rg_im.thumbnail((560, 560), Image.LANCZOS)
        dr = ImageDraw.Draw(rg_im)
        for bx in it["boxes"]:
            ymin, xmin, ymax, xmax = bx
            dr.rectangle([
                xmin * rg_im.width / 1000.0,
                ymin * rg_im.height / 1000.0,
                xmax * rg_im.width / 1000.0,
                ymax * rg_im.height / 1000.0,
            ], outline=(255, 65, 65), width=3)
        rg_b64 = base64.b64encode(img_to_jpeg(rg_im, max_side=560, quality=82)).decode("ascii")
        b0 = it["boxes"][0]
        rw, rh = rg_orig.size
        crop = rg_orig.crop((
            max(0, int(b0[1] * rw / 1000.0) - 8),
            max(0, int(b0[0] * rh / 1000.0) - 8),
            min(rw, int(b0[3] * rw / 1000.0) + 8),
            min(rh, int(b0[2] * rh / 1000.0) + 8),
        ))
        cr_b64 = base64.b64encode(img_to_jpeg(crop, max_side=320, quality=84)).decode("ascii")
        cards.append({
            "id": f"{it['code']}__{it['rid']}",
            "code": it["code"],
            "name": f"{it['name']} ({it['translation']})" if it["translation"] else it["name"],
            "carpet": it["carpet"],
            "rid": it["rid"],
            "where": it["where"],
            "conf": round(it["confidence"], 2),
            "n_boxes": len(it["boxes"]),
            "reason": it["reason"],
            "sc": sc_b64,
            "rg": rg_b64,
            "cr": cr_b64,
        })
    html_code = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<title>Керимов -> Реальные ковры ({len(cards)} топ-находок)</title>
<style>
body{{font-family:-apple-system,sans-serif;background:#141418;color:#eee;margin:0;padding:18px}}
.bar{{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:14px;background:#1e1e26;padding:12px 16px;border-radius:10px}}
.card{{display:grid;grid-template-columns:250px 1fr 250px;gap:16px;background:#1b1b22;padding:16px;border-radius:12px;align-items:start}}
.card img{{max-width:100%;max-height:520px;border-radius:6px;background:#0d0d10}}
button{{padding:8px 14px;border:0;border-radius:6px;cursor:pointer;font-weight:600}}
.ok{{background:#22863a;color:#fff}} .mid{{background:#b08800;color:#fff}} .bad{{background:#cb2431;color:#fff}} .nav{{background:#343444;color:#fff}}
.muted{{color:#aaa;font-size:13px}}
</style></head><body>
<div class="bar">
  <strong>Масштабный поиск Л. Керимова -> Реальные ковры</strong>
  <span id="pos" class="muted"></span> <span id="stat" class="muted"></span>
  <button class="nav" onclick="go(-1)">←</button> <button class="nav" onclick="go(1)">→</button>
  <button class="ok" onclick="vote('yes')">1 · Точно оно</button>
  <button class="mid" onclick="vote('maybe')">2 · Похоже</button>
  <button class="bad" onclick="vote('no')">3 · Мимо</button>
  <button class="nav" onclick="exp()">Скачать JSON</button>
</div><div id="view"></div>
<script>
const CARDS={json.dumps(cards, ensure_ascii=False)};
let idx=0; const VOTES=JSON.parse(localStorage.getItem('kerimov_batch_v1')||'{{}}');
function render(){{
  const c=CARDS[idx]; if(!c)return;
  const v=VOTES[c.id]||'—';
  document.getElementById('pos').textContent=(idx+1)+' / '+CARDS.length+' | вердикт: '+v;
  const cnt={{yes:0,maybe:0,no:0}}; Object.values(VOTES).forEach(x=>cnt[x]=(cnt[x]||0)+1);
  document.getElementById('stat').textContent=`✓${{cnt.yes}} ~${{cnt.maybe}} ✗${{cnt.no}}`;
  document.getElementById('view').innerHTML=`
    <div style="margin-bottom:10px"><b>${{c.code}} · ${{c.name}}</b> <span class="muted">(${{c.carpet}})</span> → <code>${{c.rid}}</code> [${{c.where}}, conf=${{c.conf}}, боксов=${{c.n_boxes}}]<br><span class="muted">${{c.reason}}</span></div>
    <div class="card">
      <div><div class="muted">Схема Керимова</div><img src="data:image/jpeg;base64,${{c.sc}}"></div>
      <div><div class="muted">Реальный ковёр</div><img src="data:image/jpeg;base64,${{c.rg}}"></div>
      <div><div class="muted">Крупный план</div><img src="data:image/jpeg;base64,${{c.cr}}"></div>
    </div>`;
}}
function go(d){{idx=(idx+d+CARDS.length)%CARDS.length;render();}}
function vote(v){{VOTES[CARDS[idx].id]=v;localStorage.setItem('kerimov_batch_v1',JSON.stringify(VOTES));go(1);}}
function exp(){{const a=document.createElement('a');a.href='data:application/json,'+encodeURIComponent(JSON.stringify(VOTES,null,2));a.download='kerimov_batch_votes.json';a.click();}}
document.addEventListener('keydown',e=>{{if(e.key==='1')vote('yes');else if(e.key==='2')vote('maybe');else if(e.key==='3')vote('no');else if(e.key==='ArrowRight')go(1);else if(e.key==='ArrowLeft')go(-1);}});
render();
</script></body></html>"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_code)


def main():
    t0 = time.time()
    schemes, scheme_crops, need_rids = load_schemes_and_pairs(t0)
    ok_rids = fetch_rugs(need_rids, t0)

    tasks = []
    for sc in schemes:
        pr = build_prompt(sc)
        for rid in sc["rugs"]:
            if rid in ok_rids:
                tasks.append({
                    "code": sc["code"], "table": sc["table"], "fig": sc["fig"],
                    "comp": sc["comp"], "name": sc["name"], "translation": sc["translation"],
                    "carpet": sc["carpet"], "rid": rid, "prompt": pr,
                })

    raw_lines = run_batch(tasks, scheme_crops, t0)
    results = []
    tot_in = tot_out = tot_think = errs = 0
    for ln in raw_lines:
        if not ln.strip():
            continue
        obj = json.loads(ln)
        key = obj.get("key") or "k_0"
        idx = int(key.split("_")[1])
        tk = tasks[idx]
        resp = obj.get("response") or {}
        usage = resp.get("usageMetadata") or {}
        tot_in += int(usage.get("promptTokenCount") or 0)
        tot_out += int(usage.get("candidatesTokenCount") or 0)
        tot_think += int(usage.get("thoughtsTokenCount") or 0)
        try:
            txt = resp["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(txt)
            boxes = parsed.get("boxes") or []
            found = bool(parsed.get("found")) and len(boxes) > 0
            results.append({
                "code": tk["code"], "table": tk["table"], "fig": tk["fig"], "comp": tk["comp"],
                "name": tk["name"], "translation": tk["translation"], "carpet": tk["carpet"],
                "rid": tk["rid"], "found": found,
                "confidence": float(parsed.get("confidence") or 0.0),
                "where": parsed.get("where") or "none",
                "boxes": boxes, "reason": parsed.get("reason") or "", "error": "",
            })
        except Exception as e:
            errs += 1
            results.append({
                "code": tk["code"], "rid": tk["rid"], "found": False, "confidence": 0.0,
                "where": "none", "boxes": [], "reason": "", "error": str(e)[:120],
            })

    bill_out = tot_out + tot_think
    cost_batch = (tot_in / 1e6 * 0.75 + bill_out / 1e6 * 3.75) * 0.5
    hits = [r for r in results if r["found"]]
    hits.sort(key=lambda x: (-x["confidence"], -len(x["boxes"])))
    hi_hits = [r for r in hits if r["confidence"] >= 0.85]
    summary = {
        "model": MODEL,
        "n_schemes": len(schemes),
        "n_pairs": len(tasks),
        "errors": errs,
        "hit_pairs": len(hits),
        "hit_pairs_conf85": len(hi_hits),
        "hit_schemes": len({r["code"] for r in hits}),
        "hit_schemes_conf85": len({r["code"] for r in hi_hits}),
        "total_boxes": sum(len(r["boxes"]) for r in hits),
        "tokens": {"in": tot_in, "out": tot_out, "think": tot_think},
        "cost_batch_usd": round(cost_batch, 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print("\n=== ИТОГ МАСШТАБНОГО ПОИСКА КЕРИМОВА (BATCH API) ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    with open(os.path.join(OUT_DIR, "kerimov_batch_results.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, ensure_ascii=False, indent=1)
    make_sheet(hi_hits or hits, scheme_crops, os.path.join(OUT_DIR, "kerimov_batch_sheet.jpg"))
    make_html_reviewer(hi_hits or hits, scheme_crops, os.path.join(OUT_DIR, "kerimov_batch_review.html"))
    print(f"[{time.time()-t0:5.1f}s] Сохранены kerimov_batch_results.json, sheet.jpg и review.html!", flush=True)


if __name__ == "__main__":
    main()
