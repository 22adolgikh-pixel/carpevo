# gemini_kerimov_to_rug_bench.py — Пилот №2: поиск реальных примеров орнаментов Л. Керимова на выпрямленных коврах через gemini-3.8-flash.
# Локальный запуск (0 GPU Colab), только чтение /api/open/... (ничего не пишет на продовый сервер).
import base64
import concurrent.futures
import csv
import html
import io
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENV_PATH = os.path.join(ROOT, ".env")
OUT_DIR = os.path.join(ROOT, "eval_out")
MODEL = os.environ.get("KERIMOV_MODEL", "gemini-3.8-flash")
WORKERS = int(os.environ.get("KERIMOV_WORKERS", "8"))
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


def api_get(path, timeout=120):
    sep = "&" if "?" in path else "?"
    url = f"{BASE_URL}{path}{sep}key={urllib.parse.quote(CPS_KEY)}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


# 15 характерных орнаментов из легенды Керимова (преимущественно пустые в словаре), с привязкой к comp в базе
TARGETS = [
    (16, 1, "bico"),            # Кепенек (Бабочка) — основной элемент ковра Биджо
    (17, 1, "bico"),            # Балыг (Рыба) — Биджо
    (33, 3, "mereze-carpet"),   # Тахт (Престол) — основной элемент ковра Мараза
    (33, 2, "mereze-carpet"),   # Гендил (Подвесная лампада) — Мараза
    (16, 7, "qaraqashli"),      # Гоша (Парный) — Карагашлы
    (19, 10, "qaraqashli"),     # Чинар (Тополь) — Карагашлы
    (77, 1, "xileafshan"),      # Ярпаг (Листочек) — Хилаафшан
    (22, 1, "pirebedil"),       # Дэвэ (Верблюд) — Пиребедиль
    (31, 1, "faxrali"),         # Сырга (Сережка) — Фахралы
    (35, 2, "faxrali"),         # Габ (Посуда / ваза с грушами) — Фахралы
    (29, 4, "qollu-chichi"),    # Чичек (Цветок) — Чичи
    (32, 7, "qollu-chichi"),    # Гую чархы (Колодезное колесо) — Чичи
    (34, 8, "zeyve"),           # Симавар (Самовар) — Зейва
    (20, 10, "zeyve"),          # Газ (Гусь) — Зейва
    (24, 8, "lampa"),           # Тутугушу (Попугай) — Лампа
]


def load_legend_and_book_map():
    leg = {}
    with open(os.path.join(ROOT, "cps/tools/kerimov_fix/legend_book.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                leg[(int(r["table"]), int(r["fig"]))] = r
            except Exception:
                pass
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
    return leg, rev


def fetch_kerimov_crop(book_table, book_fig, rev, sheet_cache, scan_cache):
    pages = rev.get(book_table) or []
    for pg, inv_f in pages:
        if pg not in sheet_cache:
            sheet_cache[pg] = json.loads(api_get(f"/api/open/ksheet/{pg}.json").decode("utf-8"))
        sh = sheet_cache[pg]
        cps_fig = inv_f.get(book_fig, book_fig)
        box = next((b for b in (sh.get("boxes") or []) if int(b.get("fig") or -1) == cps_fig), None)
        if box is None:
            continue
        if pg not in scan_cache:
            scan_cache[pg] = Image.open(io.BytesIO(api_get(f"/api/open/kscan/{pg}.jpg"))).convert("RGB")
        im = scan_cache[pg]
        pad = 12
        x0 = max(0, int(box["x"]) - pad)
        y0 = max(0, int(box["y"]) - pad)
        x1 = min(im.width, int(box["x"] + box["w"]) + pad)
        y1 = min(im.height, int(box["y"] + box["h"]) + pad)
        return im.crop((x0, y0, x1, y1)), pg
    raise RuntimeError(f"Не найдена вырезка для t{book_table}_f{book_fig}")


def img_to_jpeg(im, max_side=1024, quality=86):
    w, h = im.size
    if max(w, h) > max_side:
        sc = max_side / max(w, h)
        im = im.resize((max(16, int(round(w * sc))), max(16, int(round(h * sc)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def build_prompt(meta):
    name = meta.get("name") or meta.get("name_az") or "?"
    tr = meta.get("translation") or ""
    cp = meta.get("carpet") or ""
    nt = meta.get("note") or ""
    desc = f'"{name}"'
    if tr:
        desc += f' ("{tr}")'
    if cp:
        desc += f', associated with "{cp}" carpets'
    if nt:
        desc += f'. Note: {nt}'
    return f"""You are an expert in traditional Azerbaijani and Caucasian carpet ornaments.
Image 1 is a black-and-white schematic drawing from Latif Kerimov's catalog: ornament {desc}.
Note: schematic drawings show pure motif geometry without color and often smooth or regularize hand-woven stepped diagonals; in real carpets, colors vary widely (may be inverted light-on-dark or dark-on-light) and the motif may be stretched, mirrored, or rotated 90 degrees.

Image 2 is a real woven carpet (rectified).
TASK:
1. Carefully inspect Image 2 (central field, medallions, spandrels, main border, and guard stripes) to see if THIS SPECIFIC ornament from Image 1 appears in Image 2.
2. Be strict: only mark "found": true if the structural geometry genuinely matches Image 1 (do not mark vague geometric shapes like random diamonds or hooks if the motif structure is different).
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


def call_gemini(scheme_jpg, rug_jpg, prompt, retries=3):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={urllib.parse.quote(GEM_KEY)}"
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(scheme_jpg).decode("ascii")}},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(rug_jpg).decode("ascii")}},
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
            parsed = json.loads(txt)
            usage = resp.get("usageMetadata") or {}
            return parsed, usage
        except Exception as e:
            if attempt == retries - 1:
                return {"error": str(e)[:200], "found": False, "boxes": []}, {}
            time.sleep(1.5 * (attempt + 1))


def make_visual_sheet(hits, out_path):
    # Показываем до 18 лучших находок: [Схема Керимова | Ковёр с боксами | Крупный кроп 1-го бокса]
    show = hits[:18]
    if not show:
        return
    cw, ch = 900, 260
    cols = 1
    canvas = Image.new("RGB", (cw * cols, ch * len(show)), (24, 24, 28))
    dr = ImageDraw.Draw(canvas)
    for i, item in enumerate(show):
        y0 = i * ch
        sc_im = item["_scheme_im"].copy()
        sc_im.thumbnail((230, 210), Image.LANCZOS)
        canvas.paste(sc_im, (15 + (230 - sc_im.width) // 2, y0 + 35 + (210 - sc_im.height) // 2))

        rg_im = item["_rug_im"].copy()
        rg_im.thumbnail((320, 220), Image.LANCZOS)
        rx = 265 + (320 - rg_im.width) // 2
        ry = y0 + 30 + (220 - rg_im.height) // 2
        canvas.paste(rg_im, (rx, ry))
        for bx in item["boxes"]:
            ymin, xmin, ymax, xmax = bx
            dr.rectangle([
                rx + xmin * rg_im.width / 1000.0,
                ry + ymin * rg_im.height / 1000.0,
                rx + xmax * rg_im.width / 1000.0,
                ry + ymax * rg_im.height / 1000.0,
            ], outline=(255, 70, 70), width=3)

        # Zoom on first box
        b0 = item["boxes"][0]
        rw, rh = item["_rug_im"].size
        x0 = max(0, int(b0[1] * rw / 1000.0) - 8)
        y_0 = max(0, int(b0[0] * rh / 1000.0) - 8)
        x1 = min(rw, int(b0[3] * rw / 1000.0) + 8)
        y_1 = min(rh, int(b0[2] * rh / 1000.0) + 8)
        crop = item["_rug_im"].crop((x0, y_0, max(x0 + 4, x1), max(y_0 + 4, y_1)))
        crop.thumbnail((250, 210), Image.LANCZOS)
        canvas.paste(crop, (615 + (250 - crop.width) // 2, y0 + 35 + (210 - crop.height) // 2))

        title = f"{item['code']} {item['name']} ({item['translation']}) -> {item['rid']} [{item['where']}] conf={item['confidence']:.2f} n={len(item['boxes'])}"
        dr.text((15, y0 + 8), title, fill=(240, 240, 240))
        dr.line([(0, y0 + ch - 1), (cw, y0 + ch - 1)], fill=(60, 60, 70), width=1)
    canvas.save(out_path, quality=90)


def make_html_reviewer(hits, out_path):
    cards = []
    for idx, it in enumerate(hits):
        sc_b64 = base64.b64encode(img_to_jpeg(it["_scheme_im"], max_side=420, quality=85)).decode("ascii")
        rg_draw = it["_rug_im"].copy()
        rg_draw.thumbnail((680, 680), Image.LANCZOS)
        dr = ImageDraw.Draw(rg_draw)
        for bx in it["boxes"]:
            ymin, xmin, ymax, xmax = bx
            dr.rectangle([
                xmin * rg_draw.width / 1000.0,
                ymin * rg_draw.height / 1000.0,
                xmax * rg_draw.width / 1000.0,
                ymax * rg_draw.height / 1000.0,
            ], outline=(255, 65, 65), width=3)
        rg_b64 = base64.b64encode(img_to_jpeg(rg_draw, max_side=680, quality=86)).decode("ascii")

        b0 = it["boxes"][0]
        rw, rh = it["_rug_im"].size
        crop = it["_rug_im"].crop((
            max(0, int(b0[1] * rw / 1000.0) - 10),
            max(0, int(b0[0] * rh / 1000.0) - 10),
            min(rw, int(b0[3] * rw / 1000.0) + 10),
            min(rh, int(b0[2] * rh / 1000.0) + 10),
        ))
        cr_b64 = base64.b64encode(img_to_jpeg(crop, max_side=360, quality=88)).decode("ascii")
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

    tpl = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<title>Пилот №2: Схемы Керимова -> Реальные ковры ({len(cards)} находок)</title>
<style>
body{{font-family:-apple-system,sans-serif;background:#141418;color:#eee;margin:0;padding:18px}}
.bar{{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:14px;background:#1e1e26;padding:12px 16px;border-radius:10px}}
.card{{display:grid;grid-template-columns:260px 1fr 260px;gap:16px;background:#1b1b22;padding:16px;border-radius:12px;align-items:start}}
.card img{{max-width:100%;max-height:520px;border-radius:6px;background:#0d0d10}}
button{{padding:8px 14px;border:0;border-radius:6px;cursor:pointer;font-weight:600}}
.ok{{background:#22863a;color:#fff}} .mid{{background:#b08800;color:#fff}} .bad{{background:#cb2431;color:#fff}}
.nav{{background:#343444;color:#fff}} .muted{{color:#aaa;font-size:13px}}
</style></head><body>
<div class="bar">
  <strong>Схемы Л. Керимова -> Реальные ковры</strong>
  <span id="pos" class="muted"></span>
  <span id="stat" class="muted"></span>
  <button class="nav" onclick="go(-1)">← Назад</button>
  <button class="nav" onclick="go(1)">Вперёд →</button>
  <button class="ok" onclick="vote('yes')">1 · Точно оно</button>
  <button class="mid" onclick="vote('maybe')">2 · Похоже</button>
  <button class="bad" onclick="vote('no')">3 · Мимо</button>
  <button class="nav" onclick="exp()">Скачать JSON</button>
</div>
<div id="view"></div>
<script>
const CARDS = {json.dumps(cards, ensure_ascii=False)};
let idx = 0;
const VOTES = JSON.parse(localStorage.getItem('kerimov_v1') || '{{}}');
function render(){{
  const c = CARDS[idx];
  if(!c){{document.getElementById('view').innerHTML='<p>Нет карточек</p>';return;}}
  const v = VOTES[c.id] || '—';
  document.getElementById('pos').textContent = (idx+1)+' / '+CARDS.length+' | вердикт: '+v;
  const cnt = {{yes:0,maybe:0,no:0}}; Object.values(VOTES).forEach(x=>cnt[x]=(cnt[x]||0)+1);
  document.getElementById('stat').textContent = `✓${{cnt.yes}} ~${{cnt.maybe}} ✗${{cnt.no}}`;
  document.getElementById('view').innerHTML = `
    <div style="margin-bottom:10px"><b>${{c.code}} · ${{c.name}}</b> <span class="muted">(${{c.carpet}})</span> → <code>${{c.rid}}</code> [${{c.where}}, conf=${{c.conf}}, боксов=${{c.n_boxes}}]<br><span class="muted">${{c.reason}}</span></div>
    <div class="card">
      <div><div class="muted">Схема Керимова</div><img src="data:image/jpeg;base64,${{c.sc}}"></div>
      <div><div class="muted">Реальный ковёр (боксы Gemini)</div><img src="data:image/jpeg;base64,${{c.rg}}"></div>
      <div><div class="muted">Крупный план</div><img src="data:image/jpeg;base64,${{c.cr}}"></div>
    </div>`;
}}
function go(d){{ idx = (idx + d + CARDS.length) % CARDS.length; render(); }}
function vote(v){{ VOTES[CARDS[idx].id]=v; localStorage.setItem('kerimov_v1', JSON.stringify(VOTES)); go(1); }}
function exp(){{ const a=document.createElement('a'); a.href='data:application/json,'+encodeURIComponent(JSON.stringify(VOTES,null,2)); a.download='kerimov_votes.json'; a.click(); }}
document.addEventListener('keydown', e=>{{ if(e.key==='1')vote('yes'); else if(e.key==='2')vote('maybe'); else if(e.key==='3')vote('no'); else if(e.key==='ArrowRight')go(1); else if(e.key==='ArrowLeft')go(-1); }});
render();
</script></body></html>"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(tpl)


def main():
    meta = json.load(open(os.path.join(OUT_DIR, "cards_meta_cache.json"), encoding="utf-8"))
    leg, rev = load_legend_and_book_map()
    sheet_cache, scan_cache, rug_cache = {}, {}, {}

    tasks = []
    for bt, bf, comp in TARGETS:
        row = leg.get((bt, bf))
        assert row, f"нет строки в legend_book.csv для t{bt}_f{bf}"
        scheme_im, pg = fetch_kerimov_crop(bt, bf, rev, sheet_cache, scan_cache)
        scheme_jpg = img_to_jpeg(scheme_im, max_side=640, quality=90)
        # Подбираем 3 реальных ковра нужной композиции с quad
        cands = [rid for rid, v in meta.items() if v.get("has_quad") and v.get("comp") == comp]
        cands = sorted(cands)[:3]
        for rid in cands:
            if rid not in rug_cache:
                raw = api_get(f"/api/open/file/rect/{urllib.parse.quote(rid)}.jpg")
                rug_im = Image.open(io.BytesIO(raw)).convert("RGB")
                rug_cache[rid] = (rug_im, img_to_jpeg(rug_im, max_side=1024, quality=86))
            rug_im, rug_jpg = rug_cache[rid]
            tasks.append({
                "code": f"t{bt:03d}_f{bf:02d}",
                "table": bt,
                "fig": bf,
                "page": pg,
                "comp": comp,
                "name": row.get("name") or "",
                "translation": row.get("translation") or "",
                "carpet": row.get("carpet") or "",
                "note": row.get("note") or "",
                "rid": rid,
                "_scheme_im": scheme_im,
                "_scheme_jpg": scheme_jpg,
                "_rug_im": rug_im,
                "_rug_jpg": rug_jpg,
                "prompt": build_prompt(row),
            })

    print(f"Подготовлено {len(tasks)} пар ({len(TARGETS)} схем Керимова × до 3 ковров), запуск {MODEL}...")
    t0 = time.time()
    results = []
    in_tok = out_tok = 0

    def run_one(t):
        res, usage = call_gemini(t["_scheme_jpg"], t["_rug_jpg"], t["prompt"])
        return t, res, usage

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for t, res, usage in ex.map(run_one, tasks):
            in_tok += int(usage.get("promptTokenCount") or 0)
            out_tok += int(usage.get("candidatesTokenCount") or 0) + int(usage.get("thoughtsTokenCount") or 0)
            boxes = res.get("boxes") or []
            found = bool(res.get("found")) and len(boxes) > 0
            results.append({
                "code": t["code"],
                "table": t["table"],
                "fig": t["fig"],
                "page": t["page"],
                "comp": t["comp"],
                "name": t["name"],
                "translation": t["translation"],
                "carpet": t["carpet"],
                "rid": t["rid"],
                "found": found,
                "confidence": float(res.get("confidence") or 0.0),
                "where": res.get("where") or "none",
                "boxes": boxes,
                "reason": res.get("reason") or "",
                "error": res.get("error") or "",
                "_scheme_im": t["_scheme_im"],
                "_rug_im": t["_rug_im"],
            })

    dt = time.time() - t0
    cost_std = (in_tok * 0.75 + out_tok * 3.75) / 1_000_000
    cost_batch = cost_std * 0.5
    hits = [r for r in results if r["found"]]
    hits.sort(key=lambda x: (-x["confidence"], -len(x["boxes"])))
    hit_schemes = len({r["code"] for r in hits})
    total_boxes = sum(len(r["boxes"]) for r in hits)
    errs = sum(1 for r in results if r["error"])

    print(f"Готово за {dt:.1f}с | ошибок: {errs}/{len(results)} | находок: {len(hits)}/{len(results)} пар ({hit_schemes}/{len(TARGETS)} схем, {total_boxes} боксов)")
    print(f"Токены: in={in_tok:,}, out+think={out_tok:,} | стоимость: ${cost_std:.3f} Std / ${cost_batch:.3f} Batch")

    make_visual_sheet(hits, os.path.join(OUT_DIR, "gemini_kerimov_to_rug_sheet.jpg"))
    make_html_reviewer(hits, os.path.join(OUT_DIR, "gemini_kerimov_to_rug_review.html"))

    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    with open(os.path.join(OUT_DIR, "gemini_kerimov_to_rug_results.json"), "w", encoding="utf-8") as f:
        json.dump({
            "model": MODEL,
            "n_pairs": len(results),
            "n_schemes": len(TARGETS),
            "hit_pairs": len(hits),
            "hit_schemes": hit_schemes,
            "total_boxes": total_boxes,
            "elapsed_sec": round(dt, 1),
            "cost_std_usd": round(cost_std, 4),
            "cost_batch_usd": round(cost_batch, 4),
            "results": clean,
        }, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
