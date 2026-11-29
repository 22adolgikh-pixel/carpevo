# xfind_vlm_rerank_eval.py — локальное переранжирование топ-10 кандидатов M0 (DINOv3-S 112px)
# через Gemini VLM (Google AI Studio) + A/B-сравнение с M0 и M0+SigLIP2 + строгая попарная
# фильтрация новых находок на неразмеченных (включая Tier A) коврах.
#
# Запуск (локально, GPU не нужен):
#   python3 cps/tools/xfind_vlm_rerank_eval.py
# Настройки (env):
#   VLM_MODEL=gemini-2.5-flash (по умолчанию)
#   VLM_WORKERS=8
#   VLM_BUNDLE=eval_out/xfind_m0_top10_bundle.zip
import base64
import concurrent.futures
import io
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENV_PATH = os.path.join(ROOT, ".env")
BUNDLE_PATH = os.environ.get("VLM_BUNDLE", os.path.join(ROOT, "eval_out", "xfind_m0_top10_bundle.zip"))
MODEL = os.environ.get("VLM_MODEL", "gemini-3.8-flash")
WORKERS = int(os.environ.get("VLM_WORKERS", "8"))
OUT_DIR = os.path.join(ROOT, "eval_out")
os.makedirs(OUT_DIR, exist_ok=True)


def load_gemini_key():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    with open(ENV_PATH, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip().replace("export ", "").strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                return v.strip().strip("\"'")
    raise RuntimeError("GEMINI_API_KEY not found in .env")


API_KEY = load_gemini_key()

LISTWISE_PROMPT = """You are an expert in traditional Azerbaijani and Caucasian carpet ornaments.
Look at the composite image:
- TOP LEFT shows the QUERY ornament (both isolated in an oval and with surrounding carpet context inside the green box).
- BOTTOM shows 10 numbered candidate crops (#1 through #10) from other carpets.

Your task: for EACH candidate #1..#10, judge whether it shows the EXACT SAME traditional ornament/motif as the QUERY ornament.

CRITICAL RULES:
1. IGNORE color swaps (e.g., red on blue vs blue on red, dark vs light background) and wool wear/blur — traditional motifs frequently change color palettes across rugs.
2. FOCUS STRICTLY on the geometric shape, outline, internal structure, and motif identity (e.g. stepped diamond/gul, star, hooked octagon, S-hook/cloudband, animal/camel, floral rosette, specific corner motif, specific border guard).
3. REJECT candidates that merely share similar colors, wool texture, diagonal hatching, or generic stripes, OR that only capture an unaligned tiny fragment/corner of a different motif.
4. Be STRICT: most candidates (#1..#10) may be false positives (same=false). Only give score >= 75 if the motif geometry genuinely matches.

Return ONLY valid JSON matching this exact schema:
{
  "scores": [
    {"id": 1, "same": true, "score": 88, "why": "short 4-8 word reason"},
    ...
    {"id": 10, "same": false, "score": 15, "why": "short 4-8 word reason"}
  ]
}
Include all 10 ids (1..10). score is integer 0..100 (0 = totally different, 50 = ambiguous/partial, 85-100 = unmistakably the same motif)."""

PAIRWISE_PROMPT = """You are a strict expert curator of Azerbaijani and Caucasian carpet ornaments.
Look at this side-by-side image:
- LEFT shows the QUERY ornament (isolated oval + wider carpet context).
- RIGHT shows a CANDIDATE crop from another carpet (isolated oval + wider carpet context).

Question: Is the RIGHT candidate unmistakably the EXACT SAME traditional carpet motif/ornament as the LEFT query?

STRICT CURATOR RULES:
1. Ignore color swaps (red<->blue, light<->dark), rotation (90/180/270 deg), mirror flips, and photo resolution differences.
2. DO NOT accept matches just because they share similar colors, general Caucasian geometric style, generic border lines, or a vague triangular/corner shape.
3. Both crops must depict the SAME recognizable ornament structure (and the candidate crop must actually be centered on that motif, not a random cropped corner of something else).

Return ONLY valid JSON:
{"same": true/false, "conf": 0..100, "reason": "concise 6-12 word explanation"}
where conf is your probability (0..100) that they are genuinely the same motif."""


def call_gemini(img_bytes, prompt, retries=4):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={urllib.parse.quote(API_KEY)}"
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(img_bytes).decode("ascii")}},
            ]
        }],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(retries):
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                resp = json.loads(r.read().decode("utf-8"))
            txt = resp["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(txt)
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")[:250]
            # If thinkingConfig not supported by model, retry once without it
            if e.code == 400 and "thinking" in err_body.lower() and "thinkingConfig" in payload["generationConfig"]:
                del payload["generationConfig"]["thinkingConfig"]
                body = json.dumps(payload).encode("utf-8")
                continue
            if e.code in (429, 500, 503) and attempt < retries - 1:
                time.sleep(2.0 * (attempt + 1))
                continue
            return {"_error": f"HTTP {e.code}: {err_body}"}
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2.0 * (attempt + 1))
                continue
            return {"_error": str(e)[:200]}
    return {"_error": "max_retries"}


def score_ranking(items, key_fn):
    n = max(1, len(items))
    r1 = r5 = r10 = b1 = b5 = b10 = 0
    mrr_b = []
    mrr_r = []
    for it in items:
        rk = sorted(it["top10"], key=key_fn, reverse=True)
        rh = [x["rug_hit"] for x in rk]
        bh = [x["box_hit"] for x in rk]
        if any(rh[:1]): r1 += 1
        if any(rh[:5]): r5 += 1
        if any(rh[:10]): r10 += 1
        if any(bh[:1]): b1 += 1
        if any(bh[:5]): b5 += 1
        if any(bh[:10]): b10 += 1
        mrr_r.append(next((1.0 / (i + 1) for i, ok in enumerate(rh) if ok), 0.0))
        mrr_b.append(next((1.0 / (i + 1) for i, ok in enumerate(bh) if ok), 0.0))
    return {
        "box@1": round(b1 / n, 3),
        "box@5": round(b5 / n, 3),
        "box@10": round(b10 / n, 3),
        "rug@1": round(r1 / n, 3),
        "rug@5": round(r5 / n, 3),
        "MRR_b": round(sum(mrr_b) / n, 3),
        "MRR_r": round(sum(mrr_r) / n, 3),
    }


def make_contact_sheet(entries, zf, out_path, title_prefix=""):
    if not entries:
        return
    rows = []
    for d in entries:
        im = Image.open(io.BytesIO(zf.read(f"disc/pair_{d['di']:02d}.jpg"))).convert("RGB")
        # Add footer strip with label, s_dino, VLM conf, reason
        W, H = im.size
        canvas = Image.new("RGB", (W, H + 34), (24, 24, 24))
        canvas.paste(im, (0, 0))
        draw = ImageDraw.Draw(canvas)
        tag = "TIER-A" if d.get("is_tier_a") else "RECT"
        verdict = "ACCEPT" if d.get("vlm_same") else "REJECT"
        col = (90, 240, 120) if d.get("vlm_same") else (255, 110, 100)
        line = f"[{verdict} {d.get('vlm_conf', 0)}%] {d['lab']} ({tag}, dino={d['s_dino']:.3f}) — {d.get('vlm_reason', '')[:78]}"
        draw.text((10, H + 9), line, fill=col)
        rows.append(canvas)

    # 2 columns if > 6 entries else 1 column
    cols = 2 if len(rows) > 6 else 1
    w0, h0 = rows[0].size
    while len(rows) % cols:
        rows.append(Image.new("RGB", (w0, h0), (24, 24, 24)))
    nrows = len(rows) // cols
    grid = Image.new("RGB", (w0 * cols + 10 * (cols - 1), h0 * nrows + 8 * (nrows - 1)), (12, 12, 12))
    for i, r_im in enumerate(rows):
        rr, cc = divmod(i, cols)
        grid.paste(r_im, (cc * (w0 + 10), rr * (h0 + 8)))
    grid.save(out_path, quality=86)


def main():
    t0 = time.time()
    print(f"Loading bundle: {BUNDLE_PATH} | Gemini model: {MODEL} | workers: {WORKERS}", flush=True)
    zf = zipfile.ZipFile(BUNDLE_PATH, "r")
    meta = json.loads(zf.read("meta.json").decode("utf-8"))
    items = meta["items"]
    discoveries = meta.get("discoveries") or []

    # ---------- 1. Listwise VLM rerank on all 159 queries ----------
    print(f"\n=== Stage 1: Gemini VLM listwise rerank on {len(items)} queries ===", flush=True)
    sheet_bytes = {it["qi"]: zf.read(f"sheets/q_{it['qi']:03d}.jpg") for it in items}

    def run_one_query(it):
        res = call_gemini(sheet_bytes[it["qi"]], LISTWISE_PROMPT)
        return it["qi"], res

    vlm_errors = 0
    done = 0
    by_qi = {it["qi"]: it for it in items}
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(run_one_query, it) for it in items]
        for fut in concurrent.futures.as_completed(futs):
            qi, res = fut.result()
            it = by_qi[qi]
            done += 1
            if "_error" in res or not isinstance(res.get("scores"), list):
                vlm_errors += 1
                for x in it["top10"]:
                    x["vlm_score"] = 0.0
                    x["vlm_same"] = False
                    x["vlm_why"] = res.get("_error", "bad_json")[:60]
            else:
                smap = {int(s["id"]): s for s in res["scores"] if isinstance(s, dict) and "id" in s}
                for idx, x in enumerate(it["top10"], 1):
                    s = smap.get(idx) or {}
                    x["vlm_score"] = float(s.get("score", 0)) / 100.0
                    x["vlm_same"] = bool(s.get("same", False))
                    x["vlm_why"] = str(s.get("why", ""))[:80]
            if done % 25 == 0 or done == len(items):
                print(f"  [{time.time()-t0:5.1f}s] {done}/{len(items)} (errors={vlm_errors})", flush=True)

    # ---------- 2. Compute A/B table ----------
    methods = [
        ("M0_prod_dino3s", lambda x: x["s_dino"]),
        ("M0_siglip2_solo", lambda x: x["s_sig"]),
        ("M0_dino70_sig30", lambda x: 0.70 * x["s_dino"] + 0.30 * x["s_sig"]),
        ("M0_dino50_sig50", lambda x: 0.50 * x["s_dino"] + 0.50 * x["s_sig"]),
        ("M0_vlm_solo", lambda x: (x["vlm_score"], x["s_dino"])),
        ("M0_vlm70_dino30", lambda x: 0.70 * x["vlm_score"] + 0.30 * x["s_dino"]),
        ("M0_vlm50_dino50", lambda x: 0.50 * x["vlm_score"] + 0.50 * x["s_dino"]),
        ("M0_vlm60_dino25_sig15", lambda x: 0.60 * x["vlm_score"] + 0.25 * x["s_dino"] + 0.15 * x["s_sig"]),
    ]
    ab_table = {}
    print("\n=== A/B РЕЗУЛЬТАТЫ ПЕРЕРАНЖИРОВАНИЯ ТОП-10 (n=%d запросов) ===" % len(items))
    print(f"{'Метод':24s} | {'box@1':>6s} | {'box@5':>6s} | {'box@10':>6s} | {'rug@1':>6s} | {'rug@5':>6s} | {'MRR_b':>6s} | {'MRR_r':>6s}")
    for name, fn in methods:
        st = score_ranking(items, fn)
        ab_table[name] = st
        print(f"{name:24s} | {st['box@1']:6.3f} | {st['box@5']:6.3f} | {st['box@10']:6.3f} | {st['rug@1']:6.3f} | {st['rug@5']:6.3f} | {st['MRR_b']:6.3f} | {st['MRR_r']:6.3f}")

    # Precision / acceptance curve по порогу vlm_score на топ-1 (или всех парах)
    print("\n=== КАЛИБРОВКА ПОРОГА VLM (только для топ-1 кандидата по vlm_score) ===")
    cal_rows = []
    top1_vlm = [max(it["top10"], key=lambda x: (x["vlm_score"], x["s_dino"])) for it in items if it["top10"]]
    for thr in (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        sub = [x for x in top1_vlm if x["vlm_score"] >= thr]
        k = len(sub)
        r_ok = sum(1 for x in sub if x["rug_hit"])
        b_ok = sum(1 for x in sub if x["box_hit"])
        row = {
            "thr": thr,
            "n_accepted": k,
            "coverage": round(k / max(1, len(top1_vlm)), 3),
            "rug_prec": round(r_ok / k, 3) if k else None,
            "box_prec": round(b_ok / k, 3) if k else None,
        }
        cal_rows.append(row)
        print(f"  vlm >= {thr:.2f}: accepted={k:3d}/{len(top1_vlm)} ({row['coverage']*100:5.1f}%) | rug_prec={str(row['rug_prec']):>5s} | box_prec={str(row['box_prec']):>5s}")

    # ---------- 3. Strict pairwise VLM verification on unlabeled / Tier A discoveries ----------
    print(f"\n=== Stage 2: Строгая попарная VLM-проверка {len(discoveries)} новых находок (в т.ч. Tier A) ===", flush=True)
    disc_bytes = {di: zf.read(f"disc/pair_{di:02d}.jpg") for di in range(len(discoveries))}

    def run_one_disc(di):
        res = call_gemini(disc_bytes[di], PAIRWISE_PROMPT)
        return di, res

    disc_results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(run_one_disc, di) for di in range(len(discoveries))]
        for fut in concurrent.futures.as_completed(futs):
            di, res = fut.result()
            d = dict(discoveries[di])
            d["di"] = di
            if "_error" in res:
                d["vlm_same"] = False
                d["vlm_conf"] = 0
                d["vlm_reason"] = res["_error"][:80]
            else:
                d["vlm_same"] = bool(res.get("same", False))
                d["vlm_conf"] = int(res.get("conf", 0))
                d["vlm_reason"] = str(res.get("reason", ""))[:120]
            disc_results.append(d)

    disc_results.sort(key=lambda d: (-int(d["vlm_same"]), -d["vlm_conf"], -d["s_dino"]))
    acc = [d for d in disc_results if d["vlm_same"] and d["vlm_conf"] >= 70]
    rej = [d for d in disc_results if not (d["vlm_same"] and d["vlm_conf"] >= 70)]
    print(f"  Принято VLM (same=True, conf>=70): {len(acc)}/{len(disc_results)} | Отсеяно как ложные: {len(rej)}/{len(disc_results)}")
    for d in acc[:12]:
        print(f"    [ACCEPT {d['vlm_conf']:3d}%] {d['lab']:16s} dino={d['s_dino']:.3f} tierA={d['is_tier_a']} — {d['vlm_reason']}")

    make_contact_sheet(acc[:16], zf, os.path.join(OUT_DIR, "xfind_vlm_accepted_discoveries.jpg"))
    # Для отсеянных — показываем 10 с самым высоким s_dino (самые коварные ложные срабатывания DINOv3!)
    rej_hard = sorted(rej, key=lambda d: -d["s_dino"])[:10]
    make_contact_sheet(rej_hard, zf, os.path.join(OUT_DIR, "xfind_vlm_rejected_sample.jpg"))

    out_json = {
        "model": MODEL,
        "n_queries": len(items),
        "vlm_errors": vlm_errors,
        "sec_total": round(time.time() - t0, 1),
        "ab_table": ab_table,
        "calibration_top1": cal_rows,
        "discoveries_summary": {"total": len(disc_results), "accepted_ge70": len(acc), "rejected": len(rej)},
        "discoveries": disc_results,
        "items": items,
    }
    out_path = os.path.join(OUT_DIR, "xfind_vlm_rerank_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=1)
    print(f"\nГотово за {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
