# xfind_tier_a_gemini_pilot.py — Шаг 2 сквозного пилота (100% локально на Mac, 0 GPU Colab):
# Берёт eval_out/xfind_tier_a_shortlist.zip (20 орнаментов × топ-5 новых автовыпрямленных Tier A ковров = 100 пар),
# прогоняет каждую пару через gemini-3.8-flash (native box_2d), считает точные токены и фактическую стоимость,
# и собирает визуальный контактный лист найденных, идеально отцентрированных орнаментов на новых коврах!
import base64
import concurrent.futures
import io
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENV_PATH = os.path.join(ROOT, ".env")
OUT_DIR = os.path.join(ROOT, "eval_out")
ZIP_PATH = os.environ.get("PILOT_ZIP", os.path.join(OUT_DIR, "xfind_tier_a_shortlist.zip"))
MODEL = os.environ.get("PILOT_MODEL", "gemini-3.8-flash")
WORKERS = int(os.environ.get("PILOT_WORKERS", "6"))


def load_gem_key():
    key = ""
    with open(ENV_PATH, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip().replace("export ", "").strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                key = v.strip().strip("\"'")
    assert key, "GEMINI_API_KEY not found in .env"
    return key


GEM_KEY = load_gem_key()

PROMPT = """You are a strict expert curator of traditional Azerbaijani and Caucasian carpet ornaments.
You are given TWO images:
- IMAGE 1: A REFERENCE carpet ornament (tight crop on the left, and its exact green bounding box in carpet context on the right).
- IMAGE 2: A full rectified TARGET carpet.

TASK:
Determine if the EXACT SAME traditional ornament/motif appears in IMAGE 2. If yes, return tight, well-centered bounding boxes around each visible instance.

STRICT CURATOR RULES:
1. Ignore color swaps (red<->blue, dark<->light), 90/180/270-degree rotations, and mirror flips.
2. Focus strictly on the GEOMETRIC STRUCTURE and MOTIF IDENTITY. Do NOT detect different ornaments that merely share similar colors, general Caucasian style, or vague border lines.
3. If the reference ornament does NOT genuinely appear in IMAGE 2, set "present": false and return "detections": []. Be strict — false positives are worse than misses.
4. Each bounding box MUST be tightly fitted and centered around ONE discrete instance of the motif (matching the exact scope shown by the green box in IMAGE 1).
5. Use Gemini normalized coordinates box_2d = [ymin, xmin, ymax, xmax] as integers in [0, 1000] referring ONLY to IMAGE 2. Return up to 16 highest-confidence detections.

Return ONLY valid JSON:
{
  "present": true/false,
  "detections": [
    {"box_2d": [ymin, xmin, ymax, xmax], "conf": 90}
  ],
  "reason": "short 6-12 word explanation"
}"""


def img_to_jpeg(im, max_side=1024, quality=88):
    w, h = im.size
    if max(w, h) > max_side:
        sc = max_side / max(w, h)
        im = im.resize((max(16, int(round(w * sc))), max(16, int(round(h * sc)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def make_query_ref_image(im_rect, box):
    W, H = im_rect.size
    x, y, bw, bh = box
    cx, cy = (x + bw / 2) * W, (y + bh / 2) * H
    pad1 = 0.10
    c1 = im_rect.crop((max(0, int(cx - bw * W * (0.5 + pad1))), max(0, int(cy - bh * H * (0.5 + pad1))),
                       min(W, int(cx + bw * W * (0.5 + pad1))), min(H, int(cy + bh * H * (0.5 + pad1)))))
    pad2 = 0.60
    x0_2, y0_2 = max(0, int(cx - bw * W * (0.5 + pad2))), max(0, int(cy - bh * H * (0.5 + pad2)))
    x1_2, y1_2 = min(W, int(cx + bw * W * (0.5 + pad2))), min(H, int(cy + bh * H * (0.5 + pad2)))
    c2 = im_rect.crop((x0_2, y0_2, x1_2, y1_2)).copy()
    d2 = ImageDraw.Draw(c2)
    d2.rectangle([int(x * W) - x0_2, int(y * H) - y0_2, int((x + bw) * W) - x0_2, int((y + bh) * H) - y0_2],
                 outline=(0, 235, 0), width=max(2, int(min(c2.size) / 60)))

    T = 260
    def fit(im, title):
        im2 = im.copy()
        im2.thumbnail((T, T), Image.LANCZOS)
        out = Image.new("RGB", (T, T + 24), (25, 25, 25))
        out.paste(im2, ((T - im2.size[0]) // 2, 24 + (T - im2.size[1]) // 2))
        ImageDraw.Draw(out).text((8, 5), title, fill=(130, 255, 140))
        return out

    comb = Image.new("RGB", (2 * T + 8, T + 24), (180, 180, 180))
    comb.paste(fit(c1, "REFERENCE MOTIF"), (0, 0))
    comb.paste(fit(c2, "IN CONTEXT (GREEN)"), (T + 8, 0))
    return comb, c1


def call_gemini(ref_jpg, target_jpg, retries=3):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={urllib.parse.quote(GEM_KEY)}"
    payload = {
        "contents": [{
            "parts": [
                {"text": PROMPT},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(ref_jpg).decode("ascii")}},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(target_jpg).decode("ascii")}},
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
            err = e.read().decode("utf-8", errors="ignore")[:250]
            if e.code in (429, 500, 503) and attempt < retries - 1:
                time.sleep(3.0 * (attempt + 1))
                continue
            return {"_error": f"HTTP {e.code}: {err}"}, {}
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2.0 * (attempt + 1))
                continue
            return {"_error": str(e)[:200]}, {}
    return {"_error": "max_retries"}, {}


def crop_tight(im, box, pad=0.12):
    W, H = im.size
    x, y, bw, bh = box
    cx, cy = (x + bw / 2) * W, (y + bh / 2) * H
    return im.crop((max(0, int(cx - bw * W * (0.5 + pad))), max(0, int(cy - bh * H * (0.5 + pad))),
                    min(W, int(cx + bw * W * (0.5 + pad))), min(H, int(cy + bh * H * (0.5 + pad)))))


def render_discoveries_sheet(accepted, imgs, out_path):
    """Для каждой принятой находки: [Эталон 240px] | [Найденный элемент крупно 240px] | [Весь Tier-A ковёр 320px с красными рамками]."""
    if not accepted:
        return
    T_SM, T_LG = 240, 320
    rows = []
    for r in accepted:
        q_im = imgs[r["q_rid"]]
        t_im = imgs[r["t_rid"]]
        ref_crop = crop_tight(q_im, r["q_box"], pad=0.12)
        best_det = max(r["dets"], key=lambda d: d["conf"])
        found_crop = crop_tight(t_im, best_det["box"], pad=0.12)

        t_vis = t_im.copy()
        tw, th = t_vis.size
        dr = ImageDraw.Draw(t_vis)
        for d in r["dets"]:
            b = d["box"]
            dr.rectangle([int(b[0] * tw), int(b[1] * th), int((b[0] + b[2]) * tw), int((b[1] + b[3]) * th)],
                         outline=(255, 45, 45), width=max(3, int(max(tw, th) / 240)))

        def box_fit(im, W, H, label, col):
            im2 = im.copy()
            im2.thumbnail((W, H - 24), Image.LANCZOS)
            c = Image.new("RGB", (W, H), (24, 24, 24))
            c.paste(im2, ((W - im2.size[0]) // 2, 24 + (H - 24 - im2.size[1]) // 2))
            ImageDraw.Draw(c).text((6, 5), label, fill=col)
            return c

        p1 = box_fit(ref_crop, T_SM, T_LG, f"REF: {r['lab'][:20]}", (120, 255, 140))
        p2 = box_fit(found_crop, T_SM, T_LG, f"FOUND ({best_det['conf']}%, x{len(r['dets'])})", (255, 220, 100))
        p3 = box_fit(t_vis, T_LG, T_LG, f"TIER-A: {r['t_rid'][:22]}", (140, 210, 255))

        w_tot = T_SM + 6 + T_SM + 6 + T_LG
        row = Image.new("RGB", (w_tot, T_LG + 26), (18, 18, 18))
        row.paste(p1, (0, 0))
        row.paste(p2, (T_SM + 6, 0))
        row.paste(p3, (2 * T_SM + 12, 0))
        ImageDraw.Draw(row).text((8, T_LG + 6), f"dino={r['s_dino']:.3f} | {r['reason'][:95]}", fill=(215, 215, 215))
        rows.append(row)

    cols = 2 if len(rows) > 6 else 1
    w0, h0 = rows[0].size
    while len(rows) % cols:
        rows.append(Image.new("RGB", (w0, h0), (18, 18, 18)))
    nrows = len(rows) // cols
    grid = Image.new("RGB", (w0 * cols + 10 * (cols - 1), h0 * nrows + 8 * (nrows - 1)), (10, 10, 10))
    for i, im in enumerate(rows):
        rr, cc = divmod(i, cols)
        grid.paste(im, (cc * (w0 + 10), rr * (h0 + 8)))
    grid.save(out_path, quality=86)


def main():
    t0 = time.time()
    zf = zipfile.ZipFile(ZIP_PATH, "r")
    meta = json.loads(zf.read("shortlist.json").decode("utf-8"))
    shortlist = meta["shortlist"]

    imgs = {}
    for nm in zf.namelist():
        if nm.startswith("rect/") and nm.endswith(".jpg"):
            imgs[nm[5:-4]] = Image.open(io.BytesIO(zf.read(nm))).convert("RGB")

    # Готовим список всех пар (орнамент × кандидат Tier A)
    tasks = []
    ref_jpg_cache = {}
    targ_jpg_cache = {}
    for entry in shortlist:
        lab = entry["lab"]
        q_rid = entry["q_rid"]
        q_box = entry["q_box"]
        if (lab, q_rid) not in ref_jpg_cache:
            ref_im, _ = make_query_ref_image(imgs[q_rid], q_box)
            ref_jpg_cache[(lab, q_rid)] = img_to_jpeg(ref_im, max_side=640)
        for c in entry["candidates"]:
            t_rid = c["rid"]
            if t_rid not in targ_jpg_cache:
                targ_jpg_cache[t_rid] = img_to_jpeg(imgs[t_rid], max_side=1024)
            tasks.append({"lab": lab, "q_rid": q_rid, "q_box": q_box, "t_rid": t_rid, "s_dino": c["s_dino"], "dino_box": c["dino_box"]})

    print(f"Пилот {MODEL}: {len(tasks)} пар ({len(shortlist)} орнаментов × топ-{meta['top_k']} из {meta['n_tier_a_pool']} новых Tier A ковров)", flush=True)

    tot_in = tot_out = tot_think = errs = 0
    results = [None] * len(tasks)

    def run_one(idx):
        tk = tasks[idx]
        resp, usage = call_gemini(ref_jpg_cache[(tk["lab"], tk["q_rid"])], targ_jpg_cache[tk["t_rid"]])
        return idx, resp, usage

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(run_one, i) for i in range(len(tasks))]
        for fut in concurrent.futures.as_completed(futs):
            idx, resp, usage = fut.result()
            tk = tasks[idx]
            done += 1
            tot_in += int(usage.get("promptTokenCount", 0))
            tot_out += int(usage.get("candidatesTokenCount", 0))
            tot_think += int(usage.get("thoughtsTokenCount", 0))
            dets = []
            if "_error" in resp:
                errs += 1
            else:
                for d in resp.get("detections") or []:
                    b2 = d.get("box_2d")
                    if isinstance(b2, list) and len(b2) == 4:
                        y0, x0, y1, x1 = [max(0.0, min(1.0, float(v) / 1000.0)) for v in b2]
                        if x1 > x0 + 0.01 and y1 > y0 + 0.01:
                            dets.append({"box": [round(x0, 5), round(y0, 5), round(x1 - x0, 5), round(y1 - y0, 5)], "conf": int(d.get("conf", 80))})
            max_conf = max((d["conf"] for d in dets), default=0)
            results[idx] = {
                **tk,
                "present": bool(resp.get("present", bool(dets))) if "_error" not in resp else False,
                "dets": dets,
                "n_dets": len(dets),
                "max_conf": max_conf,
                "reason": str(resp.get("reason", resp.get("_error", "")))[:120],
                "error": resp.get("_error", ""),
            }
            if done % 20 == 0 or done == len(tasks):
                print(f"  [{time.time()-t0:5.1f}s] {done}/{len(tasks)} (found_rugs={sum(1 for r in results if r and r['n_dets']>0)}, errs={errs})", flush=True)

    # Считаем фактическую стоимость (Standard и Batch, прайс до 31.12.2026: $0.75 in / $3.75 out+think)
    bill_out = tot_out + tot_think
    cost_std = tot_in / 1e6 * 0.75 + bill_out / 1e6 * 3.75
    cost_batch = cost_std * 0.5

    accepted_all = [r for r in results if r["n_dets"] > 0]
    accepted_hi = sorted([r for r in accepted_all if r["max_conf"] >= 80], key=lambda r: (-r["max_conf"], -r["n_dets"], -r["s_dino"]))
    total_boxes_hi = sum(r["n_dets"] for r in accepted_hi)
    motifs_found = len({r["lab"] for r in accepted_hi})
    rugs_found = len({r["t_rid"] for r in accepted_hi})

    summary = {
        "model": MODEL,
        "sec": round(time.time() - t0, 1),
        "n_tier_a_pool": meta["n_tier_a_pool"],
        "n_motifs": len(shortlist),
        "n_pairs": len(tasks),
        "errors": errs,
        "accepted_pairs_any": len(accepted_all),
        "accepted_pairs_conf80": len(accepted_hi),
        "total_boxes_conf80": total_boxes_hi,
        "unique_motifs_found_conf80": motifs_found,
        "unique_tier_a_rugs_enriched_conf80": rugs_found,
        "tokens": {"input": tot_in, "output": tot_out, "thinking": tot_think, "billable_out": bill_out},
        "cost_usd_standard": round(cost_std, 4),
        "cost_usd_batch": round(cost_batch, 4),
        "avg_tokens_per_call": {"in": round(tot_in / max(1, len(tasks))), "out_plus_think": round(bill_out / max(1, len(tasks)))},
    }
    print("\n=== ИТОГ СКВОЗНОГО ПИЛОТА ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    # Рендерим топ-20 самых уверенных находок (разнообразных по орнаментам: до 3 на орнамент)
    sheet_pick = []
    seen_m = {}
    for r in accepted_hi:
        if seen_m.get(r["lab"], 0) >= 3:
            continue
        seen_m[r["lab"]] = seen_m.get(r["lab"], 0) + 1
        sheet_pick.append(r)
        if len(sheet_pick) >= 20:
            break
    if not sheet_pick:
        sheet_pick = sorted(accepted_all, key=lambda r: -r["max_conf"])[:20]

    sheet_path = os.path.join(OUT_DIR, "xfind_tier_a_gemini_pilot_sheet.jpg")
    render_discoveries_sheet(sheet_pick, imgs, sheet_path)

    out_json = {"summary": summary, "accepted_conf80": accepted_hi, "all_pairs": results}
    with open(os.path.join(OUT_DIR, "xfind_tier_a_gemini_pilot_results.json"), "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=1)
    print(f"Готово! Лист находок: {sheet_path} ({len(sheet_pick)} карточек)", flush=True)


if __name__ == "__main__":
    main()
