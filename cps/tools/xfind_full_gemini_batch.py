# xfind_full_gemini_batch.py — Шаг 2 полнокаталожного прогона (~2 900 неразмеченных ковров, локально, 0 GPU Colab):
#   1. Загружает eval_out/xfind_full_shortlist.zip (~500–600 уникальных пар «мульти-эталон × ковёр»)
#   2. Прогоняет через gemini-3.8-flash:
#        - сначала пробует Gemini Batch API (−50% скидка, загрузка JSONL через Files API -> batchGenerateContent)
#        - если Batch API недоступен/отклоняет или задан XFULL_MODE=standard — работает через параллельный Standard API
#          с инкрементальным чекпоинтом eval_out/xfind_full_checkpoint.jsonl (ни один вызов не теряется при паузе!)
#   3. Переводит найденные рамки в raw-координаты студии (обратная гомография quad)
#   4. Генерирует:
#        - eval_out/xfind_full_results.json
#        - eval_out/xfind_full_sheet.jpg (топ-36 находок)
#        - eval_out/xfind_review_full.html (интерактивный /m-ревьюер всех находок + экспорт JSON для студии)
import base64
import concurrent.futures
import io
import json
import os
import threading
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
ZIP_PATH = os.environ.get("XFULL_ZIP", os.path.join(OUT_DIR, "xfind_full_shortlist.zip"))
CKPT_PATH = os.path.join(OUT_DIR, "xfind_full_checkpoint.jsonl")
MODEL = os.environ.get("XFULL_MODEL", "gemini-3.8-flash")
MODE = os.environ.get("XFULL_MODE", "batch")   # batch | standard
WORKERS = int(os.environ.get("XFULL_WORKERS", "10"))
os.makedirs(OUT_DIR, exist_ok=True)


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


def homography_4pt(src, dst):
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b.append(v)
    h = np.linalg.solve(np.array(A, np.float64), np.array(b, np.float64))
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], np.float64)


def rect_to_raw_box(box, quad):
    U = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    H = homography_4pt(U, quad)
    x, y, w, h = box
    pts = np.array([[x, y, 1], [x + w, y, 1], [x + w, y + h, 1], [x, y + h, 1]], np.float64).T
    t = H @ pts
    t = t[:2] / np.clip(t[2:3], 1e-9, None)
    x0, y0 = float(np.clip(t[0].min(), 0, 1)), float(np.clip(t[1].min(), 0, 1))
    x1, y1 = float(np.clip(t[0].max(), 0, 1)), float(np.clip(t[1].max(), 0, 1))
    return [round(x0, 5), round(y0, 5), round(x1 - x0, 5), round(y1 - y0, 5)]


def img_to_jpeg(im, max_side=1024, quality=84):
    w, h = im.size
    if max(w, h) > max_side:
        sc = max_side / max(w, h)
        im = im.resize((max(16, int(round(w * sc))), max(16, int(round(h * sc)))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def img_to_data_uri(im, max_side=640, quality=80):
    jb = img_to_jpeg(im, max_side=max_side, quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(jb).decode("ascii")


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

    T = 250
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


def crop_tight(im, box, pad=0.12):
    W, H = im.size
    x, y, bw, bh = box
    cx, cy = (x + bw / 2) * W, (y + bh / 2) * H
    return im.crop((max(0, int(cx - bw * W * (0.5 + pad))), max(0, int(cy - bh * H * (0.5 + pad))),
                    min(W, int(cx + bw * W * (0.5 + pad))), min(H, int(cy + bh * H * (0.5 + pad)))))


def build_request_body(ref_jpg, target_jpg):
    return {
        "contents": [{
            "parts": [
                {"text": PROMPT},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(ref_jpg).decode("ascii")}},
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(target_jpg).decode("ascii")}},
            ]
        }],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }


def try_batch_api(todo_indices, tasks, ref_jpg_cache, targ_jpg_cache, t0):
    """Запуск через Gemini Batch API (−50% скидка): Files API JSONL upload -> batchGenerateContent -> poll -> download."""
    jsonl_path = os.path.join(OUT_DIR, "_xfind_full_batch_in.jsonl")
    print(f"[{time.time()-t0:5.1f}s] Собираю JSONL для Batch API ({len(todo_indices)} запросов)…", flush=True)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for idx in todo_indices:
            tk = tasks[idx]
            req_body = build_request_body(ref_jpg_cache[(tk["lab"], tk["q_rid"], tk["ref_idx"])], targ_jpg_cache[tk["t_rid"]])
            f.write(json.dumps({"key": f"p_{idx}", "request": req_body}, separators=(",", ":")) + "\n")

    fsize = os.path.getsize(jsonl_path)
    print(f"[{time.time()-t0:5.1f}s] Загружаю JSONL ({fsize / 1e6:.1f} MB) в Gemini Files API…", flush=True)

    # Resumable upload
    init_url = f"https://generativelanguage.googleapis.com/upload/v1beta/files?key={urllib.parse.quote(GEM_KEY)}"
    init_req = urllib.request.Request(
        init_url,
        data=json.dumps({"file": {"display_name": "carpets_xfind_full.jsonl"}}).encode("utf-8"),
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
    assert upload_url, "no x-goog-upload-url returned"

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
                "display_name": "carpets_xfind_full_2900",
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

    # Поллинг до завершения (до 45 мин, шаг 20 с)
    poll_url = f"https://generativelanguage.googleapis.com/v1beta/{job_name}?key={urllib.parse.quote(GEM_KEY)}"
    last_state = ""
    while True:
        with urllib.request.urlopen(poll_url, timeout=60) as r:
            st = json.loads(r.read().decode("utf-8"))
        meta = st.get("metadata") or {}
        state = meta.get("state") or st.get("state") or ("DONE" if st.get("done") else "RUNNING")
        stats = meta.get("batchStats") or {}
        if state != last_state or stats:
            print(f"[{time.time()-t0:5.1f}s] Batch state={state} stats={stats}", flush=True)
            last_state = state
        if st.get("done") or state in ("JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"):
            break
        time.sleep(20)

    if state in ("JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED") or "error" in st:
        raise RuntimeError(f"Batch failed: {st.get('error') or state}")

    resp_obj = st.get("response") or {}
    out_file = resp_obj.get("responsesFile") or (st.get("metadata") or {}).get("output", {}).get("responsesFile")
    assert out_file, f"no responsesFile in batch result: {json.dumps(st)[:400]}"
    dl_url = f"https://generativelanguage.googleapis.com/download/v1beta/{out_file}:download?alt=media&key={urllib.parse.quote(GEM_KEY)}"
    print(f"[{time.time()-t0:5.1f}s] Скачиваю ответы Batch API: {out_file}…", flush=True)
    with urllib.request.urlopen(dl_url, timeout=300) as r:
        raw_lines = r.read().decode("utf-8").splitlines()

    parsed = {}
    for line in raw_lines:
        if not line.strip():
            continue
        obj = json.loads(line)
        k = obj.get("key", "")
        if not k.startswith("p_"):
            continue
        idx = int(k[2:])
        resp = obj.get("response") or {}
        usage = resp.get("usageMetadata") or {}
        try:
            txt = resp["candidates"][0]["content"]["parts"][0]["text"]
            parsed[idx] = (json.loads(txt), usage)
        except Exception as e:
            parsed[idx] = ({"_error": str(obj.get("status") or e)[:180]}, usage)

    try:
        os.remove(jsonl_path)
    except OSError:
        pass
    return parsed


def call_gemini_std(ref_jpg, target_jpg, retries=4):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={urllib.parse.quote(GEM_KEY)}"
    body = json.dumps(build_request_body(ref_jpg, target_jpg)).encode("utf-8")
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


def render_overview_sheet(accepted, imgs, out_path):
    if not accepted:
        return
    T_SM, T_LG = 200, 270
    rows = []
    for r in accepted[:36]:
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
            im2.thumbnail((W, H - 22), Image.LANCZOS)
            c = Image.new("RGB", (W, H), (24, 24, 24))
            c.paste(im2, ((W - im2.size[0]) // 2, 22 + (H - 22 - im2.size[1]) // 2))
            ImageDraw.Draw(c).text((6, 4), label, fill=col)
            return c

        tag = r["src"].upper().replace("_", "-")
        p1 = box_fit(ref_crop, T_SM, T_LG, f"REF#{r['ref_idx']}: {r['lab'][:14]}", (120, 255, 140))
        p2 = box_fit(found_crop, T_SM, T_LG, f"FOUND ({best_det['conf']}%, x{len(r['dets'])})", (255, 220, 100))
        p3 = box_fit(t_vis, T_LG, T_LG, f"{tag}: {r['t_rid'][:20]}", (140, 210, 255))

        w_tot = T_SM + 6 + T_SM + 6 + T_LG
        row = Image.new("RGB", (w_tot, T_LG + 24), (18, 18, 18))
        row.paste(p1, (0, 0))
        row.paste(p2, (T_SM + 6, 0))
        row.paste(p3, (2 * T_SM + 12, 0))
        ImageDraw.Draw(row).text((8, T_LG + 5), f"dino={r['s_dino']:.3f} | {r['reason'][:85]}", fill=(215, 215, 215))
        rows.append(row)

    cols = 2
    w0, h0 = rows[0].size
    while len(rows) % cols:
        rows.append(Image.new("RGB", (w0, h0), (18, 18, 18)))
    nrows = len(rows) // cols
    grid = Image.new("RGB", (w0 * cols + 10, h0 * nrows + 8 * (nrows - 1)), (10, 10, 10))
    for i, im in enumerate(rows):
        rr, cc = divmod(i, cols)
        grid.paste(im, (cc * (w0 + 10), rr * (h0 + 8)))
    grid.save(out_path, quality=84)


def build_interactive_html(accepted, imgs, summary, out_path):
    cards_data = []
    ref_uri_cache = {}
    for idx, r in enumerate(accepted):
        rk = (r["lab"], r["q_rid"], r["ref_idx"])
        if rk not in ref_uri_cache:
            ref_comb, ref_tight = make_query_ref_image(imgs[r["q_rid"]], r["q_box"])
            ref_uri_cache[rk] = (img_to_data_uri(ref_tight, 260, 82), img_to_data_uri(ref_comb, 480, 78))
        ref_tight_uri, ref_comb_uri = ref_uri_cache[rk]

        t_im = imgs[r["t_rid"]]
        best_det = max(r["dets"], key=lambda d: d["conf"])
        found_uri = img_to_data_uri(crop_tight(t_im, best_det["box"], pad=0.14), 260, 82)

        t_vis = t_im.copy()
        tw, th = t_vis.size
        dr = ImageDraw.Draw(t_vis)
        for j, d in enumerate(r["dets"]):
            b = d["box"]
            col = (255, 65, 65) if j == 0 else (255, 160, 40)
            dr.rectangle([int(b[0] * tw), int(b[1] * th), int((b[0] + b[2]) * tw), int((b[1] + b[3]) * th)],
                         outline=col, width=max(3, int(max(tw, th) / 220)))
        rug_uri = img_to_data_uri(t_vis, 680, 80)

        cards_data.append({
            "cid": f"{r['lab']}__{r['t_rid']}",
            "idx": idx,
            "lab": r["lab"],
            "ref_idx": r["ref_idx"],
            "q_rid": r["q_rid"],
            "q_g": r["q_g"],
            "t_rid": r["t_rid"],
            "src": r["src"],
            "s_dino": r["s_dino"],
            "max_conf": r["max_conf"],
            "n_dets": r["n_dets"],
            "reason": r["reason"],
            "quad": r["quad"],
            "rect_boxes": [d["box"] for d in r["dets"]],
            "raw_boxes": [d["raw_box"] for d in r["dets"]],
            "confs": [d["conf"] for d in r["dets"]],
            "ref_tight": ref_tight_uri,
            "ref_comb": ref_comb_uri,
            "found_crop": found_uri,
            "rug_img": rug_uri,
        })

    data_json = json.dumps({"summary": summary, "cards": cards_data}, ensure_ascii=False)
    html_tpl = f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CARPETS.WIKI — Полнокаталожное ревью Gemini 3.8 Flash ({summary['n_pool']} ковров)</title>
<style>
  :root {{ --bg:#121316; --card:#1b1d22; --line:#2c303a; --txt:#e8eaf0; --muted:#9aa3b2; --ok:#2ecc71; --warn:#f39c12; --bad:#e74c3c; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--txt); }}
  header {{ position:sticky; top:0; z-index:20; background:#16181d; border-bottom:1px solid var(--line); padding:10px 16px; display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:space-between; }}
  .stats {{ display:flex; flex-wrap:wrap; gap:14px; font-size:13px; color:var(--muted); }}
  .stats b {{ color:var(--txt); }}
  .stats .ok {{ color:var(--ok); }}
  .stats .bad {{ color:var(--bad); }}
  .controls {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; }}
  select, button {{ background:#242832; color:var(--txt); border:1px solid #383e4d; border-radius:8px; padding:7px 11px; font-size:13px; cursor:pointer; }}
  button:hover {{ background:#2e3340; }}
  button.primary {{ background:#1f5fa8; border-color:#2d7ad1; font-weight:600; }}
  main {{ max-width:1340px; margin:18px auto; padding:0 16px 40px; }}
  .card-view {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:16px; }}
  .card-top {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:12px; border-bottom:1px solid var(--line); padding-bottom:10px; }}
  .badge {{ display:inline-block; padding:3px 8px; border-radius:6px; font-size:12px; font-weight:600; }}
  .b-ta {{ background:#193d2b; color:#6df0a8; }}
  .b-tb {{ background:#343118; color:#e6d36a; }}
  .b-rect {{ background:#1a304d; color:#86c1ff; }}
  .b-conf {{ background:#3a2f15; color:#ffd166; }}
  .panels {{ display:grid; grid-template-columns: 1fr 1fr 1.5fr; gap:14px; align-items:start; }}
  @media (max-width:960px) {{ .panels {{ grid-template-columns:1fr; }} }}
  .pane {{ background:#14161a; border:1px solid var(--line); border-radius:10px; padding:10px; text-align:center; }}
  .pane h4 {{ margin:0 0 8px; font-size:12px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); }}
  .pane img {{ max-width:100%; max-height:480px; border-radius:6px; display:block; margin:0 auto; object-fit:contain; }}
  .reason {{ margin-top:10px; padding:8px 12px; background:#14161a; border-radius:8px; color:#c8d0de; font-size:13px; }}
  .actions {{ display:flex; flex-wrap:wrap; gap:10px; justify-content:center; margin-top:16px; }}
  .btn-act {{ min-width:140px; padding:12px 18px; font-size:15px; font-weight:600; border-radius:10px; border:2px solid transparent; }}
  .btn-ok {{ background:#163b25; color:#7cf2ac; border-color:#266b41; }}
  .btn-ok.sel, .btn-ok:hover {{ background:#228c4e; color:#fff; }}
  .btn-adj {{ background:#3d2f12; color:#ffd166; border-color:#73571e; }}
  .btn-adj.sel, .btn-adj:hover {{ background:#c98212; color:#fff; }}
  .btn-bad {{ background:#42191c; color:#ff8a8a; border-color:#7d292f; }}
  .btn-bad.sel, .btn-bad:hover {{ background:#c0392b; color:#fff; }}
  .nav-row {{ display:flex; justify-content:space-between; align-items:center; margin-top:14px; color:var(--muted); font-size:13px; }}
  .grid-view {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(340px, 1fr)); gap:12px; }}
  .mini {{ background:var(--card); border:2px solid var(--line); border-radius:10px; padding:10px; cursor:pointer; }}
  .mini.v-ok {{ border-color:var(--ok); }}
  .mini.v-adj {{ border-color:var(--warn); }}
  .mini.v-bad {{ border-color:var(--bad); opacity:.55; }}
  .mini-imgs {{ display:grid; grid-template-columns:1fr 1fr 1.2fr; gap:6px; margin-top:8px; }}
  .mini-imgs img {{ width:100%; height:110px; object-fit:contain; background:#111; border-radius:5px; }}
  .kbd {{ background:#2b303c; border:1px solid #444b5e; border-radius:4px; padding:1px 5px; font-size:11px; color:#d0d6e3; }}
</style>
</head>
<body>
<header>
  <div>
    <strong>CARPETS.WIKI · Полный каталог ({summary['n_pool']} ковров, {summary['n_refs']} мульти-эталонов)</strong>
    <div class="stats" id="stats"></div>
  </div>
  <div class="controls">
    <select id="fMotif"><option value="">Все орнаменты</option></select>
    <select id="fSrc">
      <option value="">Все источники</option>
      <option value="prod_rect">Prod Rect</option>
      <option value="tier_a">Новый Tier A</option>
      <option value="tier_b">Новый Tier B</option>
    </select>
    <select id="fStatus">
      <option value="">Все статусы</option>
      <option value="todo">Непроверенные</option>
      <option value="ok">✓ Верные</option>
      <option value="adj">~ Поправить</option>
      <option value="bad">✗ Ложные</option>
    </select>
    <button id="btnMode">Сетка</button>
    <button id="btnExport" class="primary">⬇ Экспорт подтверждённых (JSON)</button>
  </div>
</header>
<main id="app"></main>
<script>
const DATA = {data_json};
const STORE_KEY = "cps_xfind_full_votes_v1";
let votes = {{}};
try {{ votes = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}"); }} catch(e) {{}}
let mode = "card";
let curIdx = 0;

const fMotif = document.getElementById("fMotif");
const fSrc = document.getElementById("fSrc");
const fStatus = document.getElementById("fStatus");
const btnMode = document.getElementById("btnMode");
const btnExport = document.getElementById("btnExport");

[...new Set(DATA.cards.map(c => c.lab))].sort().forEach(m => {{
  const cnt = DATA.cards.filter(c => c.lab === m).length;
  const o = document.createElement("option");
  o.value = m; o.textContent = `${{m}} (${{cnt}})`;
  fMotif.appendChild(o);
}});

function saveVotes() {{ localStorage.setItem(STORE_KEY, JSON.stringify(votes)); }}
function srcBadge(s) {{
  if (s === "tier_a") return `<span class="badge b-ta">TIER-A</span>`;
  if (s === "tier_b") return `<span class="badge b-tb">TIER-B</span>`;
  return `<span class="badge b-rect">PROD RECT</span>`;
}}
function filtered() {{
  const m = fMotif.value, s = fSrc.value, st = fStatus.value;
  return DATA.cards.filter(c => {{
    if (m && c.lab !== m) return false;
    if (s && c.src !== s) return false;
    const v = votes[c.cid] || "";
    if (st === "todo" && v) return false;
    if (st && st !== "todo" && v !== st) return false;
    return true;
  }});
}}
function renderStats() {{
  const all = DATA.cards;
  let ok = 0, adj = 0, bad = 0, okBoxes = 0;
  all.forEach(c => {{
    const v = votes[c.cid];
    if (v === "ok") {{ ok++; okBoxes += c.n_dets; }}
    else if (v === "adj") adj++;
    else if (v === "bad") bad++;
  }});
  const rev = ok + adj + bad;
  const prec = rev ? ((ok / rev) * 100).toFixed(1) + "%" : "—";
  const precSoft = rev ? (((ok + adj) / rev) * 100).toFixed(1) + "%" : "—";
  const cost = DATA.summary.used_batch_api ? DATA.summary.cost_usd_batch : DATA.summary.cost_usd_standard;
  document.getElementById("stats").innerHTML = `
    <span>Карточек: <b>${{all.length}}</b></span>
    <span>Проверено: <b>${{rev}}/${{all.length}}</b></span>
    <span class="ok">✓ Верно: <b>${{ok}}</b> (${{okBoxes}} рамок)</span>
    <span>~ Поправить: <b>${{adj}}</b></span>
    <span class="bad">✗ Ложные: <b>${{bad}}</b></span>
    <span>Точность ✓: <b>${{prec}}</b> (✓+~: ${{precSoft}})</span>
    <span>Стоимость (${{DATA.summary.used_batch_api ? 'Batch' : 'Std'}}): <b>$${{cost}}</b></span>
  `;
}}
function setVote(cid, val) {{
  votes[cid] = (votes[cid] === val) ? "" : val;
  if (!votes[cid]) delete votes[cid];
  saveVotes();
  const list = filtered();
  if (mode === "card" && val && curIdx < list.length - 1) curIdx++;
  render();
}}
function render() {{
  renderStats();
  const list = filtered();
  const app = document.getElementById("app");
  if (!list.length) {{
    app.innerHTML = `<div class="card-view" style="text-align:center;padding:40px;color:var(--muted)">Нет карточек по текущим фильтрам.</div>`;
    return;
  }}
  if (curIdx >= list.length) curIdx = list.length - 1;
  if (curIdx < 0) curIdx = 0;
  if (mode === "grid") {{
    app.innerHTML = `<div class="grid-view">${{list.map((c, i) => {{
      const v = votes[c.cid] || "";
      const cls = v ? "v-" + v : "";
      const stTxt = v === "ok" ? "✓" : v === "adj" ? "~" : v === "bad" ? "✗" : "";
      return `<div class="mini ${{cls}}" onclick="openCard(${{i}})">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <b>${{c.lab}} <span style="color:var(--muted);font-weight:400">#${{c.ref_idx}}</span></b>
          <span>${{stTxt}} ${{srcBadge(c.src)}} <span class="badge b-conf">${{c.max_conf}}% · ×${{c.n_dets}}</span></span>
        </div>
        <div style="font-size:12px;color:var(--muted);margin-top:2px">${{c.t_rid}}</div>
        <div class="mini-imgs">
          <img src="${{c.ref_tight}}" alt="ref">
          <img src="${{c.found_crop}}" alt="found">
          <img src="${{c.rug_img}}" alt="rug">
        </div>
      </div>`;
    }}).join("")}}</div>`;
    return;
  }}
  const c = list[curIdx];
  const v = votes[c.cid] || "";
  app.innerHTML = `
    <div class="card-view">
      <div class="card-top">
        <div>
          <span style="font-size:18px;font-weight:700">${{c.lab}}</span>
          <span style="color:var(--muted);margin-left:6px">(эталон #${{c.ref_idx}})</span>
          <span style="color:var(--muted);margin-left:10px">→ <code>${{c.t_rid}}</code></span>
        </div>
        <div>
          ${{srcBadge(c.src)}}
          <span class="badge b-conf">Gemini ${{c.max_conf}}% · ×${{c.n_dets}} рамок</span>
          <span class="badge" style="background:#262a34;color:#b8c0d0">DINO ${{c.s_dino.toFixed(3)}}</span>
        </div>
      </div>
      <div class="panels">
        <div class="pane"><h4>Эталон (из ${{c.q_rid}})</h4><img src="${{c.ref_comb}}" alt="ref"></div>
        <div class="pane"><h4>Лучшая найденная вырезка</h4><img src="${{c.found_crop}}" alt="found"></div>
        <div class="pane"><h4>Целевой ковёр (×${{c.n_dets}} рамок)</h4><img src="${{c.rug_img}}" alt="rug"></div>
      </div>
      <div class="reason"><b>Gemini:</b> ${{c.reason}}</div>
      <div class="actions">
        <button class="btn-act btn-ok ${{v==='ok'?'sel':''}}" onclick="setVote('${{c.cid}}','ok')">✓ Верно <span class="kbd">1</span></button>
        <button class="btn-act btn-adj ${{v==='adj'?'sel':''}}" onclick="setVote('${{c.cid}}','adj')">~ Поправить <span class="kbd">2</span></button>
        <button class="btn-act btn-bad ${{v==='bad'?'sel':''}}" onclick="setVote('${{c.cid}}','bad')">✗ Ложное <span class="kbd">3</span></button>
      </div>
      <div class="nav-row">
        <button onclick="move(-1)">← Назад <span class="kbd">←</span></button>
        <span>Карточка <b>${{curIdx + 1}}</b> из <b>${{list.length}}</b></span>
        <button onclick="move(1)">Вперёд → <span class="kbd">→</span></button>
      </div>
    </div>`;
}}
window.openCard = function(i) {{ curIdx = i; mode = "card"; btnMode.textContent = "Сетка"; render(); }};
window.move = function(d) {{ const l = filtered(); curIdx = Math.max(0, Math.min(l.length - 1, curIdx + d)); render(); }};
window.setVote = setVote;
[fMotif, fSrc, fStatus].forEach(el => el.addEventListener("change", () => {{ curIdx = 0; render(); }}));
btnMode.addEventListener("click", () => {{ mode = (mode === "card") ? "grid" : "card"; btnMode.textContent = (mode === "card") ? "Сетка" : "Карточка"; render(); }});
btnExport.addEventListener("click", () => {{
  const confirmed = DATA.cards.filter(c => votes[c.cid] === "ok").map(c => ({{
    lab: c.lab, ref_idx: c.ref_idx, q_rid: c.q_rid, q_g: c.q_g, t_rid: c.t_rid, src: c.src,
    quad: c.quad, max_conf: c.max_conf, s_dino: c.s_dino,
    rect_boxes: c.rect_boxes, raw_boxes: c.raw_boxes, confs: c.confs,
  }}));
  const payload = {{
    exported_at: new Date().toISOString(),
    model: DATA.summary.model,
    n_pool: DATA.summary.n_pool,
    confirmed_cards: confirmed.length,
    confirmed_boxes: confirmed.reduce((a, b) => a + b.raw_boxes.length, 0),
    all_votes: votes,
    items: confirmed,
  }};
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{type: "application/json"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "confirmed_ornaments_full_catalog.json";
  a.click();
}});
document.addEventListener("keydown", e => {{
  if (e.target.tagName === "SELECT") return;
  const l = filtered();
  if (!l.length) return;
  if (e.key === "ArrowRight") move(1);
  else if (e.key === "ArrowLeft") move(-1);
  else if (mode === "card" && e.key === "1") setVote(l[curIdx].cid, "ok");
  else if (mode === "card" && e.key === "2") setVote(l[curIdx].cid, "adj");
  else if (mode === "card" && e.key === "3") setVote(l[curIdx].cid, "bad");
}});
render();
</script>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_tpl)


def main():
    t0 = time.time()
    zf = zipfile.ZipFile(ZIP_PATH, "r")
    meta = json.loads(zf.read("shortlist.json").decode("utf-8"))
    tasks = meta["pairs"]

    imgs = {}
    for nm in zf.namelist():
        if nm.startswith("rect/") and nm.endswith(".jpg"):
            imgs[nm[5:-4]] = Image.open(io.BytesIO(zf.read(nm))).convert("RGB")

    ref_jpg_cache = {}
    targ_jpg_cache = {}
    for tk in tasks:
        rk = (tk["lab"], tk["q_rid"], tk["ref_idx"])
        if rk not in ref_jpg_cache:
            ref_im, _ = make_query_ref_image(imgs[tk["q_rid"]], tk["q_box"])
            ref_jpg_cache[rk] = img_to_jpeg(ref_im, max_side=640)
        if tk["t_rid"] not in targ_jpg_cache:
            targ_jpg_cache[tk["t_rid"]] = img_to_jpeg(imgs[tk["t_rid"]], max_side=1024)

    # Загружаем существующий чекпоинт (если был перезапуск)
    ckpt = {}
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    o = json.loads(line)
                    ckpt[o["idx"]] = (o["resp"], o["usage"])
    todo = [i for i in range(len(tasks)) if i not in ckpt]
    print(f"Полнокаталожный прогон {MODEL} (mode={MODE}): всего {len(tasks)} пар, из чекпоинта={len(ckpt)}, осталось={len(todo)}", flush=True)

    used_batch = False
    if todo and MODE == "batch":
        try:
            batch_out = try_batch_api(todo, tasks, ref_jpg_cache, targ_jpg_cache, t0)
            used_batch = True
            with open(CKPT_PATH, "a", encoding="utf-8") as f:
                for idx, (resp, usage) in batch_out.items():
                    ckpt[idx] = (resp, usage)
                    f.write(json.dumps({"idx": idx, "resp": resp, "usage": usage}, ensure_ascii=False) + "\n")
            todo = [i for i in range(len(tasks)) if i not in ckpt]
        except Exception as e:
            print(f"[{time.time()-t0:5.1f}s] Batch API fallback -> Standard API: {str(e)[:200]}", flush=True)

    if todo:
        lock = threading.Lock()
        done = 0

        def run_one(idx):
            tk = tasks[idx]
            resp, usage = call_gemini_std(ref_jpg_cache[(tk["lab"], tk["q_rid"], tk["ref_idx"])], targ_jpg_cache[tk["t_rid"]])
            return idx, resp, usage

        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(run_one, i) for i in todo]
            for fut in concurrent.futures.as_completed(futs):
                idx, resp, usage = fut.result()
                with lock:
                    ckpt[idx] = (resp, usage)
                    with open(CKPT_PATH, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"idx": idx, "resp": resp, "usage": usage}, ensure_ascii=False) + "\n")
                    done += 1
                    if done % 30 == 0 or done == len(todo):
                        acc_now = sum(1 for r, _ in ckpt.values() if isinstance(r, dict) and r.get("detections"))
                        err_now = sum(1 for r, _ in ckpt.values() if isinstance(r, dict) and "_error" in r)
                        print(f"  [{time.time()-t0:5.1f}s] std {done}/{len(todo)} (всего={len(ckpt)}/{len(tasks)}, accepted={acc_now}, errs={err_now})", flush=True)

    tot_in = tot_out = tot_think = errs = 0
    results = []
    for idx, tk in enumerate(tasks):
        resp, usage = ckpt.get(idx, ({"_error": "missing"}, {}))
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
                        rbox = [round(x0, 5), round(y0, 5), round(x1 - x0, 5), round(y1 - y0, 5)]
                        raw_b = rect_to_raw_box(rbox, tk["quad"]) if tk.get("quad") else rbox
                        dets.append({"box": rbox, "raw_box": raw_b, "conf": int(d.get("conf", 80))})
        max_conf = max((d["conf"] for d in dets), default=0)
        results.append({
            **tk,
            "present": bool(resp.get("present", bool(dets))) if "_error" not in resp else False,
            "dets": dets,
            "n_dets": len(dets),
            "max_conf": max_conf,
            "reason": str(resp.get("reason", resp.get("_error", "")))[:140],
            "error": resp.get("_error", ""),
        })

    bill_out = tot_out + tot_think
    cost_std = tot_in / 1e6 * 0.75 + bill_out / 1e6 * 3.75
    cost_batch = cost_std * 0.5

    accepted_all = sorted([r for r in results if r["n_dets"] > 0], key=lambda r: (-r["max_conf"], -r["n_dets"], -r["s_dino"]))
    accepted_hi = [r for r in accepted_all if r["max_conf"] >= 80]

    summary = {
        "model": MODEL,
        "used_batch_api": used_batch,
        "sec": round(time.time() - t0, 1),
        "n_pool": meta["n_pool"],
        "n_prod_rect": meta["n_prod_rect"],
        "n_tier_a": meta["n_tier_a"],
        "n_tier_b": meta["n_tier_b"],
        "n_motifs": meta["n_motifs"],
        "n_refs": meta["n_refs"],
        "n_pairs": len(tasks),
        "errors": errs,
        "accepted_pairs_any": len(accepted_all),
        "accepted_pairs_conf80": len(accepted_hi),
        "accepted_prod_rect_conf80": sum(1 for r in accepted_hi if r["src"] == "prod_rect"),
        "accepted_tier_a_conf80": sum(1 for r in accepted_hi if r["src"] == "tier_a"),
        "accepted_tier_b_conf80": sum(1 for r in accepted_hi if r["src"] == "tier_b"),
        "total_boxes_conf80": sum(r["n_dets"] for r in accepted_hi),
        "unique_motifs_found_conf80": len({r["lab"] for r in accepted_hi}),
        "unique_rugs_enriched_conf80": len({r["t_rid"] for r in accepted_hi}),
        "tokens": {"input": tot_in, "output": tot_out, "thinking": tot_think, "billable_out": bill_out},
        "cost_usd_standard": round(cost_std, 4),
        "cost_usd_batch": round(cost_batch, 4),
    }
    print("\n=== ИТОГ ПОЛНОКАТАЛОЖНОГО ПРОГОНА ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    with open(os.path.join(OUT_DIR, "xfind_full_results.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "accepted_conf80": accepted_hi, "all_pairs": results}, f, ensure_ascii=False, indent=1)

    # Обзорный контактный лист (топ-36 разнообразных)
    sheet_pick = []
    seen_m = {}
    for r in accepted_hi:
        if seen_m.get(r["lab"], 0) >= 4:
            continue
        seen_m[r["lab"]] = seen_m.get(r["lab"], 0) + 1
        sheet_pick.append(r)
        if len(sheet_pick) >= 36:
            break
    render_overview_sheet(sheet_pick or accepted_all[:36], imgs, os.path.join(OUT_DIR, "xfind_full_sheet.jpg"))

    html_path = os.path.join(OUT_DIR, "xfind_review_full.html")
    build_interactive_html(accepted_all, imgs, summary, html_path)
    print(f"Готово! Интерактивный ревьюер: {html_path} ({os.path.getsize(html_path)/1e6:.1f} MB, {len(accepted_all)} карточек)", flush=True)


if __name__ == "__main__":
    main()
