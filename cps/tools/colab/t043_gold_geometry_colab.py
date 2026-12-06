"""T-043: Массовый GPU-прогон field_net_v2 и corner_refine_v7 по Золотому пулу в Colab T4."""
import io
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

BASE_URL = "https://studio.carpets.wiki"
CPS_KEY = os.environ["CPS_UP_KEY"]
INPUT_JSON = os.environ.get("T043_INPUT", "/content/_t043_input.json")
OUT_DIR = os.environ.get("T043_OUT", "/content")

FIELD_DRIVE_ID = "1BmRvVhePcVwWJnf5PK04zD4W7LjvboSS"
CORNER_PT_ID = "1xdi9V5ji65URj6gsH1mFgEOjIcUAEoJJ"
CORNER_JSON_ID = "1lLl22LQ0TtTk5TQgCA51zob5bTh0wtT0"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def ensure_file(path, gdrive_id):
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return
    try:
        import gdown  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gdown"])
    import gdown
    gdown.download(id=gdrive_id, output=path, quiet=False)


def api_get(path, timeout=300):
    sep = "&" if "?" in path else "?"
    url = f"{BASE_URL}{path}{sep}key={urllib.parse.quote(CPS_KEY)}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def fetch_zip_images(rids, kind="rect", chunk=40):
    imgs = {}
    for i in range(0, len(rids), chunk):
        part = rids[i:i + chunk]
        q_ids = urllib.parse.quote(",".join(part), safe=",")
        try:
            raw = api_get(f"/api/open/files.zip?kind={kind}&ids={q_ids}", timeout=300)
            z = zipfile.ZipFile(io.BytesIO(raw))
            for nm in z.namelist():
                if not nm.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                rid = os.path.basename(nm).rsplit(".", 1)[0]
                if rid.endswith(f"_{kind}"):
                    rid = rid[:-(len(kind) + 1)]
                arr = np.frombuffer(z.read(nm), np.uint8)
                im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if im is not None:
                    imgs[rid] = im
            print(f"[T-043] fetched {kind}: {len(imgs)}/{len(rids)} (chunk {i + len(part)})", flush=True)
        except Exception as e:
            print(f"[warn] fetch_zip {kind} chunk {i}: {e}", flush=True)
    return imgs


def prep_field_rgb(rgb, size=384):
    im = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    x = im.astype(np.float32).transpose(2, 0, 1) / 255.0
    return (x - MEAN) / STD


def run_field_net(net, img_bgr, thr=0.5, n_pts=24):
    h, w = img_bgr.shape[:2]
    rgb = img_bgr[:, :, ::-1].copy()
    variants = [
        (rgb, False, False),
        (rgb[:, ::-1, :].copy(), True, False),
        (rgb[::-1, :, :].copy(), False, True),
        (rgb[::-1, ::-1, :].copy(), True, True),
    ]
    batch = torch.from_numpy(np.stack([prep_field_rgb(im) for im, _, _ in variants], axis=0)).to(DEVICE)
    with torch.no_grad():
        logits, boxes = net(batch)
        probs = torch.sigmoid(logits).cpu().numpy()
        boxes = boxes.cpu().numpy()

    unflipped = []
    for (_, hf, vf), b in zip(variants, boxes):
        x0, y0, x1, y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        if hf:
            x0, x1 = 1.0 - x1, 1.0 - x0
        if vf:
            y0, y1 = 1.0 - y1, 1.0 - y0
        unflipped.append([x0, y0, x1, y1])

    unflipped = np.array(unflipped, dtype=np.float32)
    box = np.clip(unflipped.mean(axis=0), 0.0, 1.0).tolist()
    smax_pct = float(unflipped.std(axis=0).max() * 100.0)
    prob = float(probs.mean())
    has_border = prob >= float(thr)
    curves = None
    if has_border:
        x0, y0, x1, y1 = box
        curves = {
            "left": [round(x0 * w, 1)] * n_pts,
            "right": [round((1.0 - x1) * w, 1)] * n_pts,
            "top": [round(y0 * h, 1)] * n_pts,
            "bot": [round((1.0 - y1) * h, 1)] * n_pts,
        }
    return {
        "has_border": has_border,
        "prob": round(prob, 4),
        "box": [round(v, 5) for v in box] if has_border else None,
        "smax_pct": round(smax_pct, 2),
        "curves": curves,
        "w": int(w),
        "h": int(h),
    }


FLIP = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
MEAN_C = np.array([0.485, 0.456, 0.406], np.float32)
STD_C = np.array([0.229, 0.224, 0.225], np.float32)


def _window(a, cx, cy, half, k, W, mag):
    h, w = a.shape[:2]
    hp = half * max(h, w)
    sx, sy = FLIP[k]
    M = np.array([[sx * 2 * hp / W, 0, cx * w - sx * hp], [0, sy * 2 * hp / W, cy * h - sy * hp]], np.float32)
    return cv2.warpAffine(a, M, (W, W), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=mag)


def refine_corners_one(net, meta, img_bgr, init_quad):
    W = int(meta.get("W", 128))
    L0 = int(meta.get("long", 1024))
    mag = tuple(meta.get("mag", (255, 0, 255)))
    halves = meta.get("halves", (0.5, 0.3, 0.16, 0.08, 0.04, 0.02))
    a = img_bgr
    k0 = L0 / max(a.shape[:2])
    if k0 < 1:
        a = cv2.resize(a, None, fx=k0, fy=k0, interpolation=cv2.INTER_AREA)
    h, w = a.shape[:2]
    L = max(h, w)
    q = [[float(x), float(y)] for x, y in init_quad]
    with torch.no_grad():
        for half in halves:
            b = np.stack([
                ((_window(a, q[k][0], q[k][1], half, k, W, mag)[:, :, ::-1].astype(np.float32) / 255.0 - MEAN_C) / STD_C).transpose(2, 0, 1)
                for k in range(4)
            ])
            o = net(torch.from_numpy(np.ascontiguousarray(b)).to(DEVICE)).cpu().numpy()
            for k in range(4):
                sx, sy = FLIP[k]
                d = np.clip(o[k], -1, 1)
                q[k][0] += sx * float(d[0]) * half * L / w
                q[k][1] += sy * float(d[1]) * half * L / h
    return [[round(float(np.clip(x, 0.0, 1.0)), 5), round(float(np.clip(y, 0.0, 1.0)), 5)] for x, y in q]


def run_corner_tta(net, meta, img_bgr, auto_quad):
    frame_q = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    starts = [frame_q]
    if auto_quad and len(auto_quad) == 4:
        starts.append(auto_quad)
        # + jittered auto_quad
        starts.append([[float(np.clip(x + 0.015, 0, 1)), float(np.clip(y + 0.015, 0, 1))] for x, y in auto_quad])
    else:
        starts.append([[0.03, 0.03], [0.97, 0.03], [0.97, 0.97], [0.03, 0.97]])
        starts.append([[0.06, 0.06], [0.94, 0.06], [0.94, 0.94], [0.06, 0.94]])

    preds = np.array([refine_corners_one(net, meta, img_bgr, st) for st in starts], dtype=np.float32)
    med = np.median(preds, axis=0)
    spread = np.max(np.linalg.norm(preds - med[None, :, :], axis=2)) * 100.0
    return [[round(float(x), 5), round(float(y), 5)] for x, y in med], round(float(spread), 3)


def make_sheet(items, draw_fn, out_path, cols=6, rows=5, cell_w=240, cell_h=240):
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (24, 24, 28))
    for idx, it in enumerate(items[:cols * rows]):
        r, c = divmod(idx, cols)
        tile = draw_fn(it, cell_w, cell_h)
        canvas.paste(tile, (c * cell_w, r * cell_h))
    canvas.save(out_path, quality=88)


def main():
    t0 = time.time()
    print(f"[T-043] Device: {DEVICE}", flush=True)
    inp = json.load(open(INPUT_JSON, encoding="utf-8"))
    need_field = inp["need_field"]
    need_quad = inp["need_quad"]
    print(f"[T-043] Input: need_field={len(need_field)}, need_quad={len(need_quad)}", flush=True)

    f_pt = os.path.join(OUT_DIR, "field_net_v2.pt")
    c_pt = os.path.join(OUT_DIR, "corner_refine_v7.pt")
    c_js = os.path.join(OUT_DIR, "corner_refine_v7.json")
    ensure_file(f_pt, FIELD_DRIVE_ID)
    ensure_file(c_pt, CORNER_PT_ID)
    ensure_file(c_js, CORNER_JSON_ID)

    field_net = torch.jit.load(f_pt, map_location=DEVICE).eval()
    corner_net = torch.jit.load(c_pt, map_location=DEVICE).eval()
    corner_meta = json.load(open(c_js, encoding="utf-8"))

    # 1. Field predictions
    f_rids = [x["id"] for x in need_field]
    print("[T-043] Downloading rect images...", flush=True)
    rect_imgs = fetch_zip_images(f_rids, kind="rect", chunk=80)
    print(f"[T-043] Downloaded {len(rect_imgs)}/{len(f_rids)} rect images", flush=True)

    field_preds = {}
    sheet_field_items = []
    for i, rid in enumerate(f_rids):
        im = rect_imgs.get(rid)
        if im is None:
            continue
        res = run_field_net(field_net, im)
        field_preds[rid] = res
        if len(sheet_field_items) < 30 and (i % max(1, len(f_rids) // 30) == 0):
            sheet_field_items.append((rid, im, res))

    with open(os.path.join(OUT_DIR, "t043_field_net_gold_preds.json"), "w", encoding="utf-8") as f:
        json.dump({"count": len(field_preds), "preds": field_preds}, f, ensure_ascii=False)

    def _draw_field(item, cw, ch):
        rid, im, res = item
        pil = Image.fromarray(im[:, :, ::-1]).resize((cw, ch))
        dr = ImageDraw.Draw(pil)
        if res["has_border"] and res["box"]:
            x0, y0, x1, y1 = res["box"]
            dr.rectangle([x0 * cw, y0 * ch, x1 * cw, y1 * ch], outline=(0, 255, 128), width=3)
        dr.text((6, 6), f"{rid[:14]} p={res['prob']:.2f} s={res['smax_pct']:.1f}%", fill=(255, 255, 0))
        return pil

    if sheet_field_items:
        make_sheet(sheet_field_items, _draw_field, os.path.join(OUT_DIR, "t043_field_sheet.jpg"), cols=6, rows=5)

    # 2. Corner v7 predictions
    q_rids = [x["id"] for x in need_quad]
    aq_map = {x["id"]: x.get("auto_quad") for x in need_quad}
    print("[T-043] Downloading raw images for corners...", flush=True)
    raw_imgs = fetch_zip_images(q_rids, kind="raw", chunk=60)
    print(f"[T-043] Downloaded {len(raw_imgs)}/{len(q_rids)} raw images", flush=True)

    corner_preds = {}
    sheet_corner_items = []
    for i, rid in enumerate(q_rids):
        im = raw_imgs.get(rid)
        if im is None:
            continue
        q, spread = run_corner_tta(corner_net, corner_meta, im, aq_map.get(rid))
        corner_preds[rid] = {"quad": q, "smax_pct": spread}
        if len(sheet_corner_items) < 24 and (i % max(1, len(q_rids) // 24) == 0):
            sheet_corner_items.append((rid, im, q, spread))

    with open(os.path.join(OUT_DIR, "t043_corner_v7_gold_preds.json"), "w", encoding="utf-8") as f:
        json.dump({"count": len(corner_preds), "preds": corner_preds}, f, ensure_ascii=False)

    def _draw_corner(item, cw, ch):
        rid, im, q, spread = item
        pil = Image.fromarray(im[:, :, ::-1]).resize((cw, ch))
        dr = ImageDraw.Draw(pil)
        pts = [(x * cw, y * ch) for x, y in q]
        dr.polygon(pts, outline=(0, 220, 255), width=3)
        for px, py in pts:
            dr.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 80, 80))
        dr.text((6, 6), f"{rid[:14]} s={spread:.2f}%", fill=(255, 255, 0))
        return pil

    if sheet_corner_items:
        make_sheet(sheet_corner_items, _draw_corner, os.path.join(OUT_DIR, "t043_corner_sheet.jpg"), cols=6, rows=4)

    print(f"[T-043] Done in {time.time() - t0:.1f}s: field={len(field_preds)}, corners={len(corner_preds)}", flush=True)


if __name__ == "__main__":
    main()
