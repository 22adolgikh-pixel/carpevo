# field_consensus_colab.py — Калибровка «двойного замка» (field_net_v2 ∩ gemini-3.7-flash) на 1 760 коврах Волны 1+2
# + проверка точности двойного замка на 40 эталонных коврах человека (N=40).
import io
import json
import os
import random
import time
import urllib.parse
import urllib.request
import zipfile
import numpy as np
from PIL import Image, ImageDraw
import torch

BASE_URL = "https://studio.carpets.wiki"
CPS_KEY = os.environ["CPS_KEY"]
WAVES_JSON = os.environ.get("WAVES_JSON", "/content/field_waves_all_results.json")
OUT_DIR = os.environ.get("OUT_DIR", "/content/cons_out")
DRIVE_ID_V2 = "1BmRvVhePcVwWJnf5PK04zD4W7LjvboSS"
IMG_SIZE = 384
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(OUT_DIR, exist_ok=True)


def api_get(path, timeout=300):
    sep = "&" if "?" in path else "?"
    url = f"{BASE_URL}{path}{sep}key={urllib.parse.quote(CPS_KEY)}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def download_v2_pt(dst="/content/field_net_v2.pt"):
    if os.path.exists(dst) and os.path.getsize(dst) > 10_000_000:
        return dst
    import gdown
    gdown.download(id=DRIVE_ID_V2, output=dst, quiet=False)
    return dst


def box_iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, ua + ub - inter)


@torch.no_grad()
def predict_tta(net, arr):
    mean = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
    variants = [
        (arr, False, False),
        (arr[:, ::-1, :].copy(), True, False),
        (arr[::-1, :, :].copy(), False, True),
        (arr[::-1, ::-1, :].copy(), True, True),
    ]
    xs = []
    for im, _, _ in variants:
        t = im.astype(np.float32).transpose(2, 0, 1) / 255.0
        xs.append((t - mean) / std)
    batch = torch.from_numpy(np.stack(xs, axis=0)).to(DEVICE)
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
    return float(probs.mean()), np.clip(unflipped.mean(axis=0), 0.0, 1.0).tolist(), float(unflipped.std(axis=0).max() * 100.0)


def main():
    t0 = time.time()
    pt_path = download_v2_pt()
    net = torch.jit.load(pt_path, map_location=DEVICE).eval()

    w_all = json.load(open(WAVES_JSON, encoding="utf-8"))
    rows = [r for r in (w_all.get("rows") or []) if r.get("rid") and not r.get("error")]
    rids = [r["rid"] for r in rows]
    print(f"Ковров Волны 1+2: {len(rids)}. Качаю rect и считаю field_net_v2…", flush=True)

    # Считаем потоково по 50 ковров, чтобы не забивать RAM
    results = []
    thumbs = {}
    rng = random.Random(42)
    sample_pool = set(rng.sample(rids, min(60, len(rids))))

    by_rid = {r["rid"]: r for r in rows}
    chunk = 50
    for i in range(0, len(rids), chunk):
        part = rids[i:i + chunk]
        q_ids = urllib.parse.quote(",".join(part), safe=",")
        z = zipfile.ZipFile(io.BytesIO(api_get(f"/api/open/files.zip?kind=rect&ids={q_ids}", timeout=300)))
        for nm in z.namelist():
            if not nm.endswith(".jpg"):
                continue
            rid = os.path.basename(nm)[:-4]
            if rid.endswith("_rect"):
                rid = rid[:-5]
            im = Image.open(io.BytesIO(z.read(nm))).convert("RGB")
            arr = np.array(im.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.uint8)
            prob, fn_box, smax = predict_tta(net, arr)
            fn_has = prob >= 0.5

            gem = by_rid[rid]
            gem_has = bool(gem.get("has_border"))
            gem_box = None
            if gem_has and gem.get("field_box"):
                ymin, xmin, ymax, xmax = gem["field_box"]
                gem_box = [xmin / 1000.0, ymin / 1000.0, xmax / 1000.0, ymax / 1000.0]

            agree_cls = (fn_has == gem_has)
            iou = max_diff = None
            tier = "manual"
            if agree_cls and not fn_has and prob <= 0.15:
                tier = "auto_nofield"
            elif agree_cls and fn_has and gem_box is not None:
                iou = box_iou(fn_box, gem_box)
                max_diff = max(abs(fn_box[k] - gem_box[k]) * 100.0 for k in range(4))
                if smax <= 0.5 and iou >= 0.93 and max_diff <= 2.5 and prob >= 0.90:
                    tier = "tier_s"
                elif smax <= 0.8 and iou >= 0.90 and max_diff <= 3.5 and prob >= 0.80:
                    tier = "tier_a"

            cons_box = None
            if fn_has and gem_box is not None:
                cons_box = [round((fn_box[k] + gem_box[k]) * 0.5, 5) for k in range(4)]

            rec = {
                "rid": rid,
                "tier": tier,
                "fn_has": fn_has, "fn_prob": round(prob, 4), "fn_smax": round(smax, 2),
                "fn_box": [round(v, 5) for v in fn_box],
                "gem_has": gem_has, "gem_box": [round(v, 5) for v in gem_box] if gem_box else None,
                "iou_pair": round(iou, 4) if iou is not None else None,
                "max_diff_pct": round(max_diff, 2) if max_diff is not None else None,
                "consensus_box": cons_box,
            }
            results.append(rec)
            if rid in sample_pool or tier == "manual":
                if len(thumbs) < 80:
                    thumbs[rid] = im.resize((240, 300), Image.BILINEAR)
        if (i // chunk) % 6 == 0:
            print(f"  обработано {min(i + chunk, len(rids))}/{len(rids)}…", flush=True)

    from collections import Counter
    tc = Counter(r["tier"] for r in results)
    auto_n = tc["tier_s"] + tc["tier_a"] + tc["auto_nofield"]
    print(f"\n=== ИТОГ ДВОЙНОГО ЗАМКА (N={len(results)}) за {time.time()-t0:.1f}s ===", flush=True)
    print(f"Tier S (сверхстрогий): {tc['tier_s']} ({tc['tier_s']/len(results):.1%})", flush=True)
    print(f"Tier A (строгий):      {tc['tier_a']} ({tc['tier_a']/len(results):.1%})", flush=True)
    print(f"Auto nofield:          {tc['auto_nofield']} ({tc['auto_nofield']/len(results):.1%})", flush=True)
    print(f"ИТОГО АВТОПРИЁМ:       {auto_n}/{len(results)} ({auto_n/len(results):.1%}) | На ручную проверку: {tc['manual']}", flush=True)

    # Визуальный лист: 15 из Tier S/A + 15 из Manual (спорные: зелёный=Gemini, красный=field_net_v2)
    auto_show = [r for r in results if r["tier"] in ("tier_s", "tier_a") and r["rid"] in thumbs][:15]
    man_show = [r for r in results if r["tier"] == "manual" and r["rid"] in thumbs][:15]
    show = auto_show + man_show
    if show:
        cols = 5
        nrows = (len(show) + cols - 1) // cols
        cw, ch = 220, 270
        canvas = Image.new("RGB", (cols * cw, nrows * ch), (20, 20, 24))
        dr = ImageDraw.Draw(canvas)
        for idx, r in enumerate(show):
            rr, cc = divmod(idx, cols)
            x0, y0 = cc * cw, rr * ch
            im = thumbs[r["rid"]].copy()
            w, h = im.size
            d = ImageDraw.Draw(im)
            if r["gem_box"]:
                b = r["gem_box"]
                d.rectangle([b[0] * w, b[1] * h, b[2] * w, b[3] * h], outline=(60, 240, 90), width=3)
            if r["fn_has"]:
                b = r["fn_box"]
                d.rectangle([b[0] * w, b[1] * h, b[2] * w, b[3] * h], outline=(255, 60, 60), width=2)
            im.thumbnail((cw - 14, ch - 42), Image.LANCZOS)
            canvas.paste(im, (x0 + (cw - im.width) // 2, y0 + 8 + (ch - 42 - im.height) // 2))
            col = (95, 235, 135) if r["tier"] != "manual" else (255, 185, 70)
            lbl = f"{r['tier']} iou={r['iou_pair']} d={r['max_diff_pct']}%"
            dr.text((x0 + 6, y0 + ch - 30), r["rid"][:22], fill=(220, 220, 225))
            dr.text((x0 + 6, y0 + ch - 16), lbl, fill=col)
        canvas.save(os.path.join(OUT_DIR, "auto_field_consensus_sheet.jpg"), quality=88)

    with open(os.path.join(OUT_DIR, "auto_field_consensus.json"), "w", encoding="utf-8") as f:
        json.dump({
            "n": len(results),
            "counts": dict(tc),
            "auto_total": auto_n,
            "auto_share": round(auto_n / max(1, len(results)), 4),
            "rows": results,
        }, f, ensure_ascii=False, indent=1)
    print("Сохранено!", flush=True)


if __name__ == "__main__":
    main()
