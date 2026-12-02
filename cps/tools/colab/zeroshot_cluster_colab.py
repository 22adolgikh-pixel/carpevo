# zeroshot_cluster_colab.py (v2) — Чистая кластеризация 2 145 zero-shot элементов Волны 1 на Colab T4
# через DINOv3-S + овал 112x112 БЕЗ размывающего sym4-усреднения (точное сравнение по e0 / max sym4).
# Цель v2: вместо гигантских ролевых куч (300-440 шт) получить компактные чистые кластеры (3-30 ковров одного узора)
# в формате /api/open/cluster_upload.
import base64
import io
import json
import os
import time
import urllib.parse
import urllib.request
import zipfile
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
import timm

BASE_URL = "https://studio.carpets.wiki"
CPS_KEY = os.environ["CPS_KEY"]
WAVE1_JSON = os.environ.get("WAVE1_JSON", "field_wave1_results.json")
OUT_DIR = os.environ.get("OUT_DIR", "zeroshot_out_v2")
CROP_SIZE = 112
SIM_THR = float(os.environ.get("ZS_THR", "0.80"))
MAX_CL_RUGS = int(os.environ.get("ZS_MAX_RUGS", "32"))
os.makedirs(OUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def api_get(path, timeout=300):
    sep = "&" if "?" in path else "?"
    url = f"{BASE_URL}{path}{sep}key={urllib.parse.quote(CPS_KEY)}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def make_oval_mask(sz=112):
    yy, xx = np.mgrid[0:sz, 0:sz]
    cx = (sz - 1) / 2.0
    r2 = ((xx - cx) / (sz * 0.48)) ** 2 + ((yy - cx) / (sz * 0.48)) ** 2
    return (r2 <= 1.0).astype(np.float32)[:, :, None]


OVAL_MASK = make_oval_mask(CROP_SIZE)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def prep_oval_crop(im, box_xyxy):
    w, h = im.size
    x0, y0, x1, y1 = box_xyxy
    px0 = max(0, int(round(x0 * w)))
    py0 = max(0, int(round(y0 * h)))
    px1 = min(w, int(round(x1 * w)))
    py1 = min(h, int(round(y1 * h)))
    if px1 - px0 < 12 or py1 - py0 < 12:
        return None
    crop = im.crop((px0, py0, px1, py1)).resize((CROP_SIZE, CROP_SIZE), Image.BILINEAR)
    arr = np.array(crop, dtype=np.float32) / 255.0
    arr_norm = ((arr - MEAN) / STD) * OVAL_MASK
    return arr_norm, crop


def main():
    t0 = time.time()
    w1 = json.load(open(WAVE1_JSON, encoding="utf-8"))
    items = []
    need_rids = set()
    for row in w1.get("rows") or []:
        rid = row.get("rid")
        if not rid or row.get("error"):
            continue
        for el in row.get("key_elements") or []:
            bx = el.get("box_2d")
            role = el.get("role") or "field_motif"
            if not isinstance(bx, list) or len(bx) != 4:
                continue
            ymin, xmin, ymax, xmax = bx
            if xmax <= xmin or ymax <= ymin:
                continue
            x0, y0, x1, y1 = xmin / 1000.0, ymin / 1000.0, xmax / 1000.0, ymax / 1000.0
            if (x1 - x0) < 0.03 or (y1 - y0) < 0.03 or (x1 - x0) > 0.90 or (y1 - y0) > 0.90:
                continue
            items.append({"rid": rid, "role": role, "box": [x0, y0, x1, y1]})
            need_rids.add(rid)

    print(f"Элементов: {len(items)} из {len(need_rids)} ковров. Качаю rect и сразу режу кропы 112x112…", flush=True)
    by_rid = {}
    for it in items:
        by_rid.setdefault(it["rid"], []).append(it)
    rids = sorted(need_rids)
    valid, crops_rgb, tensors = [], [], []
    os.makedirs("/tmp/rect_cache", exist_ok=True)
    chunk = 100
    for i in range(0, len(rids), chunk):
        part = rids[i:i + chunk]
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
            # Кэшируем 384x384 на диск для последующего обучения field_net_v2
            c_path = f"/tmp/rect_cache/{rid}.jpg"
            if not os.path.exists(c_path):
                im.resize((384, 384), Image.BILINEAR).save(c_path, quality=90)
            for it in by_rid.get(rid) or []:
                res = prep_oval_crop(im, it["box"])
                if res is None:
                    continue
                arr_norm, crop_im = res
                valid.append(it)
                crops_rgb.append(crop_im)
                tensors.append(arr_norm.transpose(2, 0, 1))
        if (i // chunk) % 4 == 0:
            print(f"  обработано {min(i + chunk, len(rids))}/{len(rids)} ковров ({len(valid)} кропов)…", flush=True)

    print(f"Загружаю DINOv3-S на {DEVICE}…", flush=True)
    try:
        model = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0, img_size=CROP_SIZE).to(DEVICE).eval()
    except Exception:
        wf = "/tmp/dinov3_s.safetensors"
        if not os.path.exists(wf):
            open(wf, "wb").write(api_get("/api/open/wfile/dinov3_s", timeout=300))
        model = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=False, num_classes=0, img_size=CROP_SIZE)
        from safetensors.torch import load_file
        model.load_state_dict(load_file(wf), strict=False)
        model = model.to(DEVICE).eval()

    print(f"Валидных кропов: {len(valid)}. Считаю неразмытые DINOv3-S эмбеддинги (4 ориентации, max)…", flush=True)
    X = torch.from_numpy(np.stack(tensors, axis=0))
    E0, E1, E2, E3 = [], [], [], []
    bs = 128
    with torch.no_grad():
        for i in range(0, len(X), bs):
            b = X[i:i + bs].to(DEVICE)
            E0.append(F.normalize(model(b), dim=-1))
            E1.append(F.normalize(model(torch.rot90(b, 1, dims=(2, 3))), dim=-1))
            E2.append(F.normalize(model(torch.flip(b, dims=(3,))), dim=-1))
            E3.append(F.normalize(model(torch.flip(b, dims=(2,))), dim=-1))
    e0 = torch.cat(E0, dim=0)
    e1 = torch.cat(E1, dim=0)
    e2 = torch.cat(E2, dim=0)
    e3 = torch.cat(E3, dim=0)

    # Попарная схожесть = max(cos(e0[i], e_v[j])) по 4 чётким ориентациям (БЕЗ размытия формы!)
    sim = torch.maximum(
        torch.maximum(e0 @ e0.T, e0 @ e1.T),
        torch.maximum(e0 @ e2.T, e0 @ e3.T),
    ).cpu().numpy()

    # Строгая кластеризация: сначала пробуем высокий порог (0.86 -> 0.82), чтобы вытащить плотные ядра без слипания
    used = np.zeros(len(valid), dtype=bool)
    clusters = []
    cid = 0
    for thr in (0.86, 0.83, SIM_THR):
        deg = np.zeros(len(valid), dtype=int)
        for i in range(len(valid)):
            if used[i]:
                continue
            ri = valid[i]["role"]
            deg[i] = sum(1 for j in range(len(valid)) if not used[j] and valid[j]["role"] == ri and sim[i, j] >= thr)
        for seed in np.argsort(-deg):
            if used[seed] or deg[seed] < 3:
                continue
            ri = valid[seed]["role"]
            nbrs = [j for j in range(len(valid)) if not used[j] and valid[j]["role"] == ri and sim[seed, j] >= thr]
            by_rug = {}
            for j in nbrs:
                rid = valid[j]["rid"]
                s = float(sim[seed, j])
                if rid not in by_rug or s > by_rug[rid][1]:
                    by_rug[rid] = (j, s)
            if len(by_rug) < 3:
                continue
            chosen = sorted(by_rug.values(), key=lambda x: -x[1])[:MAX_CL_RUGS]
            chosen_rids = {valid[j]["rid"] for j, _ in chosen}
            for j in nbrs:
                if valid[j]["rid"] in chosen_rids:
                    used[j] = True

            cid += 1
            reps = [{
                "idx": int(j),
                "rid": valid[j]["rid"],
                "box": [round(valid[j]["box"][0], 4), round(valid[j]["box"][1], 4),
                        round(valid[j]["box"][2] - valid[j]["box"][0], 4),
                        round(valid[j]["box"][3] - valid[j]["box"][1], 4)],
                "s": round(s, 3),
            } for j, s in chosen[:16]]
            more = [{
                "idx": int(j),
                "rid": valid[j]["rid"],
                "box": [round(valid[j]["box"][0], 4), round(valid[j]["box"][1], 4),
                        round(valid[j]["box"][2] - valid[j]["box"][0], 4),
                        round(valid[j]["box"][3] - valid[j]["box"][1], 4)],
                "s": round(s, 3),
            } for j, s in chosen[16:]]
            clusters.append({
                "id": f"zs2_{cid:03d}",
                "role": ri,
                "thr": thr,
                "n_rugs": len(chosen),
                "reps": reps,
                "more": more,
            })

    clusters.sort(key=lambda c: (-c["thr"], -c["n_rugs"]))
    print(f"v2 Кластеров (>=3 ковров, без sym4-размытия): {len(clusters)} | элементов: {sum(c['n_rugs'] for c in clusters)}", flush=True)
    for c in clusters[:18]:
        print(f"  {c['id']} [{c['role']:17s}] thr={c['thr']:.2f} n={c['n_rugs']:2d} | {c['reps'][0]['rid']}", flush=True)

    # Сводный лист топ-18 чистых кластеров
    show_c = clusters[:18]
    if show_c:
        cols = 8
        cw, ch = 128, 148
        canvas = Image.new("RGB", (cols * cw, len(show_c) * ch), (20, 20, 24))
        dr = ImageDraw.Draw(canvas)
        for r_i, cl in enumerate(show_c):
            y0 = r_i * ch
            dr.text((6, y0 + 4), f"{cl['id']} [{cl['role']}] thr={cl['thr']:.2f} n={cl['n_rugs']}", fill=(120, 240, 160))
            for k, rep in enumerate(cl["reps"][:cols]):
                im_c = crops_rgb[rep["idx"]].copy()
                im_c.thumbnail((cw - 10, ch - 30), Image.LANCZOS)
                canvas.paste(im_c, (k * cw + (cw - im_c.width) // 2, y0 + 22 + (ch - 30 - im_c.height) // 2))
        canvas.save(os.path.join(OUT_DIR, "zeroshot_clusters_v2_sheet.jpg"), quality=90)

    # Интерактивный HTML-ревьюер топ-60 кластеров
    html_cards = []
    for cl in clusters[:60]:
        thumbs = []
        for rep in cl["reps"][:12]:
            buf = io.BytesIO()
            crops_rgb[rep["idx"]].save(buf, format="JPEG", quality=85)
            thumbs.append({"rid": rep["rid"], "s": rep["s"], "b64": base64.b64encode(buf.getvalue()).decode("ascii")})
        html_cards.append({"id": cl["id"], "role": cl["role"], "thr": cl["thr"], "n_rugs": cl["n_rugs"], "thumbs": thumbs})

    html_code = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<title>Кластеры v2 zero-shot элементов ({len(html_cards)} кластеров)</title>
<style>
body{{font-family:-apple-system,sans-serif;background:#141418;color:#eee;margin:0;padding:18px}}
.cl{{background:#1c1c24;padding:14px;border-radius:10px;margin-bottom:14px}}
.grid{{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}}
.item{{background:#111;padding:4px;border-radius:6px;text-align:center;width:118px}}
.item img{{width:112px;height:112px;object-fit:contain;border-radius:4px}}
.muted{{color:#aaa;font-size:12px}}
</style></head><body>
<h2>Кластеры v2 (DINOv3-S + овал 112×112, max sym4 без размытия, $0 API)</h2>
<p class="muted">Всего кластеров: {len(clusters)} · элементов: {sum(c['n_rugs'] for c in clusters)} из {len(valid)}</p>
<div id="app"></div>
<script>
const CL={json.dumps(html_cards, ensure_ascii=False)};
document.getElementById('app').innerHTML=CL.map(c=>`
  <div class="cl">
    <b>${{c.id}}</b> · <code>${{c.role}}</code> · thr=${{c.thr}} · <b>${{c.n_rugs}}</b> ковров
    <div class="grid">${{c.thumbs.map(t=>`<div class="item"><img src="data:image/jpeg;base64,${{t.b64}}"><div class="muted">${{t.rid.slice(0,16)}}<br>${{t.s}}</div></div>`).join('')}}</div>
  </div>`).join('');
</script></body></html>"""
    with open(os.path.join(OUT_DIR, "zeroshot_clusters_v2_review.html"), "w", encoding="utf-8") as f:
        f.write(html_code)

    for cl in clusters:
        for arr in (cl["reps"], cl["more"]):
            for x in arr:
                x.pop("idx", None)

    out_json = {
        "n_elements": len(valid),
        "n_clusters": len(clusters),
        "n_clustered_elements": sum(c["n_rugs"] for c in clusters),
        "elapsed_sec": round(time.time() - t0, 1),
        "clusters": clusters,
    }
    with open(os.path.join(OUT_DIR, "zeroshot_clusters_v2.json"), "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)
    print(f"Готово за {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
