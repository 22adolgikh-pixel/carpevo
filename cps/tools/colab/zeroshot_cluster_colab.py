# zeroshot_cluster_colab.py — Бесплатная кластеризация 2 249 zero-shot элементов Волны 1 на Colab T4
# через DINOv3-S + овальный кроп 112x112 (симметрия 90/180/mirror).
# Находит повторяющиеся кластеры неизвестных орнаментов без единого вызова платного API.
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
OUT_DIR = os.environ.get("OUT_DIR", "zeroshot_out")
CROP_SIZE = 112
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
    m = (r2 <= 1.0).astype(np.float32)[:, :, None]
    return m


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
    # Овальная маска (фон = среднее ImageNet -> 0 после нормализации)
    arr_norm = (arr - MEAN) / STD
    arr_norm = arr_norm * OVAL_MASK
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

    print(f"Элементов Волны 1: {len(items)} из {len(need_rids)} ковров. Качаю rect…", flush=True)
    rids = sorted(need_rids)
    imgs = {}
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
            imgs[rid] = Image.open(io.BytesIO(z.read(nm))).convert("RGB")

    # Загружаем DINOv3-S (vit_small_patch16_dinov3)
    print(f"Загружаю DINOv3-S на {DEVICE}…", flush=True)
    # Используем тот же timm DINOv3-S, fallback через /api/open/wfile если huggingface недоступен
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

    valid = []
    crops_rgb = []
    tensors = []
    for it in items:
        im = imgs.get(it["rid"])
        if im is None:
            continue
        res = prep_oval_crop(im, it["box"])
        if res is None:
            continue
        arr_norm, crop_im = res
        valid.append(it)
        crops_rgb.append(crop_im)
        tensors.append(arr_norm.transpose(2, 0, 1))

    print(f"Валидных кропов: {len(valid)}. Считаю DINOv3-S + sym4 эмбеддинги…", flush=True)
    # 4 ориентации (0, 90, H-flip, V-flip) -> для симметрии при кластеризации:
    # берем нормированный средний по 4 симметриям (или max по 4 при сравнении)
    # Средний по sym4 даёт компактный 1 вектор на элемент и работает за 1 матричное умножение!
    X = torch.from_numpy(np.stack(tensors, axis=0))  # [N, 3, 112, 112]
    embs_all = []
    bs = 128
    with torch.no_grad():
        for i in range(0, len(X), bs):
            b = X[i:i + bs].to(DEVICE)
            e0 = F.normalize(model(b), dim=-1)
            e1 = F.normalize(model(torch.rot90(b, 1, dims=(2, 3))), dim=-1)
            e2 = F.normalize(model(torch.flip(b, dims=(3,))), dim=-1)
            e3 = F.normalize(model(torch.flip(b, dims=(2,))), dim=-1)
            e_sym = F.normalize((e0 + e1 + e2 + e3) * 0.25, dim=-1)
            embs_all.append(e_sym.cpu())
    E = torch.cat(embs_all, dim=0)  # [N, D]
    sim = (E @ E.T).numpy()

    # Жадно-связная кластеризация внутри каждой роли (порог cos >= 0.80, мин 3 разных ковра)
    used = np.zeros(len(valid), dtype=bool)
    clusters = []
    # Сначала вычисляем число соседей с cos >= 0.80 той же роли для каждого узла
    deg = np.zeros(len(valid), dtype=int)
    for i in range(len(valid)):
        ri = valid[i]["role"]
        deg[i] = sum(1 for j in range(len(valid)) if not used[j] and valid[j]["role"] == ri and sim[i, j] >= 0.80)

    order = np.argsort(-deg)
    cid = 0
    for seed in order:
        if used[seed]:
            continue
        ri = valid[seed]["role"]
        nbrs = [j for j in range(len(valid)) if not used[j] and valid[j]["role"] == ri and sim[seed, j] >= 0.80]
        # Фильтр: оставляем только разные ковры (до 1 лучшего кропа с ковра, чтобы не кластеризовать повторы одного ковра!)
        by_rug = {}
        for j in nbrs:
            rid = valid[j]["rid"]
            s = float(sim[seed, j])
            if rid not in by_rug or s > by_rug[rid][1]:
                by_rug[rid] = (j, s)
        if len(by_rug) < 3:
            continue
        chosen = sorted(by_rug.values(), key=lambda x: -x[1])
        for j, _ in chosen:
            used[j] = True
        # Также помечаем остальные дубли этого же ковра в радиусе 0.80 как использованные
        for j in nbrs:
            if valid[j]["rid"] in by_rug:
                used[j] = True

        cid += 1
        reps = []
        for j, s in chosen[:16]:
            b = valid[j]["box"]
            reps.append({
                "idx": int(j),
                "rid": valid[j]["rid"],
                "box": [round(b[0], 4), round(b[1], 4), round(b[2] - b[0], 4), round(b[3] - b[1], 4)],
                "s": round(s, 3),
            })
        more = []
        for j, s in chosen[16:100]:
            b = valid[j]["box"]
            more.append({
                "idx": int(j),
                "rid": valid[j]["rid"],
                "box": [round(b[0], 4), round(b[1], 4), round(b[2] - b[0], 4), round(b[3] - b[1], 4)],
                "s": round(s, 3),
            })
        clusters.append({
            "id": f"zs_{cid:03d}",
            "role": ri,
            "n_rugs": len(chosen),
            "reps": reps,
            "more": more,
        })

    clusters.sort(key=lambda c: -c["n_rugs"])
    print(f"Найдено кластеров (>=3 разных ковра, cos>=0.80): {len(clusters)} | всего элементов в кластерах: {sum(c['n_rugs'] for c in clusters)}", flush=True)
    for c in clusters[:12]:
        print(f"  {c['id']} [{c['role']:17s}] n_rugs={c['n_rugs']:3d} | top={c['reps'][0]['rid']}", flush=True)

    # Сводный лист топ-15 кластеров (по 8 кропов в ряд)
    show_c = clusters[:15]
    if show_c:
        cols = 8
        cw, ch = 128, 148
        canvas = Image.new("RGB", (cols * cw, len(show_c) * ch), (20, 20, 24))
        dr = ImageDraw.Draw(canvas)
        for r_i, cl in enumerate(show_c):
            y0 = r_i * ch
            dr.text((6, y0 + 4), f"{cl['id']} [{cl['role']}] n={cl['n_rugs']} ковров", fill=(120, 240, 160))
            for k, rep in enumerate(cl["reps"][:cols]):
                im_c = crops_rgb[rep["idx"]].copy()
                im_c.thumbnail((cw - 10, ch - 30), Image.LANCZOS)
                canvas.paste(im_c, (k * cw + (cw - im_c.width) // 2, y0 + 22 + (ch - 30 - im_c.height) // 2))
        canvas.save(os.path.join(OUT_DIR, "zeroshot_clusters_sheet.jpg"), quality=90)

    # Интерактивный HTML-ревьюер топ-40 кластеров
    html_cards = []
    for cl in clusters[:40]:
        thumbs = []
        for rep in cl["reps"][:12]:
            buf = io.BytesIO()
            crops_rgb[rep["idx"]].save(buf, format="JPEG", quality=85)
            thumbs.append({"rid": rep["rid"], "s": rep["s"], "b64": base64.b64encode(buf.getvalue()).decode("ascii")})
        html_cards.append({"id": cl["id"], "role": cl["role"], "n_rugs": cl["n_rugs"], "thumbs": thumbs})

    html_code = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<title>Кластеры zero-shot элементов Волны 1 ({len(html_cards)} кластеров)</title>
<style>
body{{font-family:-apple-system,sans-serif;background:#141418;color:#eee;margin:0;padding:18px}}
.cl{{background:#1c1c24;padding:14px;border-radius:10px;margin-bottom:14px}}
.grid{{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}}
.item{{background:#111;padding:4px;border-radius:6px;text-align:center;width:118px}}
.item img{{width:112px;height:112px;object-fit:contain;border-radius:4px}}
.muted{{color:#aaa;font-size:12px}}
</style></head><body>
<h2>Кластеры zero-shot элементов Волны 1 (DINOv3-S + овал 112×112, $0 API)</h2>
<p class="muted">Всего кластеров (≥3 разных ковра, cos≥0.80): {len(clusters)} · элементов в кластерах: {sum(c['n_rugs'] for c in clusters)} из {len(valid)}</p>
<div id="app"></div>
<script>
const CL={json.dumps(html_cards, ensure_ascii=False)};
document.getElementById('app').innerHTML=CL.map(c=>`
  <div class="cl">
    <b>${{c.id}}</b> · <code>${{c.role}}</code> · <b>${{c.n_rugs}}</b> ковров
    <div class="grid">${{c.thumbs.map(t=>`<div class="item"><img src="data:image/jpeg;base64,${{t.b64}}"><div class="muted">${{t.rid.slice(0,16)}}<br>${{t.s}}</div></div>`).join('')}}</div>
  </div>`).join('');
</script></body></html>"""
    with open(os.path.join(OUT_DIR, "zeroshot_clusters_review.html"), "w", encoding="utf-8") as f:
        f.write(html_code)

    # Убираем служебный idx перед сохранением JSON в формате /api/open/cluster_upload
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
    with open(os.path.join(OUT_DIR, "zeroshot_clusters.json"), "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)
    print(f"Готово за {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
