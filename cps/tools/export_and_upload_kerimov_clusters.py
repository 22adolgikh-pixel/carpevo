# export_and_upload_kerimov_clusters.py — Упаковка 1 258 находок Л. Керимова (134 схемы) в формат /api/open/cluster_upload
# с переводом координат rect -> raw_box через layout.quad и отправкой с append=true через CPS_UP_KEY.
import io
import json
import os
import urllib.parse
import urllib.request
import zipfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENV_PATH = os.path.join(ROOT, ".env")
OUT_DIR = os.path.join(ROOT, "eval_out")
BASE_URL = "https://studio.carpets.wiki"


def load_up_key():
    key = ""
    with open(ENV_PATH, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                if k.strip().replace("export ", "").strip() == "CPS_UP_KEY":
                    key = v.strip().strip("\"'")
    assert key, "нужен CPS_UP_KEY в .env"
    return key


UP_KEY = load_up_key()


def homography_4pt(src, dst):
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b.append(v)
    h = np.linalg.solve(np.array(A, np.float64), np.array(b, np.float64))
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], np.float64)


def rect_to_raw_box(box_xywh, quad):
    U = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    H = homography_4pt(U, quad)
    x, y, w, h = box_xywh
    pts = np.array([[x, y, 1], [x + w, y, 1], [x + w, y + h, 1], [x, y + h, 1]], np.float64).T
    t = H @ pts
    t = t[:2] / np.clip(t[2:3], 1e-9, None)
    x0, y0 = float(np.clip(t[0].min(), 0, 1)), float(np.clip(t[1].min(), 0, 1))
    x1, y1 = float(np.clip(t[0].max(), 0, 1)), float(np.clip(t[1].max(), 0, 1))
    return [round(x0, 5), round(y0, 5), round(max(0.005, x1 - x0), 5), round(max(0.005, y1 - y0), 5)]


def main():
    kb = json.load(open(os.path.join(OUT_DIR, "kerimov_batch_results.json"), encoding="utf-8"))
    hits = [r for r in kb.get("results") or [] if r.get("found") and r.get("boxes")]

    # Загружаем layout.quad из cards.zip?live=1
    url = f"{BASE_URL}/api/open/cards.zip?live=1&key={urllib.parse.quote(UP_KEY)}"
    cz = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url, timeout=180).read()))
    quads = {}
    for nm in cz.namelist():
        if nm.startswith("rugs/") and nm.endswith(".json"):
            c = json.loads(cz.read(nm))
            rid = c.get("id") or nm[5:-5]
            q = (c.get("layout") or {}).get("quad")
            if q and len(q) == 4:
                quads[rid] = q

    by_code = {}
    for r in hits:
        rid = r["rid"]
        quad = quads.get(rid)
        if not quad:
            continue
        code = r["code"]
        conf = round(float(r.get("confidence") or 0.0), 3)
        for bx in r["boxes"]:
            ymin, xmin, ymax, xmax = bx
            if xmax <= xmin or ymax <= ymin:
                continue
            r_xywh = [xmin / 1000.0, ymin / 1000.0, (xmax - xmin) / 1000.0, (ymax - ymin) / 1000.0]
            raw_box = rect_to_raw_box(r_xywh, quad)
            by_code.setdefault(code, []).append({"rid": rid, "box": raw_box, "s": conf})

    clusters = []
    for code, items in sorted(by_code.items()):
        items.sort(key=lambda x: -x["s"])
        # Берём до 16 лучших в reps и до 40 в more (убирая слишком близкие дубли с одного ковра в reps)
        reps, more = [], []
        per_rug = {}
        for it in items:
            cnt = per_rug.get(it["rid"], 0)
            if len(reps) < 16 and cnt < 2:
                reps.append(it)
                per_rug[it["rid"]] = cnt + 1
            elif len(more) < 80:
                more.append({"rid": it["rid"], "box": it["box"]})
        if reps:
            clusters.append({
                "id": f"ker_{code}",
                "n": len(items),
                "rugs": len({it["rid"] for it in items}),
                "reps": reps,
                "more": more,
            })

    pack = {"append": True, "params": {"src": "kerimov_batch_gemini_3_7"}, "clusters": clusters}
    out_path = os.path.join(OUT_DIR, "kerimov_clusters_pack.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(pack, f, ensure_ascii=False)
    print(f"Упаковано кластеров Керимова: {len(clusters)} ({sum(c['n'] for c in clusters)} боксов) -> {out_path}")

    up_url = f"{BASE_URL}/api/open/cluster_upload?key={urllib.parse.quote(UP_KEY)}"
    req = urllib.request.Request(
        up_url,
        data=json.dumps(pack, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        resp = json.loads(r.read().decode("utf-8"))
    print("Ответ сервера /api/open/cluster_upload:", resp)


if __name__ == "__main__":
    main()
