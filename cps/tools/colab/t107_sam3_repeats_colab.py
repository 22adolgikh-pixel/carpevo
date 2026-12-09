# t107_sam3_repeats_colab.py — T-107 (H3): SAM 3 по визуальному образцу ищет все повторы элемента на ковре (задача Т1 бенчмарка T-104).
#
# Что делает:
#   1. Берёт эталон Т1 из cps/tools/bench/gold.json (ветка exp/latif-bench): для каждой группы — первая подтверждённая рамка (образец)
#      и все подтверждённые рамки группы (эталон). Картинки — /api/open/file/raw/{rid}.jpg (ключ-наблюдатель).
#   2. SAM 3 (transformers: Sam3Model, подсказка — рамка-образец, input_boxes_labels=1) → все найденные экземпляры с баллами.
#   3. Порог балла подбирается на dev (максимум F1), затем один раз применяется к test. Ничего не меняется на сервере.
#   4. Итог: preds/sam3_t1.jsonl (формат score.py), таблица Т1 с 95 % CI и парное сравнение с историческим Latif (preds/latif_hist.jsonl).
#
# Запуск (Colab, T4):
#   !pip -q install -U "transformers>=4.57" accelerate
#   !rm -rf /content/carpevo && git clone --depth 1 -b exp/latif-bench https://github.com/22adolgikh-pixel/carpevo.git /content/carpevo
#   %env CPS_KEY=<ключ из студии: «Люди» → «ключ»>
#   %env HF_TOKEN=<токен Hugging Face; доступ к facebook/sam3 запрашивается на странице модели>
#   %cd /content/carpevo
#   %run cps/tools/colab/t107_sam3_repeats_colab.py
# Настройки (env): S3_MODEL=facebook/sam3 · S3_MAXSIDE=2048 (уменьшение фото перед моделью)
# Образец сам себя не засчитывает: score.py выбрасывает находки с IoU ≥ 0,5 к образцу.
import os, io, json, time, urllib.request, urllib.parse, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.getcwd())
from cps.tools.bench import score as S

URL = os.environ.get("CPS_URL", "https://studio.carpets.wiki").rstrip("/")
KEY = os.environ.get("CPS_KEY", "").strip()
if "key=" in KEY: KEY = urllib.parse.parse_qs(urllib.parse.urlparse(KEY).query).get("key", [""])[0] or KEY.split("key=")[-1]
assert KEY, "задайте ключ: %env CPS_KEY=…"
MODEL = os.environ.get("S3_MODEL", "facebook/sam3"); MAXSIDE = int(os.environ.get("S3_MAXSIDE", "2048"))
OUT = "/content/drive/MyDrive/cps_t107" if os.path.isdir("/content/drive/MyDrive") else "/content/t107"
CACHE = os.path.join(OUT, "img"); os.makedirs(CACHE, exist_ok=True); T0 = time.time()
def log(*a): print("[%5.0fs]" % (time.time() - T0), *a, flush=True)

gold = json.load(open("cps/tools/bench/gold.json", encoding="utf-8"))
rows = gold["T1"]; log("групп Т1:", sum(r["split"] == "test" for r in rows), "test,", sum(r["split"] == "dev" for r in rows), "dev")

def img(rid):
    p = os.path.join(CACHE, rid + ".jpg")
    if not os.path.exists(p):
        u = URL + "/api/open/file/raw/" + urllib.parse.quote(rid) + ".jpg?key=" + urllib.parse.quote(KEY)
        with urllib.request.urlopen(u, timeout=300) as r: open(p, "wb").write(r.read())
    im = Image.open(p).convert("RGB"); k = MAXSIDE / max(im.size)
    return im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS) if k < 1 else im

import torch
from transformers import Sam3Model, Sam3Processor
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = Sam3Model.from_pretrained(MODEL, token=os.environ.get("HF_TOKEN")).to(dev).eval()
proc = Sam3Processor.from_pretrained(MODEL, token=os.environ.get("HF_TOKEN"))
log("SAM 3:", MODEL, dev)

def detect(im, ex):
    W, H = im.size; x, y, w, h = ex
    box = [x * W, y * H, (x + w) * W, (y + h) * H]
    inp = proc(images=im, input_boxes=[[box]], input_boxes_labels=[[1]], return_tensors="pt").to(dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):  # у T4 нет bf16
        out = model(**inp)
    res = proc.post_process_instance_segmentation(out, threshold=0.05, mask_threshold=0.5,
                                                  target_sizes=inp.get("original_sizes").tolist())[0]
    dets = []
    boxes = res.get("boxes")
    if boxes is None:  # на случай другой версии transformers: рамки по маскам
        ms = res["masks"].cpu().numpy() > 0
        boxes = torch.tensor([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1] for m in ms for ys, xs in [np.nonzero(m)] if len(xs)])
    for b, s in zip(boxes.float().cpu().numpy(), res["scores"].float().cpu().numpy()):
        x1, y1, x2, y2 = b
        dets.append(([float(x1 / W), float(y1 / H), float((x2 - x1) / W), float((y2 - y1) / H)], float(s)))
    return dets

RAW = os.path.join(OUT, "sam3_raw.jsonl")
done = {}
if os.path.exists(RAW):
    for l in open(RAW): d = json.loads(l); done[(d["rid"], d["group"])] = d
with open(RAW, "a") as w:
    for i, g in enumerate(rows):
        k = (g["rid"], g["group"])
        if k in done: continue
        try:
            dets = detect(img(g["rid"]), g["exemplar"])
        except Exception as e:
            log("  ошибка", g["rid"], str(e)[:120]); dets = []
        d = {"rid": g["rid"], "group": g["group"], "split": g["split"], "dets": dets}
        done[k] = d; w.write(json.dumps(d) + "\n"); w.flush()
        if i % 10 == 0: log(f"  {i + 1}/{len(rows)}  находок {len(dets)}")

def preds_at(thr):
    return [{"task": "T1", "rid": d["rid"], "group": d["group"], "boxes": [b for b, s in d["dets"] if s >= thr]} for d in done.values()]

grid = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7]
dev_rows = [g for g in rows if g["split"] == "dev"]
best = max(grid, key=lambda t: S.aggregate("T1", S.per_example("T1", dev_rows, preds_at(t)))["f1"])
log("порог по dev:", best, S.aggregate("T1", S.per_example("T1", dev_rows, preds_at(best))))

os.makedirs("cps/tools/bench/preds", exist_ok=True)
P = "cps/tools/bench/preds/sam3_t1.jsonl"
with open(P, "w") as w:
    for p in preds_at(best): w.write(json.dumps(p) + "\n")
res = S.score(gold, {"T1": preds_at(best)}, "test", ["T1"])["T1"]
log("TEST Т1 SAM 3:", {m: round(v, 3) for m, v in res["point"].items()}, "CI", {m: tuple(round(x, 3) for x in c) for m, c in res["ci95"].items()})
H = S.load_preds("cps/tools/bench/preds/latif_hist.jsonl") if os.path.exists("cps/tools/bench/preds/latif_hist.jsonl") else {}
if "T1" in H:
    test_rows = [g for g in rows if g["split"] == "test"]
    a, b = S.per_example("T1", test_rows, preds_at(best)), S.per_example("T1", test_rows, H["T1"])
    log("Latif (история):", {m: round(v, 3) for m, v in S.aggregate("T1", b).items()})
    for m in ("f1", "recall", "precision"):
        log(f"  p(SAM 3 не лучше Latif по {m}) = {S.paired_p('T1', a, b, m):.3f}")
json.dump({"threshold": best, "test": res, "model": MODEL, "t": time.time()}, open(os.path.join(OUT, "t107_result.json"), "w"), indent=1)
log("готово:", P, "— закоммитить preds и результат в exp/latif-bench, итог — в REPORT.md")
