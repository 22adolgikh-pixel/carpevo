# t108_scheme_photo_bridge_colab.py — T-108 (H4) + лёгкая синтетика T-113: схемы Керимова как «учитель» для вырезок с фото (подход ArcAid).
#
# Вопрос: найдёт ли модель верную схему Керимова по вырезке элемента с фото? Сейчас схемы как образцы дают ~7 % верных первыми.
# Что делает:
#   1. Пары «вырезка с фото ↔ схема»: подтверждённые рамки с полем scheme (cps-data: data/rugs), рендер схемы из data/work/<id>.json
#      (тот же рендер, что на сервере: cps/scheme_dino.render). Ковры бенчмарка и их двойники (leak_exclude.json) — не в обучении.
#   2. Оценка: вырезки эталона Т2 (test) со схемой → поиск среди ВСЕХ схем (8 поворотов/отражений, берётся лучший) → top-1/top-3
#      по id схемы и по названию. База — замороженный DINOv3-S; затем дообучение последних блоков с контрастным лоссом фото↔схема.
#   3. SYNTH=1 добавляет к схеме «тканевые» искажения (шаг узла, палитра, размытие, шум, перспектива) — лёгкая версия T-113.
#   4. Итог: таблица до/после, cps/tools/bench/preds/t108_t2.jsonl (top-3 названий для score.py), веса в Drive.
#
# Запуск (Colab, T4, ~30–60 мин):
#   !pip -q install -U "timm>=1.0.20"
#   !rm -rf /content/carpevo && git clone --depth 1 -b exp/latif-bench https://github.com/22adolgikh-pixel/carpevo.git /content/carpevo
#   !git clone --depth 1 --filter=blob:none --sparse -b cps-data https://github.com/22adolgikh-pixel/carpevo.git /content/cd && cd /content/cd && git sparse-checkout set --no-cone '/data/rugs/*' '/data/work/*'
#   %env CPS_KEY=<ключ из студии>
#   %cd /content/carpevo
#   %run cps/tools/colab/t108_scheme_photo_bridge_colab.py
# Настройки (env): T108_MODEL=vit_small_patch16_dinov3.lvd1689m · T108_EPOCHS=15 · T108_UNFREEZE=2 (последних блоков) · SYNTH=1 · T108_MARGIN=0.15
import os, io, json, glob, time, random, urllib.request, urllib.parse, sys
import numpy as np, cv2

sys.path.insert(0, os.getcwd())
from cps import scheme_dino as SD
from cps import wool_synth as WS

URL = os.environ.get("CPS_URL", "https://studio.carpets.wiki").rstrip("/")
KEY = os.environ.get("CPS_KEY", "").strip()
if "key=" in KEY: KEY = urllib.parse.parse_qs(urllib.parse.urlparse(KEY).query).get("key", [""])[0] or KEY.split("key=")[-1]
assert KEY, "задайте ключ: %env CPS_KEY=…"
CD = os.environ.get("CPS_DATA", "/content/cd/data")
MODEL = os.environ.get("T108_MODEL", "vit_small_patch16_dinov3.lvd1689m"); EPOCHS = int(os.environ.get("T108_EPOCHS", "15"))
UNF = int(os.environ.get("T108_UNFREEZE", "2")); SYN = os.environ.get("SYNTH", "1") == "1"; MARGIN = float(os.environ.get("T108_MARGIN", "0.15"))
SYN_V3 = os.environ.get("SYNTH_V3", "1") == "1"; SYN_PER_EP = int(os.environ.get("T113_SYNTH_PER_EPOCH", "512"))
OUT = "/content/drive/MyDrive/cps_t108" if os.path.isdir("/content/drive/MyDrive") else "/content/t108"
CACHE = os.path.join(OUT, "img"); os.makedirs(CACHE, exist_ok=True); T0 = time.time()
random.seed(0); np.random.seed(0)
def log(*a): print("[%5.0fs]" % (time.time() - T0), *a, flush=True)

# ---------- схемы ----------
SCH, SNAME, SMAT, SPAL = {}, {}, {}, {}
for f in glob.glob(os.path.join(CD, "work", "*.json")):
    try: d = json.load(open(f, encoding="utf-8"))
    except Exception: continue
    m = d.get("matrix") or {}
    rows = m.get("rows") or []
    pal = d.get("palette") or []
    im = SD.render(rows, pal)
    if im is None: continue
    SCH[d["id"]] = im; SNAME[d["id"]] = ((d.get("meta") or {}).get("name_az") or "").strip().lower()
    SMAT[d["id"]] = WS.rows_to_matrix(rows); SPAL[d["id"]] = pal
log("схем:", len(SCH))

# ---------- пары ----------
leak = set(json.load(open("cps/tools/bench/leak_exclude.json"))["test_clusters"]) | set(json.load(open("cps/tools/bench/leak_exclude.json"))["dev_clusters"])
gold = json.load(open("cps/tools/bench/gold.json"))
test_keys = {(g["rid"], g["group"]) for g in gold["T2"] if g["split"] == "test"}
train, test = [], []
motif_of_scheme = {}
for f in glob.glob(os.path.join(CD, "rugs", "*.json")):
    c = json.load(open(f, encoding="utf-8"))
    for m in c.get("marks") or []:
        if m.get("status") != "confirmed" or not m.get("scheme") or m["scheme"] not in SCH: continue
        motif_of_scheme.setdefault(m["scheme"], {}).setdefault(m.get("motif") or "", 0)
        motif_of_scheme[m["scheme"]][m.get("motif") or ""] += 1
        it = {"rid": c["id"], "box": m["box"], "scheme": m["scheme"], "motif": m.get("motif") or "", "group": m.get("group"), "angle": m.get("angle") or 0, "flip": m.get("flip") or 0}
        if (c["id"], m.get("group")) in test_keys: test.append(it)
        elif c["id"] not in leak: train.append(it)
name_of = {s: max(v, key=v.get) if any(v) else SNAME.get(s, "") for s, v in motif_of_scheme.items()}
for s in SCH: name_of.setdefault(s, SNAME.get(s, ""))
# один пример на группу теста (первая рамка), как в Т2
seen = set(); test = [t for t in test if not ((t["rid"], t["group"]) in seen or seen.add((t["rid"], t["group"])))]
log("пар для обучения:", len(train), "· вырезок теста:", len(test), "· схем с фото-примерами:", len({t['scheme'] for t in train}))

def img(rid):
    p = os.path.join(CACHE, rid + ".jpg")
    if not os.path.exists(p):
        u = URL + "/api/open/file/raw/" + urllib.parse.quote(rid) + ".jpg?key=" + urllib.parse.quote(KEY)
        with urllib.request.urlopen(u, timeout=300) as r: open(p, "wb").write(r.read())
    return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)

_IM = {}
def crop(it, size=224):
    if it["rid"] not in _IM: _IM[it["rid"]] = img(it["rid"])
    a = _IM[it["rid"]]; H, W = a.shape[:2]; x, y, w, h = it["box"]
    x0, y0 = int(max(0, (x - MARGIN * w) * W)), int(max(0, (y - MARGIN * h) * H)); x1, y1 = int(min(W, (x + w * (1 + MARGIN)) * W)), int(min(H, (y + h * (1 + MARGIN)) * H))
    c = a[y0:max(y1, y0 + 2), x0:max(x1, x0 + 2)]; s = max(c.shape[:2]); can = np.full((s, s, 3), 255, np.uint8)
    can[(s - c.shape[0]) // 2:(s - c.shape[0]) // 2 + c.shape[0], (s - c.shape[1]) // 2:(s - c.shape[1]) // 2 + c.shape[1]] = c
    return cv2.resize(can, (size, size), interpolation=cv2.INTER_AREA)

log("режу вырезки…")
for lst in (train, test):
    ok = []
    for it in lst:
        try: it["crop"] = crop(it); ok.append(it)
        except Exception as e: log("  нет картинки", it["rid"], str(e)[:80])
    lst[:] = ok
_IM.clear()

def d8(im, k):  # 8 положений: 4 поворота × зеркало
    im = np.rot90(im, k % 4)
    return np.ascontiguousarray(im[:, ::-1] if k >= 4 else im)

def wovenize(im, sid=None):  # T-113 Synth v3 (wool_synth) или лёгкий fallback
    if SYN_V3 and sid is not None and sid in SMAT:
        return WS.render_synth_v3_crop(SMAT[sid], SPAL.get(sid), out_size=224, d8_k=random.randrange(8))
    a = im.astype(np.float32)
    a = a * np.random.uniform(0.6, 1.1, 3) + np.random.uniform(-30, 30, 3)
    k = random.choice([2, 3, 4]); small = cv2.resize(a, (224 // k, 224 // k), interpolation=cv2.INTER_AREA); a = cv2.resize(small, (224, 224), interpolation=cv2.INTER_NEAREST)
    a += np.random.normal(0, random.uniform(4, 14), a.shape)
    a = cv2.GaussianBlur(a, (0, 0), random.uniform(0.6, 2.0))
    s = 224; d = s * random.uniform(0, 0.08); src = np.float32([[0, 0], [s, 0], [s, s], [0, s]]); dst = src + np.random.uniform(-d, d, (4, 2)).astype(np.float32)
    a = cv2.warpPerspective(a, cv2.getPerspectiveTransform(src, dst), (s, s), borderMode=cv2.BORDER_REPLICATE)
    return np.clip(a, 0, 255).astype(np.uint8)

import torch, timm, torch.nn.functional as F
dev = "cuda" if torch.cuda.is_available() else "cpu"
net = timm.create_model(MODEL, pretrained=True, num_classes=0).to(dev)
cfg = timm.data.resolve_data_config({}, model=net); MEAN = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1); STD = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
def T(batch): return (torch.from_numpy(np.stack(batch)).to(dev).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD

@torch.no_grad()
def embed(ims, bs=64):
    net.eval(); out = []
    for i in range(0, len(ims), bs):
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            out.append(F.normalize(net(T(ims[i:i + bs])).float(), dim=-1).cpu())
    return torch.cat(out)

SIDS = sorted(SCH)
TRAIN_SCHEMES = {t["scheme"] for t in train}
TRAIN_MOTIFS = {t["motif"] for t in train if t.get("motif")}
def evaluate(tag):
    G = torch.stack([embed([d8(SCH[s], k) for s in SIDS]) for k in range(8)])  # 8 × S × D
    Q = embed([t["crop"] for t in test])
    sim = torch.einsum("qd,ksd->qks", Q, G).max(1).values  # лучший из 8 положений
    order = sim.argsort(1, descending=True)[:, :50].numpy()
    t1 = t3 = n1 = n3 = 0; ut1 = un1 = un3 = nu = 0; rows = []
    for t, o in zip(test, order):
        ids = [SIDS[j] for j in o]
        hit_s1 = ids[0] == t["scheme"]
        t1 += hit_s1; t3 += t["scheme"] in ids[:3]
        names = []
        for s in ids:
            nm = name_of.get(s, "")
            if nm and nm not in names: names.append(nm)
            if len(names) == 3: break
        hit_n1 = names[:1] == [t["motif"]]; hit_n3 = t["motif"] in names[:3]
        n1 += hit_n1; n3 += hit_n3
        if t["motif"] not in TRAIN_MOTIFS or t["scheme"] not in TRAIN_SCHEMES:
            nu += 1; ut1 += hit_s1; un1 += hit_n1; un3 += hit_n3
        rows.append({"task": "T2", "rid": t["rid"], "group": t["group"], "top3": names})
    n = max(1, len(test)); un = max(1, nu)
    log(f"{tag}: схема top-1 {t1 / n:.1%}, top-3 {t3 / n:.1%} · название top-1 {n1 / n:.1%}, top-3 {n3 / n:.1%} (n={len(test)}) · unseen(n={nu}): схема {ut1 / un:.1%}, имя {un1 / un:.1%}/{un3 / un:.1%}")
    return {"scheme_top1": t1 / n, "scheme_top3": t3 / n, "name_top1": n1 / n, "name_top3": n3 / n, "n": len(test),
            "unseen_scheme_top1": ut1 / un, "unseen_name_top1": un1 / un, "unseen_name_top3": un3 / un, "n_unseen": nu}, rows

base, _ = evaluate("замороженный " + MODEL)

# ---------- дообучение: контрастный лосс «вырезка ↔ схема» (ArcAid-подобный) ----------
for p in net.parameters(): p.requires_grad = False
blocks = net.blocks[-UNF:] if UNF > 0 else []
for b in blocks:
    for p in b.parameters(): p.requires_grad = True
for p in net.norm.parameters(): p.requires_grad = True
params = [p for p in net.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=2e-5, weight_decay=0.05); scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
tau = 0.07; BS = 48

def photo_aug(im):
    im = d8(im, random.randrange(8))
    a = im.astype(np.float32) * np.random.uniform(0.8, 1.2, 3) + np.random.uniform(-15, 15, 3)
    return np.clip(a, 0, 255).astype(np.uint8)

for ep in range(EPOCHS):
    net.train(); random.shuffle(train); tot = 0
    for i in range(0, len(train) - BS + 1, BS):
        b = train[i:i + BS]
        # в пачке схемы должны быть разными, иначе «негатив» окажется той же схемой
        uniq, bb = set(), []
        for it in b:
            if it["scheme"] not in uniq: uniq.add(it["scheme"]); bb.append(it)
        if len(bb) < 8: continue
        P = [photo_aug(it["crop"]) for it in bb]
        Sx = [d8(SCH[it["scheme"]], 0) for it in bb]
        if SYN: Sx = [wovenize(s, it["scheme"]) if random.random() < 0.5 else s for s, it in zip(Sx, bb)]
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            zp = F.normalize(net(T(P)).float(), dim=-1); zs = F.normalize(net(T(Sx)).float(), dim=-1)
        # ориентация вырезки случайна (photo_aug) — модель учится не зависеть от поворота; при поиске схема берётся в лучшем из 8 положений
        logits = zp @ zs.T / tau; y = torch.arange(len(bb), device=dev)
        loss = (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tot += loss.item()
    # T-113: дополнительные синтетические пары (ткань v3 ↔ чистая схема) по ВСЕМ 1 183 схемам (включая невидимые имена)
    if SYN and SYN_V3 and SYN_PER_EP > 0:
        syn_pool = random.sample(SIDS, min(len(SIDS), SYN_PER_EP))
        for j in range(0, len(syn_pool) - BS + 1, BS):
            sbatch = syn_pool[j:j + BS]
            P_syn = [wovenize(SCH[sid], sid) for sid in sbatch]
            S_clean = [d8(SCH[sid], 0) for sid in sbatch]
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                zp = F.normalize(net(T(P_syn)).float(), dim=-1); zs = F.normalize(net(T(S_clean)).float(), dim=-1)
            logits = zp @ zs.T / tau; y = torch.arange(len(sbatch), device=dev)
            loss = (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tot += loss.item()
    log(f"эпоха {ep + 1}/{EPOCHS}: лосс {tot:.2f}")
    if (ep + 1) % 5 == 0 or ep + 1 == EPOCHS:
        cur, rows = evaluate(f"после {ep + 1} эпох")

os.makedirs("cps/tools/bench/preds", exist_ok=True)
with open("cps/tools/bench/preds/t108_t2.jsonl", "w") as w:
    for r in rows: w.write(json.dumps(r, ensure_ascii=False) + "\n")
torch.save({k: v.cpu() for k, v in net.state_dict().items()}, os.path.join(OUT, "t108_dinov3s_bridge.pt"))
json.dump({"base": base, "after": cur, "model": MODEL, "epochs": EPOCHS, "unfreeze": UNF, "synth": SYN, "n_train": len(train), "t": time.time()},
          open(os.path.join(OUT, "t108_result.json"), "w"), indent=1)
log("готово. Сравнить на бенчмарке: python3 -m cps.tools.bench.score --pred cps/tools/bench/preds/t108_t2.jsonl (только Т2; вырезки без схемы — промах)")
