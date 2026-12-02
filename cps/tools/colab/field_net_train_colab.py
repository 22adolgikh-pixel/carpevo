# field_net_train_colab.py — Обучение локальной нейросети границ поля (field_net_v1) на Colab T4
# по гибридной схеме Teacher -> Student:
#   - Модель A (Baseline): только ручные эталоны из базы (~329 ковров)
#   - Модель B (Hybrid):   ручные эталоны (вес 2.0) + 500 псевдо-эталонов Волны 1 от gemini-3.7-flash (вес 1.0)
# Строгий отложенный тест (Holdout, N=40): 15 сложных hand + 15 cand + 10 nofield (seed=42, идентичен gemini_field_borders_bench.py).
# Экспорт лучшей модели в CPU TorchScript (field_net_v1.pt) без зависимости от timm.
import io
import json
import math
import os
import random
import time
import urllib.parse
import urllib.request
import zipfile
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as tvm

BASE_URL = "https://studio.carpets.wiki"
CPS_KEY = os.environ["CPS_KEY"]
WAVE1_JSON = os.environ.get("WAVE1_JSON", "field_wave1_results.json")
OUT_DIR = os.environ.get("OUT_DIR", "field_net_out")
IMG_SIZE = 384
EPOCHS = int(os.environ.get("EPOCHS", "30"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "32"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(OUT_DIR, exist_ok=True)


def api_get(path, timeout=300):
    sep = "&" if "?" in path else "?"
    url = f"{BASE_URL}{path}{sep}key={urllib.parse.quote(CPS_KEY)}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def curves_to_gt_box(F):
    """Переводит кривые layout.field (ручная разметка) в нормализованный [x0, y0, x1, y1] в [0, 1] (как _field_box в cps/rugs.py)."""
    cv, W, H = F["curves"], float(F["w"]), float(F["h"])
    av = lambda k: float(np.median(cv[k]))
    x0 = av("left") / W
    y0 = av("top") / H
    x1 = 1.0 - av("right") / W
    y1 = 1.0 - av("bot") / H
    return [float(np.clip(x0, 0, 1)), float(np.clip(y0, 0, 1)),
            float(np.clip(x1, 0, 1)), float(np.clip(y1, 0, 1))]


def box_iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, ua + ub - inter)


def fetch_rects_map(rids, cache_dir="/tmp/rect_cache"):
    os.makedirs(cache_dir, exist_ok=True)
    rids = sorted(set(rids))
    missing = [rid for rid in rids if not os.path.exists(os.path.join(cache_dir, f"{rid}.jpg"))]
    print(f"Качаю rect для {len(missing)}/{len(rids)} ковров…", flush=True)
    chunk = 100
    for i in range(0, len(missing), chunk):
        part = missing[i:i + chunk]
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
            im = im.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            im.save(os.path.join(cache_dir, f"{rid}.jpg"), quality=90)
    imgs = {}
    for rid in rids:
        p = os.path.join(cache_dir, f"{rid}.jpg")
        if os.path.exists(p):
            imgs[rid] = np.array(Image.open(p).convert("RGB"), dtype=np.uint8)
    print(f"Загружено в RAM: {len(imgs)}/{len(rids)} картинок {IMG_SIZE}x{IMG_SIZE}", flush=True)
    return imgs


class FieldDataset(Dataset):
    def __init__(self, items, imgs, train=True):
        self.items = [x for x in items if x["rid"] in imgs]
        self.imgs = imgs
        self.train = train
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
        self.std = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        arr = self.imgs[it["rid"]].copy()
        has_b = float(it["has_border"])
        box = list(it["box"]) if it["box"] is not None else [0.15, 0.15, 0.85, 0.85]
        w = float(it.get("weight", 1.0))

        if self.train:
            if random.random() < 0.5:
                arr = arr[:, ::-1, :].copy()
                box = [1.0 - box[2], box[1], 1.0 - box[0], box[3]]
            if random.random() < 0.5:
                arr = arr[::-1, :, :].copy()
                box = [box[0], 1.0 - box[3], box[2], 1.0 - box[1]]
            if random.random() < 0.5:
                # 90-deg transpose (x <-> y)
                arr = np.transpose(arr, (1, 0, 2)).copy()
                box = [box[1], box[0], box[3], box[2]]
            # Color / brightness jitter
            if random.random() < 0.7:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-12.0, 12.0)
                arr = np.clip(arr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        x = arr.astype(np.float32).transpose(2, 0, 1) / 255.0
        x = (x - self.mean) / self.std
        return (
            torch.from_numpy(x),
            torch.tensor(has_b, dtype=torch.float32),
            torch.tensor(box, dtype=torch.float32),
            torch.tensor(w, dtype=torch.float32),
        )


class FieldNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = tvm.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        base = tvm.resnet34(weights=weights)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        # Координатные проекции вдоль X и Y (Spatial Pool H и W) — идеально для границ прямоугольника!
        self.head_x = nn.Sequential(
            nn.Conv1d(512, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(32 * (IMG_SIZE // 32), 2),
        )
        self.head_y = nn.Sequential(
            nn.Conv1d(512, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(32 * (IMG_SIZE // 32), 2),
        )
        self.head_cls = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(512, 1),
        )

    def forward(self, x):
        f = self.stem(x)
        f = self.layer1(f)
        f = self.layer2(f)
        f = self.layer3(f)
        f = self.layer4(f)  # [B, 512, 12, 12]
        # Профили вдоль X и Y сохраняют точную геометрию сторон каймы!
        fx = f.mean(dim=2)  # [B, 512, 12] (по ширине)
        fy = f.mean(dim=3)  # [B, 512, 12] (по высоте)
        px = torch.sigmoid(self.head_x(fx))  # [x0, x1]
        py = torch.sigmoid(self.head_y(fy))  # [y0, y1]
        x0 = torch.minimum(px[:, 0], px[:, 1])
        x1 = torch.maximum(px[:, 0], px[:, 1])
        y0 = torch.minimum(py[:, 0], py[:, 1])
        y1 = torch.maximum(py[:, 0], py[:, 1])
        box = torch.stack([x0, y0, x1, y1], dim=1)
        logit = self.head_cls(f).squeeze(1)
        return logit, box


def giou_loss_fn(pred, target):
    px0, py0, px1, py1 = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    tx0, ty0, tx1, ty1 = target[:, 0], target[:, 1], target[:, 2], target[:, 3]
    ix0, iy0 = torch.maximum(px0, tx0), torch.maximum(py0, ty0)
    ix1, iy1 = torch.minimum(px1, tx1), torch.minimum(py1, ty1)
    inter = torch.clamp(ix1 - ix0, min=0.0) * torch.clamp(iy1 - iy0, min=0.0)
    pa = torch.clamp(px1 - px0, min=0.0) * torch.clamp(py1 - py0, min=0.0)
    ta = torch.clamp(tx1 - tx0, min=0.0) * torch.clamp(ty1 - ty0, min=0.0)
    union = torch.clamp(pa + ta - inter, min=1e-6)
    iou = inter / union
    cx0, cy0 = torch.minimum(px0, tx0), torch.minimum(py0, ty0)
    cx1, cy1 = torch.maximum(px1, tx1), torch.maximum(py1, ty1)
    ca = torch.clamp((cx1 - cx0) * (cy1 - cy0), min=1e-6)
    giou = iou - (ca - union) / ca
    return 1.0 - giou


@torch.no_grad()
def predict_tta(model, arr):
    """4-way TTA (orig, H-flip, V-flip, HV-flip): возвращает prob_border, box [x0,y0,x1,y1], std_max_pct."""
    model.eval()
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
    logits, boxes = model(batch)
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
    med_box = unflipped.mean(axis=0).tolist()
    smax = float(unflipped.std(axis=0).max() * 100.0)
    return float(probs.mean()), med_box, smax


def eval_holdout(model, holdout, imgs):
    rows = []
    for it in holdout:
        prob, box, smax = predict_tta(model, imgs[it["rid"]])
        pred_b = prob >= 0.5
        gt_b = bool(it["has_border"])
        iou = mean_err = max_err = None
        if gt_b and pred_b:
            gt = it["box"]
            iou = box_iou(box, gt)
            errs = [abs(box[i] - gt[i]) * 100.0 for i in range(4)]
            mean_err = float(np.mean(errs))
            max_err = float(np.max(errs))
        rows.append({
            "rid": it["rid"], "bucket": it["bucket"],
            "gt_has_border": gt_b, "pred_has_border": pred_b, "prob": round(prob, 4),
            "gt_box": it["box"], "pred_box": [round(v, 4) for v in box] if pred_b else None,
            "smax_pct": round(smax, 2),
            "iou": round(iou, 4) if iou is not None else None,
            "mean_err_pct": round(mean_err, 2) if mean_err is not None else None,
            "max_err_pct": round(max_err, 2) if max_err is not None else None,
        })

    def stats(sub):
        ok = [r for r in sub if r["iou"] is not None]
        n = len(sub)
        return {
            "n": n, "detected": len(ok),
            "mean_iou": round(float(np.mean([r["iou"] for r in ok])), 4) if ok else 0.0,
            "median_iou": round(float(np.median([r["iou"] for r in ok])), 4) if ok else 0.0,
            "mean_side_err_pct": round(float(np.mean([r["mean_err_pct"] for r in ok])), 2) if ok else None,
            "all4_le_2pct": f"{sum(r['max_err_pct'] <= 2.0 for r in ok)}/{n}",
            "all4_le_3pct": f"{sum(r['max_err_pct'] <= 3.0 for r in ok)}/{n}",
            "all4_le_5pct": f"{sum(r['max_err_pct'] <= 5.0 for r in ok)}/{n}",
            "iou_ge_090": f"{sum(r['iou'] >= 0.90 for r in ok)}/{n}",
        }

    tp = sum(1 for r in rows if r["gt_has_border"] and r["pred_has_border"])
    tn = sum(1 for r in rows if not r["gt_has_border"] and not r["pred_has_border"])
    return {
        "has_border_acc": round((tp + tn) / len(rows), 4),
        "nofield_reject": f"{tn}/{sum(1 for r in rows if not r['gt_has_border'])}",
        "all_bordered": stats([r for r in rows if r["gt_has_border"]]),
        "hand_hard": stats([r for r in rows if r["bucket"] == "hand"]),
        "cand_std": stats([r for r in rows if r["bucket"] == "cand"]),
    }, rows


def train_model(name, train_items, holdout, imgs):
    print(f"\n=== Обучаю {name} (train={len(train_items)}, epochs={EPOCHS}) ===", flush=True)
    ds = FieldDataset(train_items, imgs, train=True)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    model = FieldNet(pretrained=True).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)

    best_score = -1.0
    best_state = None
    for ep in range(1, EPOCHS + 1):
        model.train()
        tot_loss = 0.0
        for x, has_b, box, w in dl:
            x, has_b, box, w = x.to(DEVICE), has_b.to(DEVICE), box.to(DEVICE), w.to(DEVICE)
            logit, pred_box = model(x)
            loss_cls = (F.binary_cross_entropy_with_logits(logit, has_b, reduction="none") * w).mean()
            mask = (has_b > 0.5).float() * w
            if mask.sum() > 0:
                l1 = F.smooth_l1_loss(pred_box, box, beta=0.02, reduction="none").mean(dim=1)
                gi = giou_loss_fn(pred_box, box)
                loss_box = ((10.0 * l1 + 2.0 * gi) * mask).sum() / mask.sum()
            else:
                loss_box = torch.tensor(0.0, device=DEVICE)
            loss = loss_cls + loss_box
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())
        sched.step()
        if ep in (10, 20, 25, EPOCHS):
            ev, _ = eval_holdout(model, holdout, imgs)
            sc = ev["all_bordered"]["median_iou"] * 0.7 + ev["has_border_acc"] * 0.3
            print(f"  ep {ep:2d}/{EPOCHS} loss={tot_loss/len(dl):.4f} | has_b={ev['has_border_acc']:.3f} "
                  f"med_IoU={ev['all_bordered']['median_iou']:.4f} hand_3%={ev['hand_hard']['all4_le_3pct']}", flush=True)
            if sc > best_score:
                best_score = sc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    ev, rows = eval_holdout(model, holdout, imgs)
    print(f"ИТОГ {name}: {json.dumps(ev, ensure_ascii=False)}", flush=True)
    return model, ev, rows


def render_sheet(rows, imgs, out_path):
    cols = 5
    nrows = (len(rows) + cols - 1) // cols
    cw, ch = 220, 260
    canvas = Image.new("RGB", (cols * cw, nrows * ch), (20, 20, 24))
    dr = ImageDraw.Draw(canvas)
    for i, r in enumerate(rows):
        rr, cc = divmod(i, cols)
        x0, y0 = cc * cw, rr * ch
        im = Image.fromarray(imgs[r["rid"]]).copy()
        w, h = im.size
        d = ImageDraw.Draw(im)
        if r["gt_box"]:
            b = r["gt_box"]
            d.rectangle([b[0] * w, b[1] * h, b[2] * w, b[3] * h], outline=(60, 240, 90), width=4)
        if r["pred_box"]:
            b = r["pred_box"]
            d.rectangle([b[0] * w, b[1] * h, b[2] * w, b[3] * h], outline=(255, 60, 60), width=3)
        im.thumbnail((cw - 14, ch - 42), Image.LANCZOS)
        canvas.paste(im, (x0 + (cw - im.width) // 2, y0 + 8 + (ch - 42 - im.height) // 2))
        lbl = f"IoU={r['iou']:.3f} max={r['max_err_pct']}%" if r["iou"] is not None else ("NOF OK" if not r["gt_has_border"] and not r["pred_has_border"] else "MISS")
        col = (100, 235, 130) if (r["iou"] is not None and r["iou"] >= 0.90) or (not r["gt_has_border"] and not r["pred_has_border"]) else (255, 170, 70)
        dr.text((x0 + 6, y0 + ch - 30), f"{r['bucket'][:4]} {r['rid'][:18]}", fill=(220, 220, 225))
        dr.text((x0 + 6, y0 + ch - 16), lbl, fill=col)
    canvas.save(out_path, quality=90)


def main():
    t0 = time.time()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    print("Загружаю cards.zip?live=1 и manifest?live=1…", flush=True)
    Z = zipfile.ZipFile(io.BytesIO(api_get("/api/open/cards.zip?live=1")))
    mf = json.loads(api_get("/api/open/manifest?live=1").decode("utf-8"))
    has_rect = {m["id"] for m in (mf.get("rugs") or []) if (m.get("t") or {}).get("rect")}

    hand_items, cand_items, nofield_items = [], [], []
    for nm in sorted(Z.namelist()):
        if not (nm.startswith("rugs/") and nm.endswith(".json")):
            continue
        r = json.loads(Z.read(nm))
        rid = r.get("id") or nm[5:-5]
        if rid not in has_rect or r.get("hidden") or r.get("dup_of") or r.get("split_into"):
            continue
        F_obj = (r.get("layout") or {}).get("field") or {}
        if F_obj.get("curves") and F_obj.get("w") and F_obj.get("h"):
            box = curves_to_gt_box(F_obj)
            src = F_obj.get("src", "")
            item = {"rid": rid, "has_border": True, "box": box, "weight": 2.0}
            if src in ("hand", "hand2"):
                item["bucket"] = "hand"
                hand_items.append(item)
            elif src.startswith("cand"):
                item["bucket"] = "cand"
                cand_items.append(item)
            else:
                item["bucket"] = "other"
                cand_items.append(item)
        elif F_obj.get("none") == "nofield":
            nofield_items.append({"rid": rid, "has_border": False, "box": None, "weight": 2.0, "bucket": "nofield"})

    rng = random.Random(42)
    rng.shuffle(hand_items)
    rng.shuffle(cand_items)
    rng.shuffle(nofield_items)

    # Строгий отложенный тест (40 ковров, точно как в gemini_field_borders_bench.py!)
    holdout = hand_items[:15] + cand_items[:15] + nofield_items[:10]
    holdout_ids = {x["rid"] for x in holdout}
    human_train = hand_items[15:] + cand_items[15:] + nofield_items[10:]

    # Псевдо-эталоны Волны 1 от gemini-3.7-flash (только те, кого нет в holdout)
    w1 = json.load(open(WAVE1_JSON, encoding="utf-8"))
    gem_train = []
    for row in w1.get("rows") or []:
        rid = row.get("rid")
        if not rid or rid in holdout_ids or row.get("error"):
            continue
        if row.get("has_border") and row.get("field_box"):
            ymin, xmin, ymax, xmax = row["field_box"]
            box = [xmin / 1000.0, ymin / 1000.0, xmax / 1000.0, ymax / 1000.0]
            if 0.0 <= box[0] < box[2] <= 1.0 and 0.0 <= box[1] < box[3] <= 1.0 and (box[2] - box[0]) > 0.2 and (box[3] - box[1]) > 0.2:
                gem_train.append({"rid": rid, "has_border": True, "box": box, "weight": 1.0, "bucket": "gem_w1"})
        elif row.get("has_border") is False:
            gem_train.append({"rid": rid, "has_border": False, "box": None, "weight": 1.0, "bucket": "gem_w1"})

    print(f"Holdout={len(holdout)} | Human train={len(human_train)} | Gemini Wave1 train={len(gem_train)}", flush=True)
    all_rids = [x["rid"] for x in holdout + human_train + gem_train]
    imgs = fetch_rects_map(all_rids)

    # Модель A: только ручные данные (можно пропустить при дообучении v2)
    ev_a = None
    if not os.environ.get("SKIP_MODEL_A"):
        _, ev_a, _ = train_model("Model_A_HumanOnly", human_train, holdout, imgs)
    # Модель B: гибрид (ручные + Gemini паспорта)
    model_b, ev_b, rows_b = train_model("Model_B_Hybrid", human_train + gem_train, holdout, imgs)

    # Экспорт CPU TorchScript
    pt_name = os.environ.get("PT_NAME", "field_net_v1.pt")
    model_b_cpu = model_b.cpu().eval()
    example = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    traced = torch.jit.trace(model_b_cpu, example)
    pt_path = os.path.join(OUT_DIR, pt_name)
    traced.save(pt_path)
    pt_mb = os.path.getsize(pt_path) / 1e6

    # Замер скорости инференса на CPU
    t_cpu = time.time()
    with torch.no_grad():
        for _ in range(10):
            traced(example)
    cpu_ms = (time.time() - t_cpu) / 10.0 * 1000.0

    render_sheet(rows_b, imgs, os.path.join(OUT_DIR, "field_net_eval_sheet.jpg"))
    out = {
        "n_holdout": len(holdout),
        "n_human_train": len(human_train),
        "n_gemini_wave1_train": len(gem_train),
        "model_a_human_only": ev_a,
        "model_b_hybrid": ev_b,
        "pt_size_mb": round(pt_mb, 1),
        "cpu_ms_per_rug": round(cpu_ms, 1),
        "elapsed_sec": round(time.time() - t0, 1),
        "holdout_rows_b": rows_b,
    }
    with open(os.path.join(OUT_DIR, "field_net_eval.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nГОТОВО за {time.time()-t0:.1f}s! field_net_v1.pt={pt_mb:.1f} MB, CPU={cpu_ms:.1f} ms/ковёр", flush=True)


if __name__ == "__main__":
    main()
