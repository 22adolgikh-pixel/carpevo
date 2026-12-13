# t109_metric_learning_colab.py — T-109 (H5): Metric learning DINOv3-S + LoRA (SupCon) на подтверждённых рамках (Т3, Т2).
#
# Гипотеза: SupCon на подтверждённых рамках (положительные — один мотив, повторы на ковре и у двойников)
# поднимет Т3 hit@5 с 56 % до ≥ 68 %, hit@1 с 28 % до ≥ 38 %, Т2 top-1 с 81 % до ≥ 85 %.
#
# Запуск (Colab T4, ~30–60 мин):
#   !pip -q install -U "timm>=1.0.20"
#   !rm -rf /content/carpevo && git clone --depth 1 -b cps-v5 https://github.com/22adolgikh-pixel/carpevo.git /content/carpevo
#   !git clone --depth 1 --filter=blob:none --sparse -b cps-data https://github.com/22adolgikh-pixel/carpevo.git /content/cd && cd /content/cd && git sparse-checkout set --no-cone '/data/rugs/*'
#   %env CPS_KEY=<ключ-наблюдатель из Студии>
#   %cd /content/carpevo
#   %run cps/tools/colab/t109_metric_learning_colab.py
#
# Настройки (env): T109_MODEL=vit_small_patch16_dinov3.lvd1689m · T109_EPOCHS=20 · T109_LORA_R=8 · T109_LORA_BLOCKS=6 · T109_LR=3e-4
import glob, json, math, os, random, sys, time, urllib.parse, urllib.request
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

sys.path.insert(0, os.getcwd())
from cps import metric_learning as ML

URL = os.environ.get("CPS_URL", "https://studio.carpets.wiki").rstrip("/")
KEY = os.environ.get("CPS_KEY", "").strip()
assert KEY, "задайте ключ: %env CPS_KEY=…"
CD = os.environ.get("CPS_DATA", "/content/cd/data")
MODEL = os.environ.get("T109_MODEL", "vit_small_patch16_dinov3.lvd1689m")
EPOCHS = int(os.environ.get("T109_EPOCHS", "20"))
LORA_R = int(os.environ.get("T109_LORA_R", "8"))
LORA_BLOCKS = int(os.environ.get("T109_LORA_BLOCKS", "6"))
LR = float(os.environ.get("T109_LR", "3e-4"))
MARGIN = float(os.environ.get("T109_MARGIN", "0.15"))
OUT = "/content/drive/MyDrive/cps_t109" if os.path.isdir("/content/drive/MyDrive") else "/content/t109"
CACHE = os.path.join(OUT, "img")
os.makedirs(CACHE, exist_ok=True)
T0 = time.time()
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)


def log(*a):
    print("[%5.0fs]" % (time.time() - T0), *a, flush=True)


# ---------- LoRA wrapper (zero external peft dependency) ----------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / max(1, r)
        self.drop = nn.Dropout(dropout)
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.A.T @ self.B.T) * self.scale


def inject_lora(net: nn.Module, last_n_blocks: int = 6, r: int = 8) -> int:
    for p in net.parameters():
        p.requires_grad = False
    blocks = list(net.blocks)[-last_n_blocks:]
    n_inj = 0
    for blk in blocks:
        for attr in ("qkv", "proj"):
            if hasattr(blk.attn, attr) and isinstance(getattr(blk.attn, attr), nn.Linear):
                setattr(blk.attn, attr, LoRALinear(getattr(blk.attn, attr), r=r, alpha=float(2 * r)))
                n_inj += 1
    if hasattr(net, "norm"):
        for p in net.norm.parameters():
            p.requires_grad = True
    return n_inj


def supcon_loss(z: torch.Tensor, labels: torch.Tensor, tau: float = 0.07) -> torch.Tensor:
    """Supervised Contrastive Loss (Khosla et al., NeurIPS 2020) over L2-normalized embeddings."""
    z = z.float()
    sim = (z @ z.T) / tau
    B = z.size(0)
    eye = torch.eye(B, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos_mask = (labels[:, None] == labels[None, :]) & (~eye)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_cnt = pos_mask.sum(dim=1)
    valid = pos_cnt > 0
    if not valid.any():
        return torch.tensor(0.0, device=z.device, requires_grad=True)
    mean_log_pos = (pos_mask * log_prob).sum(dim=1)[valid] / pos_cnt[valid]
    return -mean_log_pos.mean()


# ---------- Data & twin-safe splits ----------
cards = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(CD, "rugs", "*.json")))]
leak_obj = json.load(open("cps/tools/bench/leak_exclude.json", encoding="utf-8"))
leak = set(leak_obj.get("test_clusters", [])) | set(leak_obj.get("dev_clusters", []))
gold = json.load(open("cps/tools/bench/gold.json", encoding="utf-8"))

train_rids, dev_rids = ML.build_twin_safe_splits(cards, leak_exclude=leak, dev_frac=0.15, seed=42)
train_items = ML.build_positive_items(cards, allowed_rids=train_rids)
dev_items = ML.build_positive_items(cards, allowed_rids=dev_rids)
test_t2_keys = {(g["rid"], g["group"]) for g in gold.get("T2", []) if g.get("split") == "test"}
test_t2_items = [it for it in ML.build_positive_items(cards) if (it["rid"], it["group"]) in test_t2_keys]
seen_t2 = set()
test_t2_items = [it for it in test_t2_items if not ((it["rid"], it["group"]) in seen_t2 or seen_t2.add((it["rid"], it["group"])))]
log(f"train rugs={len(train_rids)} marks={len(train_items)} · dev rugs={len(dev_rids)} marks={len(dev_items)} · test T2={len(test_t2_items)}")


def load_img(rid: str) -> np.ndarray:
    p = os.path.join(CACHE, rid + ".jpg")
    if not os.path.exists(p):
        u = URL + "/api/open/file/raw/" + urllib.parse.quote(rid) + ".jpg?key=" + urllib.parse.quote(KEY)
        with urllib.request.urlopen(u, timeout=300) as r:
            open(p, "wb").write(r.read())
    return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)


_IM = {}


def make_crop(it, size=224):
    if it["rid"] not in _IM:
        _IM[it["rid"]] = load_img(it["rid"])
    a = _IM[it["rid"]]
    H, W = a.shape[:2]
    x, y, w, h = it["box"]
    x0, y0 = int(max(0, (x - MARGIN * w) * W)), int(max(0, (y - MARGIN * h) * H))
    x1, y1 = int(min(W, (x + w * (1 + MARGIN)) * W)), int(min(H, (y + h * (1 + MARGIN)) * H))
    c = a[y0 : max(y1, y0 + 2), x0 : max(x1, x0 + 2)]
    s = max(c.shape[:2])
    can = np.full((s, s, 3), 255, np.uint8)
    can[(s - c.shape[0]) // 2 : (s - c.shape[0]) // 2 + c.shape[0], (s - c.shape[1]) // 2 : (s - c.shape[1]) // 2 + c.shape[1]] = c
    return cv2.resize(can, (size, size), interpolation=cv2.INTER_AREA)


for lst in (train_items, dev_items, test_t2_items):
    ok = []
    for it in lst:
        try:
            it["crop"] = make_crop(it)
            ok.append(it)
        except Exception:
            pass
    lst[:] = ok
_IM.clear()

dev = "cuda" if torch.cuda.is_available() else "cpu"
net = timm.create_model(MODEL, pretrained=True, num_classes=0).to(dev)
n_lora = inject_lora(net, last_n_blocks=LORA_BLOCKS, r=LORA_R)
net.to(dev)
cfg = timm.data.resolve_data_config({}, model=net)
MEAN = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
STD = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
log(f"LoRA injected into {n_lora} layers, trainable params={sum(p.numel() for p in net.parameters() if p.requires_grad):,}")


def to_tensor(batch):
    return (torch.from_numpy(np.stack(batch)).to(dev).permute(0, 3, 1, 2).float() / 255.0 - MEAN) / STD


@torch.no_grad()
def embed(ims, bs=64):
    net.eval()
    out = []
    for i in range(0, len(ims), bs):
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            out.append(F.normalize(net(to_tensor(ims[i : i + bs])).float(), dim=-1).cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, 384), dtype=np.float32)


def d8_aug(im):
    k = random.randrange(8)
    im = np.rot90(im, k % 4)
    im = im[:, ::-1] if k >= 4 else im
    a = im.astype(np.float32) * np.random.uniform(0.82, 1.18, 3) + np.random.uniform(-14, 14, 3)
    return np.clip(a, 0, 255).astype(np.uint8)


# Group train items by SupCon class (only classes with >= 2 positives)
by_cls = defaultdict(list)
for it in train_items:
    by_cls[it["class_key"]].append(it)
pk_classes = [k for k, v in by_cls.items() if len(v) >= 2]
cls_to_id = {k: i for i, k in enumerate(pk_classes)}
log(f"SupCon PK classes (>=2 examples): {len(pk_classes)}")

ref_items = [it for it in train_items if it["motif"]]
dev_named = [it for it in dev_items if it["motif"]]


def eval_split(tag):
    ref_e = embed([it["crop"] for it in ref_items])
    ref_m = [it["motif"] for it in ref_items]
    dev_e = embed([it["crop"] for it in dev_named])
    dev_m, _ = ML.eval_t2_knn(dev_e, dev_named, ref_e, ref_m)
    test_e = embed([it["crop"] for it in test_t2_items])
    test_m, t2_rows = ML.eval_t2_knn(test_e, test_t2_items, ref_e, ref_m)
    log(f"{tag}: dev T2 top-1={dev_m['top1']:.3f} top-3={dev_m['top3']:.3f} · test T2 top-1={test_m['top1']:.3f} top-3={test_m['top3']:.3f}")
    return dev_m, test_m, t2_rows


base_dev, base_test, _ = eval_split("baseline frozen")

opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=LR, weight_decay=0.05)
scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
best_dev_top1 = base_dev["top1"]
best_state = {k: v.cpu().clone() for k, v in net.state_dict().items() if "A" in k or "B" in k or "norm" in k}
best_test = base_test
best_rows = []

P, K = 16, 4  # 64 crops per PK batch
for ep in range(EPOCHS):
    net.train()
    random.shuffle(pk_classes)
    tot_loss = 0.0
    steps = 0
    for i in range(0, len(pk_classes) - P + 1, P):
        chosen = pk_classes[i : i + P]
        batch_ims, batch_y = [], []
        for ck in chosen:
            pool = by_cls[ck]
            picks = random.sample(pool, min(K, len(pool)))
            while len(picks) < K:
                picks.append(random.choice(pool))
            for it in picks:
                batch_ims.append(d8_aug(it["crop"]))
                batch_y.append(cls_to_id[ck])
        y_t = torch.tensor(batch_y, device=dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            z = F.normalize(net(to_tensor(batch_ims)).float(), dim=-1)
        loss = supcon_loss(z, y_t, tau=0.07)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        tot_loss += float(loss.item())
        steps += 1
    dev_m, test_m, rows = eval_split(f"ep {ep + 1}/{EPOCHS} (loss={tot_loss / max(1, steps):.3f})")
    if dev_m["top1"] >= best_dev_top1:
        best_dev_top1 = dev_m["top1"]
        best_test = test_m
        best_rows = rows
        best_state = {k: v.cpu().clone() for k, v in net.state_dict().items() if "A" in k or "B" in k or "norm" in k}

os.makedirs("cps/tools/bench/preds", exist_ok=True)
with open("cps/tools/bench/preds/t109_t2.jsonl", "w", encoding="utf-8") as w:
    for r in best_rows:
        w.write(json.dumps(r, ensure_ascii=False) + "\n")
torch.save(best_state, os.path.join(OUT, "t109_dinov3s_lora.pt"))
os.makedirs("eval_out", exist_ok=True)
with open("eval_out/t109_metric_learning.md", "w", encoding="utf-8") as w:
    w.write(
        f"# T-109 Metric Learning (DINOv3-S + LoRA SupCon)\n\n"
        f"- Model: `{MODEL}`, LoRA `r={LORA_R}`, last `{LORA_BLOCKS}` blocks, epochs `{EPOCHS}`\n"
        f"- Baseline T2: dev top-1 `{base_dev['top1']:.3f}`, test top-1 `{base_test['top1']:.3f}`\n"
        f"- Best LoRA T2: dev top-1 `{best_dev_top1:.3f}`, test top-1 `{best_test['top1']:.3f}`, top-3 `{best_test['top3']:.3f}`\n"
    )
log("done → eval_out/t109_metric_learning.md & cps/tools/bench/preds/t109_t2.jsonl")
