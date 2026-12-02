#!/usr/bin/env python3
"""kerimov_adapter_colab.py — Contrastive Domain Adapter (Kerimov Scheme <-> Blurry/Noisy Carpet Photo).

Trains a lightweight projection head on top of frozen `DINOv3-S` (oval 112x112 crops)
so that clean Kerimov knot matrices and degraded/blurry/recolored real-world carpet
crops map into the same L2-normalized geometry embedding space.

Key design (follows AGENTS.md):
  - Strictly read-only against `https://studio.carpets.wiki/api/open/...` (zero writes).
  - Always uses `112x112` oval crops (`crop_oval`, ctx=0.15) — never raw rectangles.
  - Trains primarily via self-supervised domain bridge on all 1,141 Kerimov schemes
    (on-the-fly random dye palettes / color inversion + wool tuft texture + Gaussian
    blur + JPEG artifacts + perspective/crop jitter), optionally boosted by real
    train-split pairs from `cards.zip` (strictly split by `rug_id` to prevent leakage).
  - Benchmarks on held-out REAL confirmed carpet crops vs all 1,141 schemes:
      1. Baseline: raw `DINOv3-S` (112x112 oval)
      2. Baseline: CLAHE grayscale `DINOv3-S` (112x112 oval)
      3. Experiment: `DINOv3-S + Domain Adapter` (single crop & sym4/rot8 TTA)

Usage on Colab T4:
  export CPS_KEY=...
  python3 cps/tools/colab/kerimov_adapter_colab.py
"""
from __future__ import annotations

import gzip
import io
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

URL = os.environ.get("CPS_URL", "https://studio.carpets.wiki").rstrip("/")
KEY = os.environ.get("CPS_KEY", "").strip()
if "key=" in KEY:
    KEY = urllib.parse.parse_qs(urllib.parse.urlparse(KEY).query).get("key", [""])[0] or KEY.split("key=")[-1]

REPO_ROOT = Path(__file__).resolve().parents[3] if "__file__" in globals() else Path("/content/carpevo")
SCHEMES_PATH = Path(
    os.environ.get("SCHEMES_PATH", str(REPO_ROOT / "site" / "proto" / "inputs" / "schemes_db_full.json.gz"))
)
OUT_DIR = Path(os.environ.get("OUT_DIR", str(REPO_ROOT / "eval_out")))
WEIGHTS_OUT = Path(os.environ.get("ADAPTER_OUT", "/content/kerimov_adapter_v1.pt"))

EPOCHS = int(os.environ.get("ADAPTER_EPOCHS", "18"))
BATCH_SIZE = int(os.environ.get("ADAPTER_BS", "64"))
LR = float(os.environ.get("ADAPTER_LR", "3e-4"))
PROJ_DIM = int(os.environ.get("ADAPTER_DIM", "256"))
OVAL_SIZE = 112
SEED = 42
T0 = time.time()

MU = np.array([0.485, 0.456, 0.406], np.float32)
SD = np.array([0.229, 0.224, 0.225], np.float32)

# Natural dye palettes (BGR uint8) for on-the-fly synthetic scheme-to-photo domain bridge
SYNTH_PALETTES_BGR: List[List[Tuple[int, int, int]]] = [
    [(33, 29, 33), (40, 44, 166), (210, 230, 239), (62, 162, 212), (99, 61, 36), (73, 104, 60)],
    [(82, 49, 31), (32, 30, 35), (212, 232, 241), (41, 50, 176), (70, 167, 214), (166, 140, 91)],
    [(36, 41, 158), (30, 29, 34), (213, 231, 240), (97, 60, 35), (60, 160, 207), (76, 107, 61)],
    [(214, 230, 238), (35, 32, 38), (44, 48, 162), (96, 62, 34), (72, 155, 198), (74, 104, 64)],
    [(52, 42, 46), (220, 234, 242), (48, 66, 145), (140, 118, 92), (76, 150, 185), (112, 76, 54)],
]


def log(*a: Any) -> None:
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def api_get(path: str, timeout: int = 600) -> bytes:
    assert KEY, "Задайте CPS_KEY в окружении"
    sep = "&" if "?" in path else "?"
    url = f"{URL}{path}{sep}key={urllib.parse.quote(KEY)}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def ensure_deps() -> None:
    try:
        import timm  # noqa: F401
        from safetensors.torch import load_file  # noqa: F401
    except ImportError:
        subprocess.run(["pip", "-q", "install", "timm", "safetensors"], check=True)


def crop_oval_bgr(img_bgr: np.ndarray, box: Sequence[float], S: int = OVAL_SIZE, ctx: float = 0.15) -> np.ndarray:
    """Standard CARPETS.WIKI 112x112 oval crop on gray=127 background."""
    h, w = img_bgr.shape[:2]
    x, y, bw, bh = box
    cx, cy = (x + bw / 2.0) * w, (y + bh / 2.0) * h
    side = max(4.0, max(bw * w, bh * h) * (1.0 + 2.0 * ctx))
    M = np.array([[side / S, 0.0, cx - side / 2.0], [0.0, side / S, cy - side / 2.0]], np.float32)
    c = cv2.warpAffine(
        img_bgr,
        M,
        (S, S),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    m = np.zeros((S, S), np.uint8)
    rx = max(2, int(round(bw * w / side * S / 2.0)))
    ry = max(2, int(round(bh * h / side * S / 2.0)))
    cv2.ellipse(m, (S // 2, S // 2), (rx, ry), 0, 0, 360, 255, -1)
    return np.where(m[:, :, None] > 0, c, np.uint8(127))


def to_clahe_gray_bgr(img_bgr: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    g = clahe.apply(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
    return cv2.merge([g, g, g])


def prep_tensor(img_bgr: np.ndarray) -> torch.Tensor:
    rgb = np.ascontiguousarray(img_bgr)[:, :, ::-1].astype(np.float32) / 255.0
    norm = (rgb - MU) / SD
    return torch.from_numpy(norm.transpose(2, 0, 1).copy())


def rows_to_mat(rows: Sequence[str], w: int, h: int) -> np.ndarray:
    mat = np.zeros((h, w), dtype=np.int16)
    for j, row in enumerate(rows[:h]):
        for i in range(min(w, len(row))):
            ch = row[i]
            mat[j, i] = 0 if ch == "." else int(ch, 36)
    return mat


def render_clean_scheme_oval(scheme: Dict[str, Any], S: int = OVAL_SIZE) -> np.ndarray:
    """Render canonical high-contrast clean scheme inside 112x112 oval."""
    w, h = int(scheme["w"]), int(scheme["h"])
    mat = rows_to_mat(scheme["rows"], w, h)
    # Render clean high-contrast grayscale/palette chart
    pal = scheme.get("palette") or ["#ffffff", "#1a1a1a", "#b8b8b8"]
    bgr_pal = []
    for hx in pal:
        hx = hx.lstrip("#")
        if len(hx) == 6:
            r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
            bgr_pal.append((b, g, r))
        else:
            bgr_pal.append((255, 255, 255))
    pal_arr = np.array(bgr_pal, dtype=np.uint8)
    idx = np.clip(mat, 0, len(pal_arr) - 1)
    img = pal_arr[idx]
    pad = max(4, int(round(max(w, h) * 0.14)))
    bordered = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    return crop_oval_bgr(bordered, [0.12, 0.12, 0.76, 0.76], S=S, ctx=0.10)


def synthesize_degraded_photo_oval(
    scheme: Dict[str, Any],
    rng: random.Random,
    S: int = OVAL_SIZE,
) -> np.ndarray:
    """Simulate a blurry, recolored, low-res, JPEG-compressed museum rug crop from a clean scheme."""
    w, h = int(scheme["w"]), int(scheme["h"])
    mat = rows_to_mat(scheme["rows"], w, h)

    # 1. Random natural dye palette + occasional color inversion (ground <-> body)
    pal = list(rng.choice(SYNTH_PALETTES_BGR))
    rng.shuffle(pal)
    pal_arr = np.array(pal, dtype=np.uint8)
    mapped = np.where(mat == 0, 0, np.where(mat == 1, 1, 2 + (mat - 2) % max(1, len(pal_arr) - 2)))
    base = pal_arr[np.clip(mapped, 0, len(pal_arr) - 1)]

    # Upscale to ~128px with nearest-neighbor then add wool pile texture + weft abrash
    scale = max(2, int(round(128.0 / max(w, h))))
    up = cv2.resize(base, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST).astype(np.float32)

    # Horizontal weft abrash & per-knot noise
    abrash = np.random.normal(0.0, rng.uniform(4.0, 12.0), size=(up.shape[0], 1, 1)).astype(np.float32)
    grain = np.random.normal(0.0, rng.uniform(6.0, 16.0), size=up.shape).astype(np.float32)
    up = np.clip(up + abrash + grain, 0, 255).astype(np.uint8)

    # 2. Geometric jitter: rotation, slight perspective warp, and random crop shift
    uh, uw = up.shape[:2]
    ang = rng.uniform(-14.0, 14.0)
    if rng.random() < 0.25:
        ang += rng.choice([90.0, 180.0, 270.0])
    M_rot = cv2.getRotationMatrix2D((uw / 2.0, uh / 2.0), ang, rng.uniform(0.86, 1.12))
    warped = cv2.warpAffine(up, M_rot, (uw, uh), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:
        warped = warped[:, ::-1].copy()

    # 3. Blur + downscale/upscale ("bad museum thumbnail") + JPEG compression artifacts
    k_blur = rng.choice([1, 3, 5, 7])
    if k_blur > 1:
        warped = cv2.GaussianBlur(warped, (k_blur, k_blur), rng.uniform(0.6, 1.8))
    if rng.random() < 0.65:
        low_s = rng.randint(36, 76)
        warped = cv2.resize(
            cv2.resize(warped, (low_s, low_s), interpolation=cv2.INTER_AREA),
            (uw, uh),
            interpolation=cv2.INTER_LINEAR,
        )
    if rng.random() < 0.7:
        q = rng.randint(28, 75)
        ok, enc = cv2.imencode(".jpg", warped, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            warped = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    # Random brightness/contrast shift
    alpha = rng.uniform(0.75, 1.25)
    beta = rng.uniform(-24.0, 24.0)
    warped = np.clip(warped.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 4. Random box jitter around center -> 112x112 oval crop
    dx = rng.uniform(-0.07, 0.07)
    dy = rng.uniform(-0.07, 0.07)
    bw = rng.uniform(0.66, 0.88)
    bh = rng.uniform(0.66, 0.88)
    box = [max(0.02, 0.5 - bw / 2.0 + dx), max(0.02, 0.5 - bh / 2.0 + dy), bw, bh]
    return crop_oval_bgr(warped, box, S=S, ctx=0.15)


class Dino3Wrapper(nn.Module):
    def __init__(self, timm_model: nn.Module) -> None:
        super().__init__()
        self.m = timm_model

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.m.forward_features(x)
        # timm DINOv3 returns (B, 1 + reg + patches, C); pool CLS + patch mean
        if feats.ndim == 3:
            cls_tok = feats[:, 0]
            patch_mean = feats[:, 5:].mean(dim=1) if feats.shape[1] > 5 else feats[:, 1:].mean(dim=1)
            vec = torch.cat([cls_tok, patch_mean], dim=1)
        else:
            vec = feats
        return F.normalize(vec.float(), dim=1)


class DomainAdapterHead(nn.Module):
    """Symmetric projection head mapping frozen DINOv3-S embeddings into a shared geometry space."""

    def __init__(self, in_dim: int = 768, out_dim: int = PROJ_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(512, out_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual blend preserves pretrained DINOv3-S geometry while suppressing color/blur gap
        proj = self.net(x)
        return F.normalize(proj, dim=1)


def load_dinov3_s(dev: str) -> Dino3Wrapper:
    import timm
    from safetensors.torch import load_file

    wf = Path("/content/dinov3_s.safetensors")
    if not wf.exists() and KEY:
        log("Скачиваю /api/open/wfile/dinov3_s …")
        wf.write_bytes(api_get("/api/open/wfile/dinov3_s"))
    m = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=not wf.exists(), num_classes=0)
    if wf.exists():
        m.load_state_dict(load_file(str(wf)), strict=False)
    return Dino3Wrapper(m).to(dev).eval()


def build_real_scheme_pairs(schemes: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Fetch confirmed real rug marks from /api/open/cards.zip and match to scheme IDs."""
    if not KEY:
        log("CPS_KEY не задан — пропускаю загрузку реальных пар из cards.zip (только синтетический бенчмарк).")
        return [], {}

    scheme_by_id = {s["id"]: idx for idx, s in enumerate(schemes) if s.get("id")}
    motif_to_scheme: Dict[str, int] = {}
    for idx, s in enumerate(schemes):
        for sid in s.get("site_ids") or []:
            motif_to_scheme.setdefault(str(sid).strip().lower(), idx)
        nm = (s.get("name") or "").strip().lower()
        if nm:
            motif_to_scheme.setdefault(nm, idx)

    log("Загружаю /api/open/cards.zip?live=1 …")
    zb = api_get("/api/open/cards.zip?live=1")
    z = zipfile.ZipFile(io.BytesIO(zb))
    rugs: Dict[str, Dict[str, Any]] = {}
    for fn in z.namelist():
        if fn.endswith(".json"):
            c = json.loads(z.read(fn))
            rugs[c.get("id") or Path(fn).stem] = c

    pairs: List[Dict[str, Any]] = []
    for rid, r in sorted(rugs.items()):
        for m in r.get("marks") or []:
            if m.get("status") != "confirmed" or not isinstance(m.get("box"), list) or len(m["box"]) != 4:
                continue
            sc_id = (m.get("scheme") or "").strip()
            s_idx: Optional[int] = scheme_by_id.get(sc_id)
            if s_idx is None:
                mot = (m.get("motif") or m.get("motif_text") or "").strip().lower()
                s_idx = motif_to_scheme.get(mot)
            if s_idx is not None:
                pairs.append({"rid": rid, "box": m["box"], "scheme_idx": s_idx, "scheme_id": schemes[s_idx]["id"]})

    # Download unique rect images needed for real pairs
    needed_rids = sorted({p["rid"] for p in pairs})
    img_cache: Dict[str, np.ndarray] = {}
    log(f"Найдено реальных пар схема<->кроп: {len(pairs)} на {len(needed_rids)} коврах. Скачиваю rect-фото…")
    for rid in needed_rids:
        try:
            raw = api_get(f"/api/open/file/rect/{urllib.parse.quote(rid, safe='')}.jpg", timeout=60)
            arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if arr is not None:
                img_cache[rid] = arr
        except Exception as exc:
            log(f"  skip {rid}: {exc}")

    valid_pairs = []
    for p in pairs:
        if p["rid"] in img_cache:
            img = img_cache[p["rid"]]
            p["crop_bgr"] = crop_oval_bgr(img, p["box"], S=OVAL_SIZE, ctx=0.15)
            p["img_ref"] = img
            valid_pairs.append(p)
    return valid_pairs, scheme_by_id


def rot8_views(img_bgr: np.ndarray) -> List[np.ndarray]:
    """8 dihedral symmetries (4 rotations x 2 flips) for orientation-invariant matching."""
    out = []
    for flip in (False, True):
        base = img_bgr[:, ::-1].copy() if flip else img_bgr
        for r in range(4):
            out.append(np.rot90(base, r).copy())
    return out


def compute_retrieval_metrics_sims(
    sims: np.ndarray,
    gt_indices: Sequence[int],
) -> Dict[str, float]:
    n_q = len(gt_indices)
    if n_q == 0:
        return {"n": 0, "top1": 0.0, "top5": 0.0, "top10": 0.0, "top20": 0.0, "mrr": 0.0}
    ranks = np.argsort(-sims, axis=1)
    t1 = t5 = t10 = t20 = 0
    rr_sum = 0.0
    for i, gt in enumerate(gt_indices):
        pos = int(np.where(ranks[i] == gt)[0][0]) + 1
        t1 += int(pos <= 1)
        t5 += int(pos <= 5)
        t10 += int(pos <= 10)
        t20 += int(pos <= 20)
        rr_sum += 1.0 / pos
    return {
        "n": n_q,
        "top1": round(t1 / n_q, 4),
        "top5": round(t5 / n_q, 4),
        "top10": round(t10 / n_q, 4),
        "top20": round(t20 / n_q, 4),
        "mrr": round(rr_sum / n_q, 4),
    }


@torch.no_grad()
def encode_images(dino: Dino3Wrapper, imgs_bgr: Sequence[np.ndarray], dev: str, bs: int = 64) -> torch.Tensor:
    outs: List[torch.Tensor] = []
    for i in range(0, len(imgs_bgr), bs):
        batch = torch.stack([prep_tensor(im) for im in imgs_bgr[i : i + bs]]).to(dev)
        outs.append(dino(batch).cpu())
    return torch.cat(outs, dim=0) if outs else torch.empty((0, 768))


def compute_retrieval_metrics(
    q_vecs: np.ndarray,
    g_vecs: np.ndarray,
    gt_indices: Sequence[int],
) -> Dict[str, float]:
    """Compute Top@1, Top@5, Top@10, Top@20, and MRR against full 1,141-scheme gallery."""
    sims = q_vecs @ g_vecs.T  # (N_q, N_g)
    n_q = len(gt_indices)
    if n_q == 0:
        return {"n": 0, "top1": 0.0, "top5": 0.0, "top10": 0.0, "top20": 0.0, "mrr": 0.0}

    ranks = np.argsort(-sims, axis=1)
    t1 = t5 = t10 = t20 = 0
    rr_sum = 0.0
    for i, gt in enumerate(gt_indices):
        pos = int(np.where(ranks[i] == gt)[0][0]) + 1
        t1 += int(pos <= 1)
        t5 += int(pos <= 5)
        t10 += int(pos <= 10)
        t20 += int(pos <= 20)
        rr_sum += 1.0 / pos
    return {
        "n": n_q,
        "top1": round(t1 / n_q, 4),
        "top5": round(t5 / n_q, 4),
        "top10": round(t10 / n_q, 4),
        "top20": round(t20 / n_q, 4),
        "mrr": round(rr_sum / n_q, 4),
    }


def main() -> int:
    ensure_deps()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log("Устройство:", dev)

    with gzip.open(SCHEMES_PATH, "rt", encoding="utf-8") as f:
        raw_schemes = json.load(f)
    schemes = [s for s in raw_schemes if s.get("id") and s.get("rows") and int(s.get("w", 0)) >= 5 and int(s.get("h", 0)) >= 5]
    log(f"Загружено схем Керимова: {len(schemes)}")

    dino = load_dinov3_s(dev)

    # 1. Precompute clean scheme gallery embeddings (raw & CLAHE gray)
    clean_ovals = [render_clean_scheme_oval(s, S=OVAL_SIZE) for s in schemes]
    clean_gray_ovals = [to_clahe_gray_bgr(im) for im in clean_ovals]
    emb_scheme_raw = encode_images(dino, clean_ovals, dev)
    emb_scheme_gray = encode_images(dino, clean_gray_ovals, dev)

    # 2. Load real pairs (split strictly by rug_id: 60% train boost, 40% held-out eval)
    real_pairs, _ = build_real_scheme_pairs(schemes)
    all_rids = sorted({p["rid"] for p in real_pairs})
    rng = random.Random(SEED)
    rng.shuffle(all_rids)
    split_at = int(0.6 * len(all_rids))
    train_rids = set(all_rids[:split_at])
    val_pairs = [p for p in real_pairs if p["rid"] not in train_rids]
    train_real_pairs = [p for p in real_pairs if p["rid"] in train_rids]
    log(f"Реальные пары: train={len(train_real_pairs)}, val_heldout={len(val_pairs)}")

    # Also build a fixed degraded synthetic validation set (200 schemes) for consistent tracking
    val_synth_idx = rng.sample(range(len(schemes)), min(200, len(schemes)))
    val_synth_ovals = [synthesize_degraded_photo_oval(schemes[i], rng, S=OVAL_SIZE) for i in val_synth_idx]
    emb_val_synth = encode_images(dino, val_synth_ovals, dev)

    if val_pairs:
        val_real_ovals = [p["crop_bgr"] for p in val_pairs]
        val_real_gray = [to_clahe_gray_bgr(im) for im in val_real_ovals]
        emb_val_real = encode_images(dino, val_real_ovals, dev)
        emb_val_real_gray = encode_images(dino, val_real_gray, dev)
        val_real_gt = [p["scheme_idx"] for p in val_pairs]
    else:
        emb_val_real = torch.empty((0, 768))
        emb_val_real_gray = torch.empty((0, 768))
        val_real_gt = []

    # 3. Train DomainAdapterHead with symmetric InfoNCE loss
    adapter = DomainAdapterHead(in_dim=emb_scheme_raw.shape[1], out_dim=PROJ_DIM).to(dev)
    opt = torch.optim.AdamW(adapter.parameters(), lr=LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    emb_scheme_dev = emb_scheme_raw.to(dev)
    real_train_embs = encode_images(dino, [p["crop_bgr"] for p in train_real_pairs], dev).to(dev) if train_real_pairs else None
    real_train_sidx = torch.tensor([p["scheme_idx"] for p in train_real_pairs], dtype=torch.long, device=dev) if train_real_pairs else None

    log(f"Обучаю DomainAdapterHead ({EPOCHS} эпох, dim={PROJ_DIM})…")
    precomputed_views: Optional[List[torch.Tensor]] = None
    if dev == "cpu":
        n_views = int(os.environ.get("ADAPTER_CPU_VIEWS", "4"))
        log(f"CPU-режим: предвычисляю {n_views} аугментированных видов на схему один раз…")
        precomputed_views = []
        for v in range(n_views):
            synth_ovals = [synthesize_degraded_photo_oval(s, rng, S=OVAL_SIZE) for s in schemes]
            precomputed_views.append(encode_images(dino, synth_ovals, dev))
            log(f"  вид {v + 1}/{n_views} закодирован")

    for epoch in range(1, EPOCHS + 1):
        adapter.train()
        if precomputed_views is not None:
            emb_synth = precomputed_views[(epoch - 1) % len(precomputed_views)].to(dev)
        else:
            synth_ovals = [synthesize_degraded_photo_oval(s, rng, S=OVAL_SIZE) for s in schemes]
            emb_synth = encode_images(dino, synth_ovals, dev).to(dev)

        perm = torch.randperm(len(schemes), device=dev)
        total_loss = 0.0
        steps = 0
        for i in range(0, len(schemes), BATCH_SIZE):
            idx = perm[i : i + BATCH_SIZE]
            if len(idx) < 4:
                continue
            z_clean = adapter(emb_scheme_dev[idx])
            z_deg = adapter(emb_synth[idx])
            scale = adapter.logit_scale.exp().clamp(max=60.0)
            logits = scale * (z_clean @ z_deg.T)
            targets = torch.arange(len(idx), device=dev)
            loss = 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))

            if real_train_embs is not None and len(real_train_embs) >= 8:
                r_pick = torch.randperm(len(real_train_embs), device=dev)[: min(32, len(real_train_embs))]
                zr_img = adapter(real_train_embs[r_pick])
                zr_sch = adapter(emb_scheme_dev[real_train_sidx[r_pick]])
                r_logits = scale * (zr_img @ zr_sch.T)
                r_tgt = torch.arange(len(r_pick), device=dev)
                loss = loss + 0.35 * 0.5 * (F.cross_entropy(r_logits, r_tgt) + F.cross_entropy(r_logits.T, r_tgt))

            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            steps += 1
        sched.step()
        if epoch in (1, EPOCHS // 2, EPOCHS):
            log(f"  epoch {epoch:2d}/{EPOCHS} | loss={total_loss / max(1, steps):.4f}")

    # Stage 2: Fine-tune on real museum crops with rot8 + box-jitter augmentations (balanced with synthetic replay)
    if real_train_embs is not None and len(real_train_embs) >= 16:
        log("Stage 2: Дообучаю адаптер на реальных коврах + rot8/jitter аугментациях…")
        real_aug_crops: List[np.ndarray] = []
        real_aug_sidx: List[int] = []
        for p in train_real_pairs:
            bx, by, bw, bh = p["box"]
            # Add 2 slight box-jittered / rotated views per real training crop
            for _ in range(2):
                jbox = [
                    max(0.0, bx + rng.uniform(-0.08, 0.08) * bw),
                    max(0.0, by + rng.uniform(-0.08, 0.08) * bh),
                    min(1.0, bw * rng.uniform(0.88, 1.14)),
                    min(1.0, bh * rng.uniform(0.88, 1.14)),
                ]
                c = crop_oval_bgr(p["img_ref"], jbox, S=OVAL_SIZE, ctx=0.15)
                if rng.random() < 0.5:
                    c = c[:, ::-1].copy()
                c = np.rot90(c, rng.randint(0, 3)).copy()
                real_aug_crops.append(c)
                real_aug_sidx.append(p["scheme_idx"])

        emb_real_aug = encode_images(dino, real_aug_crops, dev).to(dev)
        t_real_aug = torch.tensor(real_aug_sidx, dtype=torch.long, device=dev)
        all_real_embs = torch.cat([real_train_embs, emb_real_aug], dim=0)
        all_real_sidx = torch.cat([real_train_sidx, t_real_aug], dim=0)

        ft_opt = torch.optim.AdamW(adapter.parameters(), lr=1.2e-4, weight_decay=2e-2)
        ft_epochs = 16
        replay_view = precomputed_views[0].to(dev) if precomputed_views is not None else emb_scheme_dev
        for ep in range(1, ft_epochs + 1):
            adapter.train()
            r_perm = torch.randperm(len(all_real_embs), device=dev)
            for i in range(0, len(all_real_embs), 48):
                r_idx = r_perm[i : i + 48]
                if len(r_idx) < 4:
                    continue
                scale = adapter.logit_scale.exp().clamp(max=60.0)
                zr_img = adapter(all_real_embs[r_idx])
                zr_sch = adapter(emb_scheme_dev[all_real_sidx[r_idx]])
                # Contrastive loss against all 1,098 schemes (prevents collapsing to frequent schemes!)
                logits_all = scale * (zr_img @ adapter(emb_scheme_dev).T)
                loss_real = F.cross_entropy(logits_all, all_real_sidx[r_idx])

                # Replay synthetic schemes so unseen Kerimov schemes remain sharp
                s_idx = torch.randperm(len(schemes), device=dev)[:32]
                zc = adapter(emb_scheme_dev[s_idx])
                zd = adapter(replay_view[s_idx])
                s_log = scale * (zc @ zd.T)
                s_tgt = torch.arange(len(s_idx), device=dev)
                loss_rep = 0.5 * (F.cross_entropy(s_log, s_tgt) + F.cross_entropy(s_log.T, s_tgt))

                loss = loss_real + 0.35 * loss_rep
                ft_opt.zero_grad()
                loss.backward()
                ft_opt.step()
        log("  Stage 2 завершён.")

    # 4. Benchmark: Baseline DINOv3-S vs CLAHE Gray vs Domain Adapter (1-view and rot8 TTA)
    adapter.eval()
    with torch.no_grad():
        g_base = emb_scheme_raw.numpy()
        g_gray = emb_scheme_gray.numpy()
        g_adap = adapter(emb_scheme_dev).cpu().numpy()

        q_synth_base = emb_val_synth.numpy()
        q_synth_adap = adapter(emb_val_synth.to(dev)).cpu().numpy()

        results: Dict[str, Any] = {
            "schemes_count": len(schemes),
            "epochs": EPOCHS,
            "proj_dim": PROJ_DIM,
            "synthetic_degraded_200": {
                "baseline_dinov3s": compute_retrieval_metrics(q_synth_base, g_base, val_synth_idx),
                "adapter_dinov3s": compute_retrieval_metrics(q_synth_adap, g_adap, val_synth_idx),
            },
        }

        if len(val_real_gt) > 0:
            q_real_base = emb_val_real.numpy()
            q_real_gray = emb_val_real_gray.numpy()
            q_real_adap = adapter(emb_val_real.to(dev)).cpu().numpy()

            # Compute rot8 TTA embeddings for held-out real crops
            log(f"Считаю rot8 TTA на {len(val_pairs)} отложенных реальных кропах…")
            rot8_flat = [v for p in val_pairs for v in rot8_views(p["crop_bgr"])]
            emb_rot8 = encode_images(dino, rot8_flat, dev)
            emb_rot8_adap = adapter(emb_rot8.to(dev)).cpu().numpy().reshape(len(val_pairs), 8, -1)
            emb_rot8_base = emb_rot8.numpy().reshape(len(val_pairs), 8, -1)

            sims_base_rot8 = np.max(np.einsum("nqd,gd->nqg", emb_rot8_base, g_base), axis=1)
            sims_adap_rot8 = np.max(np.einsum("nqd,gd->nqg", emb_rot8_adap, g_adap), axis=1)

            results["real_heldout_crops"] = {
                "baseline_dinov3s": compute_retrieval_metrics(q_real_base, g_base, val_real_gt),
                "baseline_dinov3s_rot8": compute_retrieval_metrics_sims(sims_base_rot8, val_real_gt),
                "baseline_clahe_gray": compute_retrieval_metrics(q_real_gray, g_gray, val_real_gt),
                "adapter_dinov3s_1view": compute_retrieval_metrics(q_real_adap, g_adap, val_real_gt),
                "adapter_dinov3s_rot8": compute_retrieval_metrics_sims(sims_adap_rot8, val_real_gt),
            }

            # Sample concrete real-data predictions for inspection
            sample_preds = []
            top_idx = np.argsort(-sims_adap_rot8, axis=1)[:, :3]
            for i in range(min(15, len(val_pairs))):
                gt_s = schemes[val_real_gt[i]]
                preds = [
                    {
                        "scheme_id": schemes[j]["id"],
                        "name": schemes[j].get("name", ""),
                        "score": round(float(sims_adap_rot8[i, j]), 3),
                    }
                    for j in top_idx[i]
                ]
                sample_preds.append(
                    {
                        "rug_id": val_pairs[i]["rid"],
                        "gt_scheme": gt_s["id"],
                        "gt_name": gt_s.get("name", ""),
                        "hit_top3": val_real_gt[i] in top_idx[i],
                        "top3": preds,
                    }
                )
            results["sample_real_predictions"] = sample_preds

    # Save weights + A/B report
    WEIGHTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": adapter.state_dict(), "proj_dim": PROJ_DIM, "epochs": EPOCHS}, WEIGHTS_OUT)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "kerimov_adapter_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Поисковый адаптер «Схема Керимова ↔ Плохое фото» (DINOv3-S + овал 112×112)",
        "",
        f"- Галерея: **{len(schemes)}** схем Керимова (`1` вектор на схему, без перебора палитр)",
        f"- Обучение: {EPOCHS} эпох InfoNCE (`proj_dim={PROJ_DIM}`)",
        "",
        "## Синтетический стресс-тест (200 размытых/перекрашенных схем)",
        "| Метод | Top@1 | Top@5 | Top@10 | Top@20 | MRR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, lbl in (("baseline_dinov3s", "Прод DINOv3-S (без адаптера)"), ("adapter_dinov3s", "Эксперимент: DINOv3-S + Адаптер")):
        m = results["synthetic_degraded_200"][k]
        lines.append(f"| {lbl} | {m['top1']:.1%} | {m['top5']:.1%} | {m['top10']:.1%} | {m['top20']:.1%} | {m['mrr']:.3f} |")

    if "real_heldout_crops" in results:
        lines.extend(
            [
                "",
                f"## Отложенные реальные музейные кропы (`N={results['real_heldout_crops']['baseline_dinov3s']['n']}`)",
                "| Метод | Top@1 | Top@5 | Top@10 | Top@20 | MRR |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for k, lbl in (
            ("baseline_dinov3s", "Прод DINOv3-S (цвет)"),
            ("baseline_dinov3s_rot8", "Прод DINOv3-S + rot8 TTA"),
            ("baseline_clahe_gray", "DINOv3-S (Ч/Б CLAHE)"),
            ("adapter_dinov3s_1view", "Эксперимент: Адаптер (1 вид)"),
            ("adapter_dinov3s_rot8", "Эксперимент: Адаптер + rot8 TTA"),
        ):
            m = results["real_heldout_crops"][k]
            lines.append(f"| {lbl} | {m['top1']:.1%} | {m['top5']:.1%} | {m['top10']:.1%} | {m['top20']:.1%} | {m['mrr']:.3f} |")

    (OUT_DIR / "kerimov_adapter_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("Готово! Отчёт сохранён в", OUT_DIR / "kerimov_adapter_report.md")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
