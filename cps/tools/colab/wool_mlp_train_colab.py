"""Colab T4: Train & 5-fold GroupKFold-evaluate MLP InfoNCE Projector over frozen DINOv3-S.

Bridges real carpet crops <-> synthetic `wool_synth` scheme bank across 1,183 schemes:
  - Joint InfoNCE loss:
      1) Real crop -> all 1,183 schemes in `wool_synth` bank (Sim-to-Real alignment)
      2) Palette-consistency InfoNCE across ALL 1,183 schemes (preserves unseen schemes!)
  - Strict 5-fold GroupKFold by carpet `rid` (zero carpet leakage between train and eval)
    evaluating out-of-fold on the exact 76 Gold Pool queries (`is_eval_76=True`).
  - Also trains a final full-data projector and saves `wool_mlp_results.json` + `wool_mlp_projector.pt`.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.1f}s]", *a, flush=True)


def ensure_pkgs():
    try:
        import timm  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "timm"])


def parse_mat(it):
    rows = it.get("rows") or []
    if not rows:
        return np.zeros((max(1, int(it.get("h") or 1)), max(1, int(it.get("w") or 1))), dtype=np.int32)
    h = len(rows)
    w = max(len(r) for r in rows)
    mat = np.zeros((h, w), dtype=np.int32)
    for y, r in enumerate(rows):
        for x, ch in enumerate(r):
            if ch == "." or ch == "0":
                mat[y, x] = 0
            elif ch.isdigit():
                mat[y, x] = int(ch)
            elif "a" <= ch.lower() <= "z":
                mat[y, x] = 10 + ord(ch.lower()) - ord("a")
    return mat


def oval_112(rgb_arr, size=112):
    h, w = rgb_arr.shape[:2]
    side = max(h, w)
    pad_t = (side - h) // 2
    pad_b = side - h - pad_t
    pad_l = (side - w) // 2
    pad_r = side - w - pad_l
    sq = np.pad(rgb_arr, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="edge")
    ctx_p = max(1, int(round(side * 0.15)))
    sq = np.pad(sq, ((ctx_p, ctx_p), (ctx_p, ctx_p), (0, 0)), mode="edge")
    im = Image.fromarray(sq).resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.uint8)
    mask_im = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask_im)
    rx = max(2, int(round(w / (side * 1.3) * size / 2.0)))
    ry = max(2, int(round(h / (side * 1.3) * size / 2.0)))
    c = size // 2
    draw.ellipse((c - rx, c - ry, c + rx, c + ry), fill=255)
    m = np.asarray(mask_im, dtype=np.uint8)
    return np.where(m[:, :, None] > 0, arr, np.uint8(127))


CURATED_PALETTES = [
    ["#efe6d2", "#231e20", "#a83228", "#223656", "#cfa03f", "#56829b", "#3c684b"],
    ["#a83228", "#231e20", "#efe6d2", "#223656", "#cfa03f", "#56829b", "#3c684b"],
    ["#223656", "#efe6d2", "#a83228", "#cfa03f", "#56829b", "#231e20", "#3c684b"],
    ["#231e20", "#cfa03f", "#a83228", "#efe6d2", "#56829b", "#3c684b", "#b59673"],
    ["#6e1f1d", "#efe6d2", "#56829b", "#cfa03f", "#231e20", "#3c684b", "#c96f55"],
    ["#b59673", "#231e20", "#6e1f1d", "#223656", "#efe6d2", "#cfa03f", "#3c684b"],
]


@torch.no_grad()
def embed_batch(model, imgs_rgb, device, batch_size=256):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    embs = []
    for i in range(0, len(imgs_rgb), batch_size):
        arr = np.stack(imgs_rgb[i : i + batch_size], axis=0)
        x = torch.from_numpy(arr).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        x = (x - mean) / std
        f = model.forward_features(x)
        npre = getattr(model, "num_prefix_tokens", 1)
        vec = torch.cat([f[:, 0], f[:, npre:].mean(dim=1)], dim=1)
        vec = F.normalize(vec, dim=1)
        embs.append(vec.cpu())
    return torch.cat(embs, dim=0)


class ResidualProjector(nn.Module):
    """Lightweight Sim-to-Real residual MLP projector with domain bias."""

    def __init__(self, dim: int = 768, hidden: int = 512, out_dim: int = 256, drop: float = 0.2):
        super().__init__()
        self.shared = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(drop),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, out_dim),
        )
        self.skip = nn.Linear(dim, out_dim, bias=False)
        self.photo_delta = nn.Linear(out_dim, out_dim)
        self.wool_delta = nn.Linear(out_dim, out_dim)
        nn.init.zeros_(self.photo_delta.weight)
        nn.init.zeros_(self.photo_delta.bias)
        nn.init.zeros_(self.wool_delta.weight)
        nn.init.zeros_(self.wool_delta.bias)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(18.0), dtype=torch.float32))

    def encode_photo(self, x: torch.Tensor) -> torch.Tensor:
        h = self.shared(x) + self.skip(x)
        h = h + 0.35 * self.photo_delta(F.gelu(h))
        return F.normalize(h, dim=-1)

    def encode_wool(self, x: torch.Tensor) -> torch.Tensor:
        h = self.shared(x) + self.skip(x)
        h = h + 0.35 * self.wool_delta(F.gelu(h))
        return F.normalize(h, dim=-1)


def metrics_from_ranks(ranks):
    arr = np.array(ranks, dtype=np.float32)
    return {
        "hit1": round(100.0 * float((arr <= 1).mean()), 1),
        "hit5": round(100.0 * float((arr <= 5).mean()), 1),
        "hit10": round(100.0 * float((arr <= 10).mean()), 1),
        "hit20": round(100.0 * float((arr <= 20).mean()), 1),
        "mrr": round(float((1.0 / arr).mean()), 4),
        "med": round(float(np.median(arr)), 1),
    }


def train_fold(
    train_crop_embs: torch.Tensor,  # [M_tr, 4, D]
    train_targets: torch.Tensor,    # [M_tr] scheme index in 0..N-1
    wool_embs: torch.Tensor,        # [N, P, D]
    device: torch.device,
    epochs: int = 28,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    N, P, D = wool_embs.shape
    model = ResidualProjector(dim=D, hidden=512, out_dim=256, drop=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    wool_dev = wool_embs.to(device)  # [N, P, D]
    tr_x = train_crop_embs.to(device)
    tr_y = train_targets.to(device)
    M_tr = tr_x.shape[0]
    bs = min(128, M_tr)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(M_tr, device=device)
        for i in range(0, M_tr, bs):
            b_idx = perm[i : i + bs]
            # Pick random rotation of each real crop + slight Gaussian feature jitter
            r_idx = torch.randint(0, 4, (len(b_idx),), device=device)
            xb = tr_x[b_idx, r_idx]
            xb = F.normalize(xb + 0.015 * torch.randn_like(xb), dim=-1)
            yb = tr_y[b_idx]

            # Build full 1,183-scheme wool prototype bank using random palette per scheme
            p_sel = torch.randint(0, P, (N,), device=device)
            wb = model.encode_wool(wool_dev[torch.arange(N, device=device), p_sel])  # [N, 256]
            zb = model.encode_photo(xb)  # [B, 256]

            scale = model.logit_scale.exp().clamp(max=45.0)
            logits_r2w = scale * (zb @ wb.T)  # [B, N]
            loss_r2w = F.cross_entropy(logits_r2w, yb, label_smoothing=0.05)

            # Palette-consistency InfoNCE across ALL 1,183 schemes (keeps unseen schemes sharp!)
            p1 = torch.randint(0, P, (N,), device=device)
            p2 = (p1 + torch.randint(1, P, (N,), device=device)) % P
            w1 = model.encode_wool(wool_dev[torch.arange(N, device=device), p1])
            w2 = model.encode_wool(wool_dev[torch.arange(N, device=device), p2])
            logits_w2w = scale * (w1 @ w2.T)
            loss_w2w = F.cross_entropy(logits_w2w, torch.arange(N, device=device), label_smoothing=0.05)

            loss = loss_r2w + 0.35 * loss_w2w
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    return model


@torch.no_grad()
def eval_queries(
    model: ResidualProjector,
    q_embs: torch.Tensor,      # [Q, 4, D]
    wool_embs: torch.Tensor,   # [N, P, D]
    device: torch.device,
):
    N, P, D = wool_embs.shape
    w_proj = model.encode_wool(wool_embs.to(device).reshape(-1, D)).reshape(N, P, -1).cpu().numpy()
    q_proj = model.encode_photo(q_embs.to(device).reshape(-1, D)).reshape(q_embs.shape[0], 4, -1).cpu().numpy()
    return q_proj, w_proj


def main():
    ensure_pkgs()
    work = Path("/content/wool_mlp_bench")
    work.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("/content/_wool_mlp_payload.zip", "r") as zf:
        zf.extractall(work)
    sys.path.insert(0, str(work))
    import wool_synth as WS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("Device:", device)

    import timm
    backbone = timm.create_model(
        "vit_small_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0, img_size=112, dynamic_img_size=True
    ).to(device).eval()

    bundle = json.loads((work / "pixel_schemes_bundle_v2.json").read_text(encoding="utf-8"))
    items = bundle["items"]
    N = len(items)
    sids = [it["id"] for it in items]
    sid_to_idx = {sid: i for i, sid in enumerate(sids)}
    sch_wh = np.array([[max(1, int(it.get("w") or 1)), max(1, int(it.get("h") or 1))] for it in items], dtype=np.float32)
    sch_motif = [(it.get("motif") or it.get("az_name") or it.get("name") or it["id"]).strip().lower() for it in items]

    # Strict B&W <-> color family dedup (sim >= 0.95)
    kin = json.loads((work / "scheme_kinship.json").read_text(encoding="utf-8"))
    parent = {sid: sid for sid in sids}

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    for pr in kin.get("bw_color_pairs") or []:
        if float(pr.get("sim") or 0.0) >= 0.95 and pr["a"] in parent and pr["b"] in parent:
            ra, rb = find(pr["a"]), find(pr["b"])
            if ra != rb:
                parent[rb] = ra
    sch_fam = [find(sid) for sid in sids]

    # 1. Render & embed synthetic wool bank (1,183 x 6 = 7,098)
    n_pal = len(CURATED_PALETTES)
    log(f"Rendering {N} x {n_pal} synthetic wool schemes...")
    wool_imgs = []
    for idx, it in enumerate(items):
        mat = parse_mat(it)
        px_k = 4 if max(mat.shape) <= 32 else (3 if max(mat.shape) <= 56 else 2)
        for p_i, pal in enumerate(CURATED_PALETTES):
            wool_imgs.append(oval_112(WS.render_wool_pile(mat, pal, px_per_knot=px_k, seed=idx * 17 + p_i), size=112))
    wool_embs = embed_batch(backbone, wool_imgs, device).reshape(N, n_pal, -1)
    log("Wool embeddings:", tuple(wool_embs.shape))

    # 2. Embed ALL real crops (4 rotations each)
    records = json.loads((work / "records.json").read_text(encoding="utf-8"))
    log(f"Embedding {len(records)} real crops (x4 rotations)...")
    c_imgs = []
    for rec in records:
        im = np.asarray(Image.open(work / rec["file"]).convert("RGB"))
        for rk in range(4):
            c_imgs.append(np.ascontiguousarray(np.rot90(im, rk)))
    crop_embs = embed_batch(backbone, c_imgs, device).reshape(len(records), 4, -1)
    log("Crop embeddings:", tuple(crop_embs.shape))

    # 3. Assign 5 deterministic folds grouped by carpet `rid` across the 41 Gold Pool eval rugs
    eval_indices = [i for i, r in enumerate(records) if r["is_eval_76"]]
    eval_rids = sorted({records[i]["rid"] for i in eval_indices})
    rid_to_fold = {rid: idx % 5 for idx, rid in enumerate(eval_rids)}

    asp_s = np.maximum(sch_wh[:, 0] / sch_wh[:, 1], sch_wh[:, 1] / sch_wh[:, 0])

    def get_rank(scores, target_sid, target_motif, dedup_fam=True):
        order = np.argsort(-scores)
        seen = set()
        rank = 0
        for idx in order:
            if dedup_fam:
                f = sch_fam[idx]
                if f in seen:
                    continue
                seen.add(f)
            rank += 1
            if sids[idx] == target_sid or sch_motif[idx] == target_motif:
                return rank
        return rank + 1

    # Evaluate zero-shot B2 vs 5-fold Out-of-Fold MLP Projector (pure + blend with zero-shot)
    ranks_zs, ranks_mlp, ranks_blend = [], [], []
    wool_np = wool_embs.numpy()
    crop_np = crop_embs.numpy()

    for fold in range(5):
        val_rids = {rid for rid, f in rid_to_fold.items() if f == fold}
        tr_idx = [i for i, r in enumerate(records) if r["rid"] not in val_rids]
        val_eval_idx = [i for i in eval_indices if records[i]["rid"] in val_rids]

        tr_x = crop_embs[tr_idx]
        tr_y = torch.tensor([sid_to_idx[records[i]["scheme_id"]] for i in tr_idx], dtype=torch.long)
        log(f"Fold {fold}: train={len(tr_idx)} marks ({len({records[i]['rid'] for i in tr_idx})} rugs), val={len(val_eval_idx)} queries ({len(val_rids)} rugs)")

        proj = train_fold(tr_x, tr_y, wool_embs, device=device, epochs=28, seed=42 + fold)
        q_proj, w_proj = eval_queries(proj, crop_embs[val_eval_idx], wool_embs, device=device)

        for local_k, gi in enumerate(val_eval_idx):
            rec = records[gi]
            # Zero-shot similarity
            sim_zs_wp = np.einsum("npd,rd->npr", wool_np, crop_np[gi]).max(axis=2)
            zs_sorted = np.sort(sim_zs_wp, axis=1)
            sim_zs = 0.6 * zs_sorted[:, -1] + 0.4 * zs_sorted[:, -2]

            # MLP Projector similarity
            sim_mlp_wp = np.einsum("npd,rd->npr", w_proj, q_proj[local_k]).max(axis=2)
            mlp_sorted = np.sort(sim_mlp_wp, axis=1)
            sim_mlp = 0.6 * mlp_sorted[:, -1] + 0.4 * mlp_sorted[:, -2]

            asp_c = max(float(rec["aspect"]), 1.0 / max(float(rec["aspect"]), 1e-3))
            asp_pen = np.exp(-0.35 * np.abs(np.log(asp_c / np.maximum(asp_s, 1e-3))))
            ks_fac = np.array(rec["ks_fac"], dtype=np.float32)

            sc_zs = np.maximum(sim_zs, 0.0) * (0.75 + 0.25 * asp_pen) * ks_fac
            sc_mlp = np.maximum(sim_mlp, 0.0) * (0.75 + 0.25 * asp_pen) * ks_fac
            sc_blend = np.maximum(0.65 * sim_mlp + 0.35 * sim_zs, 0.0) * (0.75 + 0.25 * asp_pen) * ks_fac

            ranks_zs.append(get_rank(sc_zs, rec["scheme_id"], rec["motif"], dedup_fam=True))
            ranks_mlp.append(get_rank(sc_mlp, rec["scheme_id"], rec["motif"], dedup_fam=True))
            ranks_blend.append(get_rank(sc_blend, rec["scheme_id"], rec["motif"], dedup_fam=True))

    # Train final full-data projector for production deployment
    all_y = torch.tensor([sid_to_idx[r["scheme_id"]] for r in records], dtype=torch.long)
    full_proj = train_fold(crop_embs, all_y, wool_embs, device=device, epochs=28, seed=99)
    torch.save(full_proj.cpu().state_dict(), "/content/wool_mlp_projector.pt")

    res = {
        "n_eval_queries": len(eval_indices),
        "n_total_train_marks": len(records),
        "n_total_rugs": len({r["rid"] for r in records}),
        "elapsed_s": round(time.time() - T0, 1),
        "B2_zero_shot_wool": metrics_from_ranks(ranks_zs),
        "C1_mlp_infonce_oof": metrics_from_ranks(ranks_mlp),
        "C2_blend_mlp_zs_oof": metrics_from_ranks(ranks_blend),
    }
    Path("/content/wool_mlp_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("RESULT_JSON_START")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print("RESULT_JSON_END")


if __name__ == "__main__":
    main()
