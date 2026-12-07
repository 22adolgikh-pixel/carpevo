"""Colab T4: Strict Leave-Scheme-Out + Leave-Carpet-Out test on 76 Gold Pool queries.

Evaluates:
  1. Zero-shot `wool_synth` (`B2`)
  2. Standard GroupKFold-by-carpet (`C1` / `C2`) broken down into `seen_scheme` (62) vs `unseen_scheme` (14)
  3. Strict Leave-Scheme-Out (`D1` / `D2` blend), where ALL training marks of any `scheme_id` present in
     the validation fold are ALSO removed from training (100% unseen schemes!).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.1f}s]", *a, flush=True)


def parse_mat(it):
    rows = it.get("rows") or []
    if not rows:
        return np.zeros((max(1, int(it.get("h") or 1)), max(1, int(it.get("w") or 1))), dtype=np.int32)
    h, w = len(rows), max(len(r) for r in rows)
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
    sq = np.pad(rgb_arr, (((side - h) // 2, side - h - (side - h) // 2), ((side - w) // 2, side - w - (side - w) // 2), (0, 0)), mode="edge")
    ctx_p = max(1, int(round(side * 0.15)))
    sq = np.pad(sq, ((ctx_p, ctx_p), (ctx_p, ctx_p), (0, 0)), mode="edge")
    arr = np.asarray(Image.fromarray(sq).resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)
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
        vec = F.normalize(torch.cat([f[:, 0], f[:, npre:].mean(dim=1)], dim=1), dim=1)
        embs.append(vec.cpu())
    return torch.cat(embs, dim=0)


class ResidualProjector(nn.Module):
    def __init__(self, dim: int = 768, hidden: int = 512, out_dim: int = 256, drop: float = 0.25):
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
        return F.normalize(h + 0.35 * self.photo_delta(F.gelu(h)), dim=-1)

    def encode_wool(self, x: torch.Tensor) -> torch.Tensor:
        h = self.shared(x) + self.skip(x)
        return F.normalize(h + 0.35 * self.wool_delta(F.gelu(h)), dim=-1)


def train_fold(train_crop_embs, train_targets, wool_embs, device, epochs=28, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    N, P, D = wool_embs.shape
    model = ResidualProjector(dim=D).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    wool_dev = wool_embs.to(device)
    tr_x = train_crop_embs.to(device)
    tr_y = train_targets.to(device)
    M_tr = tr_x.shape[0]
    bs = min(128, M_tr)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(M_tr, device=device)
        for i in range(0, M_tr, bs):
            b_idx = perm[i : i + bs]
            r_idx = torch.randint(0, 4, (len(b_idx),), device=device)
            xb = F.normalize(tr_x[b_idx, r_idx] + 0.015 * torch.randn_like(tr_x[b_idx, r_idx]), dim=-1)
            yb = tr_y[b_idx]

            p_sel = torch.randint(0, P, (N,), device=device)
            wb = model.encode_wool(wool_dev[torch.arange(N, device=device), p_sel])
            zb = model.encode_photo(xb)
            scale = model.logit_scale.exp().clamp(max=45.0)
            loss_r2w = F.cross_entropy(scale * (zb @ wb.T), yb, label_smoothing=0.05)

            p1 = torch.randint(0, P, (N,), device=device)
            p2 = (p1 + torch.randint(1, P, (N,), device=device)) % P
            w1 = model.encode_wool(wool_dev[torch.arange(N, device=device), p1])
            w2 = model.encode_wool(wool_dev[torch.arange(N, device=device), p2])
            loss_w2w = F.cross_entropy(scale * (w1 @ w2.T), torch.arange(N, device=device), label_smoothing=0.05)

            loss = loss_r2w + 0.35 * loss_w2w
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def metrics_from_ranks(ranks):
    if not ranks:
        return {}
    arr = np.array(ranks, dtype=np.float32)
    return {
        "n": len(ranks),
        "hit1": round(100.0 * float((arr <= 1).mean()), 1),
        "hit5": round(100.0 * float((arr <= 5).mean()), 1),
        "hit10": round(100.0 * float((arr <= 10).mean()), 1),
        "hit20": round(100.0 * float((arr <= 20).mean()), 1),
        "mrr": round(float((1.0 / arr).mean()), 4),
        "med": round(float(np.median(arr)), 1),
    }


def main():
    work = Path("/content/wool_mlp_bench")
    sys.path.insert(0, str(work))
    import timm
    import wool_synth as WS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    n_pal = len(CURATED_PALETTES)
    wool_imgs = []
    for idx, it in enumerate(items):
        mat = parse_mat(it)
        px_k = 4 if max(mat.shape) <= 32 else (3 if max(mat.shape) <= 56 else 2)
        for p_i, pal in enumerate(CURATED_PALETTES):
            wool_imgs.append(oval_112(WS.render_wool_pile(mat, pal, px_per_knot=px_k, seed=idx * 17 + p_i), size=112))
    wool_embs = embed_batch(backbone, wool_imgs, device).reshape(N, n_pal, -1)

    records = json.loads((work / "records.json").read_text(encoding="utf-8"))
    c_imgs = []
    for rec in records:
        im = np.asarray(Image.open(work / rec["file"]).convert("RGB"))
        for rk in range(4):
            c_imgs.append(np.ascontiguousarray(np.rot90(im, rk)))
    crop_embs = embed_batch(backbone, c_imgs, device).reshape(len(records), 4, -1)
    log("Embeddings ready.")

    eval_indices = [i for i, r in enumerate(records) if r["is_eval_76"]]
    eval_rids = sorted({records[i]["rid"] for i in eval_indices})
    rid_to_fold = {rid: idx % 5 for idx, rid in enumerate(eval_rids)}
    asp_s = np.maximum(sch_wh[:, 0] / sch_wh[:, 1], sch_wh[:, 1] / sch_wh[:, 0])

    def get_rank(scores, target_sid, target_motif):
        order = np.argsort(-scores)
        seen = set()
        rank = 0
        for idx in order:
            f = sch_fam[idx]
            if f in seen:
                continue
            seen.add(f)
            rank += 1
            if sids[idx] == target_sid or sch_motif[idx] == target_motif:
                return rank
        return rank + 1

    wool_np = wool_embs.numpy()
    crop_np = crop_embs.numpy()

    ranks_zs_seen, ranks_zs_unseen = [], []
    ranks_c1_seen, ranks_c1_unseen = [], []
    ranks_lso_zs, ranks_lso_mlp, ranks_lso_blend = [], [], []

    for fold in range(5):
        val_rids = {rid for rid, f in rid_to_fold.items() if f == fold}
        val_eval_idx = [i for i in eval_indices if records[i]["rid"] in val_rids]
        val_schemes = {records[i]["scheme_id"] for i in val_eval_idx}

        # 1) Standard GroupKFold (leave-carpet-out)
        tr_idx = [i for i, r in enumerate(records) if r["rid"] not in val_rids]
        tr_sids = {records[i]["scheme_id"] for i in tr_idx}
        proj_c1 = train_fold(crop_embs[tr_idx], torch.tensor([sid_to_idx[records[i]["scheme_id"]] for i in tr_idx]), wool_embs, device, epochs=28, seed=42 + fold)
        with torch.no_grad():
            w_c1 = proj_c1.encode_wool(wool_embs.to(device).reshape(-1, 768)).reshape(N, n_pal, -1).cpu().numpy()
            q_c1 = proj_c1.encode_photo(crop_embs[val_eval_idx].to(device).reshape(-1, 768)).reshape(len(val_eval_idx), 4, -1).cpu().numpy()

        # 2) Strict Leave-Scheme-Out (exclude BOTH val_rids AND val_schemes!)
        tr_lso = [i for i, r in enumerate(records) if r["rid"] not in val_rids and r["scheme_id"] not in val_schemes]
        proj_lso = train_fold(crop_embs[tr_lso], torch.tensor([sid_to_idx[records[i]["scheme_id"]] for i in tr_lso]), wool_embs, device, epochs=28, seed=100 + fold)
        with torch.no_grad():
            w_lso = proj_lso.encode_wool(wool_embs.to(device).reshape(-1, 768)).reshape(N, n_pal, -1).cpu().numpy()
            q_lso = proj_lso.encode_photo(crop_embs[val_eval_idx].to(device).reshape(-1, 768)).reshape(len(val_eval_idx), 4, -1).cpu().numpy()

        for k, gi in enumerate(val_eval_idx):
            rec = records[gi]
            asp_c = max(float(rec["aspect"]), 1.0 / max(float(rec["aspect"]), 1e-3))
            asp_pen = np.exp(-0.35 * np.abs(np.log(asp_c / np.maximum(asp_s, 1e-3))))
            ks_fac = np.array(rec["ks_fac"], dtype=np.float32)

            s_zs = np.sort(np.einsum("npd,rd->npr", wool_np, crop_np[gi]).max(axis=2), axis=1)
            sim_zs = 0.6 * s_zs[:, -1] + 0.4 * s_zs[:, -2]

            s_c1 = np.sort(np.einsum("npd,rd->npr", w_c1, q_c1[k]).max(axis=2), axis=1)
            sim_c1 = 0.6 * s_c1[:, -1] + 0.4 * s_c1[:, -2]

            s_lso = np.sort(np.einsum("npd,rd->npr", w_lso, q_lso[k]).max(axis=2), axis=1)
            sim_lso = 0.6 * s_lso[:, -1] + 0.4 * s_lso[:, -2]

            rk_zs = get_rank(np.maximum(sim_zs, 0.0) * (0.75 + 0.25 * asp_pen) * ks_fac, rec["scheme_id"], rec["motif"])
            rk_c1 = get_rank(np.maximum(sim_c1, 0.0) * (0.75 + 0.25 * asp_pen) * ks_fac, rec["scheme_id"], rec["motif"])
            rk_lso = get_rank(np.maximum(sim_lso, 0.0) * (0.75 + 0.25 * asp_pen) * ks_fac, rec["scheme_id"], rec["motif"])
            rk_lso_bl = get_rank(np.maximum(0.5 * sim_lso + 0.5 * sim_zs, 0.0) * (0.75 + 0.25 * asp_pen) * ks_fac, rec["scheme_id"], rec["motif"])

            if rec["scheme_id"] in tr_sids:
                ranks_zs_seen.append(rk_zs)
                ranks_c1_seen.append(rk_c1)
            else:
                ranks_zs_unseen.append(rk_zs)
                ranks_c1_unseen.append(rk_c1)

            ranks_lso_zs.append(rk_zs)
            ranks_lso_mlp.append(rk_lso)
            ranks_lso_blend.append(rk_lso_bl)

        log(f"Fold {fold} done (LSO train={len(tr_lso)} marks)")

    out = {
        "GroupKFold_seen_62": {"B2_zs": metrics_from_ranks(ranks_zs_seen), "C1_mlp": metrics_from_ranks(ranks_c1_seen)},
        "GroupKFold_unseen_14": {"B2_zs": metrics_from_ranks(ranks_zs_unseen), "C1_mlp": metrics_from_ranks(ranks_c1_unseen)},
        "Strict_Leave_Scheme_Out_76": {
            "B2_zs": metrics_from_ranks(ranks_lso_zs),
            "D1_lso_mlp": metrics_from_ranks(ranks_lso_mlp),
            "D2_lso_blend_50_50": metrics_from_ranks(ranks_lso_blend),
        },
    }
    Path("/content/wool_lso_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("LSO_JSON_START")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("LSO_JSON_END")


if __name__ == "__main__":
    main()
