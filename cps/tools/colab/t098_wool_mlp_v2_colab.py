"""Colab T4 (`T-098`): Wool MLP v2 with Multi-Region Sub-Color Sim-to-Real Synthesis.

Improvements over Wool MLP v1 (`wool_mlp_train_colab.py`):
  1. Multi-region sub-coloring: splits disconnected fill/bg pockets of B&W schemes
     so inner petals/centers vary color like real woven carpets.
  2. Realistic framing jitter (+-7% crop shift + light blur) on synthetic wool renders.
  3. Evaluates BOTH 5-fold GroupKFold OOF AND strict Leave-Scheme-Out (LSO) on 76 Gold Pool queries.
  4. Exports pure-numpy `wool_mlp_bank_v2.npz` compatible with `cps/wool_scheme_search.py`.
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
from PIL import Image, ImageDraw, ImageFilter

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


def split_subregions(mat: np.ndarray, outline_idx: int = 1, min_px: int = 5) -> np.ndarray:
    """Split disconnected pockets into distinct sub-region IDs for multi-color wool synthesis."""
    h, w = mat.shape
    if len(np.unique(mat)) > 4:
        return mat
    reg = np.full((h, w), -1, dtype=np.int32)
    if int((mat == outline_idx).sum()) > 0:
        reg[mat == outline_idx] = outline_idx
    nxt = max(int(mat.max()) + 1, 3)
    for c in sorted(int(v) for v in np.unique(mat)):
        if c == outline_idx:
            continue
        ys, xs = np.nonzero(mat == c)
        for sy, sx in zip(ys.tolist(), xs.tolist()):
            if reg[sy, sx] != -1:
                continue
            comp = [(sy, sx)]
            reg[sy, sx] = -2
            border = sy == 0 or sy == h - 1 or sx == 0 or sx == w - 1
            head = 0
            while head < len(comp):
                cy, cx = comp[head]
                head += 1
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and mat[ny, nx] == c and reg[ny, nx] == -1:
                        reg[ny, nx] = -2
                        if ny == 0 or ny == h - 1 or nx == 0 or nx == w - 1:
                            border = True
                        comp.append((ny, nx))
            rid = 0 if (c == 0 and border) else (c if len(comp) < min_px else nxt)
            if rid == nxt:
                nxt += 1
            for py, px in comp:
                reg[py, px] = rid
    return np.where(reg < 0, mat, reg)


def oval_112(rgb_arr, size=112, shift_xy=(0.0, 0.0), blur_r=0.0):
    h, w = rgb_arr.shape[:2]
    if abs(shift_xy[0]) > 1e-4 or abs(shift_xy[1]) > 1e-4:
        dx = int(round(shift_xy[0] * w))
        dy = int(round(shift_xy[1] * h))
        rgb_arr = np.roll(rgb_arr, shift=(dy, dx), axis=(0, 1))
    side = max(h, w)
    pad_t = (side - h) // 2
    pad_b = side - h - pad_t
    pad_l = (side - w) // 2
    pad_r = side - w - pad_l
    sq = np.pad(rgb_arr, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="edge")
    ctx_p = max(1, int(round(side * 0.15)))
    sq = np.pad(sq, ((ctx_p, ctx_p), (ctx_p, ctx_p), (0, 0)), mode="edge")
    im = Image.fromarray(sq).resize((size, size), Image.Resampling.BILINEAR)
    if blur_r > 0.05:
        im = im.filter(ImageFilter.GaussianBlur(radius=blur_r))
    arr = np.asarray(im, dtype=np.uint8)
    mask_im = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask_im)
    rx = max(2, int(round(w / (side * 1.3) * size / 2.0)))
    ry = max(2, int(round(h / (side * 1.3) * size / 2.0)))
    c = size // 2
    draw.ellipse((c - rx, c - ry, c + rx, c + ry), fill=255)
    m = np.asarray(mask_im, dtype=np.uint8)
    return np.where(m[:, :, None] > 0, arr, np.uint8(127))


PALETTES_V2 = [
    ["#efe6d2", "#231e20", "#a83228", "#223656", "#cfa03f", "#56829b", "#3c684b"],
    ["#a83228", "#231e20", "#efe6d2", "#223656", "#cfa03f", "#56829b", "#3c684b"],
    ["#223656", "#efe6d2", "#a83228", "#cfa03f", "#56829b", "#231e20", "#3c684b"],
    ["#231e20", "#cfa03f", "#a83228", "#efe6d2", "#56829b", "#3c684b", "#b59673"],
    # Multi-color sub-region palettes
    ["#6e1f1d", "#efe6d2", "#cfa03f", "#223656", "#56829b", "#3c684b", "#c96f55", "#231e20"],
    ["#efe6d2", "#1f2a44", "#8c2f24", "#c8923a", "#3c684b", "#56829b", "#b59673", "#231e20"],
    ["#1f2a44", "#e9d8b4", "#c8923a", "#8c2f24", "#56829b", "#4d6b45", "#c96f55", "#efe6d2"],
    ["#b59673", "#231e20", "#8c2f24", "#223656", "#efe6d2", "#cfa03f", "#3c684b", "#56829b"],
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


def train_fold(train_crop_embs, train_targets, wool_embs, device, epochs=32, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    N, P, D = wool_embs.shape
    model = ResidualProjector(dim=D, hidden=512, out_dim=256, drop=0.28).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    wool_dev = wool_embs.to(device)
    tr_x = train_crop_embs.to(device)
    tr_y = train_targets.to(device)
    M_tr = tr_x.shape[0]
    bs = min(128, M_tr)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(M_tr, device=device)
        for i in range(0, M_tr, bs):
            b_idx = perm[i : i + bs]
            r_idx = torch.randint(0, 4, (len(b_idx),), device=device)
            xb = tr_x[b_idx, r_idx]
            xb = F.normalize(xb + 0.018 * torch.randn_like(xb), dim=-1)
            yb = tr_y[b_idx]

            p_sel = torch.randint(0, P, (N,), device=device)
            wb = model.encode_wool(wool_dev[torch.arange(N, device=device), p_sel])
            zb = model.encode_photo(xb)
            scale = model.logit_scale.exp().clamp(max=45.0)
            loss_r2w = F.cross_entropy(scale * (zb @ wb.T), yb, label_smoothing=0.05)

            # Stronger palette/subregion consistency across ALL 1,183 schemes
            p1 = torch.randint(0, P, (N,), device=device)
            p2 = (p1 + torch.randint(1, P, (N,), device=device)) % P
            w1 = model.encode_wool(wool_dev[torch.arange(N, device=device), p1])
            w2 = model.encode_wool(wool_dev[torch.arange(N, device=device), p2])
            loss_w2w = F.cross_entropy(scale * (w1 @ w2.T), torch.arange(N, device=device), label_smoothing=0.05)

            loss = loss_r2w + 0.55 * loss_w2w
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def eval_queries(model, q_embs, wool_embs, device):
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

    n_pal = len(PALETTES_V2)
    log(f"Rendering {N} x {n_pal} multi-region wool schemes...")
    wool_imgs = []
    for idx, it in enumerate(items):
        mat0 = parse_mat(it)
        mat_sub = split_subregions(mat0, outline_idx=1, min_px=5)
        px_k = 4 if max(mat0.shape) <= 32 else (3 if max(mat0.shape) <= 56 else 2)
        for p_i, pal in enumerate(PALETTES_V2):
            use_mat = mat_sub if p_i >= 4 else mat0
            shift = ((0.05 if p_i == 5 else (-0.05 if p_i == 6 else 0.0)), (0.04 if p_i == 7 else 0.0))
            blur = 0.45 if p_i in (5, 7) else 0.0
            wool_imgs.append(
                oval_112(WS.render_wool_pile(use_mat, pal, px_per_knot=px_k, seed=idx * 23 + p_i), size=112, shift_xy=shift, blur_r=blur)
            )
    wool_embs = embed_batch(backbone, wool_imgs, device).reshape(N, n_pal, -1)
    log("Wool v2 embeddings:", tuple(wool_embs.shape))

    records = json.loads((work / "records.json").read_text(encoding="utf-8"))
    c_imgs = []
    for rec in records:
        im = np.asarray(Image.open(work / rec["file"]).convert("RGB"))
        for rk in range(4):
            c_imgs.append(np.ascontiguousarray(np.rot90(im, rk)))
    crop_embs = embed_batch(backbone, c_imgs, device).reshape(len(records), 4, -1)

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

    # 1) 5-fold GroupKFold OOF
    ranks_oof = []
    for fold in range(5):
        val_rids = {rid for rid, f in rid_to_fold.items() if f == fold}
        tr_idx = [i for i, r in enumerate(records) if r["rid"] not in val_rids]
        val_idx = [i for i in eval_indices if records[i]["rid"] in val_rids]
        proj = train_fold(crop_embs[tr_idx], torch.tensor([sid_to_idx[records[i]["scheme_id"]] for i in tr_idx]), wool_embs, device, epochs=32, seed=42 + fold)
        q_p, w_p = eval_queries(proj, crop_embs[val_idx], wool_embs, device)
        for lk, gi in enumerate(val_idx):
            rec = records[gi]
            sim_mlp = np.sort(np.einsum("npd,rd->npr", w_p, q_p[lk]).max(axis=2), axis=1)
            sim = 0.6 * sim_mlp[:, -1] + 0.4 * sim_mlp[:, -2]
            asp_c = max(float(rec["aspect"]), 1.0 / max(float(rec["aspect"]), 1e-3))
            asp_pen = np.exp(-0.35 * np.abs(np.log(asp_c / np.maximum(asp_s, 1e-3))))
            sc = np.maximum(sim, 0.0) * (0.75 + 0.25 * asp_pen) * np.array(rec["ks_fac"], dtype=np.float32)
            ranks_oof.append(get_rank(sc, rec["scheme_id"], rec["motif"]))

    # 2) Strict Leave-Scheme-Out (5 folds by family)
    eval_fams = sorted({sch_fam[sid_to_idx[records[i]["scheme_id"]]] for i in eval_indices})
    fam_to_fold = {f: idx % 5 for idx, f in enumerate(eval_fams)}
    ranks_lso, ranks_lso_blend = [], []
    for fold in range(5):
        val_fams = {f for f, fl in fam_to_fold.items() if fl == fold}
        tr_idx = [i for i, r in enumerate(records) if sch_fam[sid_to_idx[r["scheme_id"]]] not in val_fams]
        val_idx = [i for i in eval_indices if sch_fam[sid_to_idx[records[i]["scheme_id"]]] in val_fams]
        proj = train_fold(crop_embs[tr_idx], torch.tensor([sid_to_idx[records[i]["scheme_id"]] for i in tr_idx]), wool_embs, device, epochs=32, seed=100 + fold)
        q_p, w_p = eval_queries(proj, crop_embs[val_idx], wool_embs, device)
        for lk, gi in enumerate(val_idx):
            rec = records[gi]
            sim_zs = np.sort(np.einsum("npd,rd->npr", wool_np, crop_np[gi]).max(axis=2), axis=1)
            sz = 0.6 * sim_zs[:, -1] + 0.4 * sim_zs[:, -2]
            sim_mlp = np.sort(np.einsum("npd,rd->npr", w_p, q_p[lk]).max(axis=2), axis=1)
            sm = 0.6 * sim_mlp[:, -1] + 0.4 * sim_mlp[:, -2]
            asp_c = max(float(rec["aspect"]), 1.0 / max(float(rec["aspect"]), 1e-3))
            asp_pen = np.exp(-0.35 * np.abs(np.log(asp_c / np.maximum(asp_s, 1e-3))))
            ks = np.array(rec["ks_fac"], dtype=np.float32)
            ranks_lso.append(get_rank(np.maximum(sm, 0.0) * (0.75 + 0.25 * asp_pen) * ks, rec["scheme_id"], rec["motif"]))
            ranks_lso_blend.append(get_rank(np.maximum(0.65 * sm + 0.35 * sz, 0.0) * (0.75 + 0.25 * asp_pen) * ks, rec["scheme_id"], rec["motif"]))

    # 3) Full-data model + pure-numpy export
    all_y = torch.tensor([sid_to_idx[r["scheme_id"]] for r in records], dtype=torch.long)
    full_proj = train_fold(crop_embs, all_y, wool_embs, device, epochs=32, seed=99)
    sd = {k: v.cpu().numpy().astype(np.float32) for k, v in full_proj.state_dict().items()}
    with torch.no_grad():
        bank = full_proj.encode_wool(wool_embs.to(device).reshape(-1, 768)).reshape(N, n_pal, 256).cpu().numpy().astype(np.float16)

    np.savez_compressed(
        "/content/wool_mlp_bank_v2.npz",
        bank=bank,
        ids=np.array(sids),
        wh=sch_wh.astype(np.float32),
        motifs=np.array(sch_motif),
        families=np.array(sch_fam),
        ln_w=sd["shared.0.weight"],
        ln_b=sd["shared.0.bias"],
        l1_w=sd["shared.2.weight"],
        l1_b=sd["shared.2.bias"],
        l2_w=sd["shared.5.weight"],
        l2_b=sd["shared.5.bias"],
        skip_w=sd["skip.weight"],
        pd_w=sd["photo_delta.weight"],
        pd_b=sd["photo_delta.bias"],
    )

    res = {
        "n_eval_queries": len(eval_indices),
        "elapsed_s": round(time.time() - T0, 1),
        "v2_oof": metrics_from_ranks(ranks_oof),
        "v2_lso_pure": metrics_from_ranks(ranks_lso),
        "v2_lso_blend": metrics_from_ranks(ranks_lso_blend),
    }
    Path("/content/t098_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("RESULT_JSON_START")
    print(json.dumps(res, indent=2))
    print("RESULT_JSON_END")


if __name__ == "__main__":
    main()
