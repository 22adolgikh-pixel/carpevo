"""Colab T4 Sim-to-Real benchmark: `wool_synth -> DINOv3-S/DINOv2-S (112x112 oval)` on 76 Gold Pool queries.

Compares on the exact same 76 Gold Pool (carpet, scheme) pairs:
  - B0: Raw flat scheme -> DINO (domain gap baseline)
  - B1: Synthetic wool bank (`wool_synth` x 6 diverse historical dye palettes + inversions) -> DINO
  - B2: B1 + `knot_scale` + aspect penalty + strict B&W<->color family dedup (`T-049`)
  - B3: Hybrid (0.75 * Wool-DINO + 0.25 * Flat-DINO) + `knot_scale` + family dedup
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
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


def hex_to_rgb(h):
    s = str(h or "#000000").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return (0, 0, 0)
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def oval_112(rgb_arr, size=112):
    """Fit RGB image into 112x112 oval on gray=127 background (matching CARPETS.WIKI xfind)."""
    h, w = rgb_arr.shape[:2]
    side = max(h, w)
    pad_t = (side - h) // 2
    pad_b = side - h - pad_t
    pad_l = (side - w) // 2
    pad_r = side - w - pad_l
    sq = np.pad(rgb_arr, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="edge")
    # Add 15% context border to match crop_oval_bgr(ctx=0.15)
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


def render_flat_rgb(mat, pal):
    h, w = mat.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(len(pal)):
        out[mat == c] = hex_to_rgb(pal[c])
    return out


# 6 curated historical Caucasian carpet colorways (covering dark-bg, red-bg, ivory-bg, blue-bg, inverted)
CURATED_PALETTES = [
    ["#efe6d2", "#231e20", "#a83228", "#223656", "#cfa03f", "#56829b", "#3c684b"],  # Ivory bg, dark outline, madder red
    ["#a83228", "#231e20", "#efe6d2", "#223656", "#cfa03f", "#56829b", "#3c684b"],  # Madder red bg, ivory body
    ["#223656", "#efe6d2", "#a83228", "#cfa03f", "#56829b", "#231e20", "#3c684b"],  # Deep indigo bg, ivory outline/body
    ["#231e20", "#cfa03f", "#a83228", "#efe6d2", "#56829b", "#3c684b", "#b59673"],  # Dark brown/black bg, gold/red
    ["#6e1f1d", "#efe6d2", "#56829b", "#cfa03f", "#231e20", "#3c684b", "#c96f55"],  # Burgundy bg, light blue/gold
    ["#b59673", "#231e20", "#6e1f1d", "#223656", "#efe6d2", "#cfa03f", "#3c684b"],  # Camel/beige bg, dark red/navy
]


def load_backbone(device):
    import timm
    candidates = [
        ("vit_small_patch16_dinov3.lvd1689m", 112),
        ("vit_small_patch14_reg4_dinov2.lvd142m", 112),
        ("vit_small_patch14_dinov2.lvd142m", 112),
    ]
    last_err = None
    for name, img_sz in candidates:
        try:
            m = timm.create_model(name, pretrained=True, num_classes=0, img_size=img_sz, dynamic_img_size=True)
            m = m.to(device).eval()
            log("Loaded backbone:", name)
            return name, m
        except Exception as e:
            last_err = e
            log("Backbone unavailable:", name, str(e)[:120])
    raise RuntimeError(f"Could not load any DINO backbone: {last_err}")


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
        embs.append(vec.cpu().numpy().astype(np.float32))
    return np.concatenate(embs, axis=0)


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


def main():
    ensure_pkgs()
    work = Path("/content/wool_dino_bench")
    work.mkdir(parents=True, exist_ok=True)
    zip_p = Path("/content/_wool_dino_payload.zip")
    with zipfile.ZipFile(zip_p, "r") as zf:
        zf.extractall(work)
    sys.path.insert(0, str(work))
    import wool_synth as WS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("Device:", device)
    model_name, model = load_backbone(device)

    bundle = json.loads((work / "pixel_schemes_bundle_v2.json").read_text(encoding="utf-8"))
    items = bundle["items"]
    N = len(items)
    sids = [it["id"] for it in items]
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

    # 1. Embed flat schemes (1,183)
    log(f"Rendering {N} flat schemes...")
    flat_imgs = []
    mats = []
    for it in items:
        mat = parse_mat(it)
        mats.append(mat)
        pal = it.get("palette") or it.get("pal") or ["#ffffff", "#1a1a1a"]
        flat_imgs.append(oval_112(render_flat_rgb(mat, pal), size=112))
    flat_embs = embed_batch(model, flat_imgs, device)  # [N, D]
    log("Flat embeddings done:", flat_embs.shape)

    # 2. Render & embed synthetic wool bank (N x 6 palettes = 7,098)
    n_pal = len(CURATED_PALETTES)
    log(f"Rendering {N} x {n_pal} = {N * n_pal} synthetic wool schemes...")
    wool_imgs = []
    for idx, mat in enumerate(mats):
        px_k = 4 if max(mat.shape) <= 32 else (3 if max(mat.shape) <= 56 else 2)
        for p_i, pal in enumerate(CURATED_PALETTES):
            w_rgb = WS.render_wool_pile(mat, pal, px_per_knot=px_k, seed=idx * 17 + p_i)
            wool_imgs.append(oval_112(w_rgb, size=112))
    wool_embs = embed_batch(model, wool_imgs, device).reshape(N, n_pal, -1)  # [N, P, D]
    log("Wool embeddings done:", wool_embs.shape)

    # 3. Embed 76 Gold Pool queries (4 rotations each -> max cosine!)
    queries = json.loads((work / "queries.json").read_text(encoding="utf-8"))
    q_imgs_4rot = []
    for q in queries:
        im = np.asarray(Image.open(work / q["file"]).convert("RGB"))
        for rk in range(4):
            q_imgs_4rot.append(np.ascontiguousarray(np.rot90(im, rk)))
    q_embs = embed_batch(model, q_imgs_4rot, device).reshape(len(queries), 4, -1)  # [Q, 4, D]
    log("Query embeddings done:", q_embs.shape)

    # 4. Evaluate B0, B1, B2, B3
    def get_rank(scores, target_sid, target_motif, dedup_fam=False):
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

    ranks_b0, ranks_b1, ranks_b2, ranks_b3 = [], [], [], []
    asp_s = np.maximum(sch_wh[:, 0] / sch_wh[:, 1], sch_wh[:, 1] / sch_wh[:, 0])

    for qi, q in enumerate(queries):
        qe = q_embs[qi]  # [4, D]
        # B0: Flat scheme similarity (max over 4 query rotations)
        sim_flat = np.einsum("nd,rd->nr", flat_embs, qe).max(axis=1)  # [N]
        # B1: Wool bank similarity (max over 4 rots, mean of top-2 palettes for robustness)
        sim_wp = np.einsum("npd,rd->npr", wool_embs, qe).max(axis=2)  # [N, P]
        sim_wp_sorted = np.sort(sim_wp, axis=1)
        sim_wool = 0.6 * sim_wp_sorted[:, -1] + 0.4 * sim_wp_sorted[:, -2]

        # Aspect & knot scale
        asp_c = max(float(q["aspect"]), 1.0 / max(float(q["aspect"]), 1e-3))
        asp_pen = np.exp(-0.35 * np.abs(np.log(asp_c / np.maximum(asp_s, 1e-3))))
        ks_fac = np.array(q["ks_fac"], dtype=np.float32)

        sc_b2 = np.maximum(sim_wool, 0.0) * (0.75 + 0.25 * asp_pen) * ks_fac
        sc_b3 = np.maximum(0.75 * sim_wool + 0.25 * sim_flat, 0.0) * (0.75 + 0.25 * asp_pen) * ks_fac

        ranks_b0.append(get_rank(sim_flat, q["scheme_id"], q["motif"], dedup_fam=False))
        ranks_b1.append(get_rank(sim_wool, q["scheme_id"], q["motif"], dedup_fam=False))
        ranks_b2.append(get_rank(sc_b2, q["scheme_id"], q["motif"], dedup_fam=True))
        ranks_b3.append(get_rank(sc_b3, q["scheme_id"], q["motif"], dedup_fam=True))

    res = {
        "backbone": model_name,
        "n_queries": len(queries),
        "n_schemes": N,
        "n_palettes": n_pal,
        "elapsed_s": round(time.time() - T0, 1),
        "B0_flat_dino": metrics_from_ranks(ranks_b0),
        "B1_wool_dino": metrics_from_ranks(ranks_b1),
        "B2_wool_ks_fam": metrics_from_ranks(ranks_b2),
        "B3_hybrid_ks_fam": metrics_from_ranks(ranks_b3),
    }
    Path("/content/wool_dino_gold_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("RESULT_JSON_START")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print("RESULT_JSON_END")


if __name__ == "__main__":
    main()
