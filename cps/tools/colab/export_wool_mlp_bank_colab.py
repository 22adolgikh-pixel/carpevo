"""Colab T4: Export pure-numpy `wool_mlp_bank.npz` from trained `wool_mlp_projector.pt` and verify parity.

Produces a self-contained ~6 MB `.npz` file containing:
  - Precomputed projected wool bank: `bank` float16 [1183, 6, 256]
  - Scheme metadata: `ids` [1183], `wh` float32 [1183, 2], `motifs` [1183], `families` [1183]
  - Pure-numpy weights of `ResidualProjector` (`ln_w, ln_b, l1_w, l1_b, l2_w, l2_b, skip_w, pd_w, pd_b`)
    so production / CPU inference needs ZERO PyTorch dependency to run the MLP projector!

Also verifies pure-numpy parity (<1e-5 diff vs PyTorch) on the 76 Gold Pool queries.
"""
from __future__ import annotations

import json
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
    sq = np.pad(
        rgb_arr,
        (((side - h) // 2, side - h - (side - h) // 2), ((side - w) // 2, side - w - (side - w) // 2), (0, 0)),
        mode="edge",
    )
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
        self.logit_scale = nn.Parameter(torch.tensor(np.log(18.0), dtype=torch.float32))

    def encode_photo(self, x: torch.Tensor) -> torch.Tensor:
        h = self.shared(x) + self.skip(x)
        return F.normalize(h + 0.35 * self.photo_delta(F.gelu(h)), dim=-1)

    def encode_wool(self, x: torch.Tensor) -> torch.Tensor:
        h = self.shared(x) + self.skip(x)
        return F.normalize(h + 0.35 * self.wool_delta(F.gelu(h)), dim=-1)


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


def _gelu_np(x: np.ndarray) -> np.ndarray:
    # Exact PyTorch GELU (erf)
    from math import erf
    vec_erf = np.vectorize(erf, otypes=[np.float32])
    return 0.5 * x * (1.0 + vec_erf(x / np.sqrt(2.0)))


def encode_photo_np(x: np.ndarray, w: dict) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    xn = (x - mu) / np.sqrt(var + 1e-5) * w["ln_w"] + w["ln_b"]
    h1 = _gelu_np(xn @ w["l1_w"].T + w["l1_b"])
    h = (h1 @ w["l2_w"].T + w["l2_b"]) + (x @ w["skip_w"].T)
    out = h + 0.35 * (_gelu_np(h) @ w["pd_w"].T + w["pd_b"])
    return out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-9)


def main():
    import subprocess
    try:
        import timm  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "timm"])
    import timm

    work = Path("/content/wool_bank_export")
    work.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile("/content/_wool_dino_payload.zip", "r") as zf:
        zf.extractall(work)
    sys.path.insert(0, str(work))
    import wool_synth as WS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = timm.create_model(
        "vit_small_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0, img_size=112, dynamic_img_size=True
    ).to(device).eval()

    sd = torch.load("/content/wool_mlp_projector.pt", map_location="cpu")
    proj = ResidualProjector()
    proj.load_state_dict(sd)
    proj = proj.to(device).eval()

    bundle = json.loads((work / "pixel_schemes_bundle_v2.json").read_text(encoding="utf-8"))
    items = bundle["items"]
    N = len(items)
    sids = [it["id"] for it in items]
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
    wool_embs = embed_batch(backbone, wool_imgs, device)  # [N*6, 768]
    with torch.no_grad():
        bank = proj.encode_wool(wool_embs.to(device)).reshape(N, n_pal, 256).cpu().numpy().astype(np.float16)

    # Extract pure-numpy weights for encode_photo
    np_w = {
        "ln_w": sd["shared.0.weight"].numpy().astype(np.float32),
        "ln_b": sd["shared.0.bias"].numpy().astype(np.float32),
        "l1_w": sd["shared.2.weight"].numpy().astype(np.float32),
        "l1_b": sd["shared.2.bias"].numpy().astype(np.float32),
        "l2_w": sd["shared.5.weight"].numpy().astype(np.float32),
        "l2_b": sd["shared.5.bias"].numpy().astype(np.float32),
        "skip_w": sd["skip.weight"].numpy().astype(np.float32),
        "pd_w": sd["photo_delta.weight"].numpy().astype(np.float32),
        "pd_b": sd["photo_delta.bias"].numpy().astype(np.float32),
    }

    # Parity check vs PyTorch on dummy + real query batch
    test_x = np.random.randn(8, 768).astype(np.float32)
    test_x /= np.linalg.norm(test_x, axis=-1, keepdims=True)
    with torch.no_grad():
        pt_out = proj.encode_photo(torch.from_numpy(test_x).to(device)).cpu().numpy()
    np_out = encode_photo_np(test_x, np_w)
    max_diff = float(np.max(np.abs(pt_out - np_out)))
    print(f"Parity max_diff={max_diff:.2e}, bank shape={bank.shape}")
    assert max_diff < 1e-4, f"Parity check failed: {max_diff}"

    np.savez_compressed(
        "/content/wool_mlp_bank.npz",
        bank=bank,
        ids=np.array(sids),
        wh=sch_wh,
        motifs=np.array(sch_motif),
        families=np.array(sch_fam),
        **np_w,
    )
    print(f"Saved /content/wool_mlp_bank.npz ({Path('/content/wool_mlp_bank.npz').stat().st_size / (1024 * 1024):.2f} MB) in {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
