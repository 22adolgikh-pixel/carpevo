"""Reusable inference module for matching real carpet crops to 1,098 Kerimov schemes (`cps/kerimov_matcher.py`).

Uses frozen `DINOv3-S` (`vit_small_patch16_dinov3.lvd1689m`) + trained Stage-2
`DomainAdapterHead` (`kerimov_adapter_v2.pt`) on standard 112x112 oval crops (`ctx=0.15`).

Strictly isolated from `cps/rugs.py` per AGENTS.md rules.
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMES_PATH = REPO_ROOT / "site" / "proto" / "inputs" / "schemes_db_full.json.gz"
DEFAULT_ADAPTER_PATHS = (
    REPO_ROOT / "cps" / "models" / "kerimov_adapter_v2.pt",
    REPO_ROOT / "eval_out" / "kerimov_adapter_v2.pt",
)

OVAL_SIZE = 112
MU = np.array([0.485, 0.456, 0.406], np.float32)
SD = np.array([0.229, 0.224, 0.225], np.float32)


def crop_oval_bgr(img_bgr: np.ndarray, box: Sequence[float], size: int = OVAL_SIZE, ctx: float = 0.15) -> np.ndarray:
    """Standard CARPETS.WIKI 112x112 oval crop on neutral gray=127 background."""
    h, w = img_bgr.shape[:2]
    x, y, bw, bh = box
    cx, cy = (x + bw / 2.0) * w, (y + bh / 2.0) * h
    side = max(4.0, max(bw * w, bh * h) * (1.0 + 2.0 * ctx))
    M = np.array([[side / size, 0.0, cx - side / 2.0], [0.0, side / size, cy - side / 2.0]], np.float32)
    c = cv2.warpAffine(
        img_bgr,
        M,
        (size, size),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    m = np.zeros((size, size), np.uint8)
    rx = max(2, int(round(bw * w / side * size / 2.0)))
    ry = max(2, int(round(bh * h / side * size / 2.0)))
    cv2.ellipse(m, (size // 2, size // 2), (rx, ry), 0, 0, 360, 255, -1)
    return np.where(m[:, :, None] > 0, c, np.uint8(127))


def rot8_views(img_bgr: np.ndarray) -> List[np.ndarray]:
    """8 dihedral symmetries (4 rotations x 2 flips)."""
    out = []
    for flip in (False, True):
        base = img_bgr[:, ::-1].copy() if flip else img_bgr
        for r in range(4):
            out.append(np.rot90(base, r).copy())
    return out


def prep_tensor(img_bgr: np.ndarray) -> torch.Tensor:
    rgb = np.ascontiguousarray(img_bgr)[:, :, ::-1].astype(np.float32) / 255.0
    norm = (rgb - MU) / SD
    return torch.from_numpy(norm.transpose(2, 0, 1).copy())


class Dino3Wrapper(nn.Module):
    def __init__(self, timm_model: nn.Module) -> None:
        super().__init__()
        self.m = timm_model

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.m.forward_features(x)
        if feats.ndim == 3:
            cls_tok = feats[:, 0]
            patch_mean = feats[:, 5:].mean(dim=1) if feats.shape[1] > 5 else feats[:, 1:].mean(dim=1)
            vec = torch.cat([cls_tok, patch_mean], dim=1)
        else:
            vec = feats
        return F.normalize(vec.float(), dim=1)


class DomainAdapterHead(nn.Module):
    def __init__(self, in_dim: int = 768, out_dim: int = 256) -> None:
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
        return F.normalize(self.net(x), dim=1)


def render_scheme_oval(scheme: Dict[str, Any], size: int = OVAL_SIZE) -> np.ndarray:
    w, h = int(scheme["w"]), int(scheme["h"])
    rows = scheme["rows"]
    mat = np.zeros((h, w), dtype=np.int16)
    for j, row in enumerate(rows[:h]):
        for i in range(min(w, len(row))):
            ch = row[i]
            mat[j, i] = 0 if ch == "." else int(ch, 36)

    pal = scheme.get("palette") or ["#ffffff", "#1a1a1a", "#b8b8b8"]
    bgr_pal = []
    for hx in pal:
        hx = hx.lstrip("#")
        if len(hx) == 6:
            bgr_pal.append((int(hx[4:6], 16), int(hx[2:4], 16), int(hx[0:2], 16)))
        else:
            bgr_pal.append((255, 255, 255))
    pal_arr = np.array(bgr_pal, dtype=np.uint8)
    img = pal_arr[np.clip(mat, 0, len(pal_arr) - 1)]
    pad = max(4, int(round(max(w, h) * 0.14)))
    bordered = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    return crop_oval_bgr(bordered, [0.12, 0.12, 0.76, 0.76], size=size, ctx=0.10)


class KerimovMatcher:
    """Fast matcher mapping 112x112 oval carpet crops to 1,098 Kerimov schemes."""

    def __init__(
        self,
        *,
        dinov3_weights: Path,
        adapter_weights: Optional[Path] = None,
        schemes_path: Path = DEFAULT_SCHEMES_PATH,
        device: Optional[str] = None,
    ) -> None:
        import timm
        from safetensors.torch import load_file

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        m = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=False, num_classes=0)
        m.load_state_dict(load_file(str(dinov3_weights)), strict=False)
        self.dino = Dino3Wrapper(m).to(self.device).eval()

        ckpt_path = adapter_weights or next((p for p in DEFAULT_ADAPTER_PATHS if p.exists()), None)
        if ckpt_path is None or not Path(ckpt_path).exists():
            raise FileNotFoundError("kerimov_adapter_v2.pt not found")
        ckpt = torch.load(str(ckpt_path), map_location=self.device)
        proj_dim = int(ckpt.get("proj_dim", 256))
        self.adapter = DomainAdapterHead(in_dim=768, out_dim=proj_dim).to(self.device).eval()
        self.adapter.load_state_dict(ckpt["state_dict"])

        with gzip.open(schemes_path, "rt", encoding="utf-8") as f:
            raw = json.load(f)
        self.schemes = [
            s for s in raw if s.get("id") and s.get("rows") and int(s.get("w", 0)) >= 5 and int(s.get("h", 0)) >= 5
        ]
        ovals = [render_scheme_oval(s) for s in self.schemes]
        self.scheme_vecs = self.encode_ovals(ovals)  # (N_schemes, proj_dim) numpy float32

    @torch.no_grad()
    def encode_ovals(self, ovals_bgr: Sequence[np.ndarray], batch_size: int = 64) -> np.ndarray:
        outs: List[np.ndarray] = []
        for i in range(0, len(ovals_bgr), batch_size):
            batch = torch.stack([prep_tensor(im) for im in ovals_bgr[i : i + batch_size]]).to(self.device)
            z = self.adapter(self.dino(batch))
            outs.append(z.cpu().numpy())
        return np.concatenate(outs, axis=0) if outs else np.empty((0, 256), dtype=np.float32)

    def match_crops(
        self,
        ovals_bgr: Sequence[np.ndarray],
        *,
        topk: int = 5,
        use_rot8: bool = True,
    ) -> List[List[Dict[str, Any]]]:
        """Return top-K Kerimov scheme candidates for each 112x112 oval crop."""
        if not ovals_bgr:
            return []
        if use_rot8:
            flat = [v for im in ovals_bgr for v in rot8_views(im)]
            vecs = self.encode_ovals(flat).reshape(len(ovals_bgr), 8, -1)
            sims = np.max(np.einsum("nqd,gd->nqg", vecs, self.scheme_vecs), axis=1)
        else:
            vecs = self.encode_ovals(ovals_bgr)
            sims = vecs @ self.scheme_vecs.T

        top_idx = np.argsort(-sims, axis=1)[:, :topk]
        results: List[List[Dict[str, Any]]] = []
        for i in range(len(ovals_bgr)):
            row: List[Dict[str, Any]] = []
            for j in top_idx[i]:
                s = self.schemes[int(j)]
                names = s.get("names") or {}
                row.append(
                    {
                        "scheme_id": s["id"],
                        "name": s.get("name", ""),
                        "ru": names.get("ru") or s.get("translation") or "",
                        "table": s.get("table"),
                        "fig": s.get("fig"),
                        "score": round(float(sims[i, int(j)]), 4),
                    }
                )
            results.append(row)
        return results
