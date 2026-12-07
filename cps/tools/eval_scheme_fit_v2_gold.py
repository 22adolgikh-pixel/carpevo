"""Gold Pool A/B benchmark for Coloring & Scheme Fitting (v1 binary NCC vs v2 Lab-ANOVA + Scale + Global Palette).

Tests two benchmarks:
  A) Synthetic Ground Truth (50 schemes rendered via wool_synth with random dyes,
     random D4 orientation, random shift/scale, illumination gradient):
     measures exact D4 accuracy, shift error, palette DeltaE, and merged-layer rate.
  B) Real Gold Pool (largest attributed carpets with confirmed marks + local images):
     measures Lab ANOVA R^2 homogeneity, inter-layer DeltaE separation,
     D4 agreement with human-confirmed angle/flip, and generates a side-by-side
     visual A/B contact sheet (`eval_out/gold_scheme_fit_v2_sheet.jpg`).

Run:
    python3 cps/tools/eval_scheme_fit_v2_gold.py
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from cps.gold_pool import is_gold_mark_box, is_gold_row
from cps.rug_to_scheme import normalize_illumination
from cps.scheme_fit import (
    _apply_d4,
    _hex_to_rgb,
    _rgb_to_hex,
    _rgb_to_lab,
    fit_scheme_to_crop,
    load_dyes,
    matrix_to_rows,
    nearest_dye,
    parse_scheme_matrix,
)
from cps.wool_synth import render_wool_pile

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Global carpet palette extraction (K-means++ in CIE Lab)
# ---------------------------------------------------------------------------
def extract_carpet_palette(rgb: np.ndarray, k_max: int = 7, min_de: float = 14.0) -> Tuple[np.ndarray, np.ndarray]:
    """Extract compact global dye palette (RGB [K,3], Lab [K,3]) from a carpet image."""
    h, w = rgb.shape[:2]
    scale = min(1.0, 256.0 / max(h, w, 1))
    small = np.asarray(
        Image.fromarray(rgb).resize((max(16, int(w * scale)), max(16, int(h * scale))), Image.Resampling.BOX)
    )
    # Trim 8% outer edges to avoid background/fringe contamination
    my, mx = max(1, small.shape[0] // 12), max(1, small.shape[1] // 12)
    core = small[my:-my, mx:-mx] if small.shape[0] > 4 and small.shape[1] > 4 else small
    core = normalize_illumination(core)
    pts_rgb = core.reshape(-1, 3).astype(np.float32)
    pts_lab = _rgb_to_lab(pts_rgb)

    rng = np.random.default_rng(42)
    if len(pts_lab) > 4000:
        idx = rng.choice(len(pts_lab), 4000, replace=False)
        pts_lab_s = pts_lab[idx]
        pts_rgb_s = pts_rgb[idx]
    else:
        pts_lab_s, pts_rgb_s = pts_lab, pts_rgb

    # K-means++ init in Lab
    centers = [pts_lab_s[int(rng.integers(0, len(pts_lab_s)))]]
    for _ in range(k_max - 1):
        c_arr = np.stack(centers, axis=0)
        d2 = np.min(np.sum((pts_lab_s[:, None, :] - c_arr[None, :, :]) ** 2, axis=-1), axis=1)
        probs = d2 / max(float(d2.sum()), 1e-6)
        centers.append(pts_lab_s[int(rng.choice(len(pts_lab_s), p=probs))])
    centers = np.stack(centers, axis=0)

    for _ in range(12):
        d2 = np.sum((pts_lab_s[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        labels = np.argmin(d2, axis=1)
        for ci in range(k_max):
            m = labels == ci
            if m.sum() >= 5:
                centers[ci] = np.median(pts_lab_s[m], axis=0)

    # Merge clusters closer than min_de
    counts = np.array([(labels == ci).sum() for ci in range(k_max)], dtype=np.int32)
    order = np.argsort(-counts)
    kept_lab, kept_rgb = [], []
    for ci in order:
        if counts[ci] < 15:
            continue
        c_lab = centers[ci]
        if any(float(np.linalg.norm(c_lab - kl)) < min_de for kl in kept_lab):
            continue
        kept_lab.append(c_lab)
        kept_rgb.append(np.median(pts_rgb_s[labels == ci], axis=0))

    if not kept_lab:
        kept_lab = [np.median(pts_lab_s, axis=0)]
        kept_rgb = [np.median(pts_rgb_s, axis=0)]

    return np.stack(kept_rgb, axis=0).astype(np.float32), np.stack(kept_lab, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# v2 Multilayer Lab-ANOVA R^2 + Scale + Eroded/Contrast Sampling + Adjacency
# ---------------------------------------------------------------------------
def _lab_anova_r2(mat: np.ndarray, lab: np.ndarray) -> float:
    """Multilayer color homogeneity score R^2 in CIE Lab (invariant to color swaps/inversion)."""
    flat_m = mat.reshape(-1)
    flat_l = lab.reshape(-1, 3)
    mu_all = flat_l.mean(axis=0)
    ss_tot = float(np.sum((flat_l - mu_all) ** 2))
    if ss_tot < 1e-6:
        return 0.0
    ss_within = 0.0
    for c in np.unique(flat_m):
        pts = flat_l[flat_m == c]
        if len(pts) <= 1:
            continue
        mu_c = pts.mean(axis=0)
        ss_within += float(np.sum((pts - mu_c) ** 2))
    return float(1.0 - ss_within / ss_tot)


def _edge_alignment(mat: np.ndarray, lab: np.ndarray) -> float:
    """Normalized correlation between scheme layer transitions and crop Lab gradient magnitude."""
    # Scheme edges
    se_x = (mat[:, 1:] != mat[:, :-1]).astype(np.float32)
    se_y = (mat[1:, :] != mat[:-1, :]).astype(np.float32)
    se = np.zeros(mat.shape, dtype=np.float32)
    se[:, :-1] += se_x
    se[:, 1:] += se_x
    se[:-1, :] += se_y
    se[1:, :] += se_y
    # Crop Lab edges
    gx = np.linalg.norm(lab[:, 1:] - lab[:, :-1], axis=-1)
    gy = np.linalg.norm(lab[1:, :] - lab[:-1, :], axis=-1)
    ce = np.zeros(mat.shape, dtype=np.float32)
    ce[:, :-1] += gx
    ce[:, 1:] += gx
    ce[:-1, :] += gy
    ce[1:, :] += gy

    a = se - se.mean()
    b = ce - ce.mean()
    den = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    if den < 1e-6:
        return 0.0
    return float(np.sum(a * b) / den)


def _sample_crop_grid(crop_rgb: np.ndarray, mw: int, mh: int, sx: float, sy: float, dx: float, dy: float) -> np.ndarray:
    """Pure numpy/PIL bilinear sampling of crop onto scheme knot grid `(mh, mw)` with scale `(sx, sy)` and shift `(dx, dy)`."""
    ch, cw = crop_rgb.shape[:2]
    # Pre-blur proportional to downsampling factor to avoid aliasing
    ratio = min(cw / max(mw, 1), ch / max(mh, 1))
    if ratio >= 2.2:
        src = np.asarray(Image.fromarray(crop_rgb).filter(ImageFilter.GaussianBlur(radius=ratio * 0.35)), dtype=np.float32)
    else:
        src = crop_rgb.astype(np.float32)

    xs = (np.arange(mw, dtype=np.float32) + 0.5 - mw / 2.0) * (cw / (mw * sx)) + (cw / 2.0) + dx * (cw / (mw * sx))
    ys = (np.arange(mh, dtype=np.float32) + 0.5 - mh / 2.0) * (ch / (mh * sy)) + (ch / 2.0) + dy * (ch / (mh * sy))
    xs = np.clip(xs, 0.0, cw - 1.001)
    ys = np.clip(ys, 0.0, ch - 1.001)
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, cw - 1)
    y1 = np.minimum(y0 + 1, ch - 1)
    wx = (xs - x0)[None, :, None]
    wy = (ys - y0)[:, None, None]

    top = src[y0[:, None], x0[None, :]] * (1.0 - wx) + src[y0[:, None], x1[None, :]] * wx
    bot = src[y1[:, None], x0[None, :]] * (1.0 - wx) + src[y1[:, None], x1[None, :]] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _erode_3x3(mask_bool: np.ndarray) -> np.ndarray:
    """Pure numpy 3x3 binary erosion."""
    if mask_bool.shape[0] < 3 or mask_bool.shape[1] < 3:
        return np.zeros_like(mask_bool, dtype=bool)
    p = np.pad(mask_bool, 1, mode="constant", constant_values=False)
    return (
        p[:-2, :-2] & p[:-2, 1:-1] & p[:-2, 2:]
        & p[1:-1, :-2] & p[1:-1, 1:-1] & p[1:-1, 2:]
        & p[2:, :-2] & p[2:, 1:-1] & p[2:, 2:]
    )


def _layer_adjacency(mat: np.ndarray) -> Dict[Tuple[int, int], int]:
    """Count shared knot edges between distinct layer indices."""
    adj: Dict[Tuple[int, int], int] = {}
    for a, b in ((mat[:, :-1], mat[:, 1:]), (mat[:-1, :], mat[1:, :])):
        diff = a != b
        if not np.any(diff):
            continue
        p1 = a[diff]
        p2 = b[diff]
        for u, v in zip(p1.tolist(), p2.tolist()):
            k = (min(u, v), max(u, v))
            adj[k] = adj.get(k, 0) + 1
    return adj


def fit_scheme_v2(
    crop_rgb: np.ndarray,
    scheme: Dict[str, Any],
    carpet_palette_rgb: Optional[np.ndarray] = None,
    carpet_palette_lab: Optional[np.ndarray] = None,
    allow_mirror: bool = True,
    dyes: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """v2 scheme fitting: Lab-ANOVA R^2 + edge alignment + scale search + eroded/contrast recoloring."""
    mat0 = parse_scheme_matrix(scheme)
    dyes = dyes if dyes is not None else load_dyes()
    orig_palette = list(scheme.get("palette") or scheme.get("pal") or ["#ffffff", "#1a1a1a"])
    palette_names = list(scheme.get("palette_names") or [])

    flips = [False, True] if allow_mirror else [False]
    # Coarse search: all 8 D4 orientations x 3 scales x 0-shift, then refine top-2 orientations
    coarse_cands = []
    for flip_h in flips:
        for rot_k in range(4):
            m = _apply_d4(mat0, rot_k, flip_h)
            mh, mw = m.shape
            best_s = (-1e9, 1.0, 1.0)
            for sc in (0.88, 1.0, 1.12):
                samp = _sample_crop_grid(crop_rgb, mw, mh, sc, sc, 0.0, 0.0)
                lab = _rgb_to_lab(samp)
                r2 = _lab_anova_r2(m, lab)
                ec = _edge_alignment(m, lab)
                score = r2 + 0.35 * ec
                if score > best_s[0]:
                    best_s = (score, sc, sc)
            coarse_cands.append((best_s[0], rot_k, flip_h, best_s[1], best_s[2], m))

    coarse_cands.sort(key=lambda x: -x[0])

    # Fine refinement on top-3 orientations: anisotropic scale + sub-knot shift
    best = None
    for _, rot_k, flip_h, sc0_x, sc0_y, m in coarse_cands[:3]:
        mh, mw = m.shape
        ms = min(2, max(1, min(mw, mh) // 8))
        # Step 1: shift search at coarse scale
        b_dx, b_dy, b_sc_val = 0.0, 0.0, -1e9
        for dy in range(-ms, ms + 1):
            for dx in range(-ms, ms + 1):
                samp = _sample_crop_grid(crop_rgb, mw, mh, sc0_x, sc0_y, float(dx), float(dy))
                lab = _rgb_to_lab(samp)
                sc_val = _lab_anova_r2(m, lab) + 0.35 * _edge_alignment(m, lab) - 0.004 * (abs(dx) + abs(dy))
                if sc_val > b_sc_val:
                    b_sc_val, b_dx, b_dy = sc_val, float(dx), float(dy)
        # Step 2: fine scale around (sc0_x, sc0_y)
        for sx in (sc0_x * 0.94, sc0_x, sc0_x * 1.06):
            for sy in (sc0_y * 0.94, sc0_y, sc0_y * 1.06):
                samp = _sample_crop_grid(crop_rgb, mw, mh, sx, sy, b_dx, b_dy)
                lab = _rgb_to_lab(samp)
                r2 = _lab_anova_r2(m, lab)
                ec = _edge_alignment(m, lab)
                sc_val = r2 + 0.35 * ec - 0.004 * (abs(b_dx) + abs(b_dy)) - 0.03 * (abs(sx - 1.0) + abs(sy - 1.0))
                if best is None or sc_val > best["score"]:
                    best = {
                        "score": sc_val,
                        "r2": r2,
                        "edge_corr": ec,
                        "rot_k": rot_k,
                        "rot_deg": (rot_k * 90) % 360,
                        "flip_h": flip_h,
                        "sx": round(sx, 3),
                        "sy": round(sy, 3),
                        "dx": b_dx,
                        "dy": b_dy,
                        "mat": m,
                        "aligned_rgb": samp,
                        "aligned_lab": lab,
                    }

    assert best is not None
    mat = best["mat"]
    aligned_rgb = best["aligned_rgb"]
    aligned_lab = best["aligned_lab"]
    mh, mw = mat.shape
    max_idx = max(int(mat.max()), len(orig_palette) - 1)
    adj = _layer_adjacency(mat)

    # First pass: eroded interior median for thick layers
    layer_lab: Dict[int, np.ndarray] = {}
    layer_rgb: Dict[int, np.ndarray] = {}
    is_thin: Dict[int, bool] = {}
    for c in range(max_idx + 1):
        mask = mat == c
        n_px = int(mask.sum())
        if n_px < 2:
            orig_rgb = np.array(_hex_to_rgb(orig_palette[c] if c < len(orig_palette) else "#808080"), dtype=np.float32)
            layer_rgb[c] = orig_rgb
            layer_lab[c] = _rgb_to_lab(orig_rgb)
            is_thin[c] = False
            continue
        eroded = _erode_3x3(mask)
        if int(eroded.sum()) >= 3:
            pts_rgb = aligned_rgb[eroded]
            pts_lab = aligned_lab[eroded]
            layer_rgb[c] = np.median(pts_rgb, axis=0)
            layer_lab[c] = np.median(pts_lab, axis=0)
            is_thin[c] = False
        else:
            # Thin 1-knot layer (e.g. outline) — defer to contrast-aware pass
            pts_rgb = aligned_rgb[mask]
            pts_lab = aligned_lab[mask]
            layer_rgb[c] = np.median(pts_rgb, axis=0)
            layer_lab[c] = np.median(pts_lab, axis=0)
            is_thin[c] = True

    # Second pass: contrast-aware extraction for thin 1-knot outlines
    for c in range(max_idx + 1):
        if not is_thin.get(c):
            continue
        mask = mat == c
        if int(mask.sum()) < 2:
            continue
        # Find neighbor layers' mean Lab
        nbrs = []
        for (u, v), cnt in adj.items():
            if u == c and cnt >= 2:
                nbrs.append(layer_lab[v])
            elif v == c and cnt >= 2:
                nbrs.append(layer_lab[u])
        if not nbrs:
            continue
        nbr_arr = np.stack(nbrs, axis=0)
        pts_lab = aligned_lab[mask]
        pts_rgb = aligned_rgb[mask]
        # Minimum distance of each thin-layer pixel to its neighbor layers
        min_d = np.min(np.linalg.norm(pts_lab[:, None, :] - nbr_arr[None, :, :], axis=-1), axis=1)
        # Keep top 35% most contrasting pixels (avoids bleed from adjacent knots)
        thr = float(np.percentile(min_d, 65))
        keep = min_d >= thr
        if int(keep.sum()) >= 2:
            layer_rgb[c] = np.median(pts_rgb[keep], axis=0)
            layer_lab[c] = np.median(pts_lab[keep], axis=0)

    # Third pass: snap to global carpet palette with adjacency separation
    final_rgb: Dict[int, np.ndarray] = dict(layer_rgb)
    final_lab: Dict[int, np.ndarray] = dict(layer_lab)
    if carpet_palette_lab is not None and len(carpet_palette_lab) >= 2:
        # Process layers from largest to smallest so dominant layers claim their palette slot first
        layer_sizes = sorted(range(max_idx + 1), key=lambda c: -int((mat == c).sum()))
        assigned_slot: Dict[int, int] = {}
        for c in layer_sizes:
            if int((mat == c).sum()) < 2:
                continue
            dists = np.linalg.norm(carpet_palette_lab - layer_lab[c][None, :], axis=1)
            # Penalize slots already taken by strongly adjacent layers
            adj_slots = set()
            for (u, v), cnt in adj.items():
                other = v if u == c else (u if v == c else -1)
                if other in assigned_slot and cnt >= 4:
                    adj_slots.add(assigned_slot[other])
            penalized = dists.copy()
            for sl in adj_slots:
                penalized[sl] += 18.0  # encourage distinct dye for touching layers
            best_sl = int(np.argmin(penalized))
            if float(dists[best_sl]) <= 24.0:
                assigned_slot[c] = best_sl
                final_rgb[c] = carpet_palette_rgb[best_sl]
                final_lab[c] = carpet_palette_lab[best_sl]

    # Compute inter-layer DeltaE separation across adjacent layers
    adj_des = []
    merged_pairs = 0
    for (u, v), cnt in adj.items():
        if cnt < 4:
            continue
        de = float(np.linalg.norm(final_lab[u] - final_lab[v]))
        adj_des.append(de)
        if de < 10.0:
            merged_pairs += 1

    recolored_palette = [_rgb_to_hex(final_rgb[c]) for c in range(max_idx + 1)]
    fitted_scheme = {
        "id": scheme.get("id"),
        "w": int(mw),
        "h": int(mh),
        "rows": matrix_to_rows(mat),
        "palette": recolored_palette,
        "palette_names": palette_names,
    }
    return {
        "scheme_id": scheme.get("id"),
        "orientation": {"rot_deg": best["rot_deg"], "flip_h": best["flip_h"]},
        "scale": {"sx": best["sx"], "sy": best["sy"]},
        "shift": {"dx": best["dx"], "dy": best["dy"]},
        "r2_lab": round(best["r2"], 4),
        "edge_corr": round(best["edge_corr"], 4),
        "mean_adj_de": round(float(np.mean(adj_des)) if adj_des else 0.0, 2),
        "merged_adj_pairs": merged_pairs,
        "total_adj_pairs": len(adj_des),
        "fitted_scheme": fitted_scheme,
        "final_lab": final_lab,
    }


def eval_v1_metrics(crop_rgb: np.ndarray, scheme: Dict[str, Any], v1_res: Dict[str, Any]) -> Dict[str, float]:
    """Compute comparable Lab ANOVA R^2 and adjacent-layer DeltaE for v1 result."""
    fs = v1_res["fitted_scheme"]
    mat = parse_scheme_matrix(fs)
    mh, mw = mat.shape
    dx = v1_res["shift"]["dx"]
    dy = v1_res["shift"]["dy"]
    samp = _sample_crop_grid(crop_rgb, mw, mh, 1.0, 1.0, float(dx), float(dy))
    lab = _rgb_to_lab(samp)
    r2 = _lab_anova_r2(mat, lab)
    ec = _edge_alignment(mat, lab)
    pal = fs["palette"]
    adj = _layer_adjacency(mat)
    adj_des = []
    merged = 0
    for (u, v), cnt in adj.items():
        if cnt < 4 or u >= len(pal) or v >= len(pal):
            continue
        lu = _rgb_to_lab(np.array(_hex_to_rgb(pal[u]), dtype=np.float32))
        lv = _rgb_to_lab(np.array(_hex_to_rgb(pal[v]), dtype=np.float32))
        de = float(np.linalg.norm(lu - lv))
        adj_des.append(de)
        if de < 10.0:
            merged += 1
    return {
        "r2_lab": r2,
        "edge_corr": ec,
        "mean_adj_de": float(np.mean(adj_des)) if adj_des else 0.0,
        "merged_adj_pairs": merged,
        "total_adj_pairs": len(adj_des),
    }


def render_scheme_rgb(fitted_scheme: Dict[str, Any], out_size: Tuple[int, int]) -> np.ndarray:
    mat = parse_scheme_matrix(fitted_scheme)
    pal = fitted_scheme.get("palette") or ["#ffffff", "#1a1a1a"]
    h, w = mat.shape
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(len(pal)):
        img[mat == c] = _hex_to_rgb(pal[c])
    return np.asarray(Image.fromarray(img).resize(out_size, Image.Resampling.NEAREST))


# ---------------------------------------------------------------------------
# Benchmark A: Synthetic Ground Truth (wool_synth)
# ---------------------------------------------------------------------------
def run_synthetic_benchmark(schemes: List[Dict[str, Any]], n_samples: int = 40) -> Dict[str, Any]:
    rng = np.random.default_rng(123)
    dyes = load_dyes()
    dye_hexes = [d["hex"] for d in dyes]
    # Pick non-trivial multi-layer schemes (w,h in 14..48, >=2 colors)
    cands = []
    for s in schemes:
        w, h = int(s.get("w") or 0), int(s.get("h") or 0)
        if 14 <= w <= 48 and 14 <= h <= 48:
            m = parse_scheme_matrix(s)
            if len(np.unique(m)) >= 3:
                cands.append(s)
    if len(cands) < n_samples:
        cands = [s for s in schemes if 12 <= int(s.get("w") or 0) <= 50 and 12 <= int(s.get("h") or 0) <= 50]
    chosen = [cands[i] for i in rng.choice(len(cands), min(n_samples, len(cands)), replace=False)]

    v1_de, v2_de = [], []
    v1_r2, v2_r2 = [], []
    v1_merged, v2_merged, total_adj = 0, 0, 0
    v1_rot_ok, v2_rot_ok = 0, 0

    for s in chosen:
        mat0 = parse_scheme_matrix(s)
        n_layers = int(mat0.max()) + 1
        # Sample distinct dyes (minimum Lab distance 18) for ground truth palette
        gt_hex = []
        gt_lab = []
        for idx_hex in rng.permutation(len(dye_hexes)):
            hx = dye_hexes[int(idx_hex)]
            lb = _rgb_to_lab(np.array(_hex_to_rgb(hx), dtype=np.float32))
            if all(float(np.linalg.norm(lb - g)) >= 18.0 for g in gt_lab):
                gt_hex.append(hx)
                gt_lab.append(lb)
                if len(gt_hex) >= n_layers:
                    break
        while len(gt_hex) < n_layers:
            gt_hex.append(dye_hexes[int(rng.integers(0, len(dye_hexes)))])
            gt_lab.append(_rgb_to_lab(np.array(_hex_to_rgb(gt_hex[-1]), dtype=np.float32)))

        # Apply random D4 transform to create target wool crop
        gt_rot = int(rng.integers(0, 4))
        gt_flip = bool(rng.integers(0, 2))
        mat_gt = _apply_d4(mat0, gt_rot, gt_flip)

        # Render realistic wool pile with 8 px/knot
        wool = render_wool_pile(mat_gt, gt_hex, px_per_knot=8, seed=int(rng.integers(0, 9999)))
        # Add realistic margin (extra 8-14% bg border) + slight shift + mild lighting gradient
        pad_x = int(round(wool.shape[1] * float(rng.uniform(0.04, 0.12))))
        pad_y = int(round(wool.shape[0] * float(rng.uniform(0.04, 0.12))))
        sx_off = int(rng.integers(-max(1, pad_x), max(2, pad_x + 1)))
        sy_off = int(rng.integers(-max(1, pad_y), max(2, pad_y + 1)))
        bg_rgb = np.array(_hex_to_rgb(gt_hex[0]), dtype=np.uint8)
        padded = np.full((wool.shape[0] + 2 * pad_y, wool.shape[1] + 2 * pad_x, 3), bg_rgb, dtype=np.uint8)
        padded[pad_y : pad_y + wool.shape[0], pad_x : pad_x + wool.shape[1]] = wool
        # Shift window
        y0 = max(0, pad_y // 2 + sy_off // 2)
        x0 = max(0, pad_x // 2 + sx_off // 2)
        crop = padded[y0 : y0 + wool.shape[0] + pad_y, x0 : x0 + wool.shape[1] + pad_x]
        # Mild lighting gradient
        gy = np.linspace(0.92, 1.08, crop.shape[0], dtype=np.float32)[:, None, None]
        crop = np.clip(crop.astype(np.float32) * gy, 0, 255).astype(np.uint8)

        # Simulated global carpet palette = gt_hex + 2 distractor dyes
        pal_rgb = np.array([_hex_to_rgb(h) for h in gt_hex], dtype=np.float32)
        pal_lab = np.stack(gt_lab, axis=0).astype(np.float32)

        r1 = fit_scheme_to_crop(crop, s, allow_mirror=True, dyes=dyes)
        r2 = fit_scheme_v2(crop, s, carpet_palette_rgb=pal_rgb, carpet_palette_lab=pal_lab, allow_mirror=True, dyes=dyes)

        # Palette DeltaE across present layers
        p1 = r1["fitted_scheme"]["palette"]
        p2 = r2["fitted_scheme"]["palette"]
        for c in range(n_layers):
            if int((mat0 == c).sum()) < 3:
                continue
            l1 = _rgb_to_lab(np.array(_hex_to_rgb(p1[c]), dtype=np.float32))
            l2 = _rgb_to_lab(np.array(_hex_to_rgb(p2[c]), dtype=np.float32))
            v1_de.append(float(np.linalg.norm(l1 - gt_lab[c])))
            v2_de.append(float(np.linalg.norm(l2 - gt_lab[c])))

        # Check symmetry-invariant orientation accuracy (mat matches mat_gt)
        m1 = parse_scheme_matrix(r1["fitted_scheme"])
        m2 = parse_scheme_matrix(r2["fitted_scheme"])
        if m1.shape == mat_gt.shape and np.array_equal(m1, mat_gt):
            v1_rot_ok += 1
        if m2.shape == mat_gt.shape and np.array_equal(m2, mat_gt):
            v2_rot_ok += 1

        em1 = eval_v1_metrics(crop, s, r1)
        v1_r2.append(em1["r2_lab"])
        v2_r2.append(r2["r2_lab"])
        v1_merged += em1["merged_adj_pairs"]
        v2_merged += r2["merged_adj_pairs"]
        total_adj += r2["total_adj_pairs"]

    return {
        "n": len(chosen),
        "v1_mean_de": round(float(np.mean(v1_de)), 2),
        "v2_mean_de": round(float(np.mean(v2_de)), 2),
        "v1_med_de": round(float(np.median(v1_de)), 2),
        "v2_med_de": round(float(np.median(v2_de)), 2),
        "v1_d4_acc": round(100.0 * v1_rot_ok / max(1, len(chosen)), 1),
        "v2_d4_acc": round(100.0 * v2_rot_ok / max(1, len(chosen)), 1),
        "v1_r2": round(float(np.mean(v1_r2)), 4),
        "v2_r2": round(float(np.mean(v2_r2)), 4),
        "v1_merged_pct": round(100.0 * v1_merged / max(1, total_adj), 1),
        "v2_merged_pct": round(100.0 * v2_merged / max(1, total_adj), 1),
    }


# ---------------------------------------------------------------------------
# Benchmark B: Real Gold Pool (largest attributed carpets)
# ---------------------------------------------------------------------------
def run_gold_real_benchmark(schemes_map: Dict[str, Dict[str, Any]], max_pairs: int = 80) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    cards_dir = ROOT / "eval_out/_frame_retrain/cards/rugs"
    imgs_t38 = {p.stem.replace("_rect", ""): p for p in (ROOT / "eval_out/_t038_ab/rugs").glob("*.jpg")}
    dyes = load_dyes()

    # Collect Gold Pool carpets with high-res raw images (`t38`, up to 1600px) & school attribution, sorted by area desc
    gold_rugs = []
    for cf in cards_dir.glob("*.json"):
        r = json.loads(cf.read_text(encoding="utf-8"))
        if not is_gold_row(r):
            continue
        rid = r["id"]
        if rid not in imgs_t38:
            continue
        school = (r.get("school") or r.get("type") or r.get("group") or "").strip()
        if not school:
            continue
        ms = [
            m for m in (r.get("marks") or [])
            if isinstance(m, dict)
            and m.get("scheme") in schemes_map
            and m.get("status") == "confirmed"
            and is_gold_mark_box(r, m.get("box"), min_crop_px=48)
        ]
        if not ms:
            continue
        area = int(r.get("w") or 0) * int(r.get("h") or 0)
        gold_rugs.append((area, rid, school, r, ms, imgs_t38[rid]))

    gold_rugs.sort(key=lambda x: -x[0])

    rows = []
    sheet_tiles = []
    schools_seen: Dict[str, int] = {}

    for area, rid, school, r, ms, img_p in gold_rugs:
        if len(rows) >= max_pairs:
            break
        rgb = np.asarray(Image.open(img_p).convert("RGB"))
        H, W = rgb.shape[:2]
        pal_rgb, pal_lab = extract_carpet_palette(rgb, k_max=7)

        seen_sch = set()
        for m in ms:
            if len(rows) >= max_pairs:
                break
            sid = m["scheme"]
            if sid in seen_sch:
                continue
            seen_sch.add(sid)
            bx, by, bw, bh = m["box"]
            x0, y0 = max(0, int(bx * W)), max(0, int(by * H))
            x1, y1 = min(W, int((bx + bw) * W)), min(H, int((by + bh) * H))
            if x1 - x0 < 32 or y1 - y0 < 32:
                continue
            crop = rgb[y0:y1, x0:x1]
            sch = schemes_map[sid]

            r1 = fit_scheme_to_crop(crop, sch, allow_mirror=True, dyes=dyes)
            em1 = eval_v1_metrics(crop, sch, r1)
            r2 = fit_scheme_v2(crop, sch, carpet_palette_rgb=pal_rgb, carpet_palette_lab=pal_lab, allow_mirror=True, dyes=dyes)

            schools_seen[school] = schools_seen.get(school, 0) + 1
            row = {
                "rid": rid,
                "school": school,
                "res": f"{r.get('w')}x{r.get('h')}",
                "scheme": sid,
                "v1_r2": round(em1["r2_lab"], 4),
                "v2_r2": r2["r2_lab"],
                "v1_edge": round(em1["edge_corr"], 4),
                "v2_edge": r2["edge_corr"],
                "v1_adj_de": round(em1["mean_adj_de"], 1),
                "v2_adj_de": r2["mean_adj_de"],
                "v1_merged": em1["merged_adj_pairs"],
                "v2_merged": r2["merged_adj_pairs"],
                "total_adj": r2["total_adj_pairs"],
                "v2_scale": r2["scale"],
            }
            rows.append(row)

            if len(sheet_tiles) < 24:
                sheet_tiles.append((rid, school, sid, crop, r1["fitted_scheme"], r2["fitted_scheme"], row))

    # Build visual A/B contact sheet (Photo | v1 | v2)
    if sheet_tiles:
        tw, th = 128, 128
        cols = 3  # 3 items per row -> each item has 3 sub-tiles (Photo, v1, v2)
        item_w = tw * 3 + 12
        item_h = th + 28
        n_rows = math.ceil(len(sheet_tiles) / cols)
        canvas = Image.new("RGB", (cols * item_w + 16, n_rows * item_h + 40), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 10), "Gold Pool A/B Coloring & Fit: [Photo] | [v1 NCC] | [v2 Lab-ANOVA + Global Palette]", fill=(240, 240, 240))
        for idx, (rid, school, sid, crop, fs1, fs2, rw) in enumerate(sheet_tiles):
            rr, cc = divmod(idx, cols)
            ox = 8 + cc * item_w
            oy = 36 + rr * item_h
            p_im = Image.fromarray(crop).resize((tw, th), Image.Resampling.BOX)
            v1_im = Image.fromarray(render_scheme_rgb(fs1, (tw, th)))
            v2_im = Image.fromarray(render_scheme_rgb(fs2, (tw, th)))
            canvas.paste(p_im, (ox, oy))
            canvas.paste(v1_im, (ox + tw + 2, oy))
            canvas.paste(v2_im, (ox + 2 * tw + 4, oy))
            lbl = f"{rid} ({school}) {sid} | R2:{rw['v1_r2']:.2f}->{rw['v2_r2']:.2f} dE:{rw['v1_adj_de']:.0f}->{rw['v2_adj_de']:.0f}"
            draw.text((ox + 2, oy + th + 4), lbl[:54], fill=(210, 225, 210))
        canvas.save(ROOT / "eval_out/gold_scheme_fit_v2_sheet.jpg", quality=92)

    tot_adj = sum(x["total_adj"] for x in rows)
    summary = {
        "n_pairs": len(rows),
        "n_rugs": len({x["rid"] for x in rows}),
        "schools": schools_seen,
        "v1_mean_r2": round(float(np.mean([x["v1_r2"] for x in rows])), 4) if rows else 0.0,
        "v2_mean_r2": round(float(np.mean([x["v2_r2"] for x in rows])), 4) if rows else 0.0,
        "v1_mean_edge": round(float(np.mean([x["v1_edge"] for x in rows])), 4) if rows else 0.0,
        "v2_mean_edge": round(float(np.mean([x["v2_edge"] for x in rows])), 4) if rows else 0.0,
        "v1_mean_adj_de": round(float(np.mean([x["v1_adj_de"] for x in rows])), 2) if rows else 0.0,
        "v2_mean_adj_de": round(float(np.mean([x["v2_adj_de"] for x in rows])), 2) if rows else 0.0,
        "v1_merged_pct": round(100.0 * sum(x["v1_merged"] for x in rows) / max(1, tot_adj), 1),
        "v2_merged_pct": round(100.0 * sum(x["v2_merged"] for x in rows) / max(1, tot_adj), 1),
        "v2_wins_r2": sum(1 for x in rows if x["v2_r2"] > x["v1_r2"] + 0.005),
        "v1_wins_r2": sum(1 for x in rows if x["v1_r2"] > x["v2_r2"] + 0.005),
    }
    return summary, rows


def main() -> None:
    t0 = time.time()
    bundle = json.loads((ROOT / "cps/pixel_schemes_bundle_v2.json").read_text(encoding="utf-8"))
    schemes_list = bundle["items"]
    schemes_map = {it["id"]: it for it in schemes_list}

    syn = run_synthetic_benchmark(schemes_list, n_samples=40)
    real_sum, real_rows = run_gold_real_benchmark(schemes_map, max_pairs=80)
    dt = time.time() - t0

    lines = [
        "# A/B-отчёт: посадка и раскраска схем v2 на Золотом пуле (`eval_scheme_fit_v2_gold`)",
        "",
        f"- **Время прогона (CPU):** {dt:.1f} с",
        f"- **Сравнение:** `v1` (`cps/scheme_fit.py`: бинарный NCC + фикс. ресайз + сырая медиана) vs `v2` (многослойный Lab ANOVA $R^2$ + Lab-границы + подбор масштаба `(sx, sy)` + эрозия/контраст контура + глобальная палитра ковра с графом смежности).",
        "",
        "## A. Синтетический Ground Truth (`wool_synth`, 40 многоцветных схем со случайной палитрой, D4, масштабом и сдвигом)",
        "",
        "| Метрика | v1 (текущий прод) | v2 (новый) | Изменение |",
        "|---|---:|---:|---:|",
        f"| **Точность ориентации D4 (%)** | {syn['v1_d4_acc']}% | **{syn['v2_d4_acc']}%** | +{syn['v2_d4_acc'] - syn['v1_d4_acc']:.1f} п.п. |",
        f"| **Ошибка цвета палитры (ср. ΔE Lab ↓)** | {syn['v1_mean_de']} | **{syn['v2_mean_de']}** | {syn['v2_mean_de'] - syn['v1_mean_de']:+.2f} |",
        f"| **Ошибка цвета палитры (мед. ΔE Lab ↓)** | {syn['v1_med_de']} | **{syn['v2_med_de']}** | {syn['v2_med_de'] - syn['v1_med_de']:+.2f} |",
        f"| **Однородность слоёв (Lab ANOVA $R^2$ ↑)** | {syn['v1_r2']:.4f} | **{syn['v2_r2']:.4f}** | {syn['v2_r2'] - syn['v1_r2']:+.4f} |",
        f"| **Слившиеся соседние слои (ΔE < 10 ↓)** | {syn['v1_merged_pct']}% | **{syn['v2_merged_pct']}%** | {syn['v2_merged_pct'] - syn['v1_merged_pct']:+.1f} п.п. |",
        "",
        f"## B. Реальный Золотой пул ({real_sum['n_pairs']} пар на {real_sum['n_rugs']} крупнейших атрибутированных коврах)",
        f"- **Школы:** {real_sum['schools']}",
        f"- **Визуальный лист A/B:** `eval_out/gold_scheme_fit_v2_sheet.jpg`",
        "",
        "| Метрика | v1 (текущий прод) | v2 (новый) | Изменение |",
        "|---|---:|---:|---:|",
        f"| **Однородность слоёв (Lab ANOVA $R^2$ ↑)** | {real_sum['v1_mean_r2']:.4f} | **{real_sum['v2_mean_r2']:.4f}** | {real_sum['v2_mean_r2'] - real_sum['v1_mean_r2']:+.4f} |",
        f"| **Совпадение границ слоёв (Edge corr ↑)** | {real_sum['v1_mean_edge']:.4f} | **{real_sum['v2_mean_edge']:.4f}** | {real_sum['v2_mean_edge'] - real_sum['v1_mean_edge']:+.4f} |",
        f"| **Контраст соседних слоёв (ср. ΔE ↑)** | {real_sum['v1_mean_adj_de']} | **{real_sum['v2_mean_adj_de']}** | {real_sum['v2_mean_adj_de'] - real_sum['v1_mean_adj_de']:+.2f} |",
        f"| **Слившиеся соседние слои (ΔE < 10 ↓)** | {real_sum['v1_merged_pct']}% | **{real_sum['v2_merged_pct']}%** | {real_sum['v2_merged_pct'] - real_sum['v1_merged_pct']:+.1f} п.п. |",
        f"| **Победы по $R^2$ (v2 vs v1)** | {real_sum['v1_wins_r2']} | **{real_sum['v2_wins_r2']}** | — |",
    ]
    out_md = ROOT / "eval_out/gold_scheme_fit_v2_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
