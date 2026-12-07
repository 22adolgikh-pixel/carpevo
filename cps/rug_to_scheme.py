"""Whole-Carpet Photo -> Knot Matrix Scheme & Self-Healing Reconstructor (`cps/rug_to_scheme.py`).

Pure `numpy` + `Pillow` implementation (zero OpenCV dependency).
Reconstructs a clean, weaveable knot-by-knot matrix (`W_knots x H_knots`) from a rectified
museum/archive carpet photograph, then synthesizes ultra-high-resolution (3.5K-5K) wool renders.

Strictly isolated from `cps/rugs.py` per AGENTS.md rules.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFilter

from cps.wool_synth import (
    blur_2d,
    hex_to_rgb,
    lab_to_rgb,
    matrix_to_rows,
    render_clean_chart,
    render_wool_pile,
    resize_array,
    rgb_to_hex,
    rgb_to_lab,
)

# Reference historical Caucasian natural dyes for automatic dye naming
HISTORICAL_DYES: List[Tuple[str, str, str]] = [
    ("qırmızı", "красный (марена)", "#a83228"),
    ("tünd qırmızı", "тёмно-красный", "#6e1f1d"),
    ("qara / qəhvəyi", "чёрно-коричневый (орех)", "#231e20"),
    ("sürməyi", "тёмный индиго", "#223656"),
    ("abı", "голубой индиго", "#56829b"),
    ("ağ", "слоновая кость (шерсть)", "#efe6d2"),
    ("sarı", "золотистая охра / резеда", "#cfa03f"),
    ("yaşıl", "зелёный", "#3c684b"),
    ("boz / dəvə", "верблюжий / беж", "#b59673"),
    ("çəhrayı", "терракота / розоватый", "#c96f55"),
]

_REF_DYE_LAB = rgb_to_lab(np.array([hex_to_rgb(h) for _, _, h in HISTORICAL_DYES], dtype=np.float32))


def match_historical_dye_name(lab_vec: np.ndarray) -> str:
    dists = np.linalg.norm(_REF_DYE_LAB - lab_vec[None, :], axis=1)
    best = int(np.argmin(dists))
    az, ru, _ = HISTORICAL_DYES[best]
    return f"{ru} ({az})"


def normalize_illumination(rgb: np.ndarray) -> np.ndarray:
    """Flatten uneven gallery lighting without blurring thin 1-knot outlines."""
    lab = rgb_to_lab(rgb)
    h, w = lab.shape[:2]
    sigma = max(24.0, min(h, w) * 0.18)
    illum = blur_2d(lab[:, :, 0], sigma=sigma)
    valid = lab[:, :, 0] > 8.0
    target_l = float(np.median(illum[valid])) if valid.any() else 50.0
    lab[:, :, 0] = np.clip(lab[:, :, 0] + 0.50 * (target_l - illum), 0.0, 100.0)
    return np.clip(lab_to_rgb(lab), 0, 255).astype(np.uint8)


def detect_symmetry_axes(lab: np.ndarray) -> Dict[str, Any]:
    """Find best horizontal (left-right) and vertical (top-bottom) mirror axes & correlation scores."""
    h, w = lab.shape[:2]
    sh, sw = max(64, h // 4), max(64, w // 4)
    small = resize_array(lab, sw, sh, mode="bilinear")
    ty, tx = max(2, int(sh * 0.04)), max(2, int(sw * 0.04))
    core = small[ty : sh - ty, tx : sw - tx]
    ch, cw = core.shape[:2]

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        af = a.reshape(-1, 3) - a.reshape(-1, 3).mean(0)
        bf = b.reshape(-1, 3) - b.reshape(-1, 3).mean(0)
        denom = float(np.sqrt((af * af).sum() * (bf * bf).sum()) + 1e-9)
        return float((af * bf).sum() / denom)

    best_lr = (-1.0, 0)
    max_shift_x = max(2, int(cw * 0.05))
    for dx in range(-max_shift_x, max_shift_x + 1):
        sub = core[:, dx:] if dx >= 0 else core[:, : cw + dx]
        sc = _corr(sub, sub[:, ::-1])
        if sc > best_lr[0]:
            best_lr = (sc, dx)

    best_ud = (-1.0, 0)
    max_shift_y = max(2, int(ch * 0.05))
    for dy in range(-max_shift_y, max_shift_y + 1):
        sub = core[dy:, :] if dy >= 0 else core[: ch + dy, :]
        sc = _corr(sub, sub[::-1, :])
        if sc > best_ud[0]:
            best_ud = (sc, dy)

    cx = (w / 2.0) + (best_lr[1] * 0.5 * (w / float(sw)))
    cy = (h / 2.0) + (best_ud[1] * 0.5 * (h / float(sh)))

    return {
        "lr_score": round(best_lr[0], 4),
        "ud_score": round(best_ud[0], 4),
        "has_lr_symmetry": best_lr[0] >= 0.30,
        "has_4way_symmetry": best_lr[0] >= 0.30 and best_ud[0] >= max(0.50, 0.78 * best_lr[0]),
        "center_x": round(cx, 2),
        "center_y": round(cy, 2),
    }


def heal_damage_with_symmetry(rgb: np.ndarray, sym: Dict[str, Any]) -> Tuple[np.ndarray, float]:
    """Reconstruct black border tears and worn/exposed foundation patches from aligned mirror side."""
    if not sym.get("has_lr_symmetry"):
        return rgb.copy(), 0.0

    h, w = rgb.shape[:2]
    lab = rgb_to_lab(rgb)
    yy, xx = np.indices((h, w), dtype=np.int32)
    cx = float(sym["center_x"])
    mx = np.clip(np.round(2.0 * cx - 1.0 - xx).astype(np.int32), 0, w - 1)
    lr_mirror = lab[yy, mx]

    # Local contrast (pattern detail) and colorfulness over ~12px patches
    l_mean = blur_2d(lab[:, :, 0], sigma=5.0)
    l_var_orig = np.sqrt(np.maximum(blur_2d((lab[:, :, 0] - l_mean) ** 2, sigma=5.0), 0.0))
    m_mean = blur_2d(lr_mirror[:, :, 0], sigma=5.0)
    l_var_mir = np.sqrt(np.maximum(blur_2d((lr_mirror[:, :, 0] - m_mean) ** 2, sigma=5.0), 0.0))

    chroma_orig = blur_2d(np.hypot(lab[:, :, 1], lab[:, :, 2]), sigma=5.0)
    chroma_mir = blur_2d(np.hypot(lr_mirror[:, :, 1], lr_mirror[:, :, 2]), sigma=5.0)
    patch_diff = np.linalg.norm(blur_2d(lab, sigma=5.0) - blur_2d(lr_mirror, sigma=5.0), axis=2)

    # 1. Torn black background outside frayed selvedge/fringe
    black_tear = (lab[:, :, 0] < 8.0) & (lr_mirror[:, :, 0] > 16.0)

    # 2. Antique foundation wear: pale beige/tan low-chroma, washed-out contrast where mirror side
    #    has rich chromatic dye OR strong intact pattern contrast
    foundation_wear = (
        (patch_diff > 15.0)
        & (l_mean > 48.0)
        & (chroma_orig < 21.0)
        & ((chroma_mir > chroma_orig + 7.5) | (l_var_mir > l_var_orig * 1.45 + 3.0))
    )

    raw_mask = (black_tear | foundation_wear).astype(np.float32)
    alpha = np.clip(blur_2d(raw_mask * 1.5, sigma=3.2), 0.0, 1.0)
    alpha = np.maximum(alpha, black_tear.astype(np.float32))

    healed_lab = lab * (1.0 - alpha[:, :, None]) + lr_mirror * alpha[:, :, None]
    healed_rgb = np.clip(lab_to_rgb(healed_lab), 0, 255).astype(np.uint8)
    return healed_rgb, round(100.0 * float((alpha > 0.25).mean()), 2)


def _kmeans_pp_lab(samples: np.ndarray, k: int, seed: int = 0, n_iter: int = 28) -> np.ndarray:
    """Fast vectorized K-means++ in CIE Lab space (pure NumPy)."""
    rng = np.random.default_rng(seed)
    n = len(samples)
    centers = np.empty((k, 3), dtype=np.float32)
    centers[0] = samples[rng.integers(0, n)]

    min_d2 = np.sum((samples - centers[0]) ** 2, axis=1)
    for c in range(1, k):
        probs = min_d2 / max(float(min_d2.sum()), 1e-9)
        idx = int(rng.choice(n, p=probs))
        centers[c] = samples[idx]
        d2 = np.sum((samples - centers[c]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)

    for _ in range(n_iter):
        dists = np.sum((samples[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        new_centers = centers.copy()
        for c in range(k):
            m = labels == c
            if m.any():
                new_centers[c] = samples[m].mean(axis=0)
        if np.max(np.abs(new_centers - centers)) < 0.15:
            centers = new_centers
            break
        centers = new_centers
    return centers


def extract_carpet_palette_lab(
    full_rgb: np.ndarray,
    knot_rgb: np.ndarray,
    n_colors: int = 10,
    seed: int = 0,
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Quantize `(H_k, W_k, 3)` RGB image into `n_colors` natural carpet dyes in CIE Lab.

    Fits palette on crisp interior pixels of `full_rgb` using density-filtered farthest-point
    initialization so ivory highlights, dark outlines, indigo, teal, and gold accents never
    collapse into muddy midtones.
    """
    full_lab = rgb_to_lab(full_rgb)
    fh, fw = full_lab.shape[:2]
    gy, gx = np.gradient(full_lab[:, :, 0])
    edge = np.hypot(gx, gy)
    # Sample flat/clean interior tuft centers (avoiding mixed boundary pixels!)
    clean_mask = (edge < np.percentile(edge, 68)) & (full_lab[:, :, 0] > 4.0)
    clean_pts = full_lab[clean_mask]
    if len(clean_pts) < 500:
        clean_pts = full_lab.reshape(-1, 3)

    rng = np.random.default_rng(seed)
    if len(clean_pts) > 25000:
        clean_pts = clean_pts[rng.choice(len(clean_pts), size=25000, replace=False)]

    # Pre-cluster into 48 fine micro-clusters, keep those with >= 0.25% support, then pick
    # `n_colors` well-separated dye anchors + refine!
    micro_k = min(48, len(clean_pts) // 20)
    micro_c = _kmeans_pp_lab(clean_pts, k=micro_k, seed=seed, n_iter=15)
    m_dists = np.sum((clean_pts[:, None, :] - micro_c[None, :, :]) ** 2, axis=2)
    m_lbl = np.argmin(m_dists, axis=1)
    m_cnt = np.bincount(m_lbl, minlength=micro_k)
    keep = m_cnt >= max(12, int(0.002 * len(clean_pts)))
    cand_c = micro_c[keep]
    cand_w = m_cnt[keep].astype(np.float32)

    # Seed 0 = most frequent dye; next seeds maximize perceptual distance * log(support)
    chosen = [int(np.argmax(cand_w))]
    while len(chosen) < min(n_colors, len(cand_c)):
        picked_arr = cand_c[chosen]
        d_min = np.min(np.linalg.norm(cand_c[:, None, :] - picked_arr[None, :, :], axis=2), axis=1)
        score = d_min * (0.65 + 0.35 * np.log1p(cand_w) / np.log1p(cand_w.max()))
        score[chosen] = -1.0
        chosen.append(int(np.argmax(score)))

    centers_lab = cand_c[chosen].copy()
    # Gentle 6-step weighted refinement so anchors stay anchored to distinct accents
    for _ in range(6):
        d2 = np.sum((clean_pts[:, None, :] - centers_lab[None, :, :]) ** 2, axis=2)
        lbl = np.argmin(d2, axis=1)
        for c in range(len(centers_lab)):
            m = lbl == c
            if m.sum() >= 20:
                centers_lab[c] = 0.5 * centers_lab[c] + 0.5 * clean_pts[m].mean(axis=0)

    knot_lab = rgb_to_lab(knot_rgb)
    H_k, W_k = knot_lab.shape[:2]
    flat_knot = knot_lab.reshape(-1, 3)

    dists = np.linalg.norm(flat_knot[:, None, :] - centers_lab[None, :, :], axis=2)
    raw_idx = np.argmin(dists, axis=1)
    counts = np.bincount(raw_idx, minlength=len(centers_lab))
    order = np.argsort(-counts)
    ordered_lab = centers_lab[order]

    # Mildly restore natural wool dye vibrancy (+12% chroma) lost to photo downsampling/dust
    ordered_lab[:, 1] *= 1.12
    ordered_lab[:, 2] *= 1.12

    remap = np.zeros(len(centers_lab), dtype=np.int16)
    for new_i, old_i in enumerate(order):
        remap[old_i] = new_i
    mat = remap[raw_idx].reshape(H_k, W_k)

    centers_rgb = lab_to_rgb(ordered_lab)
    palette_hex = [rgb_to_hex(c) for c in centers_rgb]
    palette_names = [match_historical_dye_name(lv) for lv in ordered_lab]
    return mat, palette_hex, palette_names


def clean_isolated_knot_speckles(mat: np.ndarray) -> np.ndarray:
    """Remove isolated 1-knot quantization noise while preserving 1-knot lines & diagonals."""
    out = mat.copy()
    h, w = out.shape
    c = out[1 : h - 1, 1 : w - 1]
    up, dn = out[0 : h - 2, 1 : w - 1], out[2:h, 1 : w - 1]
    lf, rt = out[1 : h - 1, 0 : w - 2], out[1 : h - 1, 2:w]
    ul, ur = out[0 : h - 2, 0 : w - 2], out[0 : h - 2, 2:w]
    dl, dr = out[2:h, 0 : w - 2], out[2:h, 2:w]

    isolated = (c != up) & (c != dn) & (c != lf) & (c != rt) & (c != ul) & (c != ur) & (c != dl) & (c != dr)
    ortho_same = (up == dn) & (up == lf)
    c[isolated & ortho_same] = up[isolated & ortho_same]
    return out


def reconstruct_rug_from_photo(
    image_path: Path,
    *,
    knots_short_side: int = 260,
    n_colors: int = 10,
    px_per_knot: int = 14,
) -> Dict[str, Any]:
    """End-to-end pipeline: Photo -> Self-Healed Knot Matrix -> Clean Chart + 4K Loom & Antique Renders."""
    orig_rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    h, w = orig_rgb.shape[:2]

    norm_rgb = normalize_illumination(orig_rgb)
    sym = detect_symmetry_axes(rgb_to_lab(norm_rgb))
    healed_rgb, healed_pct = heal_damage_with_symmetry(norm_rgb, sym)

    if w <= h:
        w_k = int(knots_short_side)
        h_k = int(round(knots_short_side * (h / float(w))))
    else:
        h_k = int(knots_short_side)
        w_k = int(round(knots_short_side * (w / float(h))))

    # Sample knot centers sharply (bilinear at knot centers preserves 1-knot white/black lines better than wide box average)
    knot_rgb = resize_array(healed_rgb, w_k, h_k, mode="bilinear")
    mat, palette_hex, palette_names = extract_carpet_palette_lab(healed_rgb, knot_rgb, n_colors=n_colors)
    mat = clean_isolated_knot_speckles(mat)

    chart_rgb = render_clean_chart(mat, palette_hex, cell_px=6, grid_every=1)
    wool_fresh_rgb = render_wool_pile(
        mat,
        palette_hex,
        px_per_knot=px_per_knot,
        abrash_strength=0.38,
        pile_plush=0.68,
        age=0.05,
        seed=11,
    )
    wool_antique_rgb = render_wool_pile(
        mat,
        palette_hex,
        px_per_knot=px_per_knot,
        abrash_strength=0.48,
        pile_plush=0.62,
        age=0.48,
        seed=11,
    )

    scheme_json = {
        "source_photo": image_path.name,
        "w": int(w_k),
        "h": int(h_k),
        "total_knots": int(w_k * h_k),
        "palette": palette_hex,
        "palette_names": palette_names,
        "symmetry": sym,
        "healed_area_pct": healed_pct,
        "rows": matrix_to_rows(mat),
    }

    return {
        "orig_rgb": orig_rgb,
        "healed_rgb": healed_rgb,
        "mat": mat,
        "scheme_json": scheme_json,
        "chart_rgb": chart_rgb,
        "wool_fresh_rgb": wool_fresh_rgb,
        "wool_antique_rgb": wool_antique_rgb,
    }
