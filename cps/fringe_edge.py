"""T-114: Carpet mask -> 4-corner quad extraction, T5 corner/side error metrics, and ensemble disagreement."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def order_quad_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    """Order 4 points (4, 2) as [top-left, top-right, bottom-right, bottom-left]."""
    p = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = p.sum(axis=1)
    d = np.diff(p, axis=1).ravel()
    return np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]], dtype=np.float32)


def quad_to_mask(quad_norm: Sequence[Sequence[float]], h: int, w: int) -> np.ndarray:
    """Rasterize normalized 4-corner quad [[x, y], ...] into a uint8 binary mask (0/255)."""
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.asarray(quad_norm, dtype=np.float32).reshape(4, 2).copy()
    pts[:, 0] *= w
    pts[:, 1] *= h
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
    return mask


def mask_to_quad(mask: np.ndarray, *, erode_fringe_px: int = 0) -> Optional[List[List[float]]]:
    """Extract normalized 4-corner quad [[x, y], ...] (TL, TR, BR, BL) from a carpet binary mask.

    Optionally applies vertical morphological opening (`erode_fringe_px`) to strip thin loose
    fringe strands along the top/bottom warp ends before fitting the quadrilateral.
    """
    if mask is None or mask.size == 0:
        return None
    h, w = mask.shape[:2]
    bin_m = (mask > 127).astype(np.uint8) * 255 if mask.dtype == np.uint8 else (mask > 0.5).astype(np.uint8) * 255
    if erode_fringe_px > 0:
        k = max(3, int(erode_fringe_px) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, max(3, k // 2 | 1)))
        bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_OPEN, kernel)

    cnts, _ = cv2.findContours(bin_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 0.02 * h * w:
        return None

    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    quad_px: Optional[np.ndarray] = None
    for eps in (0.015, 0.02, 0.03, 0.04, 0.06, 0.08):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            quad_px = approx.reshape(4, 2).astype(np.float32)
            break

    if quad_px is None:
        rect = cv2.minAreaRect(hull)
        quad_px = cv2.boxPoints(rect).astype(np.float32)

    ordered = order_quad_tl_tr_br_bl(quad_px)
    ordered[:, 0] = np.clip(ordered[:, 0] / max(1.0, float(w)), 0.0, 1.0)
    ordered[:, 1] = np.clip(ordered[:, 1] / max(1.0, float(h)), 0.0, 1.0)
    return [[round(float(x), 5), round(float(y), 5)] for x, y in ordered]


def corner_errors(pred_quad: Sequence[Sequence[float]], gt_quad: Sequence[Sequence[float]]) -> Dict[str, Any]:
    """Compute per-corner L2 errors, worst corner error, and per-side midpoint errors (T5)."""
    p = order_quad_tl_tr_br_bl(np.asarray(pred_quad, dtype=np.float32))
    g = order_quad_tl_tr_br_bl(np.asarray(gt_quad, dtype=np.float32))
    dists = np.linalg.norm(p - g, axis=1)
    # Per-side midpoint error: top (0-1), right (1-2), bottom (2-3), left (3-0)
    sides = {}
    for name, (i, j) in (("top", (0, 1)), ("right", (1, 2)), ("bottom", (2, 3)), ("left", (3, 0))):
        pm = 0.5 * (p[i] + p[j])
        gm = 0.5 * (g[i] + g[j])
        sides[name] = round(float(np.linalg.norm(pm - gm)), 5)
    worst = float(dists.max())
    return {
        "corner_errs": [round(float(x), 5) for x in dists],
        "worst_corner": round(worst, 5),
        "le1": worst <= 0.01,
        "le2": worst <= 0.02,
        "sides": sides,
        "all_sides_le1": all(v <= 0.01 for v in sides.values()),
        "fringe_ends_le1": sides["top"] <= 0.01 and sides["bottom"] <= 0.01,
    }


def quad_disagreement(quads: Sequence[Sequence[Sequence[float]]]) -> Dict[str, float]:
    """Measure pairwise disagreement across edge detectors (BiRefNet / CNN / heuristic) for T-105 uncertainty."""
    valid = [order_quad_tl_tr_br_bl(np.asarray(q, dtype=np.float32)) for q in quads if q is not None]
    if len(valid) < 2:
        return {"max_corner_spread": 0.0, "mean_corner_spread": 0.0, "n_models": len(valid)}
    pair_max: List[float] = []
    pair_mean: List[float] = []
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            d = np.linalg.norm(valid[i] - valid[j], axis=1)
            pair_max.append(float(d.max()))
            pair_mean.append(float(d.mean()))
    return {
        "max_corner_spread": round(max(pair_max), 5),
        "mean_corner_spread": round(float(np.mean(pair_mean)), 5),
        "n_models": len(valid),
    }
