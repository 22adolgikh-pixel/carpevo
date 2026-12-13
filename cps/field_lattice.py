"""T-110: 2D translational lattice prior for repeating carpet fields and symmetry proposals.

Estimates 2D lattice basis vectors (v1, v2) from 2D FFT normalized autocorrelation
of Lab color features (or external patch feature maps such as DINOv3 tokens),
rejects non-repeating / medallion fields (`has_lattice=False`), and generates
lattice-aligned candidate boxes from a seed element.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def _to_feature_map(field_bgr: np.ndarray, max_side: int = 224) -> np.ndarray:
    """Convert BGR field image to zero-mean normalized Lab feature map."""
    h, w = field_bgr.shape[:2]
    scale = min(1.0, max_side / max(1, max(h, w)))
    nw, nh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
    small = cv2.resize(field_bgr, (nw, nh), interpolation=cv2.INTER_AREA) if scale < 1.0 else field_bgr
    small = cv2.GaussianBlur(small, (0, 0), 1.0)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        ch = lab[:, :, c]
        mu = float(ch.mean())
        sd = float(ch.std())
        lab[:, :, c] = (ch - mu) / (sd + 1e-5)
    return lab


def autocorrelation_2d(feat: np.ndarray) -> np.ndarray:
    """Compute normalized 2D autocorrelation surface A[dy, dx] in [-1, 1] with zero-shift at center."""
    h, w, c = feat.shape
    fh, fw = 2 * h, 2 * w
    acc = np.zeros((fh, fw), dtype=np.float32)
    norm_total = 0.0
    for ch_idx in range(c):
        plane = feat[:, :, ch_idx].astype(np.float32)
        plane = plane - float(plane.mean())
        energy = float(np.sum(plane * plane))
        if energy < 1e-6:
            continue
        norm_total += energy
        F = np.fft.rfft2(plane, s=(fh, fw))
        corr = np.fft.irfft2(F * np.conj(F), s=(fh, fw))
        acc += corr
    if norm_total < 1e-6:
        return np.zeros((fh, fw), dtype=np.float32)
    # Overlap area weighting so border shifts don't artificially shrink too fast,
    # while keeping outer shifts damped.
    ones = np.ones((h, w), dtype=np.float32)
    F1 = np.fft.rfft2(ones, s=(fh, fw))
    overlap = np.fft.irfft2(F1 * np.conj(F1), s=(fh, fw))
    overlap = np.maximum(overlap, (h * w) * 0.15)
    # Scale by ratio of full area to overlap, normalized by total energy per pixel
    mean_energy = norm_total / (h * w)
    surface = acc / (overlap * mean_energy + 1e-6)
    return np.fft.fftshift(surface)


def _extract_peaks(
    surf: np.ndarray,
    *,
    min_shift: int,
    max_shift_x: int,
    max_shift_y: int,
    min_score: float = 0.22,
    max_peaks: int = 24,
) -> List[Tuple[int, int, float]]:
    """Extract local maxima (dx, dy, score) from shifted 2D autocorrelation surface."""
    sh, sw = surf.shape
    cy, cx = sh // 2, sw // 2
    # Local maximum filter via 5x5 dilation
    dil = cv2.dilate(surf, np.ones((5, 5), np.float32))
    is_max = (surf >= dil - 1e-6) & (surf >= min_score)

    ys, xs = np.where(is_max)
    peaks: List[Tuple[int, int, float]] = []
    for y, x in zip(ys, xs):
        dy, dx = int(y - cy), int(x - cx)
        if abs(dx) < min_shift and abs(dy) < min_shift:
            continue
        if abs(dx) > max_shift_x or abs(dy) > max_shift_y:
            continue
        # Keep half-plane (dy > 0 or (dy == 0 and dx > 0)) to avoid +/- duplicates
        if dy < 0 or (dy == 0 and dx <= 0):
            continue
        peaks.append((dx, dy, float(surf[y, x])))

    peaks.sort(key=lambda t: (-t[2], t[0] * t[0] + t[1] * t[1]))
    # Non-maximum suppression in shift space
    kept: List[Tuple[int, int, float]] = []
    nms_r2 = max(4, min_shift // 2) ** 2
    for dx, dy, sc in peaks:
        if all((dx - kx) ** 2 + (dy - ky) ** 2 >= nms_r2 for kx, ky, _ in kept):
            kept.append((dx, dy, sc))
        if len(kept) >= max_peaks:
            break
    return kept


def _choose_basis(
    peaks: List[Tuple[int, int, float]],
    w: int,
    h: int,
) -> Optional[Tuple[Tuple[int, int, float], Tuple[int, int, float]]]:
    """Pick two shortest linearly independent lattice basis vectors from autocorrelation peaks."""
    if len(peaks) < 2:
        return None
    # Prefer short, strong peaks
    ranked = sorted(peaks, key=lambda p: (math.hypot(p[0], p[1]) / max(0.2, p[2])))
    v1 = ranked[0]
    v1_len = math.hypot(v1[0], v1[1])
    if v1_len < 1.0:
        return None

    best_v2 = None
    best_cost = float("inf")
    for p in ranked[1:]:
        v2_len = math.hypot(p[0], p[1])
        if v2_len < 1.0:
            continue
        cross = abs(v1[0] * p[1] - v1[1] * p[0])
        sin_theta = cross / (v1_len * v2_len + 1e-6)
        if sin_theta < 0.35:  # nearly collinear
            continue
        cost = v2_len / max(0.2, p[2]) / sin_theta
        if cost < best_cost:
            best_cost = cost
            best_v2 = p

    if best_v2 is None:
        return None
    cell_area = abs(v1[0] * best_v2[1] - v1[1] * best_v2[0])
    field_area = max(1.0, float(w * h))
    # Reject if cell is too huge (> 45% of field -> likely medallion, not repeating lattice)
    if cell_area > 0.45 * field_area or cell_area < 0.002 * field_area:
        return None
    return v1, best_v2


def estimate_field_lattice(
    field_bgr: Optional[np.ndarray] = None,
    *,
    feature_map: Optional[np.ndarray] = None,
    min_score: float = 0.25,
) -> Dict[str, Any]:
    """Estimate 2D translational lattice on a rectified carpet field.

    Args:
        field_bgr: Rectified central field BGR image.
        feature_map: Optional precomputed [H, W, C] patch feature map (e.g. DINOv3).
        min_score: Minimum autocorrelation peak score to accept a lattice.

    Returns:
        Dict with `has_lattice` (bool), normalized basis vectors `v1`=(dx, dy),
        `v2`=(dx, dy) in [0, 1] field coordinates, `score`, and `reason`.
    """
    if feature_map is not None:
        feat = np.asarray(feature_map, dtype=np.float32)
        if feat.ndim == 2:
            feat = feat[:, :, None]
    elif field_bgr is not None and field_bgr.size > 0:
        feat = _to_feature_map(field_bgr)
    else:
        return {"has_lattice": False, "reason": "empty_input"}

    h, w = feat.shape[:2]
    if h < 16 or w < 16:
        return {"has_lattice": False, "reason": "too_small"}

    surf = autocorrelation_2d(feat)
    min_shift = max(6, int(round(min(w, h) * 0.06)))
    peaks = _extract_peaks(
        surf,
        min_shift=min_shift,
        max_shift_x=int(round(w * 0.65)),
        max_shift_y=int(round(h * 0.65)),
        min_score=min_score,
    )
    basis = _choose_basis(peaks, w, h)
    if basis is None:
        return {
            "has_lattice": False,
            "reason": "no_periodic_basis",
            "peaks_count": len(peaks),
            "top_score": round(peaks[0][2], 4) if peaks else 0.0,
        }

    v1, v2 = basis
    score = round(0.5 * (v1[2] + v2[2]), 4)
    return {
        "has_lattice": True,
        "v1": [round(v1[0] / w, 5), round(v1[1] / h, 5)],
        "v2": [round(v2[0] / w, 5), round(v2[1] / h, 5)],
        "v1_score": round(v1[2], 4),
        "v2_score": round(v2[2], 4),
        "score": score,
        "peaks_count": len(peaks),
    }


def generate_lattice_candidates(
    seed_box: Sequence[float],
    lattice: Dict[str, Any],
    *,
    field_box: Sequence[float] = (0.0, 0.0, 1.0, 1.0),
    margin: float = 0.02,
    max_candidates: int = 120,
) -> List[Dict[str, Any]]:
    """Generate candidate repeat boxes [x, y, w, h] at lattice nodes around `seed_box`."""
    if not lattice or not lattice.get("has_lattice"):
        return []
    sx, sy, sw, sh = [float(x) for x in seed_box]
    fx, fy, fw, fh = [float(x) for x in field_box]
    if sw <= 0 or sh <= 0 or fw <= 0 or fh <= 0:
        return []

    v1x, v1y = float(lattice["v1"][0]) * fw, float(lattice["v1"][1]) * fh
    v2x, v2y = float(lattice["v2"][0]) * fw, float(lattice["v2"][1]) * fh
    det = v1x * v2y - v1y * v2x
    if abs(det) < 1e-6:
        return []

    scx, scy = sx + sw * 0.5, sy + sh * 0.5
    max_steps = int(math.ceil(max(fw, fh) / max(1e-3, min(math.hypot(v1x, v1y), math.hypot(v2x, v2y))))) + 2
    max_steps = min(max_steps, 25)

    out: List[Dict[str, Any]] = []
    for i in range(-max_steps, max_steps + 1):
        for j in range(-max_steps, max_steps + 1):
            if i == 0 and j == 0:
                continue
            cx = scx + i * v1x + j * v2x
            cy = scy + i * v1y + j * v2y
            bx, by = cx - sw * 0.5, cy - sh * 0.5
            if bx < fx - margin * fw or by < fy - margin * fh:
                continue
            if bx + sw > fx + (1.0 + margin) * fw or by + sh > fy + (1.0 + margin) * fh:
                continue
            out.append({
                "box": [round(bx, 5), round(by, 5), round(sw, 5), round(sh, 5)],
                "ij": [i, j],
                "score": float(lattice.get("score", 0.5)),
            })
            if len(out) >= max_candidates:
                return out
    return out


def score_symmetry_with_lattice(
    proposals: Sequence[Sequence[float]],
    lattice: Dict[str, Any],
    seed_box: Sequence[float],
    *,
    field_box: Sequence[float] = (0.0, 0.0, 1.0, 1.0),
    tol_frac: float = 0.25,
) -> List[Dict[str, Any]]:
    """Score existing symmetry/repeat proposals by alignment with estimated lattice nodes."""
    nodes = generate_lattice_candidates(seed_box, lattice, field_box=field_box)
    if not nodes:
        return [{"box": list(p), "on_lattice": None, "dist": None} for p in proposals]
    node_centers = [(n["box"][0] + n["box"][2] * 0.5, n["box"][1] + n["box"][3] * 0.5) for n in nodes]
    _, _, sw, sh = [float(x) for x in seed_box]
    tol = tol_frac * max(1e-4, math.hypot(sw, sh))
    res: List[Dict[str, Any]] = []
    for p in proposals:
        px, py, pw, ph = [float(x) for x in p]
        pcx, pcy = px + pw * 0.5, py + ph * 0.5
        d = min(math.hypot(pcx - nx, pcy - ny) for nx, ny in node_centers)
        res.append({"box": [px, py, pw, ph], "on_lattice": d <= tol, "dist": round(d, 5)})
    return res
