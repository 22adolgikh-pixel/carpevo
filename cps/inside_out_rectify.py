"""Inside-Out Field-Guided Carpet Straightening (`cps/inside_out_rectify.py`).

Instead of stretching a carpet by its ragged/fringed outer corners (`mesh`), uses the
internal `field_net_v2` border curves (`left`, `right`, `top`, `bot`) to unwarp loom
waviness and residual skew so inner field borders become straight and orthogonal.

Pure `numpy` + `Pillow` (zero OpenCV/torch dependency).
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np


def _parse_passport_aspect(size_str: str, current_wh_ratio: float) -> Optional[float]:
    """Parse W/H aspect ratio from passport `size` string (e.g. '150×230 cm'), matching orientation."""
    if not size_str:
        return None
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*[xх×*]\s*(\d+(?:[.,]\d+)?)", str(size_str), re.I)
    if not m:
        return None
    a = float(m.group(1).replace(",", "."))
    b = float(m.group(2).replace(",", "."))
    if a <= 1 or b <= 1 or max(a, b) / min(a, b) > 8.0:
        return None
    lo, hi = min(a, b), max(a, b)
    return (hi / lo) if current_wh_ratio >= 1.0 else (lo / hi)


def compute_field_aspect(
    H: int,
    W: int,
    tl: float,
    tr: float,
    tt: float,
    tb: float,
    card: Optional[Dict[str, Any]] = None,
) -> Tuple[int, int, Dict[str, Any]]:
    """Compute true output `(out_H, out_W)` preserving horizontal/vertical orientation and removing fringe elongation."""
    cur_wh = W / max(1.0, float(H))
    ml, mr = tl, 1.0 - tr
    mt, mb = tt, 1.0 - tb
    side_m = 0.5 * (ml + mr)
    end_m = min(mt, mb)
    # If one end has heavy fringe/skew (>20% asymmetry), trim excess virtual height to the clean end margin
    tb_asym = abs(mt - mb) / max(0.5 * (mt + mb), 1e-6)
    out_w, out_h = W, H
    reason = "native"
    if tb_asym >= 0.20 and min(mt, mb) >= 0.03:
        excess_frac = max(0.0, (mt + mb) - 2.0 * end_m)
        if 0.02 <= excess_frac <= 0.25:
            out_h = max(64, int(round(H * (1.0 - excess_frac))))
            reason = f"fringe_trim_{excess_frac:.3f}"
    # If passport physical dimensions exist and agree in orientation, blend gently (within 35%)
    p_ratio = _parse_passport_aspect(str((card or {}).get("size") or ""), cur_wh)
    if p_ratio is not None:
        raw_ratio = out_w / max(1.0, float(out_h))
        if (p_ratio >= 1.0) == (cur_wh >= 1.0) and abs(p_ratio - raw_ratio) / raw_ratio <= 0.35:
            out_h = max(64, int(round(out_w / p_ratio)))
            reason = f"passport_{p_ratio:.3f}"
    # Hard guard: never flip landscape (W > H) into portrait (out_W < out_H) or vice versa
    if W > H and out_w <= out_h:
        out_w, out_h = W, H
        reason = "orientation_guard"
    elif H > W and out_h <= out_w:
        out_w, out_h = W, H
        reason = "orientation_guard"
    return out_h, out_w, {"reason": reason, "tb_asym": round(tb_asym, 4), "passport_ratio": round(p_ratio, 4) if p_ratio else None}


def _smooth_1d(arr: np.ndarray, passes: int = 2) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32).copy()
    if len(x) < 3:
        return x
    for _ in range(passes):
        p = np.pad(x, 1, mode="edge")
        x = 0.25 * p[:-2] + 0.50 * p[1:-1] + 0.25 * p[2:]
    return x


def straighten_by_field_curves(
    rgb: np.ndarray,
    field_pred: Dict[str, Any],
    strength: float = 0.85,
    card: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply smooth Inside-Out rail straightening using `field_net_v2` `curves` (`left`, `right`, `top`, `bot`).

    Preserves image dimensions `(H, W)` and aspect ratio while removing loom bow/wave
    along the field rails without pulling ragged outer edges or fringe.
    """
    H, W = rgb.shape[:2]
    curves = (field_pred or {}).get("curves") or {}
    fw = float(field_pred.get("w") or W)
    fh = float(field_pred.get("h") or H)
    if not curves or fw <= 0 or fh <= 0:
        return rgb.copy(), {"applied": False, "reason": "no_curves"}

    # Normalized field boundaries along 24 stations
    left_c = np.asarray(curves.get("left") or [], dtype=np.float32) / fw
    right_c = 1.0 - (np.asarray(curves.get("right") or [], dtype=np.float32) / fw)
    top_c = np.asarray(curves.get("top") or [], dtype=np.float32) / fh
    bot_c = 1.0 - (np.asarray(curves.get("bot") or [], dtype=np.float32) / fh)

    if len(left_c) < 4 or len(right_c) < 4 or len(top_c) < 4 or len(bot_c) < 4:
        return rgb.copy(), {"applied": False, "reason": "short_curves"}

    # Smooth curves so noise doesn't cause jitter
    left_s = _smooth_1d(left_c, passes=3)
    right_s = _smooth_1d(right_c, passes=3)
    top_s = _smooth_1d(top_c, passes=3)
    bot_s = _smooth_1d(bot_c, passes=3)

    # Target straight rail positions = medians of left/right/top/bot
    tl = float(np.median(left_s))
    tr = float(np.median(right_s))
    tt = float(np.median(top_s))
    tb = float(np.median(bot_s))
    if tr - tl < 0.25 or tb - tt < 0.25:
        return rgb.copy(), {"applied": False, "reason": "field_too_small"}

    # Interpolate left(y), right(y) across all H rows, and top(x), bot(x) across all W cols
    ys_norm = np.linspace(0.0, 1.0, H, dtype=np.float32)
    xs_norm = np.linspace(0.0, 1.0, W, dtype=np.float32)
    st_y = np.linspace(tt, tb, len(left_s), dtype=np.float32)
    st_x = np.linspace(tl, tr, len(top_s), dtype=np.float32)

    cur_l = np.interp(ys_norm, st_y, left_s)
    cur_r = np.interp(ys_norm, st_y, right_s)
    cur_t = np.interp(xs_norm, st_x, top_s)
    cur_b = np.interp(xs_norm, st_x, bot_s)

    # Piecewise-linear mapping per scanline:
    # 0 -> 0, tl -> cur_l(y), tr -> cur_r(y), 1 -> 1 (keeps outer edges anchored!)
    src_x = np.zeros((H, W), dtype=np.float32)
    for y in range(H):
        lx, rx = float(cur_l[y]), float(cur_r[y])
        # Blend with identity by `strength`
        lx_t = tl + strength * (lx - tl)
        rx_t = tr + strength * (rx - tr)
        xp = np.array([0.0, tl, tr, 1.0], dtype=np.float32)
        fp = np.array([0.0, lx_t, rx_t, 1.0], dtype=np.float32)
        src_x[y] = np.interp(xs_norm, xp, fp) * (W - 1)

    src_y = np.zeros((H, W), dtype=np.float32)
    for x in range(W):
        ty, by = float(cur_t[x]), float(cur_b[x])
        ty_t = tt + strength * (ty - tt)
        by_t = tb + strength * (by - tb)
        yp = np.array([0.0, tt, tb, 1.0], dtype=np.float32)
        fp = np.array([0.0, ty_t, by_t, 1.0], dtype=np.float32)
        src_y[:, x] = np.interp(ys_norm, yp, fp) * (H - 1)

    # Bilinear sampling in pure numpy
    sx = np.clip(src_x, 0.0, W - 1.001)
    sy = np.clip(src_y, 0.0, H - 1.001)
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    wx = (sx - x0)[..., None]
    wy = (sy - y0)[..., None]

    arr = rgb.astype(np.float32)
    top = arr[y0, x0] * (1.0 - wx) + arr[y0, x1] * wx
    bot = arr[y1, x0] * (1.0 - wx) + arr[y1, x1] * wx
    out = np.clip(top * (1.0 - wy) + bot * wy, 0.0, 255.0).astype(np.uint8)
    out_h, out_w, asp_meta = compute_field_aspect(H, W, tl, tr, tt, tb, card=card)
    if (out_h, out_w) != (H, W):
        from PIL import Image as _PILImage
        out = np.asarray(_PILImage.fromarray(out).resize((out_w, out_h), _PILImage.Resampling.LANCZOS), dtype=np.uint8)

    max_shift_px = float(max(np.max(np.abs(src_x - xs_norm[None, :] * (W - 1))), np.max(np.abs(src_y - ys_norm[:, None] * (H - 1)))))
    return out, {
        "applied": True,
        "max_shift_px": round(max_shift_px, 2),
        "tl_tr_tt_tb": [round(tl, 4), round(tr, 4), round(tt, 4), round(tb, 4)],
        "out_hw": [out_h, out_w],
        "aspect_meta": asp_meta,
    }
