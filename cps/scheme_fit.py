"""T-045: Посадка и перекраска схем на сетку ковра (`cps/scheme_fit.py`, Шаг 8).

Находит для пары `(фрагмент ковра, схема)`:
  1. Лучшую ориентацию из 8 вариантов D4 (0/90/180/270° ± зеркало).
  2. Точный сдвиг `(dx, dy)` на сетке узлов (нормализованная кросс-корреляция).
  3. Реальную палитру ковра для каждого слоя схемы (фон, обводка, тела)
     с привязкой к ближайшим цветам `cps/dyes.json` и точным медианным HEX.

Возвращает готовую перекрашенную матрицу `rows` + `palette`, совместимую с
`cps/vector_export.py` и `cps/wool_synth.py`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

CPS_DIR = Path(__file__).resolve().parent
DYES_PATH = CPS_DIR / "dyes.json"


def _hex_to_rgb(h: str) -> Tuple[int, int, int]:
    s = str(h or "#000000").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return (0, 0, 0)
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return (0, 0, 0)


def _rgb_to_hex(rgb: Sequence[float]) -> str:
    r, g, b = [int(np.clip(round(v), 0, 255)) for v in rgb[:3]]
    return f"#{r:02x}{g:02x}{b:02x}"


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Approximate sRGB [0..255] -> CIE Lab (vectorized numpy)."""
    x = np.asarray(rgb, dtype=np.float32) / 255.0
    mask = x > 0.04045
    lin = np.where(mask, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float32)
    xyz = lin @ M.T
    xyz = xyz / np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    eps = 0.008856
    kappa = 903.3
    f = np.where(xyz > eps, np.cbrt(np.maximum(xyz, 0.0)), (kappa * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def load_dyes() -> List[Dict[str, Any]]:
    if not DYES_PATH.exists():
        return []
    data = json.loads(DYES_PATH.read_text(encoding="utf-8"))
    return list(data.get("dyes") or [])


def nearest_dye(rgb: Sequence[float], dyes: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    dyes = dyes if dyes is not None else load_dyes()
    if not dyes:
        return {"id": "custom", "az": "xüsusi", "ru": "пользовательский", "hex": _rgb_to_hex(rgb)}
    lab_q = _rgb_to_lab(np.array(rgb[:3], dtype=np.float32))
    best = dyes[0]
    best_d = 1e9
    for d in dyes:
        drgb = np.array(_hex_to_rgb(d["hex"]), dtype=np.float32)
        dist = float(np.linalg.norm(_rgb_to_lab(drgb) - lab_q))
        if dist < best_d:
            best_d = dist
            best = d
    return dict(best)


def parse_scheme_matrix(scheme: Dict[str, Any]) -> np.ndarray:
    """Parse scheme `rows` into 2D int32 matrix (0=bg, 1..K=layers)."""
    rows = scheme.get("rows") or []
    if not rows:
        w = int(scheme.get("w") or 1)
        h = int(scheme.get("h") or 1)
        return np.zeros((h, w), dtype=np.int32)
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


def matrix_to_rows(mat: np.ndarray) -> List[str]:
    out = []
    for y in range(mat.shape[0]):
        chars = []
        for x in range(mat.shape[1]):
            v = int(mat[y, x])
            if v <= 0:
                chars.append(".")
            elif v < 10:
                chars.append(str(v))
            else:
                chars.append(chr(ord("a") + v - 10))
        out.append("".join(chars))
    return out


def _apply_d4(mat: np.ndarray, rot_k: int, flip_h: bool) -> np.ndarray:
    m = np.rot90(mat, k=rot_k)
    if flip_h:
        m = np.fliplr(m)
    return np.ascontiguousarray(m)


def _crop_salience_map(crop_rgb: np.ndarray, target_w: int, target_h: int) -> Tuple[np.ndarray, np.ndarray]:
    """Resize crop to `(target_w, target_h)` and compute Lab distance from border/median background."""
    pil = Image.fromarray(np.asarray(crop_rgb, dtype=np.uint8)).resize((target_w, target_h), Image.Resampling.BOX)
    rgb = np.asarray(pil, dtype=np.float32)
    lab = _rgb_to_lab(rgb)
    # Estimate background colour from outer 1-2px ring (or median if small)
    if target_w >= 6 and target_h >= 6:
        ring = np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]], axis=0)
        bg_lab = np.median(ring, axis=0)
    else:
        bg_lab = np.median(lab.reshape(-1, 3), axis=0)
    sal = np.linalg.norm(lab - bg_lab[None, None, :], axis=-1)
    return rgb, sal


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a.astype(np.float32) - float(a.mean())
    b0 = b.astype(np.float32) - float(b.mean())
    denom = float(np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0)))
    if denom < 1e-6:
        return 0.0
    return float(np.sum(a0 * b0) / denom)


def _best_shift_ncc(fg_mask: np.ndarray, sal: np.ndarray, max_shift: int = 2) -> Tuple[int, int, float]:
    """Find integer shift `(dx, dy)` maximizing NCC between scheme foreground and crop salience."""
    h, w = fg_mask.shape
    best_score = -1e9
    best_dx, best_dy = 0, 0
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            y0_m = max(0, -dy)
            y1_m = min(h, h - dy)
            x0_m = max(0, -dx)
            x1_m = min(w, w - dx)
            y0_s = max(0, dy)
            y1_s = min(h, h + dy)
            x0_s = max(0, dx)
            x1_s = min(w, w + dx)
            if y1_m - y0_m < 4 or x1_m - x0_m < 4:
                continue
            sc = _ncc(fg_mask[y0_m:y1_m, x0_m:x1_m], sal[y0_s:y1_s, x0_s:x1_s])
            # Slight preference for zero shift on ties
            sc_pen = sc - 0.002 * (abs(dx) + abs(dy))
            if sc_pen > best_score:
                best_score = sc_pen
                best_dx, best_dy = dx, dy
    return best_dx, best_dy, float(best_score)


def fit_scheme_to_crop(
    crop_rgb: np.ndarray,
    scheme: Dict[str, Any],
    allow_mirror: bool = True,
    max_shift: int = 2,
    dyes: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Fit a scheme onto a carpet crop: find D4 orientation, knot shift, and recolor palette."""
    mat0 = parse_scheme_matrix(scheme)
    dyes = dyes if dyes is not None else load_dyes()
    orig_palette = list(scheme.get("palette") or ["#ffffff", "#1a1a1a"])
    palette_names = list(scheme.get("palette_names") or [])

    flips = [False, True] if allow_mirror else [False]
    best: Optional[Dict[str, Any]] = None

    for flip_h in flips:
        for rot_k in range(4):
            m = _apply_d4(mat0, rot_k, flip_h)
            mh, mw = m.shape
            # Weight outline slightly less than body or uniform foreground mask
            fg = (m > 0).astype(np.float32)
            rgb_fit, sal = _crop_salience_map(crop_rgb, mw, mh)
            # Limit shift for tiny schemes
            ms = min(max_shift, max(1, min(mw, mh) // 8))
            dx, dy, score = _best_shift_ncc(fg, sal, max_shift=ms)
            if best is None or score > best["score"]:
                best = {
                    "rot_k": rot_k,
                    "rot_deg": (rot_k * 90) % 360,
                    "flip_h": flip_h,
                    "dx": dx,
                    "dy": dy,
                    "score": score,
                    "mat": m,
                    "rgb_fit": rgb_fit,
                }

    assert best is not None
    mat = best["mat"]
    rgb_fit = best["rgb_fit"]
    dx, dy = best["dx"], best["dy"]
    mh, mw = mat.shape

    # Shift rgb_fit by (-dx, -dy) to align with mat coordinates
    aligned_rgb = np.roll(rgb_fit, shift=(-dy, -dx), axis=(0, 1))

    # Extract median color per layer index
    max_idx = max(int(mat.max()), len(orig_palette) - 1)
    recolored_palette: List[str] = []
    palette_map: List[Dict[str, Any]] = []

    for c in range(max_idx + 1):
        mask = mat == c
        n_px = int(mask.sum())
        orig_hex = orig_palette[c] if c < len(orig_palette) else "#808080"
        layer_name = palette_names[c] if c < len(palette_names) else ("фон" if c == 0 else f"слой {c}")
        if n_px >= 3:
            pts = aligned_rgb[mask]
            # Robust median color
            med_rgb = np.median(pts, axis=0)
            new_hex = _rgb_to_hex(med_rgb)
            dye = nearest_dye(med_rgb, dyes=dyes)
        else:
            new_hex = orig_hex
            dye = nearest_dye(_hex_to_rgb(orig_hex), dyes=dyes)

        recolored_palette.append(new_hex)
        palette_map.append({
            "index": c,
            "layer": layer_name,
            "pixels": n_px,
            "orig_hex": orig_hex,
            "fitted_hex": new_hex,
            "dye_id": dye["id"],
            "dye_az": dye["az"],
            "dye_ru": dye["ru"],
        })

    fitted_scheme = {
        "id": scheme.get("id"),
        "name": scheme.get("name"),
        "name_az": scheme.get("name_az"),
        "w": int(mw),
        "h": int(mh),
        "rows": matrix_to_rows(mat),
        "palette": recolored_palette,
        "palette_names": palette_names,
    }

    return {
        "scheme_id": scheme.get("id"),
        "orientation": {"rot_deg": best["rot_deg"], "flip_h": best["flip_h"]},
        "shift": {"dx": dx, "dy": dy},
        "fit_score": round(best["score"], 4),
        "palette_map": palette_map,
        "fitted_scheme": fitted_scheme,
    }
