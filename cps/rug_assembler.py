"""T-046: Сквозной поузловой сборщик ковра (`cps/rug_assembler.py`, Шаг 10).

Собирает единую поузловую матрицу всего ковра (`W_knots x H_knots`) из:
  1. Границы поля `field_box` `[x0, y0, x1, y1]` и фона поля (`field_bg_hex`).
  2. Размеченных элементов поля `field_elements` (посадка и перекраска через `cps.scheme_fit`).
  3. 4-сторонней каймы с угловыми стыками (`künc`) из схемы каймы (`border_scheme`) или раппорта.

Выходной формат `{w, h, rows, palette, palette_names}` полностью совместим с:
  - `cps/vector_export.py` (чистый `<path>` SVG + JSON)
  - `cps/wool_synth.py` (рендер ворса)
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from cps.scheme_fit import (
        _hex_to_rgb,
        _rgb_to_hex,
        fit_scheme_to_crop,
        matrix_to_rows,
        parse_scheme_matrix,
    )
except ImportError:
    from scheme_fit import (
        _hex_to_rgb,
        _rgb_to_hex,
        fit_scheme_to_crop,
        matrix_to_rows,
        parse_scheme_matrix,
    )


class PaletteRegistry:
    """Maps HEX colors to compact matrix indices (0, 1, 2, ...)."""

    def __init__(self, bg_hex: str = "#6e1f1d") -> None:
        self.colors: List[str] = [bg_hex.lower()]
        self.names: List[str] = ["фон поля"]
        self._by_hex: Dict[str, int] = {bg_hex.lower(): 0}

    def add(self, hex_color: str, name: str = "") -> int:
        h = str(hex_color or "#808080").strip().lower()
        if h in self._by_hex:
            return self._by_hex[h]
        # Merge nearly identical colors (Euclidean RGB <= 8) to keep SVG layers clean
        r0, g0, b0 = _hex_to_rgb(h)
        for existing_hex, idx in self._by_hex.items():
            r1, g1, b1 = _hex_to_rgb(existing_hex)
            if (r0 - r1) ** 2 + (g0 - g1) ** 2 + (b0 - b1) ** 2 <= 64:
                return idx
        idx = len(self.colors)
        if idx >= 35:  # limit to single-char encoding 0..9, a..z
            # Snap to nearest existing color
            best_idx = 0
            best_d = 1e9
            for existing_hex, i in self._by_hex.items():
                r1, g1, b1 = _hex_to_rgb(existing_hex)
                d = (r0 - r1) ** 2 + (g0 - g1) ** 2 + (b0 - b1) ** 2
                if d < best_d:
                    best_d = d
                    best_idx = i
            return best_idx
        self._by_hex[h] = idx
        self.colors.append(h)
        self.names.append(name or f"цвет {idx}")
        return idx


def _resize_nn(mat: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Nearest-neighbor integer matrix resize (pure numpy)."""
    sh, sw = mat.shape
    if sh == target_h and sw == target_w:
        return mat
    ys = np.clip((np.arange(target_h) * sh / max(1, target_h)).astype(np.int32), 0, sh - 1)
    xs = np.clip((np.arange(target_w) * sw / max(1, target_w)).astype(np.int32), 0, sw - 1)
    return mat[ys[:, None], xs[None, :]]


def _estimate_bg_hex(rect_rgb: Optional[np.ndarray], field_box: Sequence[float]) -> str:
    if rect_rgb is None or rect_rgb.size == 0:
        return "#6e1f1d"
    H, W = rect_rgb.shape[:2]
    x0 = max(0, min(W - 1, int(round(field_box[0] * W))))
    y0 = max(0, min(H - 1, int(round(field_box[1] * H))))
    x1 = max(x0 + 1, min(W, int(round(field_box[2] * W))))
    y1 = max(y0 + 1, min(H, int(round(field_box[3] * H))))
    fld = rect_rgb[y0:y1, x0:x1]
    if fld.size == 0:
        return "#6e1f1d"
    med = np.median(fld.reshape(-1, 3), axis=0)
    return _rgb_to_hex(med)


def _paint_border_4sided(
    canvas: np.ndarray,
    reg: PaletteRegistry,
    border_scheme: Dict[str, Any],
    bw_x: int,
    bw_y: int,
    border_bg_hex: Optional[str] = None,
) -> None:
    """Tile a border rapport scheme along all 4 sides with mitered/rotated corners (künc)."""
    H, W = canvas.shape
    bw_x = min(int(bw_x), W // 2)
    bw_y = min(int(bw_y), H // 2)
    if bw_x <= 0 or bw_y <= 0:
        return
    b_mat = parse_scheme_matrix(border_scheme)
    b_pal = list(border_scheme.get("palette") or ["#223656", "#efe6d2"])
    # Map border palette indices to global registry
    idx_map: Dict[int, int] = {}
    for c in range(len(b_pal)):
        hx = border_bg_hex if (c == 0 and border_bg_hex) else b_pal[c]
        idx_map[c] = reg.add(hx, f"кайма {c}")

    # Remap b_mat to global indices
    g_bmat = np.zeros_like(b_mat)
    for c, g_idx in idx_map.items():
        g_bmat[b_mat == c] = g_idx

    sh, sw = g_bmat.shape
    # Согласуем высоту плитки точно с толщиной полосы bw_y (включая 2-3 клетки)
    unit_h = max(1, bw_y)
    unit_w = max(1, int(round(sw * (unit_h / max(1, sh)))))
    unit_top = _resize_nn(g_bmat, unit_w, unit_h)

    # Top & Bottom strips
    for x in range(bw_x, W - bw_x, unit_w):
        take = min(unit_w, (W - bw_x) - x)
        canvas[0:bw_y, x:x + take] = unit_top[:, :take]
        canvas[H - bw_y:H, x:x + take] = np.flipud(unit_top)[:, :take]

    # Left & Right strips (rotated 90 deg)
    unit_left = np.rot90(unit_top, k=1)  # shape: (unit_w, unit_h) -> height=unit_w, width=unit_h
    lh, lw = unit_left.shape
    if lw != bw_x:
        unit_left = _resize_nn(unit_left, bw_x, lh)
    for y in range(bw_y, H - bw_y, lh):
        take = min(lh, (H - bw_y) - y)
        canvas[y:y + take, 0:bw_x] = unit_left[:take, :]
        canvas[y:y + take, W - bw_x:W] = np.fliplr(unit_left)[:take, :]

    # 4 corners (künc): square crop of border unit
    corner = _resize_nn(g_bmat, bw_x, bw_y)
    canvas[0:bw_y, 0:bw_x] = corner
    canvas[0:bw_y, W - bw_x:W] = np.fliplr(corner)
    canvas[H - bw_y:H, 0:bw_x] = np.flipud(corner)
    canvas[H - bw_y:H, W - bw_x:W] = np.flipud(np.fliplr(corner))


def assemble_rug(
    w_knots: int,
    h_knots: int,
    field_box: Sequence[float] = (0.15, 0.15, 0.85, 0.85),
    field_elements: Optional[List[Dict[str, Any]]] = None,
    border_scheme: Optional[Dict[str, Any]] = None,
    rect_rgb: Optional[np.ndarray] = None,
    field_bg_hex: Optional[str] = None,
    border_bg_hex: Optional[str] = None,
    rug_id: str = "assembled_rug",
) -> Dict[str, Any]:
    """Assemble a full knot-by-knot rug matrix (`rows` + `palette`).

    Each item in `field_elements` should have:
      - `box`: `[x, y, w, h]` normalized (0..1) on the rectified carpet
      - `scheme`: scheme dict (`w`, `h`, `rows`, `palette`, ...)
      - optional `fit`: bool (default True if `rect_rgb` is provided)
    """
    W = max(16, int(w_knots))
    H = max(16, int(h_knots))
    bg_hex = field_bg_hex or _estimate_bg_hex(rect_rgb, field_box)
    reg = PaletteRegistry(bg_hex=bg_hex)
    canvas = np.zeros((H, W), dtype=np.int32)

    # 1. Paint 4-sided border if border_scheme is provided
    fx0, fy0, fx1, fy1 = [float(v) for v in field_box]
    if border_scheme is not None:
        bw_x = max(2, int(round(min(fx0, 1.0 - fx1) * W)))
        bw_y = max(2, int(round(min(fy0, 1.0 - fy1) * H)))
        _paint_border_4sided(canvas, reg, border_scheme, bw_x=bw_x, bw_y=bw_y, border_bg_hex=border_bg_hex)

    # 2. Place and recolor field elements
    placed = 0
    fit_logs: List[Dict[str, Any]] = []
    for el in (field_elements or []):
        box = el.get("box")
        sch = el.get("scheme")
        if not box or len(box) != 4 or not sch:
            continue
        bx, by, bw, bh = [float(v) for v in box]
        kx0 = max(0, min(W - 1, int(round(bx * W))))
        ky0 = max(0, min(H - 1, int(round(by * H))))
        kw = max(2, min(W - kx0, int(round(bw * W))))
        kh = max(2, min(H - ky0, int(round(bh * H))))

        use_scheme = sch
        if rect_rgb is not None and el.get("fit", True):
            ih, iw = rect_rgb.shape[:2]
            px0 = max(0, min(iw - 1, int(round(bx * iw))))
            py0 = max(0, min(ih - 1, int(round(by * ih))))
            px1 = max(px0 + 2, min(iw, int(round((bx + bw) * iw))))
            py1 = max(py0 + 2, min(ih, int(round((by + bh) * ih))))
            crop = rect_rgb[py0:py1, px0:px1]
            if crop.size > 0:
                fit_res = fit_scheme_to_crop(crop, sch, split_regions=True)
                use_scheme = fit_res["fitted_scheme"]
                fit_logs.append({
                    "scheme_id": sch.get("id"),
                    "orientation": fit_res["orientation"],
                    "fit_score": fit_res["fit_score"],
                })

        s_mat = parse_scheme_matrix(use_scheme)
        s_pal = list(use_scheme.get("palette") or ["#ffffff", "#1a1a1a"])
        s_mat_rs = _resize_nn(s_mat, kw, kh)

        # Paste non-background pixels (c > 0) onto canvas
        for c in range(1, len(s_pal)):
            mask = s_mat_rs == c
            if not np.any(mask):
                continue
            g_idx = reg.add(s_pal[c], f"узор {c}")
            sub = canvas[ky0:ky0 + kh, kx0:kx0 + kw]
            sub[mask] = g_idx
        placed += 1

    return {
        "id": rug_id,
        "w": W,
        "h": H,
        "rows": matrix_to_rows(canvas),
        "palette": reg.colors,
        "palette_names": reg.names,
        "placed_elements": placed,
        "fit_logs": fit_logs,
    }
