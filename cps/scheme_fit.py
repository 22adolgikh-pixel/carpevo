"""T-045 / v2: Посадка, доводка рамки и перекраска схем на сетку ковра (`cps/scheme_fit.py`).

v2 (подтверждено A/B-замером на Золотом пуле `eval_out/gold_scheme_fit_v2_report.md`):
  1. Многослойная посадка по критерию однородности цвета в CIE Lab (Lab ANOVA R² + совпадение границ слоёв),
     полностью инвариантная к перекраске и инверсии цветов (вместо бинарного NCC).
  2. Подбор ориентации D4 (0/90/180/270° ± зеркало) с защитой пропорций от ложных 90°-поворотов,
     подбор масштаба `(sx, sy)` и сдвига `(dx, dy)` в узлах.
  3. Извлечение палитры по внутреннему ядру слоёв (эрозия 3×3) + контрастная выборка для тонких
     1-узловых обводок + привязка к глобальной палитре ковра с защитой смежных слоёв от слипания.
  4. `refine_box_with_scheme()` — поузловая доводка грубой рамки (`xfind`/ручной) после подтверждения узора.

Pure `numpy` + `Pillow` (без зависимости от OpenCV/torch).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter

CPS_DIR = Path(__file__).resolve().parent
DYES_PATH = CPS_DIR / "dyes.json"
CALIB_PATH = CPS_DIR / "models" / "schemefit_calib_v1.json"

DEFAULT_CALIB: Dict[str, float] = {
    "merge_de": 18.0,
    "thin_pct": 65.0,
    "outline_dark_bias": 0.0,
    "palette_adj_penalty": 18.0,
    "palette_snap_max_de": 28.0,
    "palette_min_de": 14.0,
}
_CALIB_CACHE: Dict[str, Any] = {"path": None, "mtime": None, "params": None}


def load_calibration(calib_path: Optional[Path] = None, force_reload: bool = False) -> Dict[str, float]:
    """Load calibrated SchemeFit parameters from `schemefit_calib_v1.json` with safe defaults."""
    p = Path(calib_path) if calib_path is not None else CALIB_PATH
    if not p.exists():
        return dict(DEFAULT_CALIB)
    try:
        mt = p.stat().st_mtime
        if not force_reload and _CALIB_CACHE["path"] == str(p) and _CALIB_CACHE["mtime"] == mt and _CALIB_CACHE["params"] is not None:
            return dict(_CALIB_CACHE["params"])
        raw = json.loads(p.read_text(encoding="utf-8"))
        src = raw.get("params") if isinstance(raw.get("params"), dict) else raw
        merged = dict(DEFAULT_CALIB)
        for k, dv in DEFAULT_CALIB.items():
            if k in src and src[k] is not None:
                merged[k] = float(src[k])
        _CALIB_CACHE.update(path=str(p), mtime=mt, params=merged)
        return dict(merged)
    except Exception:
        return dict(DEFAULT_CALIB)


def delta_e_2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Vectorized CIEDE2000 color difference (Sharma et al., 2005) over `Lab[..., 3]` arrays."""
    a1 = np.asarray(lab1, dtype=np.float64)
    a2 = np.asarray(lab2, dtype=np.float64)
    L1, a_1, b_1 = a1[..., 0], a1[..., 1], a1[..., 2]
    L2, a_2, b_2 = a2[..., 0], a2[..., 1], a2[..., 2]

    C1 = np.hypot(a_1, b_1)
    C2 = np.hypot(a_2, b_2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7 + 1e-18)))

    a1p = (1.0 + G) * a_1
    a2p = (1.0 + G) * a_2
    C1p = np.hypot(a1p, b_1)
    C2p = np.hypot(a2p, b_2)

    h1p = np.degrees(np.arctan2(b_1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b_2, a2p)) % 360.0

    dLp = L2 - L1
    dCp = C2p - C1p

    c_prod = C1p * C2p
    dh_diff = h2p - h1p
    dhp = np.where(
        c_prod == 0.0,
        0.0,
        np.where(np.abs(dh_diff) <= 180.0, dh_diff, np.where(dh_diff > 180.0, dh_diff - 360.0, dh_diff + 360.0)),
    )
    dHp = 2.0 * np.sqrt(np.maximum(0.0, c_prod)) * np.sin(np.radians(dhp / 2.0))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1p + C2p)

    h_sum = h1p + h2p
    h_bar_p = np.where(
        c_prod == 0.0,
        h_sum,
        np.where(
            np.abs(h1p - h2p) <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p ** 7
    RC = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0 ** 7 + 1e-18))

    L_term = (L_bar_p - 50.0) ** 2
    SL = 1.0 + (0.015 * L_term) / np.sqrt(20.0 + L_term)
    SC = 1.0 + 0.045 * C_bar_p
    SH = 1.0 + 0.015 * C_bar_p * T
    RT = -np.sin(np.radians(2.0 * d_theta)) * RC

    return np.sqrt(
        np.maximum(
            0.0,
            (dLp / SL) ** 2
            + (dCp / SC) ** 2
            + (dHp / SH) ** 2
            + RT * (dCp / SC) * (dHp / SH),
        )
    )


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
    r, g, b = [int(np.clip(round(float(v)), 0, 255)) for v in rgb[:3]]
    return f"#{r:02x}{g:02x}{b:02x}"


def _build_srgb_lut() -> np.ndarray:
    x = np.arange(256, dtype=np.float64) / 255.0
    lin = np.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    return lin.astype(np.float32)


_SRGB_LUT_F32 = _build_srgb_lut()
_LAB_EPS = np.float32(0.008856)
_LAB_KAPPA_SCALE = np.float32(903.3 / 116.0)
_LAB_OFFSET = np.float32(16.0 / 116.0)
_DYE_LAB_CACHE: Dict[Tuple[str, ...], np.ndarray] = {}
_ROW_CHARS = "0123456789abcdefghijklmnopqrstuvwxyz"


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB [0..255] -> CIE Lab (fast vectorized float32 numpy, LUT for uint8)."""
    arr = np.asarray(rgb)
    if arr.dtype == np.uint8:
        lin = _SRGB_LUT_F32[arr]
    else:
        x = np.clip(arr.astype(np.float32, copy=False), 0.0, 255.0) * np.float32(1.0 / 255.0)
        lin = np.where(x > np.float32(0.04045), ((x + np.float32(0.055)) * np.float32(1.0 / 1.055)) ** np.float32(2.4), x * np.float32(1.0 / 12.92))
    r = lin[..., 0]
    g = lin[..., 1]
    b = lin[..., 2]
    X = (np.float32(0.4124564 / 0.95047) * r + np.float32(0.3575761 / 0.95047) * g + np.float32(0.1804375 / 0.95047) * b)
    Y = (np.float32(0.2126729) * r + np.float32(0.7151522) * g + np.float32(0.0721750) * b)
    Z = (np.float32(0.0193339 / 1.08883) * r + np.float32(0.1191920 / 1.08883) * g + np.float32(0.9503041 / 1.08883) * b)
    fx = np.where(X > _LAB_EPS, np.cbrt(np.maximum(X, np.float32(0.0))), _LAB_KAPPA_SCALE * X + _LAB_OFFSET)
    fy = np.where(Y > _LAB_EPS, np.cbrt(np.maximum(Y, np.float32(0.0))), _LAB_KAPPA_SCALE * Y + _LAB_OFFSET)
    fz = np.where(Z > _LAB_EPS, np.cbrt(np.maximum(Z, np.float32(0.0))), _LAB_KAPPA_SCALE * Z + _LAB_OFFSET)
    out = np.empty(arr.shape, dtype=np.float32)
    out[..., 0] = np.float32(116.0) * fy - np.float32(16.0)
    out[..., 1] = np.float32(500.0) * (fx - fy)
    out[..., 2] = np.float32(200.0) * (fy - fz)
    return out


def _get_dye_labs(dyes: List[Dict[str, Any]]) -> np.ndarray:
    key = tuple(str(d.get("hex") or "") for d in dyes)
    cached = _DYE_LAB_CACHE.get(key)
    if cached is not None:
        return cached
    rgbs = np.array([_hex_to_rgb(hx) for hx in key], dtype=np.uint8)
    labs = _rgb_to_lab(rgbs)
    if len(_DYE_LAB_CACHE) > 16:
        _DYE_LAB_CACHE.clear()
    _DYE_LAB_CACHE[key] = labs
    return labs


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
    dye_labs = _get_dye_labs(dyes)
    diff = dye_labs - lab_q[None, :]
    d2 = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1] + diff[:, 2] * diff[:, 2]
    return dict(dyes[int(np.argmin(d2))])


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
    lut = _ROW_CHARS
    n_lut = len(lut)
    out = []
    for row in mat.tolist():
        out.append("".join("." if v <= 0 else (lut[v] if v < n_lut else chr(ord("a") + v - 10)) for v in row))
    return out


def _apply_d4(mat: np.ndarray, rot_k: int, flip_h: bool) -> np.ndarray:
    m = np.rot90(mat, k=rot_k)
    if flip_h:
        m = np.fliplr(m)
    return np.ascontiguousarray(m)


def _invert_d4(arr: np.ndarray, rot_k: int, flip_h: bool) -> np.ndarray:
    """Inverse of `_apply_d4(arr, rot_k, flip_h)`."""
    m = np.fliplr(arr) if flip_h else arr
    if rot_k % 4 != 0:
        m = np.rot90(m, k=(-rot_k) % 4)
    return np.ascontiguousarray(m)


def _erode_3x3(mask_bool: np.ndarray) -> np.ndarray:
    if mask_bool.shape[0] < 3 or mask_bool.shape[1] < 3:
        return np.zeros_like(mask_bool, dtype=bool)
    p = np.pad(mask_bool, 1, mode="constant", constant_values=False)
    return (
        p[:-2, :-2] & p[:-2, 1:-1] & p[:-2, 2:]
        & p[1:-1, :-2] & p[1:-1, 1:-1] & p[1:-1, 2:]
        & p[2:, :-2] & p[2:, 1:-1] & p[2:, 2:]
    )


def _split_connected_regions(mat: np.ndarray, outline_idx: int = 1, min_region_px: int = 4) -> Tuple[np.ndarray, Dict[int, int]]:
    """Split disconnected pockets of background/fill layers into independent region IDs.

    Many Kerimov Vol. I schemes have only 3 indices (0=bg, 1=outline, 2=fill).
    Without splitting, every separate inner diamond, petal, or ring is forced to share one color.
    - Outer layer-0 pixels connected to the matrix border stay region 0 (true background).
    - Outline layer (`outline_idx`) stays a single unified region (`1`).
    - Disconnected interior pockets of layer 0 and all disconnected blobs of fill layers (>=2)
      with area >= `min_region_px` get distinct sub-region IDs, while tiny specks merge back
      into their parent layer ID.
    Returns `(region_mat, parent_layer_map)`.
    """
    h, w = mat.shape
    reg = np.full((h, w), -1, dtype=np.int32)
    parent: Dict[int, int] = {0: 0}
    if int((mat == outline_idx).sum()) > 0:
        reg[mat == outline_idx] = outline_idx
        parent[outline_idx] = outline_idx
    next_id = max(int(mat.max()) + 1, 3)

    # Label each layer's 4-connected components via fast BFS
    for c in sorted(int(v) for v in np.unique(mat)):
        if c == outline_idx:
            continue
        ys, xs = np.nonzero(mat == c)
        for sy, sx in zip(ys.tolist(), xs.tolist()):
            if reg[sy, sx] != -1:
                continue
            comp: List[Tuple[int, int]] = [(sy, sx)]
            reg[sy, sx] = -2  # visited temp
            touches_border = sy == 0 or sy == h - 1 or sx == 0 or sx == w - 1
            head = 0
            while head < len(comp):
                cy, cx = comp[head]
                head += 1
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and mat[ny, nx] == c and reg[ny, nx] == -1:
                        reg[ny, nx] = -2
                        if ny == 0 or ny == h - 1 or nx == 0 or nx == w - 1:
                            touches_border = True
                        comp.append((ny, nx))

            if c == 0 and touches_border:
                rid = 0
            elif len(comp) < min_region_px:
                rid = c
                parent.setdefault(rid, c)
            else:
                rid = next_id
                next_id += 1
                parent[rid] = c
            for py, px in comp:
                reg[py, px] = rid

    # Fallback if any pixel left -1
    reg = np.where(reg < 0, mat, reg)
    for c in range(int(mat.max()) + 1):
        parent.setdefault(c, c)
    return reg, parent


def _merge_symmetric_regions(
    reg: np.ndarray,
    parent: Dict[int, int],
    aligned_lab: Optional[np.ndarray] = None,
    max_lab_de: float = 18.0,
) -> Tuple[np.ndarray, Dict[int, int]]:
    """Group mirror-symmetric sub-regions (left-right, top-bottom, 180-deg) into shared orbit IDs.

    Reduces single-petal noise while keeping concentric rings (center vs inner petals vs outer hooks) distinct.
    """
    h, w = reg.shape
    ids = [int(v) for v in np.unique(reg) if int(v) >= 3]
    if len(ids) < 2:
        return reg, parent
    info: Dict[int, Tuple[int, float, float, int, Optional[np.ndarray]]] = {}
    for rid in ids:
        ys, xs = np.nonzero(reg == rid)
        if len(ys) == 0:
            continue
        med_lab = np.median(aligned_lab[reg == rid], axis=0) if aligned_lab is not None else None
        info[rid] = (parent.get(rid, rid), float(ys.mean()), float(xs.mean()), int(len(ys)), med_lab)

    uf = {rid: rid for rid in ids}

    def find(x: int) -> int:
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            lo, hi = min(ra, rb), max(ra, rb)
            uf[hi] = lo

    tol_y = max(2.0, 0.08 * h)
    tol_x = max(2.0, 0.08 * w)
    for i, a in enumerate(ids):
        pa, ya, xa, na, la = info[a]
        for b in ids[i + 1 :]:
            pb, yb, xb, nb, lb = info[b]
            if pa != pb:
                continue
            if abs(na - nb) / max(na, nb, 1) > 0.25:
                continue
            if la is not None and lb is not None and float(np.linalg.norm(la - lb)) > max_lab_de:
                continue
            # Check L-R mirror, T-B mirror, or 180-deg central symmetry
            lr = abs(ya - yb) <= tol_y and abs((xa + xb) - (w - 1.0)) <= tol_x
            tb = abs(xa - xb) <= tol_x and abs((ya + yb) - (h - 1.0)) <= tol_y
            c180 = abs((xa + xb) - (w - 1.0)) <= tol_x and abs((ya + yb) - (h - 1.0)) <= tol_y
            if lr or tb or c180:
                union(a, b)

    out = reg.copy()
    new_parent: Dict[int, int] = dict(parent)
    for rid in ids:
        root = find(rid)
        if root != rid:
            out[reg == rid] = root
            new_parent[root] = parent.get(root, parent.get(rid, root))
    return out, new_parent


def _layer_adjacency(mat: np.ndarray) -> Dict[Tuple[int, int], int]:
    adj: Dict[Tuple[int, int], int] = {}
    for a, b in ((mat[:, :-1], mat[:, 1:]), (mat[:-1, :], mat[1:, :])):
        diff = a != b
        if not np.any(diff):
            continue
        for u, v in zip(a[diff].tolist(), b[diff].tolist()):
            k = (min(u, v), max(u, v))
            adj[k] = adj.get(k, 0) + 1
    return adj


def _lab_anova_r2(mat: np.ndarray, lab: np.ndarray) -> float:
    """Multilayer color homogeneity R² in CIE Lab (vectorized bincount, invariant to color swaps/inversion)."""
    flat_m = mat.reshape(-1)
    flat_l = lab.reshape(-1, 3)
    min_c = int(flat_m.min())
    idx = flat_m - min_c if min_c != 0 else flat_m
    n_cls = int(idx.max()) + 1
    return _lab_anova_r2_fast(idx, n_cls, flat_l)


def _lab_anova_r2_fast(
    flat_m: np.ndarray,
    n_cls: int,
    flat_l: np.ndarray,
    inv_c: Optional[np.ndarray] = None,
) -> float:
    """Zero-loop Lab ANOVA R² via exact identity R² = SS_between / SS_tot using bincount."""
    n = flat_l.shape[0]
    if n <= 1:
        return 0.0
    if inv_c is None:
        counts = np.bincount(flat_m, minlength=n_cls)
        nz = counts > 0
        inv_c = np.zeros(n_cls, dtype=np.float64)
        inv_c[nz] = 1.0 / counts[nz]
    s0 = np.bincount(flat_m, weights=flat_l[:, 0], minlength=n_cls)
    s1 = np.bincount(flat_m, weights=flat_l[:, 1], minlength=n_cls)
    s2 = np.bincount(flat_m, weights=flat_l[:, 2], minlength=n_cls)
    st0 = float(s0.sum())
    st1 = float(s1.sum())
    st2 = float(s2.sum())
    tcorr = (st0 * st0 + st1 * st1 + st2 * st2) / n
    ss_tot = float(np.einsum("ij,ij->", flat_l, flat_l)) - tcorr
    if ss_tot < 1e-6:
        return 0.0
    ss_between = float(np.sum((s0 * s0 + s1 * s1 + s2 * s2) * inv_c)) - tcorr
    return float(max(0.0, min(1.0, ss_between / ss_tot)))


def _prepare_scheme_edge(mat: np.ndarray) -> Optional[np.ndarray]:
    """Precompute zero-mean unit-norm scheme edge map for fast Pearson correlation."""
    se_x = (mat[:, 1:] != mat[:, :-1]).astype(np.float32)
    se_y = (mat[1:, :] != mat[:-1, :]).astype(np.float32)
    se = np.zeros(mat.shape, dtype=np.float32)
    se[:, :-1] += se_x
    se[:, 1:] += se_x
    se[:-1, :] += se_y
    se[1:, :] += se_y
    a = se - se.mean()
    nrm = float(np.sqrt(np.einsum("ij,ij->", a, a)))
    if nrm < 1e-6:
        return None
    return (a / np.float32(nrm)).astype(np.float32)


def _crop_edge_map(lab: np.ndarray) -> np.ndarray:
    dx = lab[:, 1:] - lab[:, :-1]
    dy = lab[1:, :] - lab[:-1, :]
    gx = np.sqrt(dx[..., 0] * dx[..., 0] + dx[..., 1] * dx[..., 1] + dx[..., 2] * dx[..., 2])
    gy = np.sqrt(dy[..., 0] * dy[..., 0] + dy[..., 1] * dy[..., 1] + dy[..., 2] * dy[..., 2])
    ce = np.zeros(lab.shape[:2], dtype=np.float32)
    ce[:, :-1] += gx
    ce[:, 1:] += gx
    ce[:-1, :] += gy
    ce[1:, :] += gy
    return ce


def _edge_alignment_from_ce(a_unit: Optional[np.ndarray], ce: np.ndarray) -> float:
    if a_unit is None:
        return 0.0
    s_ce = float(ce.sum())
    ss_ce = float(np.einsum("ij,ij->", ce, ce)) - (s_ce * s_ce) / ce.size
    if ss_ce <= 1e-12:
        return 0.0
    return float(np.einsum("ij,ij->", a_unit, ce) / math.sqrt(ss_ce))


def _edge_alignment(mat: np.ndarray, lab: np.ndarray) -> float:
    """Normalized correlation between scheme layer transitions and crop Lab gradient magnitude."""
    a_unit = _prepare_scheme_edge(mat)
    if a_unit is None:
        return 0.0
    return _edge_alignment_from_ce(a_unit, _crop_edge_map(lab))


def _prepare_sample_src(crop_rgb: np.ndarray, mw: int, mh: int, blur_min_ratio: float = 5.0) -> np.ndarray:
    """Pre-blur crop once per `(mw, mh)` shape to avoid repeated PIL GaussianBlur in grid search."""
    ch, cw = crop_rgb.shape[:2]
    ratio = min(cw / max(mw, 1), ch / max(mh, 1))
    if ratio >= blur_min_ratio:
        radius = min(1.5, ratio * 0.18) if blur_min_ratio >= 4.0 else min(2.0, ratio * 0.32)
        return np.asarray(
            Image.fromarray(np.asarray(crop_rgb, dtype=np.uint8)).filter(
                ImageFilter.GaussianBlur(radius=radius)
            ),
            dtype=np.float32,
        )
    return np.asarray(crop_rgb, dtype=np.float32)


def _sample_from_src(
    src: np.ndarray,
    mw: int,
    mh: int,
    sx: float,
    sy: float,
    dx: float,
    dy: float,
) -> np.ndarray:
    """Exact separable bilinear sampling (mathematically identical to 2D bilinear, ~3.4x faster)."""
    ch, cw = src.shape[:2]
    step_x = np.float32(cw / (mw * sx))
    step_y = np.float32(ch / (mh * sy))
    xs = (np.arange(mw, dtype=np.float32) + np.float32(0.5 - mw / 2.0 + dx)) * step_x + np.float32(cw / 2.0)
    ys = (np.arange(mh, dtype=np.float32) + np.float32(0.5 - mh / 2.0 + dy)) * step_y + np.float32(ch / 2.0)
    np.clip(xs, 0.0, max(0.0, cw - 1.001), out=xs)
    np.clip(ys, 0.0, max(0.0, ch - 1.001), out=ys)
    x0 = xs.astype(np.int32)
    y0 = ys.astype(np.int32)
    x1 = np.minimum(x0 + 1, cw - 1)
    y1 = np.minimum(y0 + 1, ch - 1)
    wx = (xs - x0)[None, :, None]
    wy = (ys - y0)[:, None, None]
    if mh * cw <= mw * ch:
        rows = src[y0] * (np.float32(1.0) - wy) + src[y1] * wy
        return (rows[:, x0] * (np.float32(1.0) - wx) + rows[:, x1] * wx).astype(np.float32, copy=False)
    cols = src[:, x0] * (np.float32(1.0) - wx) + src[:, x1] * wx
    return (cols[y0] * (np.float32(1.0) - wy) + cols[y1] * wy).astype(np.float32, copy=False)


def _sample_extended_grid(
    src: np.ndarray,
    mw: int,
    mh: int,
    sx: float,
    sy: float,
    ms: int,
) -> np.ndarray:
    """Sample `(mh + 2*ms, mw + 2*ms)` grid once via separable bilinear so all integer shifts are exact slices."""
    ch, cw = src.shape[:2]
    emw = mw + 2 * ms
    emh = mh + 2 * ms
    step_x = np.float32(cw / (mw * sx))
    step_y = np.float32(ch / (mh * sy))
    xs = (np.arange(emw, dtype=np.float32) + np.float32(0.5 - mw / 2.0 - ms)) * step_x + np.float32(cw / 2.0)
    ys = (np.arange(emh, dtype=np.float32) + np.float32(0.5 - mh / 2.0 - ms)) * step_y + np.float32(ch / 2.0)
    np.clip(xs, 0.0, max(0.0, cw - 1.001), out=xs)
    np.clip(ys, 0.0, max(0.0, ch - 1.001), out=ys)
    x0 = xs.astype(np.int32)
    y0 = ys.astype(np.int32)
    x1 = np.minimum(x0 + 1, cw - 1)
    y1 = np.minimum(y0 + 1, ch - 1)
    wx = (xs - x0)[None, :, None]
    wy = (ys - y0)[:, None, None]
    if emh * cw <= emw * ch:
        rows = src[y0] * (np.float32(1.0) - wy) + src[y1] * wy
        return (rows[:, x0] * (np.float32(1.0) - wx) + rows[:, x1] * wx).astype(np.float32, copy=False)
    cols = src[:, x0] * (np.float32(1.0) - wx) + src[:, x1] * wx
    return (cols[y0] * (np.float32(1.0) - wy) + cols[y1] * wy).astype(np.float32, copy=False)


def _sample_crop_grid(
    crop_rgb: np.ndarray,
    mw: int,
    mh: int,
    sx: float,
    sy: float,
    dx: float,
    dy: float,
) -> np.ndarray:
    """Bilinear sampling of `crop_rgb` onto scheme knot grid `(mh, mw)` with scale `(sx, sy)` and shift `(dx, dy)`."""
    src = _prepare_sample_src(crop_rgb, mw, mh)
    return _sample_from_src(src, mw, mh, sx, sy, dx, dy)


def extract_carpet_palette(rgb: np.ndarray, k_max: int = 7, min_de: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Extract compact global dye palette `(rgb[K,3], lab[K,3])` from a carpet image via Lab k-means++."""
    if min_de is None:
        min_de = float(load_calibration().get("palette_min_de", DEFAULT_CALIB["palette_min_de"]))
    h, w = rgb.shape[:2]
    scale = min(1.0, 256.0 / max(h, w, 1))
    small = np.asarray(
        Image.fromarray(np.asarray(rgb, dtype=np.uint8)).resize(
            (max(16, int(w * scale)), max(16, int(h * scale))), Image.Resampling.BOX
        )
    )
    my, mx = max(1, small.shape[0] // 12), max(1, small.shape[1] // 12)
    core = small[my:-my, mx:-mx] if small.shape[0] > 4 and small.shape[1] > 4 else small
    pts_rgb = core.reshape(-1, 3).astype(np.float32)
    pts_lab = _rgb_to_lab(pts_rgb)

    rng = np.random.default_rng(42)
    if len(pts_lab) > 4000:
        idx = rng.choice(len(pts_lab), 4000, replace=False)
        pts_lab_s, pts_rgb_s = pts_lab[idx], pts_rgb[idx]
    else:
        pts_lab_s, pts_rgb_s = pts_lab, pts_rgb

    centers = [pts_lab_s[int(rng.integers(0, len(pts_lab_s)))]]
    for _ in range(k_max - 1):
        c_arr = np.stack(centers, axis=0)
        d2 = np.min(np.sum((pts_lab_s[:, None, :] - c_arr[None, :, :]) ** 2, axis=-1), axis=1).astype(np.float64)
        s = float(d2.sum())
        if s <= 1e-6:
            break
        probs = d2 / s
        probs /= probs.sum()
        centers.append(pts_lab_s[int(rng.choice(len(pts_lab_s), p=probs))])
    centers = np.stack(centers, axis=0)

    labels = np.zeros(len(pts_lab_s), dtype=np.int32)
    for _ in range(12):
        diff = pts_lab_s[:, None, :] - centers[None, :, :]
        d2 = diff[..., 0] * diff[..., 0] + diff[..., 1] * diff[..., 1] + diff[..., 2] * diff[..., 2]
        labels = np.argmin(d2, axis=1)
        for ci in range(k_max):
            m = labels == ci
            if m.sum() >= 5:
                centers[ci] = np.median(pts_lab_s[m], axis=0)

    counts = np.array([(labels == ci).sum() for ci in range(k_max)], dtype=np.int32)
    kept_lab, kept_rgb = [], []
    for ci in np.argsort(-counts):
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


def _fit_scheme_core(
    crop_rgb: np.ndarray,
    mat0: np.ndarray,
    allow_mirror: bool = True,
    max_shift: int = 2,
    coarse_scales: Optional[Tuple[float, ...]] = None,
    blur_min_ratio: float = 5.0,
) -> Dict[str, Any]:
    """Fast vectorized D4 + scale + shift alignment returning best alignment dict and sampled grids."""
    ch, cw = crop_rgb.shape[:2]
    crop_asp = cw / max(float(ch), 1.0)
    flips = (False, True) if allow_mirror else (False,)
    if coarse_scales is None:
        coarse_scales = (1.0,) if max_shift <= 0 else (0.80, 0.92, 1.0, 1.12)
    elif max_shift <= 0:
        coarse_scales = (1.0,)

    # Prepare blurred float32 source image at most once per unique (mw, mh) shape
    src_cache: Dict[Tuple[int, int], np.ndarray] = {}
    base_f32: Optional[np.ndarray] = None

    def get_src(mw: int, mh: int) -> np.ndarray:
        nonlocal base_f32
        key = (mw, mh)
        s = src_cache.get(key)
        if s is not None:
            return s
        ratio = min(cw / max(mw, 1), ch / max(mh, 1))
        if ratio >= blur_min_ratio:
            s = _prepare_sample_src(crop_rgb, mw, mh, blur_min_ratio=blur_min_ratio)
        else:
            if base_f32 is None:
                base_f32 = np.asarray(crop_rgb, dtype=np.float32)
            s = base_f32
        src_cache[key] = s
        return s

    # Coarse search: all D4 orientations x coarse_scales
    # Cache sampled (samp, lab, ce) keyed by (mw, mh, sx, sy) — shared across all orientations with same shape!
    coarse_grid_cache: Dict[Tuple[int, int, float, float], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    coarse_cands = []
    min_c0 = int(mat0.min())
    n_cls = int(mat0.max() - min_c0) + 1
    base_idx0 = (mat0 - min_c0) if min_c0 != 0 else mat0

    for flip_h in flips:
        for rot_k in range(4):
            m = _apply_d4(mat0, rot_k, flip_h)
            m_idx = _apply_d4(base_idx0, rot_k, flip_h)
            flat_m = m_idx.reshape(-1)
            counts = np.bincount(flat_m, minlength=n_cls)
            nz = counts > 0
            inv_c = np.zeros(n_cls, dtype=np.float64)
            inv_c[nz] = 1.0 / counts[nz]
            a_unit = _prepare_scheme_edge(m)
            mh, mw = m.shape
            src = get_src(mw, mh)
            sch_asp = mw / max(float(mh), 1.0)
            asp_pen = 0.18 * abs(math.log(max(sch_asp, 1e-3) / max(crop_asp, 1e-3)))
            best_s = (-1e9, 1.0, 1.0)
            for sc in coarse_scales:
                gkey = (mw, mh, sc, sc)
                cached = coarse_grid_cache.get(gkey)
                if cached is None:
                    samp = _sample_from_src(src, mw, mh, sc, sc, 0.0, 0.0)
                    lab = _rgb_to_lab(samp)
                    lab_c = lab - lab.mean(axis=(0, 1))
                    ce = _crop_edge_map(lab)
                    cached = (samp, lab_c, ce)
                    coarse_grid_cache[gkey] = cached
                _, lab_c, ce = cached
                score = _lab_anova_r2_fast(flat_m, n_cls, lab_c.reshape(-1, 3), inv_c) + 0.35 * _edge_alignment_from_ce(a_unit, ce) - asp_pen
                if score > best_s[0]:
                    best_s = (score, sc, sc)
            coarse_cands.append((best_s[0], rot_k, flip_h, best_s[1], best_s[2], asp_pen, m, flat_m, inv_c, a_unit, src))

    coarse_cands.sort(key=lambda x: -x[0])

    # Fine refinement on top-3 orientations
    best: Optional[Dict[str, Any]] = None
    for _, rot_k, flip_h, sc0_x, sc0_y, asp_pen, m, flat_m, inv_c, a_unit, src in coarse_cands[:3]:
        mh, mw = m.shape
        ms = 0 if max_shift <= 0 else min(max_shift, max(1, min(mw, mh) // 8))
        b_dx, b_dy, b_val = 0, 0, -1e9
        if ms == 0:
            samp = _sample_from_src(src, mw, mh, sc0_x, sc0_y, 0.0, 0.0)
            lab = _rgb_to_lab(samp)
            lab_c = lab - lab.mean(axis=(0, 1))
            ce = _crop_edge_map(lab)
            b_val = _lab_anova_r2_fast(flat_m, n_cls, lab_c.reshape(-1, 3), inv_c) + 0.35 * _edge_alignment_from_ce(a_unit, ce) - asp_pen
            best_dx_lab = lab
            best_dx_samp = samp
            best_dx_ce = ce
        else:
            # Sample enlarged grid ONCE for all (2*ms+1)^2 integer shifts!
            ext_rgb = _sample_extended_grid(src, mw, mh, sc0_x, sc0_y, ms)
            ext_lab = _rgb_to_lab(ext_rgb)
            # Center once for numerically stable zero-allocation variance in shift loop
            ext_lab_c = ext_lab - ext_lab.mean(axis=(0, 1))
            dx_e = ext_lab[:, 1:] - ext_lab[:, :-1]
            dy_e = ext_lab[1:, :] - ext_lab[:-1, :]
            gx_ext = np.sqrt(dx_e[..., 0] * dx_e[..., 0] + dx_e[..., 1] * dx_e[..., 1] + dx_e[..., 2] * dx_e[..., 2])
            gy_ext = np.sqrt(dy_e[..., 0] * dy_e[..., 0] + dy_e[..., 1] * dy_e[..., 1] + dy_e[..., 2] * dy_e[..., 2])
            ce_buf = np.empty((mh, mw), dtype=np.float32)
            for dy in range(-ms, ms + 1):
                y0 = ms + dy
                y1 = y0 + mh
                for dx in range(-ms, ms + 1):
                    x0 = ms + dx
                    x1 = x0 + mw
                    lab_c = ext_lab_c[y0:y1, x0:x1]
                    # Exact ce map for the sliced window (no boundary bleed from outside window)
                    gxv = gx_ext[y0:y1, x0:x1 - 1]
                    gyv = gy_ext[y0:y1 - 1, x0:x1]
                    ce_buf.fill(0.0)
                    ce_buf[:, :-1] += gxv
                    ce_buf[:, 1:] += gxv
                    ce_buf[:-1, :] += gyv
                    ce_buf[1:, :] += gyv
                    val = (
                        _lab_anova_r2_fast(flat_m, n_cls, lab_c.reshape(-1, 3), inv_c)
                        + 0.35 * _edge_alignment_from_ce(a_unit, ce_buf)
                        - asp_pen
                        - 0.004 * (abs(dx) + abs(dy))
                    )
                    if val > b_val:
                        b_val, b_dx, b_dy = val, dx, dy
            best_dx_samp = ext_rgb[ms + b_dy:ms + b_dy + mh, ms + b_dx:ms + b_dx + mw]
            best_dx_lab = ext_lab[ms + b_dy:ms + b_dy + mh, ms + b_dx:ms + b_dx + mw]
            best_dx_ce = _crop_edge_map(best_dx_lab)

        fine_s = (sc0_x,) if max_shift <= 0 else (sc0_x * 0.94, sc0_x, sc0_x * 1.06)
        fine_sy = (sc0_y,) if max_shift <= 0 else (sc0_y * 0.94, sc0_y, sc0_y * 1.06)
        for sx in fine_s:
            for sy in fine_sy:
                if sx == sc0_x and sy == sc0_y:
                    samp, lab, ce = best_dx_samp, best_dx_lab, best_dx_ce
                else:
                    samp = _sample_from_src(src, mw, mh, sx, sy, float(b_dx), float(b_dy))
                    lab = _rgb_to_lab(samp)
                    ce = _crop_edge_map(lab)
                lab_c = lab - lab.mean(axis=(0, 1))
                r2 = _lab_anova_r2_fast(flat_m, n_cls, lab_c.reshape(-1, 3), inv_c)
                ec = _edge_alignment_from_ce(a_unit, ce)
                sc_val = r2 + 0.35 * ec - asp_pen - 0.004 * (abs(b_dx) + abs(b_dy)) - 0.03 * (abs(sx - 1.0) + abs(sy - 1.0))
                if best is None or sc_val > best["score"]:
                    best = {
                        "score": sc_val,
                        "r2": r2,
                        "edge_corr": ec,
                        "rot_k": rot_k,
                        "rot_deg": (rot_k * 90) % 360,
                        "flip_h": flip_h,
                        "sx": round(float(sx), 3),
                        "sy": round(float(sy), 3),
                        "dx": int(b_dx),
                        "dy": int(b_dy),
                        "mat": m,
                        "aligned_rgb": samp,
                        "aligned_lab": lab,
                    }

    assert best is not None
    return best


def fit_scheme_to_crop(
    crop_rgb: np.ndarray,
    scheme: Dict[str, Any],
    allow_mirror: bool = True,
    max_shift: int = 2,
    dyes: Optional[List[Dict[str, Any]]] = None,
    carpet_palette: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    split_regions: bool = False,
    calib: Optional[Dict[str, float]] = None,
    skip_dyes: bool = False,
) -> Dict[str, Any]:
    """Fit a scheme onto a carpet crop (v2/v3): Lab-ANOVA R² + edge alignment + scale/shift + calibrated recolor."""
    cfg = {**DEFAULT_CALIB, **(calib if calib is not None else load_calibration())}
    mat0 = parse_scheme_matrix(scheme)
    dyes = dyes if dyes is not None else ([] if skip_dyes else load_dyes())
    orig_palette = list(scheme.get("palette") or scheme.get("pal") or ["#ffffff", "#1a1a1a"])
    palette_names = list(scheme.get("palette_names") or [])

    best = _fit_scheme_core(
        crop_rgb=crop_rgb,
        mat0=mat0,
        allow_mirror=allow_mirror,
        max_shift=max_shift,
    )
    out_mat, recolored_palette, palette_map, fit_r2 = _apply_recolor_passes(
        mat_orig=best["mat"],
        aligned_rgb=best["aligned_rgb"],
        aligned_lab=best["aligned_lab"],
        orig_palette=orig_palette,
        palette_names=palette_names,
        dyes=dyes,
        carpet_palette=carpet_palette,
        split_regions=split_regions,
        calib=cfg,
        base_r2=best["r2"],
        skip_dyes=skip_dyes,
    )
    mh, mw = best["mat"].shape

    fitted_scheme = {
        "id": scheme.get("id"),
        "name": scheme.get("name"),
        "name_az": scheme.get("name_az"),
        "w": int(mw),
        "h": int(mh),
        "rows": matrix_to_rows(out_mat),
        "palette": recolored_palette,
        "palette_names": palette_names,
    }

    return {
        "scheme_id": scheme.get("id"),
        "orientation": {"rot_deg": best["rot_deg"], "flip_h": best["flip_h"]},
        "scale": {"sx": best["sx"], "sy": best["sy"]},
        "shift": {"dx": best["dx"], "dy": best["dy"]},
        "fit_score": round(float(fit_r2), 4),
        "edge_corr": round(float(best["edge_corr"]), 4),
        "palette_map": palette_map,
        "fitted_scheme": fitted_scheme,
        "calib_used": {k: float(cfg[k]) for k in DEFAULT_CALIB},
    }


def _robust_core_color(pts_rgb: np.ndarray, pts_lab: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Illumination/pile-shading robust core color via L-channel 20-80% trimmed median."""
    if len(pts_lab) >= 10:
        l_lo, l_hi = np.percentile(pts_lab[:, 0], [20.0, 80.0])
        keep = (pts_lab[:, 0] >= l_lo) & (pts_lab[:, 0] <= l_hi)
        if int(keep.sum()) >= 3:
            return np.median(pts_rgb[keep], axis=0), np.median(pts_lab[keep], axis=0)
    return np.median(pts_rgb, axis=0), np.median(pts_lab, axis=0)


def fit_scheme_multi_repeat(
    crops_rgb: Sequence[np.ndarray],
    scheme: Dict[str, Any],
    allow_mirror: bool = True,
    max_shift: int = 2,
    dyes: Optional[List[Dict[str, Any]]] = None,
    carpet_palette: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    split_regions: bool = False,
    calib: Optional[Dict[str, float]] = None,
    skip_dyes: bool = False,
) -> Dict[str, Any]:
    """Fit a scheme jointly across >= 2 confirmed repeat crops on the same rug for consensus coloring.

    Each repeat is aligned independently to recover its D4 orientation, scale, and shift, then mapped back
    into the canonical scheme frame (`_invert_d4`). Low-quality outlier repeats are filtered when >= 3
    repeats exist, and the per-knot median composite image is recolored once with `_apply_recolor_passes`.
    This averages out localized pile sheen, shadows, and damaged knots while keeping sub-region splits consistent.
    """
    n_rep = len(crops_rgb)
    if n_rep == 0:
        raise ValueError("fit_scheme_multi_repeat requires at least one crop")
    if n_rep == 1:
        res = fit_scheme_to_crop(
            crops_rgb[0],
            scheme,
            allow_mirror=allow_mirror,
            max_shift=max_shift,
            dyes=dyes,
            carpet_palette=carpet_palette,
            split_regions=split_regions,
            calib=calib,
            skip_dyes=skip_dyes,
        )
        res["n_repeats"] = 1
        res["consensus"] = False
        res["best_repeat_idx"] = 0
        res["palette_spread_de"] = 0.0
        res["repeat_fits"] = [{
            "index": 0,
            "orientation": res["orientation"],
            "scale": res["scale"],
            "shift": res["shift"],
            "fit_score": res["fit_score"],
            "edge_corr": res["edge_corr"],
            "used": True,
        }]
        return res

    cfg = {**DEFAULT_CALIB, **(calib if calib is not None else load_calibration())}
    mat0 = parse_scheme_matrix(scheme)
    dyes = dyes if dyes is not None else ([] if skip_dyes else load_dyes())
    orig_palette = list(scheme.get("palette") or scheme.get("pal") or ["#ffffff", "#1a1a1a"])
    palette_names = list(scheme.get("palette_names") or [])

    fits = [
        _fit_scheme_core(crop, mat0, allow_mirror=allow_mirror, max_shift=max_shift)
        for crop in crops_rgb
    ]
    qualities = [float(f["r2"]) + 0.35 * max(float(f["edge_corr"]), 0.0) for f in fits]
    best_idx = int(np.argmax(qualities))
    best_f = fits[best_idx]
    max_q = qualities[best_idx]

    # Reject severe outlier repeats (e.g., heavily occluded/cropped/wrong box) when >= 3 repeats are available
    used_mask = [True] * n_rep
    if n_rep >= 3 and max_q > 0.15:
        keep_indices = [i for i, q in enumerate(qualities) if q >= 0.25 * max_q]
        if len(keep_indices) >= 2:
            used_mask = [i in keep_indices for i in range(n_rep)]

    canon_rgbs = [
        _invert_d4(f["aligned_rgb"], f["rot_k"], f["flip_h"])
        for i, f in enumerate(fits)
        if used_mask[i]
    ]
    canon_labs = [_rgb_to_lab(cr) for cr in canon_rgbs]

    # Compute inter-repeat layer color spread (Lab std) as a consensus confidence signal
    unique_cls = np.unique(mat0)
    layer_labs = []
    for cl in canon_labs:
        layer_labs.append(np.stack([np.median(cl[mat0 == c], axis=0) for c in unique_cls], axis=0))
    spread_de = float(np.mean(np.std(np.stack(layer_labs, axis=0), axis=0))) if len(layer_labs) >= 2 else 0.0

    # Per-knot median composite in canonical orientation -> naturally resists shadows, stains, and outliers
    cons_rgb_canon = np.median(np.stack(canon_rgbs, axis=0), axis=0).astype(np.float32)
    cons_lab_canon = _rgb_to_lab(cons_rgb_canon)
    cons_r2 = _lab_anova_r2(mat0, cons_lab_canon)
    cons_ec = _edge_alignment(mat0, cons_lab_canon)

    # Rotate consensus frame to match the highest-quality repeat's orientation
    out_mat_base = best_f["mat"]
    cons_rgb = _apply_d4(cons_rgb_canon, best_f["rot_k"], best_f["flip_h"])
    cons_lab = _apply_d4(cons_lab_canon, best_f["rot_k"], best_f["flip_h"])

    out_mat, recolored_palette, palette_map, fit_r2 = _apply_recolor_passes(
        mat_orig=out_mat_base,
        aligned_rgb=cons_rgb,
        aligned_lab=cons_lab,
        orig_palette=orig_palette,
        palette_names=palette_names,
        dyes=dyes,
        carpet_palette=carpet_palette,
        split_regions=split_regions,
        calib=cfg,
        base_r2=cons_r2,
        skip_dyes=skip_dyes,
    )
    mh, mw = out_mat_base.shape

    repeat_fits = [
        {
            "index": i,
            "orientation": {"rot_deg": f["rot_deg"], "flip_h": f["flip_h"]},
            "scale": {"sx": f["sx"], "sy": f["sy"]},
            "shift": {"dx": f["dx"], "dy": f["dy"]},
            "fit_score": round(float(f["r2"]), 4),
            "edge_corr": round(float(f["edge_corr"]), 4),
            "used": bool(used_mask[i]),
        }
        for i, f in enumerate(fits)
    ]

    fitted_scheme = {
        "id": scheme.get("id"),
        "name": scheme.get("name"),
        "name_az": scheme.get("name_az"),
        "w": int(mw),
        "h": int(mh),
        "rows": matrix_to_rows(out_mat),
        "palette": recolored_palette,
        "palette_names": palette_names,
    }

    return {
        "scheme_id": scheme.get("id"),
        "orientation": {"rot_deg": best_f["rot_deg"], "flip_h": best_f["flip_h"]},
        "scale": {"sx": best_f["sx"], "sy": best_f["sy"]},
        "shift": {"dx": best_f["dx"], "dy": best_f["dy"]},
        "fit_score": round(float(fit_r2), 4),
        "edge_corr": round(float(cons_ec), 4),
        "palette_map": palette_map,
        "fitted_scheme": fitted_scheme,
        "calib_used": {k: float(cfg[k]) for k in DEFAULT_CALIB},
        "n_repeats": n_rep,
        "consensus": True,
        "best_repeat_idx": best_idx,
        "palette_spread_de": round(spread_de, 2),
        "repeat_fits": repeat_fits,
    }


def _apply_recolor_passes(
    mat_orig: np.ndarray,
    aligned_rgb: np.ndarray,
    aligned_lab: np.ndarray,
    orig_palette: List[str],
    palette_names: List[str],
    dyes: List[Dict[str, Any]],
    carpet_palette: Optional[Tuple[np.ndarray, np.ndarray]],
    split_regions: bool,
    calib: Dict[str, float],
    base_r2: Optional[float] = None,
    skip_dyes: bool = False,
    pre_split: Optional[Tuple[np.ndarray, Dict[int, int]]] = None,
) -> Tuple[np.ndarray, List[str], List[Dict[str, Any]], float]:
    """Run symmetric sub-region merge, thin-outline extraction, and carpet-palette snapping."""
    merge_de = float(calib.get("merge_de", DEFAULT_CALIB["merge_de"]))
    thin_pct = float(calib.get("thin_pct", DEFAULT_CALIB["thin_pct"]))
    outline_dark_bias = float(calib.get("outline_dark_bias", DEFAULT_CALIB["outline_dark_bias"]))
    palette_adj_penalty = float(calib.get("palette_adj_penalty", DEFAULT_CALIB["palette_adj_penalty"]))
    palette_snap_max_de = float(calib.get("palette_snap_max_de", DEFAULT_CALIB["palette_snap_max_de"]))

    if split_regions and len(np.unique(mat_orig)) <= 4:
        if pre_split is not None:
            reg0, p0 = pre_split
            mat, parent_map = reg0.copy(), dict(p0)
        else:
            mat, parent_map = _split_connected_regions(mat_orig, outline_idx=1, min_region_px=6)
        mat, parent_map = _merge_symmetric_regions(mat, parent_map, aligned_lab=aligned_lab, max_lab_de=merge_de)
    else:
        mat = mat_orig
        parent_map = {c: c for c in range(max(int(mat_orig.max()), len(orig_palette) - 1) + 1)}

    present_ids = sorted(int(v) for v in np.unique(mat))
    max_idx = max(max(present_ids) if present_ids else 0, len(orig_palette) - 1)
    adj = _layer_adjacency(mat)

    # Pass 1: eroded interior median for thick regions
    layer_rgb: Dict[int, np.ndarray] = {}
    layer_lab: Dict[int, np.ndarray] = {}
    is_thin: Dict[int, bool] = {}

    for c in range(max_idx + 1):
        mask = mat == c
        n_px = int(mask.sum())
        p_c = parent_map.get(c, c)
        if n_px < 2:
            orig_rgb = np.array(_hex_to_rgb(orig_palette[p_c] if p_c < len(orig_palette) else "#808080"), dtype=np.float32)
            layer_rgb[c] = orig_rgb
            layer_lab[c] = _rgb_to_lab(orig_rgb)
            is_thin[c] = False
            continue
        eroded = _erode_3x3(mask)
        if int(eroded.sum()) >= 3:
            c_rgb, c_lab = _robust_core_color(aligned_rgb[eroded], aligned_lab[eroded])
            layer_rgb[c] = c_rgb
            layer_lab[c] = c_lab
            is_thin[c] = False
        else:
            layer_rgb[c] = np.median(aligned_rgb[mask], axis=0)
            layer_lab[c] = np.median(aligned_lab[mask], axis=0)
            is_thin[c] = True

    # Pass 2: contrast-aware extraction for thin 1-knot outlines
    for c in range(max_idx + 1):
        if not is_thin.get(c):
            continue
        mask = mat == c
        if int(mask.sum()) < 2:
            continue
        nbrs = [
            layer_lab[v if u == c else u]
            for (u, v), cnt in adj.items()
            if (u == c or v == c) and cnt >= 2 and (v if u == c else u) in layer_lab
        ]
        if not nbrs:
            continue
        nbr_arr = np.stack(nbrs, axis=0)
        pts_lab = aligned_lab[mask]
        pts_rgb = aligned_rgb[mask]
        min_d = np.min(np.linalg.norm(pts_lab[:, None, :] - nbr_arr[None, :, :], axis=-1), axis=1)
        if c == 1 and outline_dark_bias > 0.0:
            l_med = float(np.median(pts_lab[:, 0]))
            score = min_d - outline_dark_bias * (pts_lab[:, 0] - l_med)
        else:
            score = min_d
        thr = float(np.percentile(score, thin_pct))
        keep = score >= thr
        if int(keep.sum()) >= 2:
            layer_rgb[c] = np.median(pts_rgb[keep], axis=0)
            layer_lab[c] = np.median(pts_lab[keep], axis=0)

    # Pass 3: snap to global carpet palette with adjacency contrast separation
    final_rgb = dict(layer_rgb)
    if carpet_palette is not None:
        cp_rgb, cp_lab = carpet_palette
        if len(cp_lab) >= 2:
            layer_sizes = sorted(present_ids, key=lambda c: -int((mat == c).sum()))
            assigned_slot: Dict[int, int] = {}
            for c in layer_sizes:
                if int((mat == c).sum()) < 2:
                    continue
                dists = np.linalg.norm(cp_lab - layer_lab[c][None, :], axis=1)
                adj_slots = {
                    assigned_slot[v if u == c else u]
                    for (u, v), cnt in adj.items()
                    if (u == c or v == c) and cnt >= 3 and (v if u == c else u) in assigned_slot
                }
                penalized = dists.copy()
                for sl in adj_slots:
                    penalized[sl] += palette_adj_penalty
                best_sl = int(np.argmin(penalized))
                if float(dists[best_sl]) <= palette_snap_max_de:
                    assigned_slot[c] = best_sl
                    final_rgb[c] = cp_rgb[best_sl]

    # Compact palette: merge sub-regions sharing the same hex color so matrix stays <= 35 indices
    out_mat = mat.copy()
    if split_regions:
        hex_to_new: Dict[str, int] = {}
        recolored_palette: List[str] = []
        palette_map: List[Dict[str, Any]] = []
        ordered_c = [c for c in (0, 1) if c in present_ids] + [c for c in present_ids if c not in (0, 1)]
        old_to_new: Dict[int, int] = {}
        for c in ordered_c:
            hx = _rgb_to_hex(final_rgb[c])
            if hx in hex_to_new and c not in (0, 1):
                old_to_new[c] = hex_to_new[hx]
            elif len(recolored_palette) >= 34:
                c_lab = _rgb_to_lab(np.array(final_rgb[c], dtype=np.float32))
                best_k = min(
                    range(len(recolored_palette)),
                    key=lambda k: float(np.linalg.norm(c_lab - _rgb_to_lab(np.array(_hex_to_rgb(recolored_palette[k]), dtype=np.float32)))),
                )
                old_to_new[c] = best_k
            else:
                nid = len(recolored_palette)
                old_to_new[c] = nid
                hex_to_new.setdefault(hx, nid)
                recolored_palette.append(hx)
                p_c = parent_map.get(c, c)
                layer_name = palette_names[p_c] if p_c < len(palette_names) else ("фон" if p_c == 0 else f"область {nid}")
                dye = {"id": "custom", "az": "", "ru": ""} if skip_dyes else nearest_dye(final_rgb[c], dyes=dyes)
                palette_map.append({
                    "index": nid,
                    "layer": layer_name,
                    "pixels": int((mat == c).sum()),
                    "orig_hex": orig_palette[p_c] if p_c < len(orig_palette) else "#808080",
                    "fitted_hex": hx,
                    "dye_id": dye["id"],
                    "dye_az": dye["az"],
                    "dye_ru": dye["ru"],
                })
        out_mat = np.zeros_like(mat)
        for old_c, new_c in old_to_new.items():
            out_mat[mat == old_c] = new_c
    else:
        recolored_palette = []
        palette_map = []
        for c in range(max_idx + 1):
            n_px = int((mat == c).sum())
            orig_hex = orig_palette[c] if c < len(orig_palette) else "#808080"
            layer_name = palette_names[c] if c < len(palette_names) else ("фон" if c == 0 else f"слой {c}")
            rgb_c = final_rgb[c]
            new_hex = _rgb_to_hex(rgb_c) if n_px >= 2 else orig_hex
            dye = {"id": "custom", "az": "", "ru": ""} if skip_dyes else nearest_dye(rgb_c if n_px >= 2 else _hex_to_rgb(orig_hex), dyes=dyes)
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

    fit_r2 = _lab_anova_r2(out_mat, aligned_lab) if (split_regions or base_r2 is None) else base_r2
    return out_mat, recolored_palette, palette_map, float(fit_r2)


def refine_box_with_scheme(
    img_rgb: np.ndarray,
    box: Sequence[float],
    scheme: Dict[str, Any],
    pad_frac: float = 0.25,
    carpet_palette: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    split_regions: bool = True,
) -> Dict[str, Any]:
    """Post-confirmation box snapping: search around rough `box=[x,y,w,h]` to tighten it onto the confirmed scheme."""
    H, W = img_rgb.shape[:2]
    bx, by, bw, bh = [float(v) for v in box[:4]]
    best_box = [bx, by, bw, bh]
    best_res: Optional[Dict[str, Any]] = None
    best_obj = -1e9

    # Pre-parse scheme and load config once for the entire box-snapping grid search
    mat0 = parse_scheme_matrix(scheme)
    cfg = load_calibration()
    dyes = load_dyes()
    # Grid over center shifts (-pad..+pad) and box scales (0.85, 1.0, 1.15)
    shifts = (-pad_frac, -pad_frac * 0.5, 0.0, pad_frac * 0.5, pad_frac)
    scales = (0.85, 1.0, 1.15)
    for sc in scales:
        nbw, nbh = bw * sc, bh * sc
        for dy_f in shifts:
            for dx_f in shifts:
                nx = max(0.0, min(1.0 - nbw, bx + (bw - nbw) * 0.5 + dx_f * bw))
                ny = max(0.0, min(1.0 - nbh, by + (bh - nbh) * 0.5 + dy_f * bh))
                x0, y0 = int(round(nx * W)), int(round(ny * H))
                x1, y1 = int(round((nx + nbw) * W)), int(round((ny + nbh) * H))
                if x1 - x0 < 12 or y1 - y0 < 12:
                    continue
                crop = img_rgb[y0:y1, x0:x1]
                res = _fit_scheme_core(crop, mat0, allow_mirror=True, max_shift=0)
                obj = res["r2"] + 0.35 * res["edge_corr"] - 0.05 * (abs(dx_f) + abs(dy_f)) - 0.04 * abs(sc - 1.0)
                if obj > best_obj:
                    best_obj = obj
                    best_box = [round(nx, 5), round(ny, 5), round(nbw, 5), round(nbh, 5)]
                    best_res = res

    # Final fine fit on the snapped box
    x0, y0 = max(0, int(round(best_box[0] * W))), max(0, int(round(best_box[1] * H)))
    x1, y1 = min(W, int(round((best_box[0] + best_box[2]) * W))), min(H, int(round((best_box[1] + best_box[3]) * H)))
    final_crop = img_rgb[y0:y1, x0:x1]
    final_fit = fit_scheme_to_crop(
        final_crop,
        scheme,
        allow_mirror=True,
        max_shift=2,
        dyes=dyes,
        carpet_palette=carpet_palette,
        split_regions=split_regions,
        calib=cfg,
    )
    return {
        "orig_box": [round(bx, 5), round(by, 5), round(bw, 5), round(bh, 5)],
        "refined_box": best_box,
        "fit": final_fit,
    }
