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


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB [0..255] -> CIE Lab (vectorized numpy, float64-safe)."""
    x = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 255.0) / 255.0
    mask = x > 0.04045
    lin = np.where(mask, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    X = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    Y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    Z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    xyz = np.stack([X, Y, Z], axis=-1)
    eps = 0.008856
    kappa = 903.3
    f = np.where(xyz > eps, np.cbrt(np.maximum(xyz, 0.0)), (kappa * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b_c = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b_c], axis=-1).astype(np.float32)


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
    """Multilayer color homogeneity R² in CIE Lab (invariant to color swaps/inversion)."""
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
    se_x = (mat[:, 1:] != mat[:, :-1]).astype(np.float32)
    se_y = (mat[1:, :] != mat[:-1, :]).astype(np.float32)
    se = np.zeros(mat.shape, dtype=np.float32)
    se[:, :-1] += se_x
    se[:, 1:] += se_x
    se[:-1, :] += se_y
    se[1:, :] += se_y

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
    ch, cw = crop_rgb.shape[:2]
    ratio = min(cw / max(mw, 1), ch / max(mh, 1))
    if ratio >= 5.0:
        src = np.asarray(
            Image.fromarray(np.asarray(crop_rgb, dtype=np.uint8)).filter(
                ImageFilter.GaussianBlur(radius=min(1.5, ratio * 0.18))
            ),
            dtype=np.float32,
        )
    else:
        src = np.asarray(crop_rgb, dtype=np.float32)

    xs = (np.arange(mw, dtype=np.float32) + 0.5 - mw / 2.0) * (cw / (mw * sx)) + (cw / 2.0) + dx * (cw / (mw * sx))
    ys = (np.arange(mh, dtype=np.float32) + 0.5 - mh / 2.0) * (ch / (mh * sy)) + (ch / 2.0) + dy * (ch / (mh * sy))
    xs = np.clip(xs, 0.0, max(0.0, cw - 1.001))
    ys = np.clip(ys, 0.0, max(0.0, ch - 1.001))
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, cw - 1)
    y1 = np.minimum(y0 + 1, ch - 1)
    wx = (xs - x0)[None, :, None]
    wy = (ys - y0)[:, None, None]

    top = src[y0[:, None], x0[None, :]] * (1.0 - wx) + src[y0[:, None], x1[None, :]] * wx
    bot = src[y1[:, None], x0[None, :]] * (1.0 - wx) + src[y1[:, None], x1[None, :]] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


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
        d2 = np.sum((pts_lab_s[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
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


def fit_scheme_to_crop(
    crop_rgb: np.ndarray,
    scheme: Dict[str, Any],
    allow_mirror: bool = True,
    max_shift: int = 2,
    dyes: Optional[List[Dict[str, Any]]] = None,
    carpet_palette: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    split_regions: bool = False,
    calib: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Fit a scheme onto a carpet crop (v2/v3): Lab-ANOVA R² + edge alignment + scale/shift + calibrated recolor."""
    cfg = {**DEFAULT_CALIB, **(calib if calib is not None else load_calibration())}
    mat0 = parse_scheme_matrix(scheme)
    dyes = dyes if dyes is not None else load_dyes()
    orig_palette = list(scheme.get("palette") or scheme.get("pal") or ["#ffffff", "#1a1a1a"])
    palette_names = list(scheme.get("palette_names") or [])

    ch, cw = crop_rgb.shape[:2]
    crop_asp = cw / max(float(ch), 1.0)
    flips = [False, True] if allow_mirror else [False]

    # Coarse search: all D4 orientations x 3 scales (or 1 scale if max_shift==0)
    coarse_scales = (1.0,) if max_shift <= 0 else (0.88, 1.0, 1.12)
    coarse_cands = []
    for flip_h in flips:
        for rot_k in range(4):
            m = _apply_d4(mat0, rot_k, flip_h)
            mh, mw = m.shape
            # Aspect-ratio guard: gently penalize rotating an elongated scheme 90° against the crop
            sch_asp = mw / max(float(mh), 1.0)
            asp_pen = 0.18 * abs(math.log(max(sch_asp, 1e-3) / max(crop_asp, 1e-3)))
            best_s = (-1e9, 1.0, 1.0)
            for sc in coarse_scales:
                samp = _sample_crop_grid(crop_rgb, mw, mh, sc, sc, 0.0, 0.0)
                lab = _rgb_to_lab(samp)
                score = _lab_anova_r2(m, lab) + 0.35 * _edge_alignment(m, lab) - asp_pen
                if score > best_s[0]:
                    best_s = (score, sc, sc)
            coarse_cands.append((best_s[0], rot_k, flip_h, best_s[1], best_s[2], asp_pen, m))

    coarse_cands.sort(key=lambda x: -x[0])

    # Fine refinement on top-3 orientations
    best: Optional[Dict[str, Any]] = None
    for _, rot_k, flip_h, sc0_x, sc0_y, asp_pen, m in coarse_cands[:3]:
        mh, mw = m.shape
        ms = 0 if max_shift <= 0 else min(max_shift, max(1, min(mw, mh) // 8))
        b_dx, b_dy, b_val = 0, 0, -1e9
        for dy in range(-ms, ms + 1):
            for dx in range(-ms, ms + 1):
                samp = _sample_crop_grid(crop_rgb, mw, mh, sc0_x, sc0_y, float(dx), float(dy))
                lab = _rgb_to_lab(samp)
                val = _lab_anova_r2(m, lab) + 0.35 * _edge_alignment(m, lab) - asp_pen - 0.004 * (abs(dx) + abs(dy))
                if val > b_val:
                    b_val, b_dx, b_dy = val, dx, dy

        fine_s = (sc0_x,) if max_shift <= 0 else (sc0_x * 0.94, sc0_x, sc0_x * 1.06)
        fine_sy = (sc0_y,) if max_shift <= 0 else (sc0_y * 0.94, sc0_y, sc0_y * 1.06)
        for sx in fine_s:
            for sy in fine_sy:
                samp = _sample_crop_grid(crop_rgb, mw, mh, sx, sy, float(b_dx), float(b_dy))
                lab = _rgb_to_lab(samp)
                r2 = _lab_anova_r2(m, lab)
                ec = _edge_alignment(m, lab)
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
            layer_rgb[c] = np.median(aligned_rgb[eroded], axis=0)
            layer_lab[c] = np.median(aligned_lab[eroded], axis=0)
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
                res = fit_scheme_to_crop(crop, scheme, allow_mirror=True, max_shift=0, carpet_palette=carpet_palette)
                obj = res["fit_score"] + 0.35 * res["edge_corr"] - 0.05 * (abs(dx_f) + abs(dy_f)) - 0.04 * abs(sc - 1.0)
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
        carpet_palette=carpet_palette,
        split_regions=split_regions,
    )
    return {
        "orig_box": [round(bx, 5), round(by, 5), round(bw, 5), round(bh, 5)],
        "refined_box": best_box,
        "fit": final_fit,
    }
