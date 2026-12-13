"""Physical 2.5D Wool Pile Synthesizer & Kerimov B/W Polychrome Bridge (`cps/wool_synth.py`).

Pure `numpy` + `Pillow` implementation (zero OpenCV dependency — runs everywhere).
Turns a discrete knot matrix `K (H_knots x W_knots)` + historical dye palette into:
  1. Polychrome Caucasian/Persian dye assignments for 3-tone B/W Kerimov schemes
     (preserving exact bilateral/radial symmetry of enclosed motif cells).
  2. High-resolution (3.5K-5K) photorealistic wool pile renders (RGB uint8) with:
     - Two-lobe Ghiordes (symmetric) knot tuft micro-geometry & organic warp/weft jitter
     - Dye-specific weft-row abrash (natural skein color drift in true CIE L*a*b*)
     - Anisotropic spun-wool fiber grain & directional pile nap lighting
     - Time-Machine `age` control (0.0 = fresh off the loom -> 1.0 = antique patina & warp wear)
  3. Knot-grid mutation diff visualization between two related motif matrices.

Strictly isolated from `cps/rugs.py` per AGENTS.md rules.
"""
from __future__ import annotations

from collections import deque
import io
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter

SCHOOL_PALETTES: Dict[str, List[str]] = {
    "karabakh": [
        "#211d21",  # 0: deep dark brown-black ground / outline
        "#a62c28",  # 1: madder red (qirmizi)
        "#efe6d2",  # 2: natural ivory sheep wool (ag)
        "#d4a23e",  # 3: weld / saffron ochre yellow (sari)
        "#243d63",  # 4: dark woad/indigo blue (surmeyi)
        "#4d7c94",  # 5: sky indigo blue (abi)
        "#3c6849",  # 6: indigo+weld forest green (yasil)
        "#c96448",  # 7: light madder salmon/terracotta
    ],
    "guba_indigo": [
        "#1f3152",  # 0: deep Guba indigo ground
        "#231e20",  # 1: dark walnut outline
        "#f1e8d4",  # 2: ivory wool
        "#b03229",  # 3: rich madder red
        "#d6a746",  # 4: golden ochre
        "#5b8ca6",  # 5: light blue
        "#436e50",  # 6: herb green
        "#bd6b4d",  # 7: apricot madder
    ],
    "gazakh_madder": [
        "#9e2924",  # 0: classic Gazakh madder ground
        "#221d1e",  # 1: dark brown-black outline
        "#f0e7d5",  # 2: ivory
        "#233c61",  # 3: deep indigo
        "#cfa03c",  # 4: golden yellow
        "#3d6b4c",  # 5: forest green
        "#56849c",  # 6: medium blue
    ],
    "shirvan_ivory": [
        "#ede3cc",  # 0: natural unbleached ivory ground
        "#251e20",  # 1: dark walnut outline
        "#a8322a",  # 2: madder red
        "#233a5c",  # 3: deep indigo
        "#c99738",  # 4: saffron gold
        "#4d7a91",  # 5: sky blue
        "#3e6648",  # 6: herb green
    ],
    "baku_saffron": [
        "#c7983b",  # 0: warm Baku saffron-ochre ground
        "#231d1f",  # 1: charcoal outline
        "#203554",  # 2: dark indigo
        "#a32e27",  # 3: madder red
        "#f0e8d6",  # 4: ivory wool
        "#4c7992",  # 5: turquoise blue
        "#7d4131",  # 6: walnut rust
    ],
    "ganja_rust": [
        "#8c3826",  # 0: warm terracotta-rust ground
        "#1f1b1d",  # 1: dark outline
        "#efe5cf",  # 2: ivory
        "#263f63",  # 3: indigo
        "#d9a941",  # 4: weld yellow
        "#3b6346",  # 5: green
        "#5d8da3",  # 6: light blue
    ],
    "tabriz_silk": [
        "#8f262a",  # 0: deep Tabriz crimson ground
        "#1c283d",  # 1: navy outline
        "#f2ead8",  # 2: cream silk-wool
        "#c49c48",  # 3: antique gold
        "#4e768c",  # 4: slate blue
        "#4d6e54",  # 5: sage green
        "#b86e54",  # 6: soft rose madder
    ],
    "nakhchivan_ochre": [
        "#2b2223",  # 0: dark espresso ground
        "#a63029",  # 1: madder red
        "#e8dcbe",  # 2: warm ivory
        "#cf9b3a",  # 3: ochre
        "#294466",  # 4: indigo
        "#557d62",  # 5: olive green
        "#c26a4a",  # 6: coral
    ],
}


def rows_to_matrix(rows: Sequence[str], w: Optional[int] = None, h: Optional[int] = None) -> np.ndarray:
    """Parse CPS scheme `rows` strings ('.', '1'..'9', 'a'..'z') into int16 array (H, W)."""
    hh = h or len(rows)
    ww = w or (max((len(r) for r in rows), default=0))
    mat = np.zeros((hh, ww), dtype=np.int16)
    for j, row in enumerate(rows[:hh]):
        lim = min(ww, len(row))
        for i in range(lim):
            ch = row[i]
            mat[j, i] = 0 if ch == "." else int(ch, 36)
    return mat


def matrix_to_rows(mat: np.ndarray) -> List[str]:
    """Serialize int16 knot matrix (H, W) back to CPS compact `rows` strings."""
    out: List[str] = []
    for r in mat:
        chars = ["." if int(v) <= 0 else np.base_repr(int(v), 36).lower() for v in r]
        out.append("".join(chars))
    return out


def hex_to_rgb(hex_color: str) -> np.ndarray:
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32)


def rgb_to_hex(rgb: Sequence[float]) -> str:
    r, g, b = [int(np.clip(round(float(v)), 0, 255)) for v in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def rgb_to_lab(rgb_u8_or_f: np.ndarray) -> np.ndarray:
    """Convert RGB [0..255] array (..., 3) to true CIE L*a*b* (L in 0..100, a/b in -128..127)."""
    srgb = np.clip(np.asarray(rgb_u8_or_f, dtype=np.float32) / 255.0, 0.0, 1.0)
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    # D65 sRGB -> XYZ
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = lin @ m.T
    xyz /= np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0
    f = np.where(xyz > eps, np.cbrt(np.maximum(xyz, 0.0)), (kap * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert true CIE L*a*b* array (..., 3) back to RGB float32 [0..255]."""
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    eps = 6.0 / 29.0
    f = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(f > eps, f**3, 3.0 * (eps**2) * (f - 4.0 / 29.0))
    xyz *= np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    m_inv = np.array(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ],
        dtype=np.float32,
    )
    lin = np.clip(xyz @ m_inv.T, 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (np.maximum(lin, 1e-12) ** (1.0 / 2.4)) - 0.055)
    return np.clip(srgb * 255.0, 0.0, 255.0).astype(np.float32)


def blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur for 2D or 3D float32 arrays via separable 1D Gaussian kernel."""
    if sigma <= 0.05:
        return arr.copy()
    rad = max(1, int(round(sigma * 3.0)))
    x = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    k /= k.sum()

    def _conv_axis0(a: np.ndarray) -> np.ndarray:
        pad = np.pad(a, [(rad, rad)] + [(0, 0)] * (a.ndim - 1), mode="edge")
        out = np.zeros_like(a, dtype=np.float32)
        for idx, w in enumerate(k):
            out += w * pad[idx : idx + a.shape[0]]
        return out

    tmp = _conv_axis0(arr.astype(np.float32))
    tmp_t = np.swapaxes(tmp, 0, 1)
    res_t = _conv_axis0(tmp_t)
    return np.swapaxes(res_t, 0, 1)


def resize_array(arr: np.ndarray, out_w: int, out_h: int, mode: str = "bilinear") -> np.ndarray:
    """Resize 2D float32 or 3D uint8/float32 array via Pillow."""
    resample_map = {
        "nearest": Image.Resampling.NEAREST,
        "bilinear": Image.Resampling.BILINEAR,
        "bicubic": Image.Resampling.BICUBIC,
        "box": Image.Resampling.BOX,
    }
    rs = resample_map.get(mode, Image.Resampling.BILINEAR)
    if arr.ndim == 2:
        im = Image.fromarray(arr.astype(np.float32), mode="F")
        return np.array(im.resize((out_w, out_h), resample=rs), dtype=np.float32)
    if arr.dtype == np.uint8:
        im = Image.fromarray(arr, mode="RGB")
        return np.array(im.resize((out_w, out_h), resample=rs), dtype=np.uint8)
    channels = [
        np.array(Image.fromarray(arr[:, :, c].astype(np.float32), mode="F").resize((out_w, out_h), resample=rs), dtype=np.float32)
        for c in range(arr.shape[2])
    ]
    return np.stack(channels, axis=-1)


def _connected_components_4(mask: np.ndarray) -> Tuple[int, np.ndarray, List[Tuple[int, float, float]]]:
    """Pure Python/NumPy 4-connected components on binary motif mask; returns (count, labels, [(area, cx, cy)])."""
    H, W = mask.shape
    labels = np.zeros((H, W), dtype=np.int32)
    stats: List[Tuple[int, float, float]] = []
    cid = 0
    for y in range(H):
        for x in range(W):
            if mask[y, x] and labels[y, x] == 0:
                cid += 1
                q = deque([(y, x)])
                labels[y, x] = cid
                area = 0
                sx = 0.0
                sy = 0.0
                while q:
                    cy, cx = q.popleft()
                    area += 1
                    sx += cx
                    sy += cy
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = cid
                            q.append((ny, nx))
                stats.append((area, sx / area, sy / area))
    return cid, labels, stats


def colorize_bw_scheme(
    mat: np.ndarray,
    palette_name: str = "guba_indigo",
    seed: int = 7,
) -> Tuple[np.ndarray, List[str]]:
    """Convert a 3-tone B/W Kerimov scheme (0=bg, 1=outline, 2=body) into a symmetric polychrome matrix."""
    pal = list(SCHOOL_PALETTES.get(palette_name, SCHOOL_PALETTES["guba_indigo"]))
    out = np.zeros_like(mat, dtype=np.int16)
    out[mat == 1] = 1

    # Also detect interior enclosed background cells (`mat == 0` not touching border) so central medallions get colored!
    H, W = mat.shape
    bg_count, bg_labels, _ = _connected_components_4(mat == 0)
    border_cids = set(bg_labels[0, :]) | set(bg_labels[-1, :]) | set(bg_labels[:, 0]) | set(bg_labels[:, -1])
    enclosed_holes = np.isin(bg_labels, [c for c in range(1, bg_count + 1) if c not in border_cids])

    rng = np.random.default_rng(seed)
    fill_indices = list(range(2, len(pal)))
    rng.shuffle(fill_indices)

    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    bucket_to_color: Dict[Tuple[int, int, int, int], int] = {}
    next_slot = 0

    for kind_tag, region_mask in ((0, mat == 2), (1, enclosed_holes)):
        n_comp, labels, stats = _connected_components_4(region_mask)
        for cid in range(1, n_comp + 1):
            area, mx, my = stats[cid - 1]
            dx = int(round(abs(mx - cx) / max(2.5, W * 0.045)))
            dy = int(round(abs(my - cy) / max(2.5, H * 0.045)))
            area_bin = int(round(np.log2(max(1, area))))
            sig = (kind_tag, dx, dy, area_bin)
            if sig not in bucket_to_color:
                bucket_to_color[sig] = fill_indices[next_slot % len(fill_indices)]
                next_slot += 1
            out[labels == cid] = bucket_to_color[sig]

    extra_mask = mat > 2
    if extra_mask.any():
        out[extra_mask] = 2 + ((mat[extra_mask] - 3) % len(fill_indices))

    return out, pal


def render_clean_chart(
    mat: np.ndarray,
    palette_hex: Sequence[str],
    cell_px: int = 8,
    grid_every: int = 1,
) -> np.ndarray:
    """Render a crisp weaver's graph-paper chart (RGB uint8) from knot matrix."""
    H, W = mat.shape
    pal_rgb = np.array([hex_to_rgb(c) for c in palette_hex], dtype=np.uint8)
    idx = np.clip(mat, 0, len(pal_rgb) - 1)
    base = pal_rgb[idx]
    img = resize_array(base, W * cell_px, H * cell_px, mode="nearest")

    if cell_px >= 4 and grid_every > 0:
        img_f = img.astype(np.float32)
        step = cell_px * grid_every
        img_f[::step, :, :] = img_f[::step, :, :] * 0.84 + 32.0 * 0.16
        img_f[:, ::step, :] = img_f[:, ::step, :] * 0.84 + 32.0 * 0.16
        major = cell_px * 10
        if major < min(img.shape[0], img.shape[1]):
            img_f[::major, :, :] = img_f[::major, :, :] * 0.62 + 15.0 * 0.38
            img_f[:, ::major, :] = img_f[:, ::major, :] * 0.62 + 15.0 * 0.38
        img = np.clip(img_f, 0, 255).astype(np.uint8)
    return img


def render_wool_pile(
    mat: np.ndarray,
    palette_hex: Sequence[str],
    *,
    px_per_knot: int = 14,
    abrash_strength: float = 0.45,
    pile_plush: float = 0.65,
    age: float = 0.15,
    seed: int = 42,
) -> np.ndarray:
    """Synthesize a high-resolution 2.5D photorealistic wool carpet image (RGB uint8)."""
    H_k, W_k = mat.shape
    S = max(4, int(px_per_knot))
    out_h, out_w = H_k * S, W_k * S
    rng = np.random.default_rng(seed)

    pal_rgb = np.array([hex_to_rgb(c) for c in palette_hex], dtype=np.float32)
    pal_lab = rgb_to_lab(pal_rgb)  # (P, 3) with L in 0..100
    n_colors = len(palette_hex)
    idx_clamped = np.clip(mat, 0, n_colors - 1)

    knot_lab = pal_lab[idx_clamped].copy()  # (H_k, W_k, 3)
    if abrash_strength > 0.01:
        y_coord = np.linspace(0.0, 1.0, H_k, dtype=np.float32)
        for c_id in range(n_colors):
            mask_c = idx_clamped == c_id
            if not mask_c.any():
                continue
            raw_steps = rng.normal(0.0, 1.0, size=max(6, H_k // 14)).astype(np.float32)
            band_curve = np.interp(
                np.linspace(0, len(raw_steps) - 1, H_k),
                np.arange(len(raw_steps)),
                np.cumsum(raw_steps) * 0.35,
            ).astype(np.float32)
            band_curve -= np.mean(band_curve)
            band_curve /= max(np.std(band_curve), 1e-5)

            wave = 0.65 * band_curve + 0.35 * np.sin(2 * np.pi * (2.3 * y_coord + rng.uniform(0, 1)))
            horiz = blur_2d(rng.normal(0.0, 1.0, size=(H_k, W_k)).astype(np.float32), sigma=max(2.0, W_k * 0.06))
            dL = abrash_strength * (4.2 * wave[:, None] + 1.5 * horiz)
            da = np.broadcast_to(abrash_strength * (1.8 * wave[:, None]), (H_k, W_k))
            db = abrash_strength * (2.4 * wave[:, None] + 1.0 * horiz)

            knot_lab[mask_c, 0] += dL[mask_c]
            knot_lab[mask_c, 1] += da[mask_c]
            knot_lab[mask_c, 2] += db[mask_c]

    knot_lab[:, :, 0] += rng.normal(0.0, 1.6, size=(H_k, W_k)).astype(np.float32)
    knot_lab[:, :, 1:] += rng.normal(0.0, 0.8, size=(H_k, W_k, 2)).astype(np.float32)

    age_c = float(np.clip(age, 0.0, 1.0))
    if age_c > 0.01:
        knot_lab[:, :, 1] *= 1.0 - 0.22 * age_c
        knot_lab[:, :, 2] = knot_lab[:, :, 2] * (1.0 - 0.16 * age_c) + 4.5 * age_c
        knot_lab[:, :, 0] = knot_lab[:, :, 0] * (1.0 - 0.06 * age_c) + 4.0 * age_c

    knot_lab[:, :, 0] = np.clip(knot_lab[:, :, 0], 0.0, 100.0)
    knot_rgb = lab_to_rgb(knot_lab)

    # Organic hand-knotted warp/weft jitter & stray wool fiber halo
    yy, xx = np.indices((out_h, out_w), dtype=np.float32)
    warp_wave = blur_2d(rng.normal(0.0, 0.13 * S, size=(H_k, W_k)).astype(np.float32), sigma=1.6)
    weft_wave = blur_2d(rng.normal(0.0, 0.11 * S, size=(H_k, W_k)).astype(np.float32), sigma=1.6)
    dx_map = resize_array(warp_wave, out_w, out_h, mode="bilinear")
    dy_map = resize_array(weft_wave, out_w, out_h, mode="bilinear")

    fuzz_px = pile_plush * 0.15 * S
    jx = xx + dx_map + rng.normal(0.0, fuzz_px, size=(out_h, out_w)).astype(np.float32)
    jy = yy + dy_map + rng.normal(0.0, fuzz_px, size=(out_h, out_w)).astype(np.float32)

    ki = np.clip((jx / S).astype(np.int32), 0, W_k - 1)
    kj = np.clip((jy / S).astype(np.int32), 0, H_k - 1)
    canvas = knot_rgb[kj, ki]

    # Sub-knot 2.5D Ghiordes symmetric two-lobe tuft shading
    u = np.mod(jx / S, 1.0)
    v = np.mod(jy / S, 1.0)
    lobe_x = np.minimum((u - 0.27) ** 2, (u - 0.73) ** 2) / (0.26**2)
    lobe_y = ((v - 0.50) ** 2) / (0.48**2)
    dome = np.clip(1.0 - 0.52 * lobe_x - 0.62 * lobe_y, 0.18, 1.0)

    nap_highlight = 1.0 + 0.12 * pile_plush * np.cos(np.pi * (v - 0.32))
    cleft_groove = 1.0 - 0.10 * np.exp(-((u - 0.50) ** 2) / 0.008)
    row_groove = 1.0 - 0.18 * np.exp(-((np.minimum(v, 1.0 - v)) ** 2) / 0.012)

    fiber_small = rng.normal(0.0, 1.0, size=(out_h // 2 + 1, out_w // 2 + 1)).astype(np.float32)
    fiber = resize_array(fiber_small, out_w, out_h, mode="bilinear")
    fiber /= max(np.std(fiber), 1e-5)

    shade = (0.77 + 0.27 * dome) * nap_highlight * cleft_groove * row_groove + 0.042 * fiber
    canvas *= shade[:, :, None]

    # Antique foundation wear for higher `age`
    if age_c > 0.25:
        wear_low = blur_2d(rng.normal(0.0, 1.0, size=(max(8, H_k // 5), max(8, W_k // 5))).astype(np.float32), sigma=1.6)
        wear_low = (wear_low - wear_low.min()) / max(wear_low.max() - wear_low.min(), 1e-5)
        wear_map = resize_array(wear_low, out_w, out_h, mode="bicubic")
        thresh = 1.0 - 0.42 * (age_c - 0.20)
        exposed = np.clip((wear_map - thresh) / max(1.0 - thresh, 1e-4), 0.0, 1.0) * (0.62 * age_c)

        warp_rib = 0.86 + 0.14 * np.cos(2 * np.pi * u * 2.0) * np.sin(2 * np.pi * v * 2.0)
        foundation_rgb = np.array([214.0, 202.0, 178.0], dtype=np.float32)[None, None, :] * warp_rib[:, :, None]
        canvas = canvas * (1.0 - exposed[:, :, None]) + foundation_rgb * exposed[:, :, None]

    im_out = Image.fromarray(np.clip(canvas, 0.0, 255.0).astype(np.uint8), mode="RGB")
    im_out = im_out.filter(ImageFilter.GaussianBlur(radius=0.35))
    return np.asarray(im_out, dtype=np.uint8)


def render_mutation_diff(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    cell_px: int = 8,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Align two motif knot matrices to a shared canvas and highlight knot-level mutations."""
    ha, wa = mat_a.shape
    hb, wb = mat_b.shape
    H = max(ha, hb)
    W = max(wa, wb)

    def center_pad(m: np.ndarray) -> np.ndarray:
        canvas = np.zeros((H, W), dtype=np.uint8)
        y0 = (H - m.shape[0]) // 2
        x0 = (W - m.shape[1]) // 2
        canvas[y0 : y0 + m.shape[0], x0 : x0 + m.shape[1]] = (m > 0).astype(np.uint8)
        return canvas

    fa = center_pad(mat_a)
    fb = center_pad(mat_b)

    diff_code = np.zeros((H, W), dtype=np.int16)
    diff_code[(fa == 1) & (fb == 1)] = 1  # conserved core
    diff_code[(fa == 1) & (fb == 0)] = 2  # lost / simplified from A
    diff_code[(fa == 0) & (fb == 1)] = 3  # added / mutated in B

    diff_pal = ["#f4efe4", "#2b292c", "#2b6cb0", "#c53030"]
    img = render_clean_chart(diff_code, diff_pal, cell_px=cell_px, grid_every=1)

    union = int(((fa == 1) | (fb == 1)).sum())
    inter = int(((fa == 1) & (fb == 1)).sum())
    stats = {
        "iou_silhouette": round(inter / max(1, union), 4),
        "conserved_knots": inter,
        "lost_from_a": int(((fa == 1) & (fb == 0)).sum()),
        "added_in_b": int(((fa == 0) & (fb == 1)).sum()),
    }
    return img, stats


# ---------------- T-113: Synthetic v3 Domain Randomization (schemes -> woven photo crops) ----------------


def perturb_palette_lab(
    palette_hex: Sequence[str],
    rng: np.random.Generator,
    *,
    strength: float = 1.0,
) -> List[str]:
    """Perturb dye palette in CIE L*a*b* to simulate real carpet dye lots, fading, and white balance."""
    pal_rgb = np.array([hex_to_rgb(c) for c in palette_hex], dtype=np.float32)
    lab = rgb_to_lab(pal_rgb)
    # Per-dye natural skein variation
    lab[:, 0] += rng.normal(0.0, 5.5 * strength, size=len(lab)).astype(np.float32)
    lab[:, 1] += rng.normal(0.0, 6.0 * strength, size=len(lab)).astype(np.float32)
    lab[:, 2] += rng.normal(0.0, 6.0 * strength, size=len(lab)).astype(np.float32)
    # Global fading / chroma scaling
    chroma_scale = float(rng.uniform(max(0.55, 1.0 - 0.38 * strength), 1.0 + 0.18 * strength))
    lab[:, 1:] *= chroma_scale
    # Global exposure / warm-cool cast
    lab[:, 0] = np.clip(lab[:, 0] + float(rng.uniform(-7.0, 7.0) * strength), 3.0, 97.0)
    lab[:, 2] += float(rng.uniform(-4.5, 5.5) * strength)
    rgb = lab_to_rgb(lab)
    return [rgb_to_hex(c) for c in rgb]


def _perspective_coeffs(src_pts: Sequence[Tuple[float, float]], dst_pts: Sequence[Tuple[float, float]]) -> Tuple[float, ...]:
    """Solve 8-coefficient perspective transform mapping dst -> src for PIL Image.Transform.PERSPECTIVE."""
    matrix = []
    rhs = []
    for (sx, sy), (dx, dy) in zip(src_pts, dst_pts):
        matrix.append([dx, dy, 1.0, 0.0, 0.0, 0.0, -sx * dx, -sx * dy])
        matrix.append([0.0, 0.0, 0.0, dx, dy, 1.0, -sy * dx, -sy * dy])
        rhs.extend([sx, sy])
    A = np.asarray(matrix, dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    coeffs = np.linalg.solve(A, b)
    return tuple(float(c) for c in coeffs)


def _pad_or_crop_matrix(mat: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """Simulate real bounding-box margin and slight off-center framing with woven ground (index 0)."""
    H, W = mat.shape
    # Margin per side in [-0.05, +0.18] of dimension (negative = slight tight crop)
    m_top = float(rng.uniform(-0.05, 0.18))
    m_bot = float(rng.uniform(-0.05, 0.18))
    m_left = float(rng.uniform(-0.05, 0.18))
    m_right = float(rng.uniform(-0.05, 0.18))

    pt, pb = int(round(H * m_top)), int(round(H * m_bot))
    pl, pr = int(round(W * m_left)), int(round(W * m_right))

    y0 = max(0, -pt)
    y1 = H - max(0, -pb)
    x0 = max(0, -pl)
    x1 = W - max(0, -pr)
    if y1 <= y0 + 2:
        y0, y1 = 0, H
    if x1 <= x0 + 2:
        x0, x1 = 0, W
    sub = mat[y0:y1, x0:x1]
    padded = np.pad(
        sub,
        ((max(0, pt), max(0, pb)), (max(0, pl), max(0, pr))),
        mode="constant",
        constant_values=0,
    )
    return padded, (round(m_top, 3), round(m_bot, 3), round(m_left, 3), round(m_right, 3))


def render_synth_v3_crop(
    mat: np.ndarray,
    palette_hex: Optional[Sequence[str]] = None,
    *,
    out_size: int = 224,
    seed: Optional[int] = None,
    extra_palettes: Optional[Sequence[Sequence[str]]] = None,
    d8_k: Optional[int] = None,
    return_meta: bool = False,
) -> Any:
    """T-113 Synth v3: render a Kerimov knot matrix into a domain-randomized woven carpet crop.

    Applies:
      - Historical Azerbaijani school palettes + CIE L*a*b* dye-lot perturbation (or real-carpet palettes)
      - Framing jitter (off-center bbox shift & margin padding in ground wool)
      - Variable knot pitch & warp/weft anisotropy (0.80..1.25)
      - 2.5D Ghiordes wool pile shading, abrash, antique wear & sun-fading
      - Directional museum lighting gradient, white balance, rotation (±7°), perspective tilt
      - Optical defocus blur, sensor noise, and JPEG compression artifacts (Q=48..92)

    Pure numpy + Pillow (zero OpenCV dependency).
    """
    rng = np.random.default_rng(seed)
    mat_arr = np.asarray(mat, dtype=np.int16)
    if mat_arr.ndim != 2 or mat_arr.size == 0:
        raise ValueError("mat must be a non-empty 2D knot matrix")

    # 1. Palette selection & colorization
    pal_names = list(SCHOOL_PALETTES.keys())
    is_bw = int(mat_arr.max()) <= 2 and (not palette_hex or len(palette_hex) <= 3)
    pal_tag = "custom"
    if is_bw:
        pal_tag = str(rng.choice(pal_names))
        work_mat, base_pal = colorize_bw_scheme(mat_arr, palette_name=pal_tag, seed=int(rng.integers(0, 2**31 - 1)))
    else:
        work_mat = mat_arr.copy()
        use_school_remap = (not palette_hex) or (float(rng.random()) < 0.55)
        if use_school_remap:
            if extra_palettes and float(rng.random()) < 0.4:
                base_pal = list(extra_palettes[int(rng.integers(0, len(extra_palettes)))])
                pal_tag = "real_carpet"
            else:
                pal_tag = str(rng.choice(pal_names))
                base_pal = list(SCHOOL_PALETTES[pal_tag])
            # Optionally permute non-ground colors so model learns motif structure over fixed ink
            if len(base_pal) > 3 and float(rng.random()) < 0.6:
                rest = base_pal[2:]
                rng.shuffle(rest)
                base_pal = base_pal[:2] + rest
        else:
            base_pal = list(palette_hex)
            pal_tag = "scheme_original"

    pal_final = perturb_palette_lab(base_pal, rng, strength=float(rng.uniform(0.45, 1.15)))

    # 2. Framing / bbox shift & margin jitter
    framed_mat, margins = _pad_or_crop_matrix(work_mat, rng)
    H_k, W_k = framed_mat.shape

    # 3. Choose fast realistic knot resolution so rendered pile is ~out_size..1.4*out_size
    max_k = max(H_k, W_k)
    px_per_knot = max(4, min(10, int(round((out_size * float(rng.uniform(0.95, 1.35))) / max(1, max_k)))))
    abrash = float(rng.uniform(0.20, 0.85))
    plush = float(rng.uniform(0.35, 0.95))
    age = float(rng.uniform(0.0, 0.80))

    pile_rgb = render_wool_pile(
        framed_mat,
        pal_final,
        px_per_knot=px_per_knot,
        abrash_strength=abrash,
        pile_plush=plush,
        age=age,
        seed=int(rng.integers(0, 2**31 - 1)),
    )

    # 4. Random warp/weft knot density anisotropy & square canvas with ground-color padding
    aspect_jitter = float(rng.uniform(0.80, 1.25))
    ph, pw = pile_rgb.shape[:2]
    nw = max(16, int(round(pw * aspect_jitter)))
    nh = max(16, ph)
    im = Image.fromarray(pile_rgb, mode="RGB").resize((nw, nh), resample=Image.Resampling.BILINEAR)

    side = max(nw, nh)
    bg_rgb = tuple(int(np.clip(round(v), 0, 255)) for v in hex_to_rgb(pal_final[0]))
    canvas = Image.new("RGB", (side, side), bg_rgb)
    canvas.paste(im, ((side - nw) // 2, (side - nh) // 2))
    im = canvas.resize((out_size, out_size), resample=Image.Resampling.BILINEAR)

    # 5. Small rotation + perspective tilt (simulates camera angle & hand-woven waviness)
    rot_deg = float(rng.uniform(-7.0, 7.0))
    if abs(rot_deg) > 0.5:
        im = im.rotate(rot_deg, resample=Image.Resampling.BILINEAR, fillcolor=bg_rgb)

    persp = float(rng.uniform(0.0, 0.065))
    if persp > 0.008:
        s = float(out_size)
        d = s * persp
        src_pts = [(0.0, 0.0), (s, 0.0), (s, s), (0.0, s)]
        dst_pts = [
            (float(rng.uniform(-d, d)), float(rng.uniform(-d, d))),
            (s + float(rng.uniform(-d, d)), float(rng.uniform(-d, d))),
            (s + float(rng.uniform(-d, d)), s + float(rng.uniform(-d, d))),
            (float(rng.uniform(-d, d)), s + float(rng.uniform(-d, d))),
        ]
        try:
            coeffs = _perspective_coeffs(src_pts, dst_pts)
            im = im.transform((out_size, out_size), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BILINEAR)
        except np.linalg.LinAlgError:
            pass

    # 6. Directional museum lighting gradient + subtle vignette + sensor noise
    arr = np.asarray(im, dtype=np.float32)
    yy, xx = np.mgrid[0:out_size, 0:out_size].astype(np.float32) / max(1.0, float(out_size - 1))
    ang = float(rng.uniform(0.0, 2.0 * np.pi))
    grad_amp = float(rng.uniform(0.0, 0.18))
    grad = 1.0 + grad_amp * ((xx - 0.5) * np.cos(ang) + (yy - 0.5) * np.sin(ang))
    r2 = (xx - 0.5) ** 2 + (yy - 0.5) ** 2
    vig = 1.0 - float(rng.uniform(0.0, 0.16)) * r2
    wb = rng.uniform(0.92, 1.08, size=(1, 1, 3)).astype(np.float32)
    arr = arr * (grad * vig)[:, :, None] * wb
    noise_sd = float(rng.uniform(1.5, 7.5))
    arr += rng.normal(0.0, noise_sd, size=arr.shape).astype(np.float32)
    im = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # 7. Optical defocus blur & JPEG compression artifacts
    blur_r = float(rng.uniform(0.0, 1.35))
    if blur_r > 0.25:
        im = im.filter(ImageFilter.GaussianBlur(radius=blur_r))

    jpeg_q = int(rng.integers(48, 93))
    if jpeg_q < 90:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=jpeg_q)
        buf.seek(0)
        im = Image.open(buf).convert("RGB")

    out = np.asarray(im, dtype=np.uint8)
    if d8_k is not None:
        k = int(d8_k) % 8
        out = np.rot90(out, k % 4)
        if k >= 4:
            out = out[:, ::-1]
        out = np.ascontiguousarray(out)

    if not return_meta:
        return out
    return out, {
        "palette": pal_tag,
        "px_per_knot": px_per_knot,
        "abrash": round(abrash, 3),
        "age": round(age, 3),
        "aspect_jitter": round(aspect_jitter, 3),
        "rot_deg": round(rot_deg, 2),
        "persp": round(persp, 3),
        "blur_r": round(blur_r, 2),
        "jpeg_q": jpeg_q,
        "margins": margins,
        "d8_k": d8_k,
    }
