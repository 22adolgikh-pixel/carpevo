"""T-049: Родство схем (ч/б ↔ цветные семьи) и структурные теги поиска (`cps/scheme_kinship.py`).

Для 1 183 схем из `pixel_schemes_bundle_v2.json`:
  1. Определяет `is_bw` (ч/б прорисовка vs цветная схема).
  2. Назначает структурные теги `{az, en, ru}`:
     симметрия (2/4 оси), форма (октагон, ромб, круг, квадрат, звезда, полоса),
     составные признаки (`состоит из кругов/розеток`, `многоцветная`/`ч/б`, `кайма`, `медальон`).
  3. Вычисляет семьи родства (`families`) по силуэту (24x24 D4-инвариантный косинус),
     связывая одинаковые ч/б и цветные схемы в быстрый доступ.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from cps.scheme_fit import _hex_to_rgb, parse_scheme_matrix

TAG_CATALOG: Dict[str, Dict[str, str]] = {
    "sym_4": {"az": "4-oxlu simmetriya", "en": "4-axis symmetry", "ru": "симметрия 4 оси"},
    "sym_2": {"az": "2-oxlu simmetriya", "en": "2-axis symmetry", "ru": "симметрия 2 оси"},
    "octagon": {"az": "səkkizguşəli", "en": "octagon", "ru": "октагон"},
    "diamond": {"az": "romb", "en": "diamond", "ru": "ромб"},
    "circle": {"az": "dairə", "en": "circle", "ru": "круг"},
    "square": {"az": "kvadrat", "en": "square", "ru": "квадрат"},
    "star": {"az": "ulduz", "en": "star", "ru": "звезда"},
    "has_circles": {"az": "dairələrdən ibarət", "en": "composed of circles", "ru": "состоит из кругов"},
    "border": {"az": "haşiyə", "en": "border", "ru": "кайма"},
    "medallion": {"az": "göl / medalyon", "en": "medallion / gol", "ru": "медальон / гёль"},
    "bw": {"az": "qara-ağ sxem", "en": "b/w drawing", "ru": "ч/б схема"},
    "color": {"az": "rəngli sxem", "en": "color scheme", "ru": "цветная схема"},
}


def is_bw_palette(palette: Sequence[str]) -> bool:
    """Return True if all palette colors have very low saturation (R≈G≈B)."""
    for hx in palette:
        r, g, b = _hex_to_rgb(hx)
        if max(r, g, b) - min(r, g, b) > 22:
            return False
    return True


def _silhouette_vec(mat: np.ndarray, size: int = 20) -> np.ndarray:
    fg = (mat > 0).astype(np.uint8) * 255
    pil = Image.fromarray(fg).resize((size, size), Image.Resampling.BILINEAR)
    v = np.asarray(pil, dtype=np.float32) / 255.0
    return v


def _d4_variants(v: np.ndarray) -> List[np.ndarray]:
    out = []
    for k in range(4):
        rk = np.rot90(v, k=k)
        out.append(rk.reshape(-1))
        out.append(np.fliplr(rk).reshape(-1))
    # L2-normalize each
    normed = []
    for vec in out:
        n = float(np.linalg.norm(vec))
        normed.append(vec / n if n > 1e-6 else vec)
    return normed


def _count_connected_components(mask: np.ndarray) -> int:
    """Fast pure-numpy 4-connected component counter."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    cnt = 0
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not visited[y, x]:
                cnt += 1
                stack = [(y, x)]
                visited[y, x] = True
                while stack:
                    cy, cx = stack.pop()
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            stack.append((ny, nx))
    return cnt


def extract_scheme_tags(scheme: Dict[str, Any], shape_label: str = "") -> List[str]:
    """Compute structural tags for a scheme."""
    mat = parse_scheme_matrix(scheme)
    h, w = mat.shape
    fg = (mat > 0).astype(np.float32)
    tags: List[str] = []

    pal = list(scheme.get("palette") or [])
    tags.append("bw" if is_bw_palette(pal) else "color")

    # Symmetry checks on foreground mask
    if h >= 4 and w >= 4:
        lr = float(np.mean(fg == np.fliplr(fg)))
        ud = float(np.mean(fg == np.flipud(fg)))
        if lr >= 0.88 and ud >= 0.88:
            if abs(h - w) <= max(2, int(0.15 * max(h, w))):
                r90 = float(np.mean(fg == np.rot90(_resize_sq(fg, min(h, w))))) if h == w else 0.0
                if r90 >= 0.85:
                    tags.append("sym_4")
                else:
                    tags.append("sym_2")
            else:
                tags.append("sym_2")
        elif lr >= 0.88 or ud >= 0.88:
            tags.append("sym_2")

    # Shape hints from name/label
    nm = " ".join(str(scheme.get(k) or "") for k in ("name", "name_az", "section", "type", "motif")).lower()
    sl = shape_label.lower()
    if "октагон" in nm or "səkkiz" in nm or "octagon" in sl:
        tags.append("octagon")
    if "ромб" in nm or "diamond" in sl or "romb" in sl:
        tags.append("diamond")
    if "круг" in nm or "dairə" in nm or "circle" in sl or "round" in sl:
        tags.append("circle")
    if "квадрат" in nm or "kvadrat" in nm or "square" in sl:
        tags.append("square")
    if "звезд" in nm or "ulduz" in nm or "star" in sl:
        tags.append("star")
    if "haşiyə" in nm or "кайм" in nm or "border" in nm or (w >= h * 2.3 and h >= 6):
        tags.append("border")
    if "göl" in nm or "медальон" in nm or "medallion" in sl:
        tags.append("medallion")

    # Multi-component rosette / composed of circles heuristic
    if h <= 96 and w <= 96:
        n_cc = _count_connected_components(mat > 0)
        if n_cc >= 4 and ("circle" in tags or "octagon" in tags or "sym_4" in tags or "sym_2" in tags):
            tags.append("has_circles")

    return sorted(set(tags))


def _resize_sq(arr: np.ndarray, n: int) -> np.ndarray:
    pil = Image.fromarray((arr * 255).astype(np.uint8)).resize((n, n), Image.Resampling.NEAREST)
    return (np.asarray(pil) > 127).astype(np.float32)


def build_kinship_index(
    schemes: Sequence[Dict[str, Any]],
    shape_labels: Optional[Dict[str, str]] = None,
    sim_threshold: float = 0.87,
    top_k: int = 10,
) -> Dict[str, Any]:
    """Build kinship neighbors (highlighting b/w <-> color pairs) and structural tags."""
    shape_labels = shape_labels or {}
    ids: List[str] = []
    base_vecs: List[np.ndarray] = []
    d4_mats: List[np.ndarray] = []  # each (8, 400)
    bw_flags: List[bool] = []
    tags_by_id: Dict[str, List[str]] = {}

    for it in schemes:
        sid = str(it.get("id") or "")
        if not sid:
            continue
        mat = parse_scheme_matrix(it)
        if mat.size == 0 or not np.any(mat > 0):
            continue
        v = _silhouette_vec(mat, size=20)
        v_flat = v.reshape(-1)
        vn = float(np.linalg.norm(v_flat))
        v_norm = v_flat / vn if vn > 1e-6 else v_flat

        ids.append(sid)
        base_vecs.append(v_norm)
        d4_mats.append(np.stack(_d4_variants(v), axis=0))
        bw = is_bw_palette(it.get("palette") or [])
        bw_flags.append(bw)
        tags_by_id[sid] = extract_scheme_tags(it, shape_label=shape_labels.get(sid, ""))

    n = len(ids)
    kinship: Dict[str, List[Dict[str, Any]]] = {}
    bw_color_pairs: List[Dict[str, Any]] = []

    if n > 0:
        B = np.stack(base_vecs, axis=0)  # (N, 400)
        for i in range(n):
            # Fast max over 8 D4 variants of i against base B
            sims_8 = d4_mats[i] @ B.T  # (8, N)
            max_sims = sims_8.max(axis=0)
            max_sims[i] = -1.0

            # Filter candidates above threshold or top_k
            order = np.argsort(-max_sims)
            neighs = []
            for j in order[:top_k]:
                sc = float(max_sims[j])
                if sc < 0.78:
                    break
                cross_bw_color = bw_flags[i] != bw_flags[j]
                if sc >= sim_threshold or len(neighs) < 5:
                    neighs.append({
                        "id": ids[j],
                        "sim": round(sc, 4),
                        "cross_bw_color": cross_bw_color,
                    })
                if cross_bw_color and sc >= sim_threshold and ids[i] < ids[j]:
                    bw_color_pairs.append({
                        "a": ids[i],
                        "b": ids[j],
                        "sim": round(sc, 4),
                    })
            kinship[ids[i]] = neighs

    tag_counts: Dict[str, int] = defaultdict(int)
    for tlist in tags_by_id.values():
        for t in tlist:
            tag_counts[t] += 1

    bw_color_pairs.sort(key=lambda x: -x["sim"])
    return {
        "scheme_count": n,
        "bw_color_pair_count": len(bw_color_pairs),
        "bw_color_pairs": bw_color_pairs[:200],
        "tag_catalog": TAG_CATALOG,
        "tag_counts": dict(sorted(tag_counts.items(), key=lambda kv: -kv[1])),
        "tags_by_id": tags_by_id,
        "kinship": kinship,
    }
