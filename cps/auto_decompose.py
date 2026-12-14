"""T-101: One-Click Latif Auto-Decompose Orchestrator (`cps/auto_decompose.py`).

Given a rectified carpet image + Step 2 `field` / `bands` layout, proposes discrete
candidate boxes for:
  - central field medallions / fillers (`zone: "medallion"` / `"field"`),
  - corner spandrels (`zone: "spandrel"`),
  - main border repeat seed (`zone: "border"`).

Pure `numpy` + `Pillow` (< 1.5s on CPU, zero torch dependency).
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from cps.scheme_fit import _rgb_to_lab, extract_carpet_palette
except ImportError:
    from scheme_fit import _rgb_to_lab, extract_carpet_palette

try:
    from cps import knot_scale as KS
except ImportError:
    import knot_scale as KS


def _field_box_from_card(card: Optional[Dict[str, Any]], w: int, h: int) -> Tuple[float, float, float, float]:
    fld = ((card or {}).get("layout") or {}).get("field") or {}
    curves = fld.get("curves") or {}
    fw = float(fld.get("w") or w)
    fh = float(fld.get("h") or h)
    if curves and fw > 0 and fh > 0:
        def _avg(k: str, default: float) -> float:
            arr = curves.get(k) or []
            return float(np.mean(arr)) if arr else default

        l = max(0.02, min(0.45, _avg("left", 0.16 * fw) / fw))
        r = max(0.02, min(0.45, _avg("right", 0.16 * fw) / fw))
        t = max(0.02, min(0.45, _avg("top", 0.14 * fh) / fh))
        b = max(0.02, min(0.45, _avg("bot", 0.14 * fh) / fh))
        return (l, t, max(0.15, 1.0 - l - r), max(0.15, 1.0 - t - b))
    return (0.16, 0.14, 0.68, 0.72)


def _iou(a: List[float], b: List[float]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax0 + aw, bx0 + bw)
    iy1 = min(ay0 + ah, by0 + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    return inter / max(aw * ah + bw * bh - inter, 1e-6)


def _erode3(mask: np.ndarray) -> np.ndarray:
    """Fast 3x3 binary erosion in pure numpy to separate touching medallions."""
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    return (
        p[:-2, :-2] & p[:-2, 1:-1] & p[:-2, 2:]
        & p[1:-1, :-2] & p[1:-1, 1:-1] & p[1:-1, 2:]
        & p[2:, :-2] & p[2:, 1:-1] & p[2:, 2:]
    )


def _connected_motif_boxes(
    mask: np.ndarray,
    fx: float,
    fy: float,
    fw: float,
    fh: float,
    min_area_frac: float = 0.012,
    max_area_frac: float = 0.24,
) -> List[Tuple[float, List[float]]]:
    """Extract tight normalized bounding boxes of connected foreground blobs inside field mask."""
    mh, mw = mask.shape
    vis = np.zeros_like(mask, dtype=bool)
    total = float(mh * mw)
    out: List[Tuple[float, List[float]]] = []
    ys, xs = np.nonzero(mask)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if vis[sy, sx]:
            continue
        q = [(sy, sx)]
        vis[sy, sx] = True
        head = 0
        min_x = max_x = sx
        min_y = max_y = sy
        while head < len(q):
            cy, cx = q[head]
            head += 1
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < mh and 0 <= nx < mw and mask[ny, nx] and not vis[ny, nx]:
                    vis[ny, nx] = True
                    q.append((ny, nx))
        bw = (max_x - min_x + 1) / max(1.0, float(mw))
        bh = (max_y - min_y + 1) / max(1.0, float(mh))
        area_frac = len(q) / max(1.0, total)
        box_area = bw * bh
        if area_frac < min_area_frac or box_area > max_area_frac or bw < 0.06 or bh < 0.06 or bw > 0.62 or bh > 0.45:
            continue
        box = [
            round(fx + (min_x / mw) * fw, 4),
            round(fy + (min_y / mh) * fh, 4),
            round(bw * fw, 4),
            round(bh * fh, 4),
        ]
        out.append((float(box_area), box))
    out.sort(key=lambda t: -t[0])
    return out


def _scheme_fits_box_scale(
    kw: float,
    kh: float,
    box_w_px: float,
    box_h_px: float,
    scale_info: Optional[Dict[str, Any]],
    tol: float = 0.25,
) -> bool:
    """Return True if scheme dimensions (kw, kh) match box pixel size within ±tol at known px_per_knot."""
    if not scale_info or not scale_info.get("has_scale") or kw <= 0 or kh <= 0:
        return True
    exp = KS.expected_box_px((kw, kh), scale_info, tol=tol)
    if not exp:
        return True
    ew, eh = exp["w_px"], exp["h_px"]
    lo, hi = 1.0 - float(tol), 1.0 + float(tol)
    ok_direct = (ew * lo <= box_w_px <= ew * hi) and (eh * lo <= box_h_px <= eh * hi)
    ok_rot = (eh * lo <= box_w_px <= eh * hi) and (ew * lo <= box_h_px <= ew * hi)
    return bool(ok_direct or ok_rot)


def enrich_decomposed_items(
    rgb: np.ndarray,
    items: List[Dict[str, Any]],
    *,
    card: Optional[Dict[str, Any]] = None,
    scale_info: Optional[Dict[str, Any]] = None,
    smeta: Optional[Dict[str, Dict[str, Any]]] = None,
    scale_tol: float = 0.25,
) -> List[Dict[str, Any]]:
    """Enrich decomposed boxes with T-108+T-113 / T-109 banks (fallback: wool_mlp_bank.npz) and ±25% scale filter."""
    if not items:
        return items
    try:
        from cps import wool_scheme_search as WSS
    except ImportError:
        import wool_scheme_search as WSS

    searcher = WSS.get_searcher()
    motif_bank = WSS.get_motif_bank()
    if not searcher.available() and not motif_bank.available():
        return items

    H, W = rgb.shape[:2]
    bgr = rgb[:, :, ::-1]
    smeta_dict = smeta or {}

    # Also check precomputed batch mark suggestions if present on card
    batch_marks = ((card or {}).get("batch_marks") or {}) if isinstance(card, dict) else {}

    for it in items:
        box = it["box"]
        bw_px = float(box[2]) * W
        bh_px = float(box[3]) * H
        est = None
        if scale_info and scale_info.get("has_scale"):
            kx = float(scale_info.get("kx") or scale_info["px_per_knot"])
            ky = float(scale_info.get("ky") or scale_info["px_per_knot"])
            est = {"w": bw_px / max(kx, 1e-6), "h": bh_px / max(ky, 1e-6), "level": 0}

        cands = WSS.suggest_for_shape_hint(bgr, box, smeta_dict, est=est, zone=it.get("zone"), limit=6) if searcher.available() else None
        if cands and scale_info and scale_info.get("has_scale"):
            filtered = [c for c in cands if _scheme_fits_box_scale(c.get("kw") or 0, c.get("kh") or 0, bw_px, bh_px, scale_info, tol=scale_tol)]
            if filtered:
                cands = filtered
        if cands:
            top = cands[0]
            it["scheme"] = top.get("id") or ""
            it["motif"] = top.get("motif") or ""
            it["motif_text"] = top.get("az") or top.get("name") or ""
            it["angle"] = int(top.get("angle") or 0)
            it["flip"] = int(bool(top.get("flip")))
            it["engine"] = top.get("engine") or searcher.engine_name
        elif batch_marks and it.get("id") in batch_marks:
            bm = batch_marks[it["id"]]
            if bm.get("scheme_cands"):
                it["scheme"] = bm["scheme_cands"][0].get("id") or ""
                it["engine"] = "scheme_bridge_t108"
            if bm.get("motif_cands"):
                it["motif"] = bm["motif_cands"][0].get("motif") or ""
                it["motif_text"] = bm["motif_cands"][0].get("name") or ""
    return items


def auto_decompose_carpet(
    rgb: np.ndarray,
    card: Optional[Dict[str, Any]] = None,
    max_field_motifs: int = 6,
    target_scheme_wh: Optional[Tuple[int, int]] = None,
    scale_tol: float = 0.25,
    schemes_map: Optional[Dict[str, Any]] = None,
    work_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a fast 1-click decomposition draft (field medallions/motifs + main border seed) with T-123 scale filter."""
    t0 = time.time()
    H, W = rgb.shape[:2]
    fx, fy, fw, fh = _field_box_from_card(card, W, H)
    scale_info = (
        KS.compute_rug_px_per_knot(card, W, H, schemes_map=schemes_map, work_dir=work_dir)
        if card
        else {"has_scale": False, "n_anchors": 0, "px_per_knot": None, "kx": None, "ky": None, "anchors": []}
    )
    has_scale = bool(scale_info.get("has_scale"))

    # Downsample central field to ~160px on long side for fast Lab foreground segmentation
    x0 = max(0, int(round(fx * W)))
    y0 = max(0, int(round(fy * H)))
    x1 = min(W, max(x0 + 8, int(round((fx + fw) * W))))
    y1 = min(H, max(y0 + 8, int(round((fy + fh) * H))))
    field_rgb = rgb[y0:y1, x0:x1]

    from PIL import Image
    fh_px, fw_px = field_rgb.shape[:2]
    sc = min(1.0, 140.0 / max(fh_px, fw_px, 1))
    sw, sh = max(24, int(round(fw_px * sc))), max(24, int(round(fh_px * sc)))
    small = np.asarray(Image.fromarray(field_rgb).resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)
    lab = _rgb_to_lab(small)
    bg_lab = np.median(lab.reshape(-1, 3), axis=0)
    dist = np.linalg.norm(lab - bg_lab[None, None, :], axis=-1)
    cands: List[Tuple[float, List[float]]] = []
    for pct, use_erode in ((68, False), (76, True), (84, True)):
        thr = float(max(12.0, np.percentile(dist, pct)))
        fg_mask = dist >= thr
        if use_erode:
            fg_mask = _erode3(fg_mask)
        cands = _connected_motif_boxes(fg_mask, fx, fy, fw, fh)
        if cands:
            break
    picked: List[Dict[str, Any]] = []
    filtered_out = 0
    ts_tag = int(time.time())
    for idx, (area, box) in enumerate(cands):
        if any(_iou(box, p["box"]) > 0.45 for p in picked):
            continue
        if has_scale and not KS.box_matches_scale(box, W, H, scale_info, expected_knots_wh=target_scheme_wh, tol=scale_tol):
            filtered_out += 1
            continue
        cx = box[0] + box[2] / 2.0
        cy = box[1] + box[3] / 2.0
        rel_x = abs(cx - (fx + fw / 2.0)) / max(fw / 2.0, 1e-4)
        rel_y = abs(cy - (fy + fh / 2.0)) / max(fh / 2.0, 1e-4)
        if area >= 0.08 and rel_x < 0.35 and rel_y < 0.35:
            zone = "medallion"
        elif rel_x > 0.60 and rel_y > 0.60:
            zone = "spandrel"
        else:
            zone = "field"
        picked.append({
            "id": f"m_latif_{ts_tag}_{len(picked)}",
            "box": box,
            "zone": zone,
            "score": round(min(0.95, 0.55 + area), 3),
            "certainty": "sure" if area >= 0.06 else "maybe",
            "source": "latif_auto_decompose",
        })
        if len(picked) >= max_field_motifs:
            break

    # Add a main border repeat seed on top border band if field doesn't cover whole image
    if fy >= 0.05:
        bw_seed = round(min(0.24, max(0.08, fy * 1.15)), 4)
        bh_seed = round(max(0.04, fy * 0.78), 4)
        b_box = [round(fx + fw * 0.25, 4), round(max(0.01, fy * 0.11), 4), bw_seed, bh_seed]
        if not has_scale or KS.box_matches_scale(b_box, W, H, scale_info, expected_knots_wh=target_scheme_wh, tol=scale_tol):
            picked.append({
                "id": f"m_latif_{ts_tag}_b0",
                "box": b_box,
                "zone": "border",
                "score": 0.72,
                "certainty": "maybe",
                "source": "latif_auto_decompose",
            })

    pal_rgb, _ = extract_carpet_palette(rgb, k_max=6)
    palette_hex = [f"#{int(c[0]):02x}{int(c[1]):02x}{int(c[2]):02x}" for c in pal_rgb]
    return {
        "field_box": [round(fx, 4), round(fy, 4), round(fw, 4), round(fh, 4)],
        "palette": palette_hex,
        "items": picked,
        "scale": scale_info,
        "scale_filter_applied": has_scale,
        "scale_filtered_out": filtered_out,
        "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
    }
