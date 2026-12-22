"""T-131 & T-144: Hybrid T1 Repeat Search + Multi-Exemplar DINOv3 T-109 Reranker.

Combines:
  1. Hi-Res tiled OpenCV template matching (`cps/rug_match.py:find_repeats_hires`)
  2. 2D translational lattice proposals (`cps/field_lattice.py`, T-110) with local snapping
  3. Carpet symmetry-axis proposals (L<->R, T<->B, 180 deg) with local verification
  4. Zone filtering (field vs border via `layout.field` / `layout.bounds` / `cps/band_zone.py`)
  5. Physical `px/knot` scale filtering (`cps/knot_scale.py`, T-123)
  6. Multi-exemplar DINOv3 T-109 reranking (`max` over all confirmed frames + variants/mutations,
     with pure-CPU structural Lab-gradient fallback when torch/DINOv3 is unavailable)
  7. Two-tier output split: `confident` (`>= 0.80`) and `mutation` (`0.60 - 0.80`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from cps import band_zone as BZ
    from cps import field_lattice as FL
    from cps import knot_scale as KS
    from cps import repeat_ensemble as RE
    from cps.repeat_refs import _variant_refs
    from cps import rug_match as RM
except ImportError:
    import band_zone as BZ
    import field_lattice as FL
    import knot_scale as KS
    import repeat_ensemble as RE
    from repeat_refs import _variant_refs
    import rug_match as RM

CONFIDENT_THR = 0.80
MUTATION_THR = 0.60

_FIELD_ZONES = {"field", "medallion", "spandrel", "corner"}
_BORDER_ZONES = {"border", "ana_hashiye", "kicik_hashiye", "medaxil", "kunc", "guard", "minor"}


def filter_candidates_by_knot_scale(
    candidates: Sequence[Dict[str, Any]],
    exemplar_box: Sequence[float],
    img_w: int,
    img_h: int,
    *,
    card: Optional[Dict[str, Any]] = None,
    tol: float = 0.30,
) -> List[Dict[str, Any]]:
    """Filter repeat proposals so their size matches the exemplar & `px/knot` scale within `±tol` (default ±30%)."""
    ex_w_px = max(1.0, float(exemplar_box[2]) * float(img_w))
    ex_h_px = max(1.0, float(exemplar_box[3]) * float(img_h))

    # Optional physical knot-scale check via cps/knot_scale.py
    scale_info = None
    ex_knots = None
    if card is not None and img_w > 0 and img_h > 0:
        try:
            scale_info = KS.rug_scale(card, int(img_w), int(img_h))
            ex_knots = KS.selection_knots(card, exemplar_box, int(img_w), int(img_h))
        except Exception:
            scale_info = None
            ex_knots = None

    exp_w_px, exp_h_px = ex_w_px, ex_h_px
    if scale_info and scale_info.get("has_scale") and ex_knots and ex_knots.get("w") and ex_knots.get("h"):
        exp = KS.expected_box_px((float(ex_knots["w"]), float(ex_knots["h"])), scale_info, tol=tol)
        if exp and exp.get("w_px") and exp.get("h_px"):
            exp_w_px = float(exp["w_px"])
            exp_h_px = float(exp["h_px"])

    lo = max(0.05, 1.0 - float(tol))
    hi = 1.0 + float(tol)
    kept: List[Dict[str, Any]] = []
    for c in candidates:
        b = c.get("box")
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            continue
        bw_px = max(1.0, float(b[2]) * float(img_w))
        bh_px = max(1.0, float(b[3]) * float(img_h))
        ok_direct = (exp_w_px * lo <= bw_px <= exp_w_px * hi) and (exp_h_px * lo <= bh_px <= exp_h_px * hi)
        ok_rot = (exp_h_px * lo <= bw_px <= exp_h_px * hi) and (exp_w_px * lo <= bh_px <= exp_w_px * hi)
        if not (ok_direct or ok_rot):
            continue
        ratio = (bw_px * bh_px) / max(1.0, exp_w_px * exp_h_px)
        item = dict(c)
        item["scale_ratio"] = round(float(ratio), 4)
        item["scale_ok"] = True
        kept.append(item)
    return kept


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        nrm = float(np.linalg.norm(arr))
        return arr / max(nrm, 1e-8)
    nrms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(nrms, 1e-8)


def rerank_with_dinov3(
    candidates: Sequence[Dict[str, Any]],
    exemplar_emb: Optional[np.ndarray],
    cand_embs: Optional[np.ndarray],
    *,
    det_weight: float = 0.45,
    emb_weight: float = 0.55,
    min_sim: float = 0.0,
) -> List[Dict[str, Any]]:
    """Rerank repeat candidates by combining detector confidence with DINOv3 T-109 cosine similarity."""
    if not candidates:
        return []
    if exemplar_emb is None or cand_embs is None or len(cand_embs) != len(candidates):
        out = [dict(c) for c in candidates]
        out.sort(key=lambda d: -float(d.get("score") or 0.0))
        return out

    ex = _l2_normalize(exemplar_emb.reshape(-1))
    ce = _l2_normalize(np.asarray(cand_embs, dtype=np.float32))
    sims = ce @ ex

    w_sum = max(1e-8, float(det_weight) + float(emb_weight))
    dw = float(det_weight) / w_sum
    ew = float(emb_weight) / w_sum

    out: List[Dict[str, Any]] = []
    for c, raw_sim in zip(candidates, sims.tolist()):
        cos_sim = float(raw_sim)
        if cos_sim < float(min_sim):
            continue
        det_sc = float(c.get("score") or 0.5)
        sim_sc = max(0.0, min(1.0, cos_sim))
        fused = dw * det_sc + ew * sim_sc
        item = dict(c)
        item["det_score"] = round(det_sc, 4)
        item["cos_sim"] = round(cos_sim, 4)
        item["score"] = round(float(fused), 4)
        out.append(item)

    out.sort(key=lambda d: -float(d.get("score") or 0.0))
    return out


def select_dev_rows(gold: Dict[str, Any], dev_set_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Collect dev rows for T1 from `gold.json` (`split == 'dev'`) cross-checked with optional `dev_set.json`."""
    t1_rows = list(gold.get("T1") or [])
    dev_rows = [r for r in t1_rows if r.get("split") == "dev"]
    if dev_set_path and dev_set_path.exists():
        try:
            ds = json.loads(dev_set_path.read_text(encoding="utf-8"))
            dev_rids = {str(x.get("rid")) for x in (ds.get("rugs") or []) if isinstance(x, dict) and x.get("rid")}
            seen = {(r["rid"], r["group"]) for r in dev_rows}
            for r in t1_rows:
                if r.get("split") != "test" and r.get("rid") in dev_rids and (r["rid"], r["group"]) not in seen:
                    dev_rows.append(r)
                    seen.add((r["rid"], r["group"]))
        except Exception:
            pass
    return dev_rows


def tune_threshold_on_dev(
    dev_rows: Sequence[Dict[str, Any]],
    scored_by_key: Dict[Tuple[str, str], List[Dict[str, Any]]],
    *,
    grid: Optional[Sequence[float]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Select score threshold maximizing F1 on `dev_rows`."""
    try:
        from cps.tools.bench import score as S
    except ImportError:
        from tools.bench import score as S

    thr_grid = list(grid or [round(0.10 + 0.05 * i, 2) for i in range(17)])
    if not dev_rows:
        return 0.50, {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    best_thr = thr_grid[0]
    best_agg = {"precision": 0.0, "recall": 0.0, "f1": -1.0}
    for thr in thr_grid:
        preds = [
            {
                "task": "T1",
                "rid": r["rid"],
                "group": r["group"],
                "boxes": [it["box"] for it in scored_by_key.get((r["rid"], r["group"]), []) if float(it.get("score") or 0.0) >= thr],
            }
            for r in dev_rows
        ]
        agg = S.aggregate("T1", S.per_example("T1", list(dev_rows), preds))
        if agg["f1"] > best_agg["f1"]:
            best_agg = agg
            best_thr = float(thr)
    return best_thr, best_agg


# ---------------- T-144: Hybrid T1 Repeat Pipeline ----------------


def resolve_field_rect(card: Optional[Dict[str, Any]]) -> Tuple[Optional[Tuple[float, float, float, float]], bool]:
    """Extract central field rect `(x0, y0, x1, y1)` in normalized `[0, 1]` carpet coords.

    Supports `layout.field` (both `curves` insets and `{x,y,w,h}`/`{x1,y1,x2,y2}`),
    `layout.bounds` + `layout.rings`, and `layout.nofield`.
    Returns `(rect_or_none, is_confident)`.
    """
    lay = (card or {}).get("layout") or {}
    if lay.get("nofield"):
        return (0.0, 0.0, 1.0, 1.0), True

    fld = lay.get("field")
    if isinstance(fld, dict):
        if fld.get("none") or fld.get("no_border"):
            return (0.0, 0.0, 1.0, 1.0), True
        cv = fld.get("curves")
        W = float(fld.get("w") or 0.0)
        H = float(fld.get("h") or 0.0)
        if isinstance(cv, dict) and W > 0 and H > 0:
            try:
                av = lambda k: sum(float(v) for v in cv[k]) / max(1, len(cv[k]))
                x0 = av("left") / W
                y0 = av("top") / H
                x1 = 1.0 - av("right") / W
                y1 = 1.0 - av("bot") / H
                if 0.0 <= x0 < 0.45 and 0.0 <= y0 < 0.45 and 0.55 < x1 <= 1.0 and 0.55 < y1 <= 1.0:
                    return (float(x0), float(y0), float(x1), float(y1)), True
            except Exception:
                pass
        frect = BZ._field_rect(fld)
        if frect is not None:
            return frect, True
    elif isinstance(fld, (list, tuple)) and len(fld) == 4:
        frect = BZ._field_rect(fld)
        if frect is not None:
            return frect, True

    bounds = lay.get("bounds") or []
    rings = [str(x or "").strip().lower() for x in (lay.get("rings") or [])]
    if isinstance(bounds, list) and bounds and (not rings or "field" in rings):
        inner = bounds[-1] if isinstance(bounds[-1], dict) else None
        if inner and "ix" in inner and "iy" in inner:
            try:
                ix, iy = float(inner["ix"]), float(inner["iy"])
                if 0.0 < ix < 0.45 and 0.0 < iy < 0.45:
                    return (ix, iy, 1.0 - ix, 1.0 - iy), True
            except (TypeError, ValueError):
                pass
    return None, False


def macro_zone_name(zone: Any) -> str:
    """Collapse detailed carpet zone names into macro-zone: `'field'`, `'border'`, or `'unknown'`."""
    z = str(zone or "").strip().lower()
    if z in _FIELD_ZONES:
        return "field"
    if z in _BORDER_ZONES:
        return "border"
    return "unknown"


def classify_box_macro_zone(
    box: Sequence[float],
    *,
    card: Optional[Dict[str, Any]] = None,
    field_rect: Optional[Tuple[float, float, float, float]] = None,
    margin: float = 0.02,
    fallback_zone: Optional[str] = None,
) -> str:
    """Classify normalized `[x, y, w, h]` into `'field'`, `'border'`, or `'unknown'`."""
    frect = field_rect
    if frect is None and card is not None:
        frect, _ = resolve_field_rect(card)
    if frect is not None:
        fx0, fy0, fx1, fy1 = frect
        cx = float(box[0]) + float(box[2]) * 0.5
        cy = float(box[1]) + float(box[3]) * 0.5
        if (fx0 - margin) <= cx <= (fx1 + margin) and (fy0 - margin) <= cy <= (fy1 + margin):
            return "field"
        return "border"
    if card is not None:
        try:
            z = BZ.classify_box_zone(
                {"x": float(box[0]), "y": float(box[1]), "w": float(box[2]), "h": float(box[3])},
                card,
            ).get("zone")
            mz = macro_zone_name(z)
            if mz != "unknown":
                return mz
        except Exception:
            pass
    return macro_zone_name(fallback_zone)


def filter_candidates_by_zone(
    candidates: Sequence[Dict[str, Any]],
    exemplar_boxes: Sequence[Sequence[float]],
    *,
    card: Optional[Dict[str, Any]] = None,
    exemplar_zone: Optional[str] = None,
    margin: float = 0.02,
    anyzone: bool = False,
) -> Tuple[List[Dict[str, Any]], int]:
    """Filter repeat candidates so field exemplars stay in the field and border exemplars stay in the border."""
    if not candidates:
        return [], 0
    if anyzone:
        return [dict(c) for c in candidates], 0

    frect, has_layout = resolve_field_rect(card)
    target_macro = macro_zone_name(exemplar_zone)
    if target_macro == "unknown" and has_layout and exemplar_boxes:
        target_macro = classify_box_macro_zone(exemplar_boxes[0], card=card, field_rect=frect, margin=margin)

    if not has_layout or target_macro == "unknown" or frect == (0.0, 0.0, 1.0, 1.0):
        out = []
        for c in candidates:
            item = dict(c)
            item.setdefault("zone", target_macro if target_macro != "unknown" else "unknown")
            item["zone_ok"] = True
            out.append(item)
        return out, 0

    kept: List[Dict[str, Any]] = []
    dropped = 0
    for c in candidates:
        b = c.get("box")
        if not isinstance(b, (list, tuple)) or len(b) < 4:
            continue
        cz = classify_box_macro_zone(b, card=card, field_rect=frect, margin=margin)
        if cz != "unknown" and cz != target_macro:
            dropped += 1
            continue
        item = dict(c)
        item["zone"] = cz
        item["zone_ok"] = True
        kept.append(item)
    return kept, dropped


def _boxes_overlap_existing(box: Sequence[float], existing: Sequence[Sequence[float]], thr: float = 0.35, nest: float = 3.0) -> bool:
    bx, by, bw, bh = [float(v) for v in box[:4]]
    ba = max(1e-8, bw * bh)
    for eb in existing:
        if not isinstance(eb, (list, tuple)) or len(eb) < 4:
            continue
        ex, ey, ew, eh = [float(v) for v in eb[:4]]
        ea = max(1e-8, ew * eh)
        if nest and max(ba, ea) > nest * min(ba, ea):
            continue
        ix = max(0.0, min(bx + bw, ex + ew) - max(bx, ex))
        iy = max(0.0, min(by + bh, ey + eh) - max(by, ey))
        if (ix * iy) / min(ba, ea) > thr:
            return True
    return False


def generate_lattice_proposals(
    img: np.ndarray,
    exemplar_boxes: Sequence[Sequence[float]],
    *,
    card: Optional[Dict[str, Any]] = None,
    exclude: Sequence[Sequence[float]] = (),
    templates: Optional[List[Tuple[int, Any]]] = None,
    min_cv_score: float = 0.28,
    loose: bool = False,
    max_candidates: int = 120,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Generate locally-aligned T-110 2D translational lattice repeat candidates for repeating fields."""
    if img is None or img.size == 0 or not exemplar_boxes:
        return [], {"has_lattice": False, "reason": "empty_input"}
    H0, W0 = img.shape[:2]
    frect, has_layout = resolve_field_rect(card)
    if frect is not None and frect != (0.0, 0.0, 1.0, 1.0):
        fx0, fy0, fx1, fy1 = frect
    else:
        fx0, fy0, fx1, fy1 = 0.12, 0.12, 0.88, 0.88
    fw, fh = max(0.1, fx1 - fx0), max(0.1, fy1 - fy0)

    # Only run 2D field lattice if at least one exemplar center sits inside the field rect
    in_field = [
        b for b in exemplar_boxes
        if (fx0 - 0.02) <= (b[0] + b[2] * 0.5) <= (fx1 + 0.02)
        and (fy0 - 0.02) <= (b[1] + b[3] * 0.5) <= (fy1 + 0.02)
    ]
    if not in_field:
        return [], {"has_lattice": False, "reason": "seed_outside_field"}

    x0_px, y0_px = max(0, int(round(fx0 * W0))), max(0, int(round(fy0 * H0)))
    x1_px, y1_px = min(W0, int(round(fx1 * W0))), min(H0, int(round(fy1 * H0)))
    field_crop = img[y0_px:y1_px, x0_px:x1_px]
    lat = FL.estimate_field_lattice(field_crop, min_score=0.24)
    if not lat.get("has_lattice"):
        return [], lat

    if templates is None:
        bw = float(np.median([b[2] for b in exemplar_boxes])) * W0
        bh = float(np.median([b[3] for b in exemplar_boxes])) * H0
        s = min(1.0, 56.0 / max(1.0, max(bw, bh)))
        templates = RM._extract_hires_templates(img, exemplar_boxes, s, dedup_thr=0.94, loose=loose)
    if not templates:
        return [], lat

    raw_nodes: List[Dict[str, Any]] = []
    for seed in in_field[:4]:
        raw_nodes.extend(
            FL.generate_lattice_candidates(
                seed,
                lat,
                field_box=(fx0, fy0, fw, fh),
                margin=0.03,
                max_candidates=max_candidates,
            )
        )

    # Deduplicate overlapping lattice nodes across multiple seeds before local snapping
    dedup_nodes: List[Dict[str, Any]] = []
    ex_all = list(exclude) + list(exemplar_boxes)
    for n in raw_nodes:
        nb = n["box"]
        if _boxes_overlap_existing(nb, ex_all, thr=0.35):
            continue
        if any(RE.box_iou(nb, prev["box"]) >= 0.45 for prev in dedup_nodes):
            continue
        dedup_nodes.append(n)
        if len(dedup_nodes) >= max_candidates:
            break

    bw = float(np.median([b[2] for b in exemplar_boxes])) * W0
    bh = float(np.median([b[3] for b in exemplar_boxes])) * H0
    s_ref = min(1.0, 56.0 / max(1.0, max(bw, bh)))

    aligned: List[Dict[str, Any]] = []
    for n in dedup_nodes:
        loc = RM.refine_box_local(
            img,
            templates,
            n["box"],
            s=s_ref,
            angles_flips=RM.TF if loose else [(0, 0), (180, 0), (0, 1), (180, 1), (90, 0), (270, 0)],
            scales=(0.92, 1.0, 1.08),
            margin_frac=0.25,
            loose=loose,
        )
        if not loc or loc["score"] < float(min_cv_score):
            continue
        if _boxes_overlap_existing(loc["box"], ex_all, thr=0.35):
            continue
        # Combine lattice prior score and local visual template score
        lat_sc = float(lat.get("score") or 0.35)
        comb = min(1.0, 0.72 * float(loc["score"]) + 0.28 * min(1.0, lat_sc * 1.4))
        aligned.append({
            "box": loc["box"],
            "score": round(comb, 4),
            "cv_score": loc["score"],
            "shape_score": loc["shape_score"],
            "angle": loc["angle"],
            "flip": loc["flip"],
            "tpl_idx": loc["tpl_idx"],
            "on_lattice": True,
            "source": "lattice",
        })
    return aligned, lat


def _mirror_box_sym(
    box: Sequence[float],
    fn: Callable[[float, float], Tuple[float, float]],
    Hf: Optional[np.ndarray] = None,
    Hb: Optional[np.ndarray] = None,
) -> Optional[List[float]]:
    x, y, w, h = [float(v) for v in box[:4]]
    if Hf is not None and Hb is not None:
        pts = np.float32([[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]])
        u_pts = cv2.perspectiveTransform(pts, Hf)[0]
        m_pts = np.float32([[fn(float(u), float(v)) for u, v in u_pts]])
        b_pts = cv2.perspectiveTransform(m_pts, Hb)[0]
        x0, y0 = float(b_pts[:, 0].min()), float(b_pts[:, 1].min())
        x1, y1 = float(b_pts[:, 0].max()), float(b_pts[:, 1].max())
    else:
        c_pts = [fn(px, py) for px, py in ((x, y), (x + w, y), (x + w, y + h), (x, y + h))]
        xs = [p[0] for p in c_pts]
        ys = [p[1] for p in c_pts]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    x0 = max(0.0, min(1.0, x0))
    y0 = max(0.0, min(1.0, y0))
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    if x1 - x0 <= 0.004 or y1 - y0 <= 0.004:
        return None
    return [round(x0, 5), round(y0, 5), round(x1 - x0, 5), round(y1 - y0, 5)]


def generate_symmetry_proposals(
    img: np.ndarray,
    exemplar_boxes: Sequence[Sequence[float]],
    *,
    card: Optional[Dict[str, Any]] = None,
    exclude: Sequence[Sequence[float]] = (),
    templates: Optional[List[Tuple[int, Any]]] = None,
    min_cv_score: float = 0.34,
    loose: bool = False,
    use_quad: bool = False,
) -> List[Dict[str, Any]]:
    """Generate symmetry-axis proposals (L<->R, T<->B, 180 deg) with local OpenCV verification."""
    if img is None or img.size == 0 or not exemplar_boxes:
        return []
    H0, W0 = img.shape[:2]
    Hf = Hb = None
    if use_quad:
        q = ((card or {}).get("layout") or {}).get("quad") or (((card or {}).get("auto") or {}).get("ref_quad") or {}).get("quad")
        if q and len(q) == 4:
            Qp = np.float32([[float(p[0]), float(p[1])] for p in q])
            U = np.float32([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
            Hf = cv2.getPerspectiveTransform(Qp, U)
            Hb = cv2.getPerspectiveTransform(U, Qp)

    if templates is None:
        bw = float(np.median([b[2] for b in exemplar_boxes])) * W0
        bh = float(np.median([b[3] for b in exemplar_boxes])) * H0
        s = min(1.0, 56.0 / max(1.0, max(bw, bh)))
        templates = RM._extract_hires_templates(img, exemplar_boxes, s, dedup_thr=0.94, loose=loose)
    if not templates:
        return []

    bw = float(np.median([b[2] for b in exemplar_boxes])) * W0
    bh = float(np.median([b[3] for b in exemplar_boxes])) * H0
    s_ref = min(1.0, 56.0 / max(1.0, max(bw, bh)))

    sym_axes = (
        ("lr", lambda u, v: (1.0 - u, v), (0, 1)),
        ("tb", lambda u, v: (u, 1.0 - v), (180, 1)),
        ("rot180", lambda u, v: (1.0 - u, 1.0 - v), (180, 0)),
    )
    ex_all = list(exclude) + list(exemplar_boxes)
    out: List[Dict[str, Any]] = []
    seen_boxes: List[List[float]] = []

    for idx_ex, ex_b in enumerate(exemplar_boxes[:8]):
        for sym_why, fn, (ra, rf) in sym_axes:
            pb = _mirror_box_sym(ex_b, fn, Hf=Hf, Hb=Hb)
            if pb is None or RE.box_iou(pb, ex_b) >= 0.30:
                continue
            if _boxes_overlap_existing(pb, ex_all, thr=0.35):
                continue
            loc = RM.refine_box_local(
                img,
                templates,
                pb,
                s=s_ref,
                angles_flips=[(ra, rf), (0, 0), (180, 0), (0, 1), (180, 1)],
                scales=(0.92, 1.0, 1.08),
                margin_frac=0.22,
                loose=loose,
            )
            if not loc or loc["score"] < float(min_cv_score):
                continue
            bb = loc["box"]
            if _boxes_overlap_existing(bb, ex_all, thr=0.35):
                continue
            if any(RE.box_iou(bb, sb) >= 0.45 for sb in seen_boxes):
                continue
            seen_boxes.append(bb)
            out.append({
                "box": bb,
                "score": loc["score"],
                "shape_score": loc["shape_score"],
                "angle": loc["angle"],
                "flip": loc["flip"],
                "tpl_idx": loc["tpl_idx"],
                "sym_axis": sym_why,
                "sym_ref_idx": idx_ex,
                "source": "symmetry",
            })
    return out


def merge_hybrid_candidates(
    proposals_by_source: Dict[str, Sequence[Dict[str, Any]]],
    *,
    exclude: Sequence[Sequence[float]] = (),
    iou_thr: float = 0.38,
) -> List[Dict[str, Any]]:
    """Fuse proposals from `hires_cv`, `lattice`, and `symmetry`, preserving highest-precision boxes and multi-source votes."""
    source_priority = {"hires_cv": 3, "symmetry": 2, "lattice": 1}
    flat: List[Tuple[str, Dict[str, Any], float]] = []
    for src, items in proposals_by_source.items():
        for it in items or ():
            b = it.get("box")
            if not isinstance(b, (list, tuple)) or len(b) < 4:
                continue
            sc = float(it.get("score") or 0.0)
            flat.append((src, dict(it), sc))

    flat.sort(key=lambda t: (-source_priority.get(t[0], 0), -t[2]))
    clusters: List[Dict[str, Any]] = []

    for src, it, sc in flat:
        b = [float(v) for v in it["box"][:4]]
        if _boxes_overlap_existing(b, exclude, thr=0.35):
            continue
        best_c = None
        best_iou = iou_thr
        for c in clusters:
            ov = RE.box_iou(c["box"], b)
            if ov >= best_iou:
                best_iou = ov
                best_c = c
        if best_c is None:
            rec = dict(it)
            rec["box"] = [round(v, 5) for v in b]
            rec["sources"] = [src]
            rec["source_scores"] = {src: round(sc, 4)}
            rec["votes"] = 1
            clusters.append(rec)
        else:
            best_c["source_scores"][src] = max(best_c["source_scores"].get(src, 0.0), round(sc, 4))
            if src not in best_c["sources"]:
                best_c["sources"].append(src)
                best_c["sources"].sort()
            best_c["votes"] = len(best_c["sources"])
            if sc > float(best_c.get("score") or 0.0):
                best_c["score"] = round(sc, 4)
            if "shape_score" in it:
                best_c["shape_score"] = max(float(best_c.get("shape_score") or 0.0), float(it["shape_score"]))
            if it.get("on_lattice"):
                best_c["on_lattice"] = True
            if it.get("sym_axis") and not best_c.get("sym_axis"):
                best_c["sym_axis"] = it["sym_axis"]

    for c in clusters:
        c["det_score"] = round(float(c.get("score") or 0.0), 4)
    clusters.sort(key=lambda d: (-int(d.get("votes") or 1), -float(d.get("score") or 0.0)))
    return clusters


# ---------------- CPU Motif Descriptor & Multi-Exemplar Reranker ----------------

_ELLIPSE_MASK_CACHE: Dict[Tuple[int, int, int], np.ndarray] = {}


def _ellipse_mask(S: int, rx: int, ry: int) -> np.ndarray:
    key = (S, rx, ry)
    m = _ELLIPSE_MASK_CACHE.get(key)
    if m is None:
        m = np.zeros((S, S), np.float32)
        cv2.ellipse(m, (S // 2, S // 2), (max(2, rx), max(2, ry)), 0, 0, 360, 1.0, -1)
        if len(_ELLIPSE_MASK_CACHE) > 256:
            _ELLIPSE_MASK_CACHE.clear()
        _ELLIPSE_MASK_CACHE[key] = m
    return m


def _crop_motif_patch(img: np.ndarray, box: Sequence[float], S: int = 48, ctx: float = 0.08) -> Tuple[np.ndarray, np.ndarray]:
    H, W = img.shape[:2]
    bx, by, bw, bh = [float(v) for v in box[:4]]
    cx = (bx + bw * 0.5) * W
    cy = (by + bh * 0.5) * H
    side = max(4.0, max(bw * W, bh * H) * (1.0 + 2.0 * ctx))
    M = np.array([[side / S, 0.0, cx - side * 0.5], [0.0, side / S, cy - side * 0.5]], np.float32)
    patch = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    rx = int(round((bw * W / side) * S * 0.5))
    ry = int(round((bh * H / side) * S * 0.5))
    return patch, _ellipse_mask(S, rx, ry)


def _masked_zero_mean_norm(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero-mean ONLY over masked foreground (`mask > 0.2`) per channel, keeping background 0."""
    m_bool = mask > 0.2
    out = arr.astype(np.float32, copy=True)
    if out.ndim == 2:
        if m_bool.any():
            mu = float(out[m_bool].mean())
            out = np.where(m_bool, out - mu, 0.0)
        nrm = float(np.linalg.norm(out))
        return (out / max(1e-6, nrm)).reshape(-1)
    for c in range(out.shape[2]):
        ch = out[:, :, c]
        if m_bool.any():
            mu = float(ch[m_bool].mean())
            out[:, :, c] = np.where(m_bool, ch - mu, 0.0)
    flat = out.reshape(-1)
    nrm = float(np.linalg.norm(flat))
    return flat / max(1e-6, nrm)


def _descriptor_from_patch(patch_bgr: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(full_vec, shape_vec)`: color-swap-invariant shape descriptor + full Lab appearance."""
    lab = cv2.cvtColor(cv2.GaussianBlur(patch_bgr, (0, 0), 0.7), cv2.COLOR_BGR2LAB).astype(np.float32)

    # 1. 4-orientation Lab gradient magnitudes (color-swap invariant, masked zero-mean) -> 8x8x4 = 256 dims
    gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3)
    mx = np.linalg.norm(gx, axis=-1)
    my = np.linalg.norm(gy, axis=-1)
    md1 = np.linalg.norm((gx + gy) * 0.7071, axis=-1)
    md2 = np.linalg.norm((gx - gy) * 0.7071, axis=-1)
    orient = np.log1p(np.stack([mx, my, md1, md2], axis=-1) / 12.0)
    orient_s = cv2.resize(orient, (8, 8), interpolation=cv2.INTER_AREA)
    mask_8 = cv2.resize(mask, (8, 8), interpolation=cv2.INTER_AREA)
    hog = _masked_zero_mean_norm(orient_s, mask_8)

    # 2. Contrast saliency map inside ellipse (invariant to inverted dark<->light) -> 12x12 = 144 dims
    border_pix = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]], axis=0)
    bg = np.median(border_pix, axis=0)
    sal = np.linalg.norm(lab - bg[None, None, :], axis=-1)
    sal_s = cv2.resize(sal, (12, 12), interpolation=cv2.INTER_AREA)
    mask_12 = cv2.resize(mask, (12, 12), interpolation=cv2.INTER_AREA)
    sal_v = _masked_zero_mean_norm(sal_s, mask_12)

    # 3. Per-channel masked Lab appearance -> 10x10x3 = 300 dims
    lab_s = cv2.resize(lab, (10, 10), interpolation=cv2.INTER_AREA)
    mask_10 = cv2.resize(mask, (10, 10), interpolation=cv2.INTER_AREA)
    app_v = _masked_zero_mean_norm(lab_s, mask_10)

    shape_vec = np.concatenate([hog * 1.0, sal_v * 0.85]).astype(np.float32)
    shape_vec /= max(1e-6, float(np.linalg.norm(shape_vec)))

    full_vec = np.concatenate([hog * 1.0, sal_v * 0.85, app_v * 0.45]).astype(np.float32)
    full_vec /= max(1e-6, float(np.linalg.norm(full_vec)))
    return full_vec, shape_vec


def extract_cpu_motif_embeddings(
    img: np.ndarray,
    boxes: Sequence[Sequence[float]],
    *,
    include_rot: bool = False,
    patch_size: int = 48,
    return_shape: bool = False,
) -> Any:
    """Fast pure-CPU structural+appearance crop descriptors for `boxes` (optionally all 8 D4 rotations)."""
    if img is None or img.size == 0 or not boxes:
        empty = np.zeros((0, 700), dtype=np.float32)
        if return_shape:
            return empty, np.zeros((0, 400), dtype=np.float32)
        return empty
    vecs: List[np.ndarray] = []
    svecs: List[np.ndarray] = []
    for b in boxes:
        patch, mask = _crop_motif_patch(img, b, S=patch_size)
        if include_rot:
            for fl in (False, True):
                p0 = patch[:, ::-1] if fl else patch
                m0 = mask[:, ::-1] if fl else mask
                for rk in range(4):
                    pr = np.ascontiguousarray(np.rot90(p0, rk))
                    mr = np.ascontiguousarray(np.rot90(m0, rk))
                    fv, sv = _descriptor_from_patch(pr, mr)
                    vecs.append(fv)
                    svecs.append(sv)
        else:
            fv, sv = _descriptor_from_patch(patch, mask)
            vecs.append(fv)
            svecs.append(sv)
    full_arr = np.stack(vecs, axis=0).astype(np.float32)
    if return_shape:
        return full_arr, np.stack(svecs, axis=0).astype(np.float32)
    return full_arr


def extract_motif_embeddings(
    img: np.ndarray,
    boxes: Sequence[Sequence[float]],
    *,
    include_rot: bool = False,
    embed_fn: Optional[Callable[[np.ndarray, Sequence[Sequence[float]], bool], np.ndarray]] = None,
    use_dinov3: bool = True,
) -> Tuple[np.ndarray, str]:
    """Extract motif embeddings using custom `embed_fn`, loaded DINOv3 `element_embed`, or pure-CPU descriptor."""
    if not boxes:
        return np.zeros((0, 1), dtype=np.float32), "empty"
    if embed_fn is not None:
        arr = np.asarray(embed_fn(img, boxes, include_rot), dtype=np.float32)
        return _l2_normalize(arr), "custom_embed"

    if use_dinov3:
        try:
            try:
                from cps import element_embed as EE
            except ImportError:
                import element_embed as EE
            if EE._load("match") is not None:
                small_im = EE.small(img, "match")
                if include_rot:
                    arr = np.concatenate([EE.emb_rot(small_im, b, "match") for b in boxes], axis=0)
                else:
                    arr = EE.emb(small_im, boxes, "match")
                return _l2_normalize(arr), "dinov3_elem"
        except Exception:
            pass

    arr = extract_cpu_motif_embeddings(img, boxes, include_rot=include_rot)
    return arr, "cpu_hog_lab"


def classify_repeat_tier(
    score: float,
    *,
    confident_thr: float = CONFIDENT_THR,
    mutation_thr: float = MUTATION_THR,
) -> str:
    """Split repeat score into `'confident'` (>=0.80), `'mutation'` (0.60-0.80), or `'below'`."""
    sc = float(score)
    if sc >= float(confident_thr):
        return "confident"
    if sc >= float(mutation_thr):
        return "mutation"
    return "below"


def split_repeat_tiers(
    candidates: Sequence[Dict[str, Any]],
    *,
    confident_thr: float = CONFIDENT_THR,
    mutation_thr: float = MUTATION_THR,
) -> Dict[str, Any]:
    """Partition reranked candidates into `confident` (`>=0.80`) and `mutations` (`0.60-0.80`)."""
    confident: List[Dict[str, Any]] = []
    mutations: List[Dict[str, Any]] = []
    all_kept: List[Dict[str, Any]] = []
    for c in candidates:
        sc = float(c.get("score") or 0.0)
        tier = classify_repeat_tier(sc, confident_thr=confident_thr, mutation_thr=mutation_thr)
        if tier == "below":
            continue
        item = dict(c)
        item["tier"] = tier
        item["sure"] = tier == "confident"
        item["above"] = tier == "confident"
        item["certainty"] = "sure" if tier == "confident" else "maybe"
        item["possible_mutation"] = tier == "mutation"
        all_kept.append(item)
        if tier == "confident":
            confident.append(item)
        else:
            mutations.append(item)
    return {
        "confident": confident,
        "mutations": mutations,
        "cands": all_kept,
    }


def rerank_multi_exemplar(
    candidates: Sequence[Dict[str, Any]],
    exemplar_embs: Optional[np.ndarray],
    cand_embs: Optional[np.ndarray],
    *,
    ref_ids: Optional[Sequence[str]] = None,
    det_weight: float = 0.42,
    emb_weight: float = 0.58,
    vote_bonus: float = 0.06,
    min_sim: float = 0.0,
    confident_thr: float = CONFIDENT_THR,
    mutation_thr: float = MUTATION_THR,
) -> List[Dict[str, Any]]:
    """Multi-exemplar reranker taking `max` cosine similarity over all confirmed frames and their variants/mutations."""
    if not candidates:
        return []
    if exemplar_embs is None or cand_embs is None or len(exemplar_embs) == 0 or len(cand_embs) != len(candidates):
        out = []
        for c in candidates:
            item = dict(c)
            sc = float(item.get("score") or 0.0)
            tier = classify_repeat_tier(sc, confident_thr=confident_thr, mutation_thr=mutation_thr)
            item["tier"] = tier
            item["sure"] = tier == "confident"
            item["certainty"] = "sure" if tier == "confident" else "maybe"
            out.append(item)
        out.sort(key=lambda d: -float(d.get("score") or 0.0))
        return out

    ex = _l2_normalize(np.nan_to_num(np.asarray(exemplar_embs, dtype=np.float32)))
    if ex.ndim == 1:
        ex = ex[None, :]
    ce = _l2_normalize(np.nan_to_num(np.asarray(cand_embs, dtype=np.float32)))
    if ce.ndim == 1:
        ce = ce[None, :]

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        sim_mat = ce.astype(np.float64) @ ex.astype(np.float64).T  # [N_cand, N_ex]
    sim_mat = np.nan_to_num(sim_mat, nan=0.0, posinf=1.0, neginf=-1.0)
    max_sims = sim_mat.max(axis=1)
    best_idx = sim_mat.argmax(axis=1)

    w_sum = max(1e-8, float(det_weight) + float(emb_weight))
    dw = float(det_weight) / w_sum
    ew = float(emb_weight) / w_sum

    out: List[Dict[str, Any]] = []
    for c, raw_sim, ridx in zip(candidates, max_sims.tolist(), best_idx.tolist()):
        cos_sim = float(raw_sim)
        if cos_sim < float(min_sim):
            continue
        det_sc = float(c.get("det_score") if c.get("det_score") is not None else (c.get("score") or 0.5))
        sim_sc = max(0.0, min(1.0, cos_sim))
        votes = int(c.get("votes") or 1)
        bonus = float(vote_bonus) * max(0, votes - 1)
        fused = min(1.0, dw * det_sc + ew * sim_sc + bonus)
        tier = classify_repeat_tier(fused, confident_thr=confident_thr, mutation_thr=mutation_thr)
        item = dict(c)
        item["det_score"] = round(det_sc, 4)
        item["cos_sim"] = round(cos_sim, 4)
        item["score"] = round(float(fused), 4)
        item["tier"] = tier
        item["sure"] = tier == "confident"
        item["above"] = tier == "confident"
        item["certainty"] = "sure" if tier == "confident" else "maybe"
        item["possible_mutation"] = tier == "mutation"
        item["best_exemplar_idx"] = int(ridx)
        if ref_ids and 0 <= int(ridx) < len(ref_ids):
            item["ref"] = str(ref_ids[int(ridx)])
        out.append(item)

    out.sort(key=lambda d: -float(d.get("score") or 0.0))
    return out


def find_hybrid_repeats(
    img: np.ndarray,
    box: Sequence[float],
    *,
    boxes: Optional[Sequence[Sequence[float]]] = None,
    variant_boxes: Optional[Sequence[Sequence[float]]] = None,
    ref_ids: Optional[Sequence[str]] = None,
    exclude: Sequence[Sequence[float]] = (),
    card: Optional[Dict[str, Any]] = None,
    exemplar_zone: Optional[str] = None,
    anyzone: bool = False,
    loose: bool = False,
    limit: int = 80,
    scale_tol: float = 0.30,
    embed_fn: Optional[Callable[[np.ndarray, Sequence[Sequence[float]], bool], np.ndarray]] = None,
    exemplar_embs: Optional[np.ndarray] = None,
    cand_embs: Optional[np.ndarray] = None,
    det_weight: float = 0.42,
    emb_weight: float = 0.58,
    vote_bonus: float = 0.06,
    confident_thr: float = CONFIDENT_THR,
    mutation_thr: float = MUTATION_THR,
    min_cv_score: Optional[float] = None,
    use_lattice: bool = True,
    use_symmetry: bool = True,
    use_quad: bool = False,
) -> Dict[str, Any]:
    """Full T-144 hybrid CPU/DINOv3 T1 repeat detector + multi-exemplar reranker.

    1. Runs Hi-Res tiled OpenCV (`rug_match.find_repeats_hires`) over confirmed frames + variants.
    2. Adds T-110 2D translational lattice proposals (if seed is in field) + local alignment.
    3. Adds carpet symmetry-axis proposals (L<->R, T<->B, 180 deg) + local verification.
    4. Merges candidates across sources, filters by zone (field vs border) and `px/knot` (±30%).
    5. Reranks via `max` DINOv3 T-109 (or CPU HOG+Lab fallback) similarity across all confirmed frames & variants.
    6. Splits outputs into `confident` (`>= 0.80`) and `mutations` (`0.60-0.80`).
    """
    if img is None or img.size == 0:
        return {"cands": [], "confident": [], "mutations": [], "stats": {"total_raw": 0}}

    H0, W0 = img.shape[:2]
    # Build deduplicated list of exemplar boxes: primary + group confirmed + variant/mutation frames
    all_ex: List[List[float]] = []
    ex_refs: List[str] = []
    seen_ex: List[List[float]] = []

    def _add_ex(b_seq: Sequence[float], rid_lbl: str = "") -> None:
        if not isinstance(b_seq, (list, tuple)) or len(b_seq) < 4:
            return
        bb = [float(v) for v in b_seq[:4]]
        if bb[2] <= 0 or bb[3] <= 0:
            return
        if any(RE.box_iou(bb, prev) >= 0.92 for prev in seen_ex):
            return
        seen_ex.append(bb)
        all_ex.append(bb)
        ex_refs.append(rid_lbl)

    _add_ex(box, str(ref_ids[0]) if ref_ids else "")
    for i, b in enumerate(boxes or ()):
        lbl = str(ref_ids[i]) if (ref_ids and i < len(ref_ids)) else ""
        _add_ex(b, lbl)
    for b, label in _variant_refs(boxes, variant_boxes, ref_ids):
        _add_ex(b, label)

    all_ex = all_ex[:12]
    ex_refs = ex_refs[:12]
    if not all_ex:
        return {"cands": [], "confident": [], "mutations": [], "stats": {"total_raw": 0}}

    ex_all_excl = list(exclude) + all_ex
    cv_thr = float(min_cv_score) if min_cv_score is not None else (0.28 if loose else 0.34)

    # 1. Hi-Res OpenCV tiled search
    cv_cands = RM.find_repeats_hires(
        img,
        all_ex[0],
        exclude=exclude,
        limit=max(120, int(limit) * 2),
        min_score=cv_thr,
        boxes=all_ex,
        loose=loose,
    )

    bw = float(np.median([b[2] for b in all_ex])) * W0
    bh = float(np.median([b[3] for b in all_ex])) * H0
    s_ref = min(1.0, 56.0 / max(1.0, max(bw, bh)))
    templates = RM._extract_hires_templates(img, all_ex, s_ref, dedup_thr=0.94, loose=loose)

    # 2. T-110 2D Lattice proposals (for field motifs)
    lat_cands: List[Dict[str, Any]] = []
    lat_meta: Dict[str, Any] = {"has_lattice": False}
    target_mz = macro_zone_name(exemplar_zone)
    if use_lattice and target_mz != "border":
        lat_cands, lat_meta = generate_lattice_proposals(
            img,
            all_ex,
            card=card,
            exclude=exclude,
            templates=templates,
            min_cv_score=0.28 if loose else 0.30,
            loose=loose,
        )

    # 3. Symmetry axis proposals
    sym_cands: List[Dict[str, Any]] = []
    if use_symmetry:
        sym_cands = generate_symmetry_proposals(
            img,
            all_ex,
            card=card,
            exclude=exclude,
            templates=templates,
            min_cv_score=0.30 if loose else 0.34,
            loose=loose,
            use_quad=use_quad,
        )

    # 4. Merge proposals across all sources
    merged = merge_hybrid_candidates(
        {
            "hires_cv": cv_cands,
            "lattice": lat_cands,
            "symmetry": sym_cands,
        },
        exclude=ex_all_excl,
        iou_thr=0.38,
    )

    # 5. Zone filter (field vs border)
    zone_ok, zone_dropped = filter_candidates_by_zone(
        merged,
        all_ex,
        card=card,
        exemplar_zone=exemplar_zone,
        anyzone=anyzone,
    )

    # 6. Physical px/knot scale filter (T-123)
    scale_ok = filter_candidates_by_knot_scale(
        zone_ok,
        all_ex[0],
        img_w=W0,
        img_h=H0,
        card=card,
        tol=float(scale_tol),
    )

    if not scale_ok:
        return {
            "cands": [],
            "confident": [],
            "mutations": [],
            "stats": {
                "hires_cv": len(cv_cands),
                "lattice": len(lat_cands),
                "symmetry": len(sym_cands),
                "merged": len(merged),
                "zone_dropped": zone_dropped,
                "scale_kept": 0,
                "has_lattice": bool(lat_meta.get("has_lattice")),
                "embed_backend": "none",
            },
        }

    # 7. Multi-exemplar DINOv3 T-109 (or CPU fallback) embedding extraction & reranking
    embed_backend = "provided"
    ex_shape = None
    cand_shape = None
    if exemplar_embs is None:
        if embed_fn is None:
            try:
                from cps import element_embed as EE
            except ImportError:
                try:
                    import element_embed as EE
                except ImportError:
                    EE = None
            if EE is not None and EE._load("match") is not None:
                exemplar_embs, embed_backend = extract_motif_embeddings(img, all_ex, include_rot=True, embed_fn=None)
            else:
                exemplar_embs, ex_shape = extract_cpu_motif_embeddings(img, all_ex, include_rot=True, return_shape=True)
                embed_backend = "cpu_hog_lab"
        else:
            exemplar_embs, embed_backend = extract_motif_embeddings(img, all_ex, include_rot=True, embed_fn=embed_fn)
        rot_refs: List[str] = []
        n_per = max(1, len(exemplar_embs) // max(1, len(all_ex)))
        for idx in range(len(all_ex)):
            lbl = ex_refs[idx] if idx < len(ex_refs) else ""
            rot_refs.extend([lbl] * n_per)
        eff_refs = rot_refs if len(rot_refs) == len(exemplar_embs) else ex_refs
    else:
        eff_refs = list(ex_refs)

    if cand_embs is None:
        cand_boxes = [c["box"] for c in scale_ok]
        if embed_backend == "cpu_hog_lab":
            cand_embs, cand_shape = extract_cpu_motif_embeddings(img, cand_boxes, include_rot=False, return_shape=True)
        else:
            cand_embs, cand_backend = extract_motif_embeddings(img, cand_boxes, include_rot=False, embed_fn=embed_fn)
            if embed_backend == "provided":
                embed_backend = cand_backend

    # Compute adaptive noise floor from det_score (mirroring rug_match k0-noise logic)
    det_scores_sorted = sorted((float(c.get("det_score") or c.get("score") or 0.0) for c in scale_ok), reverse=True)
    k0 = max(6, sum(1 for v in det_scores_sorted if v >= 0.62))
    det_noise = float(np.median(det_scores_sorted[k0:])) if len(det_scores_sorted) > k0 + 2 else 0.30
    noise_floor = max(cv_thr, det_noise + (0.04 if loose else 0.12))

    # Calibrate weights: DINOv3 T-109 has higher semantic weight; CPU descriptor blends shape+appearance with OpenCV det_score
    eff_dw = det_weight
    eff_ew = emb_weight
    if embed_backend == "cpu_hog_lab":
        eff_dw = max(det_weight, 0.68)
        eff_ew = min(emb_weight, 0.32)

    eff_mut_thr = float(mutation_thr) if not loose else min(float(mutation_thr), 0.52)
    reranked = rerank_multi_exemplar(
        scale_ok,
        exemplar_embs,
        cand_embs,
        ref_ids=eff_refs,
        det_weight=eff_dw,
        emb_weight=eff_ew,
        vote_bonus=vote_bonus,
        confident_thr=confident_thr,
        mutation_thr=0.0,
    )

    # For CPU descriptor, allow shape-only match (color mutations) and enforce adaptive noise gate
    if ex_shape is not None and cand_shape is not None and len(reranked) == len(scale_ok):
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            sh_mat = cand_shape.astype(np.float64) @ ex_shape.astype(np.float64).T
        sh_sims = np.nan_to_num(sh_mat, nan=0.0).max(axis=1)
        # Re-map sh_sims by cand box order (reranked is sorted by score, so compute by box index)
        sh_by_box = {tuple(c["box"]): float(sv) for c, sv in zip(scale_ok, sh_sims)}
        w_sum = max(1e-8, float(eff_dw) + float(eff_ew))
        dw_n, ew_n = float(eff_dw) / w_sum, float(eff_ew) / w_sum
        gated: List[Dict[str, Any]] = []
        for item in reranked:
            sh_cos = sh_by_box.get(tuple(item["box"]), float(item.get("cos_sim") or 0.0))
            best_cos = max(float(item.get("cos_sim") or 0.0), 0.90 * sh_cos)
            item["cos_sim"] = round(best_cos, 4)
            votes = int(item.get("votes") or 1)
            det_sc = float(item.get("det_score") or 0.0)
            bonus = float(vote_bonus) * max(0, votes - 1)
            blended = dw_n * det_sc + ew_n * max(0.0, min(1.0, best_cos))
            # CPU HOG+Lab fallback is color-sensitive: don't let it crush strong OpenCV matches on recolored repeats
            fused = min(1.0, max(det_sc * 0.96, blended) + bonus)
            item["score"] = round(float(fused), 4)
            # Adaptive noise gate: drop single-source low-det noise unless strong shape/embedding match
            if votes < 2 and det_sc < noise_floor and best_cos < 0.76:
                continue
            gated.append(item)
        reranked = sorted(gated, key=lambda d: -float(d.get("score") or 0.0))

    tiered = split_repeat_tiers(reranked, confident_thr=confident_thr, mutation_thr=eff_mut_thr)
    cands_out = tiered["cands"][: int(limit)]
    confident_out = [c for c in cands_out if c["tier"] == "confident"]
    mutations_out = [c for c in cands_out if c["tier"] == "mutation"]

    return {
        "cands": cands_out,
        "confident": confident_out,
        "mutations": mutations_out,
        "stats": {
            "hires_cv": len(cv_cands),
            "lattice": len(lat_cands),
            "symmetry": len(sym_cands),
            "merged": len(merged),
            "zone_dropped": zone_dropped,
            "scale_kept": len(scale_ok),
            "confident_count": len(confident_out),
            "mutation_count": len(mutations_out),
            "has_lattice": bool(lat_meta.get("has_lattice")),
            "embed_backend": embed_backend,
        },
    }
