"""T-131: Post-filtering by physical `knot_scale` (±30%) & DINOv3 T-109 embedding reranking for T1 repeats."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from cps import knot_scale as KS
except ImportError:
    import knot_scale as KS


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
