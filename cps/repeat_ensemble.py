"""T-111: Repeat-detection ensemble (SAM 3 + GeCo2 + optional T-110 lattice) with WBF voting & medallion scaling."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    x0 = max(float(a[0]), float(b[0]))
    y0 = max(float(a[1]), float(b[1]))
    x1 = min(float(a[0]) + float(a[2]), float(b[0]) + float(b[2]))
    y1 = min(float(a[1]) + float(a[3]), float(b[1]) + float(b[3]))
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = max(0.0, float(a[2])) * max(0.0, float(a[3]))
    area_b = max(0.0, float(b[2])) * max(0.0, float(b[3]))
    return inter / max(1e-8, area_a + area_b - inter)


def scale_for_geco2(
    img_h: int,
    img_w: int,
    seed_box: Sequence[float],
    *,
    max_exemplar_px: int = 72,
    min_scale: float = 0.25,
) -> Tuple[float, Tuple[int, int]]:
    """Compute downscale factor so large medallion exemplars fit GeCo2's <80 px sweet spot."""
    ex_w = float(seed_box[2]) * img_w
    ex_h = float(seed_box[3]) * img_h
    ex_max = max(1.0, ex_w, ex_h)
    scale = min(1.0, max(min_scale, max_exemplar_px / ex_max))
    return round(scale, 4), (max(64, int(round(img_w * scale))), max(64, int(round(img_h * scale))))


def fuse_repeat_proposals(
    proposals_by_source: Dict[str, Sequence[Dict[str, Any]]],
    *,
    weights: Optional[Dict[str, float]] = None,
    iou_thr: float = 0.45,
    min_votes: int = 1,
    multi_vote_bonus: float = 0.18,
) -> List[Dict[str, Any]]:
    """Weighted Boxes Fusion + multi-model voting over repeat proposals (`sam3`, `geco2`, `lattice`).

    Each proposal item is `{"box": [x, y, w, h], "score": float}`.
    """
    w_map = weights or {"sam3": 1.0, "geco2": 1.0, "lattice": 0.6}
    flat: List[Tuple[str, List[float], float]] = []
    for src, items in proposals_by_source.items():
        w_src = float(w_map.get(src, 1.0))
        for it in items:
            b = [float(v) for v in it["box"]]
            sc = float(it.get("score", 0.5)) * w_src
            flat.append((src, b, sc))

    flat.sort(key=lambda t: -t[2])
    clusters: List[Dict[str, Any]] = []

    for src, box, sc in flat:
        best_c = None
        best_iou = iou_thr
        for c in clusters:
            ov = box_iou(c["box"], box)
            if ov >= best_iou:
                best_iou = ov
                best_c = c
        if best_c is None:
            clusters.append({
                "box": list(box),
                "w_sum": sc,
                "boxes": [(box, sc)],
                "sources": {src: sc},
            })
        else:
            best_c["boxes"].append((box, sc))
            best_c["w_sum"] += sc
            best_c["sources"][src] = max(best_c["sources"].get(src, 0.0), sc)
            # Recompute weighted average box
            tot = max(1e-8, best_c["w_sum"])
            best_c["box"] = [
                sum(b[k] * s for b, s in best_c["boxes"]) / tot for k in range(4)
            ]

    out: List[Dict[str, Any]] = []
    n_models = max(1, len(proposals_by_source))
    for c in clusters:
        votes = len(c["sources"])
        if votes < min_votes:
            continue
        mean_sc = sum(c["sources"].values()) / votes
        fused_sc = min(1.0, mean_sc * (0.55 + 0.45 * (votes / n_models)) + (multi_vote_bonus if votes >= 2 else 0.0))
        out.append({
            "box": [round(v, 5) for v in c["box"]],
            "score": round(float(fused_sc), 4),
            "votes": votes,
            "sources": sorted(c["sources"].keys()),
        })

    out.sort(key=lambda d: (-d["votes"], -d["score"]))
    return out
