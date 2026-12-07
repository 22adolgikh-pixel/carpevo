"""T-044: Инкубатор неизвестных узоров (`cps/motif_incubator.py`, Шаги 6 и 9).

Отбирает нераспознанные кластеры элементов поля, набравшие критическую массу
(`>= min_examples` примеров на `>= min_rugs` разных коврах), ранжирует их
по приоритету отрисовки и (при наличии кропов) синтезирует черновую
поузловую матрицу (`rows` + `palette`) через усреднение кропов и
квантование палитры (`cps/rug_to_scheme.py`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

try:
    from cps.scheme_fit import _rgb_to_hex, _rgb_to_lab, matrix_to_rows
except ImportError:
    from scheme_fit import _rgb_to_hex, _rgb_to_lab, matrix_to_rows


def score_cluster_priority(n_examples: int, n_rugs: int, mean_sim: float = 0.85) -> float:
    return round(float(n_rugs) * math.log1p(max(0, n_examples)) * max(0.1, float(mean_sim)), 4)


def build_incubator_queue(
    clusters: Sequence[Dict[str, Any]],
    known_cluster_ids: Optional[set[str]] = None,
    min_examples: int = 5,
    min_rugs: int = 3,
    allowed_roles: Optional[set[str]] = None,
) -> List[Dict[str, Any]]:
    """Filter and rank clusters ready for scheme drafting."""
    known = known_cluster_ids or set()
    roles = allowed_roles or {"field_motif", "medallion", "filler", "unknown", ""}
    queue: List[Dict[str, Any]] = []

    for cl in clusters:
        cid = str(cl.get("id") or "")
        if not cid or cid in known:
            continue
        role = str(cl.get("role") or "")
        if role not in roles:
            continue
        reps = list(cl.get("reps") or [])
        n_ex = int(cl.get("n_examples") or len(reps))
        n_rugs = int(cl.get("n_rugs") or len({r.get("rid") for r in reps if r.get("rid")}))
        if n_ex < min_examples or n_rugs < min_rugs:
            continue
        sims = [float(r.get("s") or 0.85) for r in reps if r.get("s") is not None]
        mean_sim = float(np.mean(sims)) if sims else float(cl.get("thr") or 0.85)
        prio = score_cluster_priority(n_ex, n_rugs, mean_sim)
        queue.append({
            "cluster_id": cid,
            "role": role or "field_motif",
            "n_examples": n_ex,
            "n_rugs": n_rugs,
            "mean_sim": round(mean_sim, 4),
            "priority": prio,
            "sample_reps": reps[:6],
            "status": "ready_to_draft",
        })

    queue.sort(key=lambda x: (-x["priority"], -x["n_rugs"], -x["n_examples"], x["cluster_id"]))
    return queue


def synthesize_draft_scheme_from_crops(
    crops_rgb: Sequence[np.ndarray],
    target_w: int = 24,
    target_h: int = 24,
    n_colors: int = 4,
    cluster_id: str = "draft_motif",
) -> Dict[str, Any]:
    """Build a consensus knot-matrix draft from multiple crop examples of the same motif."""
    if not crops_rgb:
        raise ValueError("crops_rgb must be non-empty")

    stack = []
    for c in crops_rgb:
        pil = Image.fromarray(np.asarray(c, dtype=np.uint8)).resize(
            (target_w, target_h), Image.Resampling.BOX
        )
        stack.append(np.asarray(pil, dtype=np.float32))
    consensus_rgb = np.median(np.stack(stack, axis=0), axis=0)  # [H, W, 3]

    # Simple k-means quantization in Lab space (pure numpy, deterministic seed)
    lab = _rgb_to_lab(consensus_rgb).reshape(-1, 3)
    rgb_flat = consensus_rgb.reshape(-1, 3)
    k = max(2, min(n_colors, len(lab)))

    # Initialize centroids with farthest-point heuristic from outer ring median (background)
    ring_idx = []
    for y in range(target_h):
        for x in range(target_w):
            if y in (0, target_h - 1) or x in (0, target_w - 1):
                ring_idx.append(y * target_w + x)
    bg_lab = np.median(lab[ring_idx], axis=0) if ring_idx else np.median(lab, axis=0)
    centroids = [bg_lab]
    for _ in range(k - 1):
        dists = np.min(np.stack([np.linalg.norm(lab - c[None, :], axis=1) for c in centroids], axis=0), axis=0)
        centroids.append(lab[int(np.argmax(dists))])
    cents = np.stack(centroids, axis=0)

    labels = np.zeros(len(lab), dtype=np.int32)
    for _ in range(8):
        dists = np.stack([np.linalg.norm(lab - c[None, :], axis=1) for c in cents], axis=1)
        labels = np.argmin(dists, axis=1).astype(np.int32)
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                cents[ci] = np.mean(lab[mask], axis=0)

    # Ensure index 0 is the dominant background color on the outer ring
    ring_labels = labels[ring_idx] if ring_idx else labels
    bg_cluster = int(np.bincount(ring_labels, minlength=k).argmax())
    if bg_cluster != 0:
        remap = {i: i for i in range(k)}
        remap[bg_cluster] = 0
        remap[0] = bg_cluster
        labels = np.vectorize(remap.get)(labels)

    palette = []
    palette_names = []
    for ci in range(k):
        mask = labels == ci
        med = np.median(rgb_flat[mask], axis=0) if np.any(mask) else np.array([128, 128, 128])
        palette.append(_rgb_to_hex(med))
        palette_names.append("фон" if ci == 0 else f"слой {ci}")

    mat = labels.reshape(target_h, target_w)
    return {
        "id": cluster_id,
        "w": int(target_w),
        "h": int(target_h),
        "rows": matrix_to_rows(mat),
        "palette": palette,
        "palette_names": palette_names,
        "source": "incubator_consensus",
        "n_crops": len(crops_rgb),
    }


def export_incubator_report(
    clusters_json_path: Path,
    out_md_path: Path,
    min_examples: int = 5,
    min_rugs: int = 3,
) -> Dict[str, Any]:
    data = json.loads(clusters_json_path.read_text(encoding="utf-8"))
    clusters = list(data.get("clusters") or [])
    queue = build_incubator_queue(clusters, min_examples=min_examples, min_rugs=min_rugs)

    lines = [
        "# Отчёт инкубатора неизвестных узоров (`T-044`)",
        "",
        f"- **Источник кластеров:** `{clusters_json_path.name}` (всего кластеров: {len(clusters)})",
        f"- **Критерий зрелости:** ≥{min_examples} примеров на ≥{min_rugs} коврах (`role=field_motif`)",
        f"- **Готово к отрисовке схем:** **{len(queue)}** кластеров",
        "",
        "## Топ-15 кластеров в очереди на отрисовку",
        "",
        "| # | ID кластера | Ковров | Примеров | Ср. сходство | Приоритет |",
        "|---|---|---|---|---|---|",
    ]
    for i, q in enumerate(queue[:15], 1):
        lines.append(
            f"| {i} | `{q['cluster_id']}` | {q['n_rugs']} | {q['n_examples']} | {q['mean_sim']:.3f} | {q['priority']:.2f} |"
        )
    out_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"total_clusters": len(clusters), "ready_count": len(queue), "top5": queue[:5]}
