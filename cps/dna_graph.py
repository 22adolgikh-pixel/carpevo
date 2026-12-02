"""Cross-regional Carpet DNA & Motif Mutation Graph (`cps/dna_graph.py`).

Tracks ornament evolution across Eurasia (China -> Xinjiang/Khotan -> Central Asia ->
Persia -> Caucasus -> Anatolia) by combining:
  1. Visual embeddings from oval 112x112 crops (`DINOv3-S` / `SigLIP 2`)
  2. CPU geometric shape descriptors from `cps/shape_feats.py` (`circ`, `diag`, `sym`, `sym4`, `reg`)
  3. Structural carpet zone (`field` vs `border`) and chronological ordering (`century`)

Strictly isolated from `cps/rugs.py` per AGENTS.md rules.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from cps.tools.crawler.common import SCHOOL_TO_REGION

MUTATION_TYPES = {
    "geometrization": "Геометризация (переход плавного мотива в ступенчатый/ромбический)",
    "field_border_migration": "Миграция «Поле ↔ Кайма» между школами",
    "symmetrization_to_gul": "Симметризация в 4-лучевой медальон / гюль",
    "simplification": "Упрощение / схематизация сложного мотива",
    "direct_transfer": "Прямой перенос мотива между регионами",
}


@dataclass
class MotifNode:
    node_id: str
    rug_id: str
    school: str
    region: str = ""
    century: Optional[int] = None  # e.g. 17, 18, 19, 20
    zone: str = "field"             # "field" | "border"
    motif_name: str = ""
    embedding: Sequence[float] = field(default_factory=list)
    shape: Dict[str, float] = field(default_factory=dict)  # output of cps.shape_feats.feats()

    def __post_init__(self) -> None:
        if not self.region and self.school:
            self.region = SCHOOL_TO_REGION.get(self.school.strip().lower(), "caucasus")


@dataclass
class MutationEdge:
    source_id: str
    target_id: str
    source_region: str
    target_region: str
    source_school: str
    target_school: str
    cosine_sim: float
    dna_score: float
    mutation_type: str
    century_delta: Optional[int]
    explanation: str


def _shape_Compatibility(sa: Dict[str, float], sb: Dict[str, float]) -> float:
    """Soft structural similarity bonus/penalty based on cps/shape_feats.py."""
    if not sa or not sb:
        return 0.0
    d_sym = abs(float(sa.get("sym", 0.0)) - float(sb.get("sym", 0.0)))
    d_circ = abs(float(sa.get("circ", 0.0)) - float(sb.get("circ", 0.0)))
    # Moderate shape shift is expected during regional mutation; extreme mismatch is penalized slightly
    score = 0.06 * (1.0 - min(1.0, d_sym)) + 0.04 * (1.0 - min(1.0, d_circ))
    return round(score, 4)


def classify_mutation(src: MotifNode, dst: MotifNode, cosine_sim: float) -> Tuple[str, str]:
    """Infer the primary art-historical transformation between an earlier/source and target motif."""
    sa, sb = src.shape or {}, dst.shape or {}
    d_circ = float(sb.get("circ", 0.0)) - float(sa.get("circ", 0.0))
    d_diag = float(sb.get("diag", 0.0)) - float(sa.get("diag", 0.0))
    d_sym4 = float(sb.get("sym4", 0.0)) - float(sa.get("sym4", 0.0))
    reg_a = float(sa.get("reg", 0.0))
    reg_b = float(sb.get("reg", 0.0))

    if src.zone and dst.zone and src.zone != dst.zone and cosine_sim >= 0.76:
        return (
            "field_border_migration",
            f"Переход мотива из зоны '{src.zone}' ({src.school}) в '{dst.zone}' ({dst.school})",
        )

    if sa and sb and d_circ <= -0.16 and d_diag >= 0.08:
        return (
            "geometrization",
            f"Геометризация: округлость {sa.get('circ', 0):.2f}->{sb.get('circ', 0):.2f}, "
            f"диагональность {sa.get('diag', 0):.2f}->{sb.get('diag', 0):.2f}",
        )

    if sa and sb and d_sym4 >= 0.18:
        return (
            "symmetrization_to_gul",
            f"4-лучевая симметризация: sym4 {sa.get('sym4', 0):.2f}->{sb.get('sym4', 0):.2f}",
        )

    if sa and sb and reg_a >= 28 and reg_b > 0 and (reg_a - reg_b) >= 12:
        return (
            "simplification",
            f"Схематизация деталей: цветовых областей {int(reg_a)}->{int(reg_b)}",
        )

    return (
        "direct_transfer",
        f"Высокое межрегиональное сходство ({src.region} -> {dst.region}, cos={cosine_sim:.3f})",
    )


def build_cross_regional_dna_edges(
    nodes: Sequence[MotifNode],
    *,
    min_cosine_sim: float = 0.74,
    top_k_per_node: int = 5,
    cross_school_only: bool = True,
) -> List[MutationEdge]:
    """Compute top cross-regional / cross-school motif links using L2-normalized embeddings."""
    valid = [n for n in nodes if len(n.embedding) > 0]
    if len(valid) < 2:
        return []

    mat = np.asarray([n.embedding for n in valid], dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.maximum(norms, 1e-9)
    sim_matrix = mat @ mat.T

    seen_pairs = set()
    edges: List[MutationEdge] = []

    for i, ni in enumerate(valid):
        sims = sim_matrix[i]
        order = np.argsort(-sims)
        picked = 0
        for j in order:
            j_idx = int(j)
            if j_idx == i:
                continue
            cos_val = float(sims[j_idx])
            if cos_val < min_cosine_sim:
                break

            nj = valid[j_idx]
            if cross_school_only and ni.school == nj.school and ni.region == nj.region:
                continue

            pair_key = tuple(sorted((ni.node_id, nj.node_id)))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            # Orient edge chronologically if centuries are known (older -> newer)
            src, dst = ni, nj
            c_delta: Optional[int] = None
            if ni.century is not None and nj.century is not None:
                if nj.century < ni.century:
                    src, dst = nj, ni
                c_delta = dst.century - src.century

            mut_type, expl = classify_mutation(src, dst, cos_val)
            cross_reg_bonus = 0.04 if src.region != dst.region else 0.0
            dna_score = round(
                min(1.0, cos_val + _shape_Compatibility(src.shape, dst.shape) + cross_reg_bonus),
                4,
            )

            edges.append(
                MutationEdge(
                    source_id=src.node_id,
                    target_id=dst.node_id,
                    source_region=src.region,
                    target_region=dst.region,
                    source_school=src.school,
                    target_school=dst.school,
                    cosine_sim=round(cos_val, 4),
                    dna_score=dna_score,
                    mutation_type=mut_type,
                    century_delta=c_delta,
                    explanation=expl,
                )
            )
            picked += 1
            if picked >= top_k_per_node:
                break

    edges.sort(key=lambda e: e.dna_score, reverse=True)
    return edges


def trace_motif_lineage(
    edges: Sequence[MutationEdge],
    start_node_id: str,
    max_hops: int = 4,
) -> List[Dict[str, Any]]:
    """Breadth-first traversal of motif evolution chains starting from a seed ornament."""
    adj: Dict[str, List[MutationEdge]] = {}
    for e in edges:
        adj.setdefault(e.source_id, []).append(e)
        adj.setdefault(e.target_id, []).append(e)

    visited = {start_node_id}
    frontier = [(start_node_id, 0)]
    chain: List[Dict[str, Any]] = []

    while frontier:
        curr, depth = frontier.pop(0)
        if depth >= max_hops:
            continue
        for edge in adj.get(curr, []):
            nxt = edge.target_id if edge.source_id == curr else edge.source_id
            if nxt in visited:
                continue
            visited.add(nxt)
            row = asdict(edge)
            row["hop"] = depth + 1
            chain.append(row)
            frontier.append((nxt, depth + 1))

    return chain
