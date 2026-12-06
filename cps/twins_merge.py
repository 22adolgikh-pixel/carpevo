"""T-047 & T-014: Склейка двойников и автовыбор мастер-ковра (`cps/twins_merge.py`).

Объединяет подтверждённые пары двойников (`twins` / `same_as` / перцептивные дубли)
в канонические кластеры (`canonical_id`) и детерминированно выбирает лучший
мастер-ковёр для дальнейшей работы, скрывая дубли из рабочих очередей.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def score_rug_master_quality(card: Dict[str, Any], tier: str = "") -> float:
    """Compute deterministic master-selection score for a rug card."""
    if not card or card.get("dead") or card.get("use") == "skip":
        return -1e6

    score = 0.0
    # 1. License tier
    t = str(tier or card.get("tier") or "").lower()
    if t == "green":
        score += 1000.0
    elif t == "yellow":
        score += 400.0
    elif t == "red":
        score -= 500.0

    # 2. Frame status
    frame = str(card.get("frame") or (card.get("auto") or {}).get("frame") or "").strip().lower()
    if frame == "whole":
        score += 200.0

    # 3. Geometry completeness
    lay = card.get("layout") or {}
    if lay.get("quad") and len(lay.get("quad")) == 4:
        score += 100.0
    fld = lay.get("field") or {}
    if fld.get("curves") or fld.get("nofield") or fld.get("status") == "nofield":
        score += 50.0
    if lay.get("bands"):
        score += 25.0

    # 4. Confirmed element marks
    marks = card.get("marks") or []
    score += min(40.0, len(marks) * 2.0)

    # 5. Resolution
    w = int(card.get("w") or 0)
    h = int(card.get("h") or 0)
    if w > 0 and h > 0:
        score += min(30.0, math.log2(max(1, w * h)) * 1.2)

    return round(score, 3)


def merge_twin_clusters(
    cards_by_id: Dict[str, Dict[str, Any]],
    twin_pairs: Iterable[Tuple[str, str]],
    tier_by_id: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Build connected components of twin pairs and pick the best master rug per cluster."""
    tier_by_id = tier_by_id or {}
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    nodes = set()
    for a, b in twin_pairs:
        a_s, b_s = str(a).strip(), str(b).strip()
        if not a_s or not b_s or a_s == b_s:
            continue
        nodes.add(a_s)
        nodes.add(b_s)
        parent.setdefault(a_s, a_s)
        parent.setdefault(b_s, b_s)
        union(a_s, b_s)

    groups: Dict[str, List[str]] = defaultdict(list)
    for n in sorted(nodes):
        groups[find(n)].append(n)

    clusters: List[Dict[str, Any]] = []
    canonical_map: Dict[str, str] = {}
    hidden_duplicates: set[str] = set()

    for root, members in sorted(groups.items()):
        if len(members) < 2:
            continue
        scored = []
        for rid in members:
            c = cards_by_id.get(rid) or {"id": rid}
            sc = score_rug_master_quality(c, tier=tier_by_id.get(rid, ""))
            scored.append((sc, rid))
        scored.sort(key=lambda t: (-t[0], t[1]))
        master_sc, master_id = scored[0]
        dups = [rid for _, rid in scored[1:]]

        for rid in members:
            canonical_map[rid] = master_id
        for rid in dups:
            hidden_duplicates.add(rid)

        clusters.append({
            "canonical_id": master_id,
            "master_id": master_id,
            "master_score": master_sc,
            "members": [{"id": rid, "score": sc} for sc, rid in scored],
            "same_as": dups,
        })

    return {
        "cluster_count": len(clusters),
        "merged_rugs": len(nodes),
        "hidden_count": len(hidden_duplicates),
        "canonical_map": canonical_map,
        "hidden_duplicates": sorted(hidden_duplicates),
        "clusters": clusters,
    }


def filter_master_rows(rows: Sequence[Dict[str, Any]], hidden_duplicates: set[str]) -> List[Dict[str, Any]]:
    """Remove duplicate rugs from active queues/catalogs, keeping only masters."""
    return [r for r in rows if str(r.get("id") or "") not in hidden_duplicates]
