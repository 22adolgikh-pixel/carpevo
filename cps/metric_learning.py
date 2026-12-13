"""T-109: Pure-NumPy utilities for twin-safe splits, SupCon positive classes, and T2/T3 evaluation."""
from __future__ import annotations

from collections import defaultdict
import random
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


def build_twin_clusters(cards: Iterable[Dict[str, Any]]) -> Dict[str, str]:
    """Union-find twin clustering over rug cards (`same_group` and `same` links).

    Returns a mapping `rid -> canonical_cluster_id`.
    """
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    by_group: Dict[str, List[str]] = defaultdict(list)
    rids: List[str] = []
    for c in cards:
        rid = str(c.get("id") or "")
        if not rid:
            continue
        rids.append(rid)
        find(rid)
        sg = c.get("same_group") or c.get("group")
        if sg:
            by_group[str(sg)].append(rid)
        for s in c.get("same") or []:
            other = s.get("id") if isinstance(s, dict) else s
            if other:
                union(rid, str(other))

    for members in by_group.values():
        for other in members[1:]:
            union(members[0], other)

    return {rid: find(rid) for rid in rids}


def build_twin_safe_splits(
    cards: Sequence[Dict[str, Any]],
    *,
    leak_exclude: Optional[Set[str]] = None,
    dev_frac: float = 0.15,
    seed: int = 42,
) -> Tuple[Set[str], Set[str]]:
    """Split non-excluded rugs into (train_rids, dev_rids) without splitting any twin cluster."""
    excl = set(leak_exclude or ())
    clusters = build_twin_clusters(cards)

    # Exclude entire cluster if any member is in leak_exclude
    excluded_clusters = {clusters[r] for r in clusters if r in excl}
    by_cluster: Dict[str, List[str]] = defaultdict(list)
    for rid, cid in clusters.items():
        if cid not in excluded_clusters:
            by_cluster[cid].append(rid)

    cids = sorted(by_cluster.keys())
    rng = random.Random(seed)
    rng.shuffle(cids)

    n_dev = max(1, int(round(len(cids) * dev_frac))) if len(cids) > 1 else 0
    dev_cids = set(cids[:n_dev])
    train_rids: Set[str] = set()
    dev_rids: Set[str] = set()
    for cid, members in by_cluster.items():
        if cid in dev_cids:
            dev_rids.update(members)
        else:
            train_rids.update(members)
    return train_rids, dev_rids


def build_positive_items(
    cards: Sequence[Dict[str, Any]],
    *,
    allowed_rids: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Extract confirmed marks with SupCon class labels (motif > scheme > repeat group across twins)."""
    clusters = build_twin_clusters(cards)
    items: List[Dict[str, Any]] = []
    for c in cards:
        rid = str(c.get("id") or "")
        if not rid or (allowed_rids is not None and rid not in allowed_rids):
            continue
        cid = clusters.get(rid, rid)
        for m in c.get("marks") or []:
            if m.get("status") != "confirmed" or not m.get("box"):
                continue
            motif = (m.get("motif") or "").strip().lower()
            scheme = (m.get("scheme") or "").strip()
            group = str(m.get("group") or m.get("id") or "")
            if motif:
                cls_key = f"motif:{motif}"
            elif scheme:
                cls_key = f"scheme:{scheme}"
            else:
                cls_key = f"rep:{cid}:{group}"
            items.append({
                "rid": rid,
                "cluster": cid,
                "box": list(m["box"]),
                "motif": motif,
                "scheme": scheme,
                "group": group,
                "class_key": cls_key,
            })
    return items


def eval_t3_retrieval(
    emb_by_rid: Dict[str, np.ndarray],
    gold_t3: Sequence[Dict[str, Any]],
    *,
    top_k: int = 20,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Evaluate T3 cross-carpet retrieval (hit@1, hit@5, mAP) from L2-normalized per-rug embeddings."""
    rids = sorted(emb_by_rid.keys())
    if not rids or not gold_t3:
        return {"hit1": 0.0, "hit5": 0.0, "mAP": 0.0, "n": 0}, []

    mat = np.stack([emb_by_rid[r] for r in rids]).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
    mat = mat / norms
    idx_of = {r: i for i, r in enumerate(rids)}

    hit1_sum = hit5_sum = ap_sum = 0.0
    n = 0
    pred_rows: List[Dict[str, Any]] = []

    for g in gold_t3:
        qrid = g["rid"]
        if qrid not in idx_of:
            continue
        qi = idx_of[qrid]
        sims = mat @ mat[qi]
        sims[qi] = -2.0  # exclude self
        order = np.argsort(-sims)[:top_k]
        ranking = [rids[j] for j in order]
        pos = set(g.get("positives") or ())
        if not pos:
            continue
        n += 1
        hits = [i for i, r in enumerate(ranking) if r in pos]
        if hits and hits[0] == 0:
            hit1_sum += 1.0
        if hits and hits[0] < 5:
            hit5_sum += 1.0
        ap = 0.0
        k = 0
        for i, r in enumerate(ranking):
            if r in pos:
                k += 1
                ap += k / (i + 1)
        ap_sum += ap / len(pos)
        pred_rows.append({"task": "T3", "rid": qrid, "ranking": ranking})

    denom = max(1, n)
    return {
        "hit1": round(hit1_sum / denom, 4),
        "hit5": round(hit5_sum / denom, 4),
        "mAP": round(ap_sum / denom, 4),
        "n": n,
    }, pred_rows


def eval_t2_knn(
    query_embs: np.ndarray,
    query_items: Sequence[Dict[str, Any]],
    ref_embs: np.ndarray,
    ref_motifs: Sequence[str],
    *,
    k: int = 7,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Weighted cosine k-NN classification for T2 motif naming (top-1 / top-3)."""
    if len(query_items) == 0 or len(ref_motifs) == 0:
        return {"top1": 0.0, "top3": 0.0, "n": 0}, []

    Q = np.asarray(query_embs, dtype=np.float32)
    Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-8)
    R = np.asarray(ref_embs, dtype=np.float32)
    R = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-8)
    sim = Q @ R.T

    top1 = top3 = 0
    rows: List[Dict[str, Any]] = []
    kk = min(k, len(ref_motifs))
    for i, item in enumerate(query_items):
        idx = np.argsort(-sim[i])[:kk]
        scores: Dict[str, float] = defaultdict(float)
        for j in idx:
            m = ref_motifs[j]
            if m:
                scores[m] += float(np.exp(sim[i, j] * 12.0))
        ranked = [m for m, _ in sorted(scores.items(), key=lambda kv: -kv[1])][:3]
        gt = (item.get("motif") or "").strip().lower()
        if ranked[:1] == [gt]:
            top1 += 1
        if gt in ranked:
            top3 += 1
        rows.append({"task": "T2", "rid": item["rid"], "group": item.get("group"), "top3": ranked})

    n = len(query_items)
    return {"top1": round(top1 / n, 4), "top3": round(top3 / n, 4), "n": n}, rows
