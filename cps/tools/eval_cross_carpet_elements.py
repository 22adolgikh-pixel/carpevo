"""Zero-leakage cross-carpet element & scheme retrieval benchmark (CPU-only, zero torch).

Evaluates two complementary tracks using assets already on disk:
  - Part A (Precomputed 384-dim DINOv3 bank `cps/models/motif_names_t109.npz`):
      * A1: Cross-carpet element-to-element retrieval (raw cosine, mean-centered,
            CSLS hubness reduction, multi-repeat query pooling, alpha-QE,
            k-reciprocal reranking).
      * A2: Element-to-scheme retrieval against `cps/models/scheme_bridge_t108.npz`
            (documents subspace mismatch between T-109 LoRA SupCon and T-108 bridge;
            compares raw, mean-centered, CSLS, multi-repeat pooling, and
            Leave-Scheme-Out Procrustes/Ridge diagnostics).
  - Part B (Pure-CPU / numpy visual retrieval on the 55 rectified rugs in
      `cps/data/rug_rect/`, 1,037 confirmed marks with scheme IDs across 33 schemes):
      * Compares baseline `elem_suggest_v2.extract_visual_descriptor` (192-d) against
        D4 rotation/flip invariance, aspect-ratio & zone reranking, improved
        multi-channel structural/color CPU descriptor, centering/CSLS, and
        multi-repeat query pooling.

Strictly excludes same-rug matches, transitive `same_ok == True` duplicate rugs,
and `cps/models/twin_nn_v2.json` twins (reports primary `twin_nn >= 0.92` and an
ultra-strict sensitivity check at `twin_nn >= 0.709`).

Usage:
    venv/bin/python cps/tools/eval_cross_carpet_elements.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cps import elem_suggest_v2 as ES2  # noqa: E402

RUGS_DIR = REPO_ROOT / "cps" / "data" / "rugs"
RECT_DIR = REPO_ROOT / "cps" / "data" / "rug_rect"
T109_PATH = REPO_ROOT / "cps" / "models" / "motif_names_t109.npz"
T108_PATH = REPO_ROOT / "cps" / "models" / "scheme_bridge_t108.npz"
TWIN_NN_PATH = REPO_ROOT / "cps" / "models" / "twin_nn_v2.json"
OUT_JSON = REPO_ROOT / "eval_out" / "cross_carpet_elements_metrics.json"


# ---------------------------------------------------------------------------
# Twin / duplicate exclusion graph
# ---------------------------------------------------------------------------
def build_exclusion_map(
    rids: Sequence[str],
    *,
    twin_thr: float = 0.92,
    use_same_ok: bool = True,
) -> Dict[str, Set[str]]:
    """Return mapping `rid -> set of excluded rids` (always includes self).

    Combines:
      1. Transitive connected components of `same_ok == True` across all rug JSONs.
      2. Direct edges from `cps/models/twin_nn_v2.json` with similarity >= `twin_thr`.
    """
    rid_set = set(rids)
    excl: Dict[str, Set[str]] = {r: {r} for r in rid_set}

    if use_same_ok and RUGS_DIR.exists():
        # Union-Find over all rugs that participate in same_ok == True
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
                parent[ra] = rb

        for p in RUGS_DIR.glob("*.json"):
            r1 = p.stem
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            sok = d.get("same_ok") or {}
            if not isinstance(sok, dict):
                continue
            for r2, v in sok.items():
                is_true = (isinstance(v, dict) and v.get("ok") is True) or (v is True)
                if is_true and r2 != r1:
                    union(r1, r2)

        comps: Dict[str, List[str]] = defaultdict(list)
        for node in list(parent.keys()):
            if node in rid_set:
                comps[find(node)].append(node)
        for members in comps.values():
            if len(members) >= 2:
                ms = set(members)
                for m in members:
                    excl[m].update(ms)

    if TWIN_NN_PATH.exists():
        tw = json.loads(TWIN_NN_PATH.read_text(encoding="utf-8"))
        nn = tw.get("nn") or {}
        for r1 in rid_set:
            for item in nn.get(r1) or []:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    r2, sc = str(item[0]), float(item[1])
                elif isinstance(item, dict):
                    r2 = str(item.get("id") or item.get("rid") or "")
                    sc = float(item.get("score") or item.get("s") or 0.0)
                else:
                    continue
                if sc >= twin_thr and r2 in rid_set and r2 != r1:
                    excl[r1].add(r2)
                    excl[r2].add(r1)

    return excl


def l2_norm(x: np.ndarray, axis: int = -1, eps: float = 1e-9) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return (x / np.maximum(n, eps)).astype(np.float32)


def compute_retrieval_metrics(
    sim_mat: np.ndarray,
    query_labels: Sequence[str],
    cand_labels: Sequence[str],
    allowed_mask: np.ndarray,
    *,
    return_details: bool = False,
) -> Dict[str, Any]:
    """Compute Top-1, Top-3, Top-5, Top-10, MRR, median rank over valid queries.

    A query is valid iff at least one `allowed_mask[i, j]` is True AND has the
    same label as `query_labels[i]`.
    """
    q_arr = np.asarray(query_labels)
    c_arr = np.asarray(cand_labels)
    n_q = sim_mat.shape[0]
    ranks: List[int] = []
    fails: List[Tuple[int, str, str, float, float, int]] = []

    for i in range(n_q):
        am = allowed_mask[i]
        if not np.any(am):
            continue
        pos = am & (c_arr == q_arr[i])
        if not np.any(pos):
            continue
        scores = sim_mat[i]
        best_pos_score = float(np.max(scores[pos]))
        # Strict greater count + 1 gives optimistic tie-break; tie-aware uses >= - 1
        # Use standard pessimistic-half tie handling: strictly greater + 1
        # (for continuous cosines ties are essentially absent).
        valid_scores = scores[am]
        rank = int(np.sum(valid_scores > best_pos_score)) + 1
        ranks.append(rank)
        if return_details and rank > 1:
            best_idx_local = int(np.argmax(np.where(am, scores, -1e9)))
            fails.append((
                i,
                str(q_arr[i]),
                str(c_arr[best_idx_local]),
                float(scores[best_idx_local]),
                best_pos_score,
                rank,
            ))

    if not ranks:
        return {"n": 0, "top1": 0.0, "top3": 0.0, "top5": 0.0, "top10": 0.0, "mrr": 0.0, "med_rank": 0.0}
    r = np.asarray(ranks, dtype=np.float32)
    out: Dict[str, Any] = {
        "n": int(len(r)),
        "top1": round(float(np.mean(r == 1)) * 100.0, 2),
        "top3": round(float(np.mean(r <= 3)) * 100.0, 2),
        "top5": round(float(np.mean(r <= 5)) * 100.0, 2),
        "top10": round(float(np.mean(r <= 10)) * 100.0, 2),
        "mrr": round(float(np.mean(1.0 / r)), 4),
        "med_rank": round(float(np.median(r)), 1),
    }
    if return_details:
        out["fails"] = fails
    return out


def compute_csls(sim: np.ndarray, k: int = 10, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Cross-Domain Similarity Local Scaling: `2*s - r_k(row) - r_k(col)`."""
    s = sim.astype(np.float32)
    if mask is not None:
        sm = np.where(mask, s, -1e4)
    else:
        sm = s
    k_c = min(k, max(1, sm.shape[1]))
    k_r = min(k, max(1, sm.shape[0]))
    # Mean of top-k similarities along each axis
    row_topk = np.partition(sm, -k_c, axis=1)[:, -k_c:]
    r_row = np.mean(np.where(row_topk > -1e3, row_topk, 0.0), axis=1, keepdims=True)
    col_topk = np.partition(sm, -k_r, axis=0)[-k_r:, :]
    r_col = np.mean(np.where(col_topk > -1e3, col_topk, 0.0), axis=0, keepdims=True)
    return 2.0 * s - r_row - r_col


def alpha_qe_embeddings(
    q_embs: np.ndarray,
    g_embs: np.ndarray,
    allowed_mask: np.ndarray,
    *,
    k: int = 3,
    alpha: float = 2.0,
    weight_q: float = 1.0,
) -> np.ndarray:
    """Unsupervised alpha-Query Expansion using only allowed gallery neighbors."""
    sim = q_embs @ g_embs.T
    out = np.empty_like(q_embs)
    for i in range(q_embs.shape[0]):
        s_i = np.where(allowed_mask[i], sim[i], -1e9)
        kk = min(k, int(np.sum(allowed_mask[i])))
        if kk <= 0:
            out[i] = q_embs[i]
            continue
        idx = np.argpartition(s_i, -kk)[-kk:]
        w = np.maximum(s_i[idx], 0.0) ** alpha
        vec = weight_q * q_embs[i] + (w[:, None] * g_embs[idx]).sum(axis=0)
        n = float(np.linalg.norm(vec))
        out[i] = (vec / n) if n > 1e-9 else q_embs[i]
    return out


def jaccard_rerank(sim: np.ndarray, allowed_mask: np.ndarray, *, k: int = 12, lam: float = 0.25) -> np.ndarray:
    """Fast k-NN Jaccard overlap reranking (unsupervised, zero label leakage)."""
    sm = np.where(allowed_mask, sim, -1e9)
    n_q, n_c = sm.shape
    kk = min(k, n_c)
    top_idx = np.argpartition(sm, -kk, axis=1)[:, -kk:]
    if n_q == n_c:
        # Build binary indicator matrix M[i, j] = 1 iff j in top-k(i)
        M = np.zeros((n_q, n_c), dtype=np.float32)
        rows = np.arange(n_q)[:, None]
        M[rows, top_idx] = 1.0
        inter = M @ M.T
        union = (2.0 * kk) - inter
        jacc = inter / np.maximum(union, 1.0)
        return (1.0 - lam) * sim + lam * jacc
    return sim


def pool_by_rug_scheme(
    embs: np.ndarray,
    rids: Sequence[str],
    schemes: Sequence[str],
    *,
    mode: str = "mean",
) -> Tuple[np.ndarray, List[str], List[str], List[int]]:
    """Aggregate embeddings by `(rid, scheme)` — strictly intra-rug (zero leakage)."""
    groups: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for i, (r, s) in enumerate(zip(rids, schemes)):
        groups[(r, s)].append(i)
    pooled_item = np.empty_like(embs)
    g_vecs: List[np.ndarray] = []
    g_rids: List[str] = []
    g_schemes: List[str] = []
    g_sizes: List[int] = []
    for (r, s), idxs in groups.items():
        if mode == "mean":
            v = l2_norm(embs[idxs].mean(axis=0))
        else:
            raise ValueError(mode)
        pooled_item[idxs] = v
        g_vecs.append(v)
        g_rids.append(r)
        g_schemes.append(s)
        g_sizes.append(len(idxs))
    return pooled_item, g_rids, g_schemes, g_sizes


# ---------------------------------------------------------------------------
# Part A: Precomputed 384-dim DINOv3 bank (t109) + scheme bridge (t108)
# ---------------------------------------------------------------------------
def run_part_a(twin_thr: float = 0.92, label: str = "primary") -> Dict[str, Any]:
    m = np.load(T109_PATH, allow_pickle=True)
    embs_all = l2_norm(m["embs"].astype(np.float32))
    rids_all = [str(x) for x in m["rids"]]
    schemes_all = [str(x) for x in m["schemes"]]
    motifs_all = [str(x) for x in m["motifs"]]

    valid_idx = [i for i, s in enumerate(schemes_all) if s]
    embs = embs_all[valid_idx]
    rids = [rids_all[i] for i in valid_idx]
    schemes = [schemes_all[i] for i in valid_idx]
    motifs = [motifs_all[i] for i in valid_idx]

    excl = build_exclusion_map(sorted(set(rids)), twin_thr=twin_thr, use_same_ok=True)
    n = len(embs)
    allowed = np.ones((n, n), dtype=bool)
    for i in range(n):
        ex = excl[rids[i]]
        for j in range(n):
            if rids[j] in ex:
                allowed[i, j] = False

    # Mean-centering (computed globally from unlabeled embeddings)
    mu_e = embs.mean(axis=0, keepdims=True)
    embs_c = l2_norm(embs - mu_e)

    # A1: Cross-carpet element-to-element retrieval
    t0 = time.perf_counter()
    sim_raw = embs @ embs.T
    dt_raw_ms = (time.perf_counter() - t0) * 1000.0 / n

    sim_cen = embs_c @ embs_c.T
    sim_csls = compute_csls(sim_raw, k=10, mask=allowed)
    sim_cen_csls = compute_csls(sim_cen, k=10, mask=allowed)

    # Multi-repeat query pooling (same rug + same scheme, strictly intra-rug!)
    pooled_item, g_rids, g_schemes, g_sizes = pool_by_rug_scheme(embs, rids, schemes)
    pooled_item_c = l2_norm(pooled_item - pooled_item.mean(axis=0, keepdims=True))
    # Build group-level query matrix (one query per (rug, scheme))
    g_vecs = np.stack([pooled_item[next(i for i, (r, s) in enumerate(zip(rids, schemes)) if r == gr and s == gs)]
                       for gr, gs in zip(g_rids, g_schemes)])
    g_vecs_c = l2_norm(g_vecs - mu_e)
    n_g = len(g_rids)
    allowed_g = np.ones((n_g, n), dtype=bool)
    for i in range(n_g):
        ex = excl[g_rids[i]]
        for j in range(n):
            if rids[j] in ex:
                allowed_g[i, j] = False

    # Unsupervised alpha-QE (no labels used, only allowed gallery)
    qe_embs = alpha_qe_embeddings(embs_c, embs_c, allowed, k=3, alpha=2.0, weight_q=1.0)
    sim_qe = qe_embs @ embs_c.T
    sim_jacc = jaccard_rerank(sim_cen, allowed, k=12, lam=0.25)

    # Per-item multi-repeat pooling vs raw gallery
    sim_mr = pooled_item @ embs.T
    sim_mr_c = pooled_item_c @ embs_c.T
    sim_mr_csls = compute_csls(sim_mr_c, k=10, mask=allowed)

    # Group-level queries (each (rug, scheme) counted once)
    sim_g_raw = g_vecs @ embs.T
    sim_g_cen = g_vecs_c @ embs_c.T
    sim_g_csls = compute_csls(sim_g_cen, k=10, mask=allowed_g)
    # Single-crop baseline at group level: take first mark of each (rug, scheme)
    first_idx = [next(i for i, (r, s) in enumerate(zip(rids, schemes)) if r == gr and s == gs)
                 for gr, gs in zip(g_rids, g_schemes)]
    sim_g_single = embs_c[first_idx] @ embs_c.T

    a1_raw_res = compute_retrieval_metrics(sim_raw, schemes, schemes, allowed, return_details=True)
    a1_results = {
        "raw_cosine": {k: v for k, v in a1_raw_res.items() if k != "fails"},
        "mean_centered": compute_retrieval_metrics(sim_cen, schemes, schemes, allowed),
        "csls_k10": compute_retrieval_metrics(sim_csls, schemes, schemes, allowed),
        "centered_csls_k10": compute_retrieval_metrics(sim_cen_csls, schemes, schemes, allowed),
        "centered_alpha_qe_k3": compute_retrieval_metrics(sim_qe, schemes, schemes, allowed),
        "centered_jaccard_k12": compute_retrieval_metrics(sim_jacc, schemes, schemes, allowed),
        "multi_repeat_pool_raw": compute_retrieval_metrics(sim_mr, schemes, schemes, allowed),
        "multi_repeat_pool_centered": compute_retrieval_metrics(sim_mr_c, schemes, schemes, allowed),
        "multi_repeat_pool_centered_csls": compute_retrieval_metrics(sim_mr_csls, schemes, schemes, allowed),
        "group_single_crop_centered": compute_retrieval_metrics(sim_g_single, g_schemes, schemes, allowed_g),
        "group_multi_repeat_raw": compute_retrieval_metrics(sim_g_raw, g_schemes, schemes, allowed_g),
        "group_multi_repeat_centered": compute_retrieval_metrics(sim_g_cen, g_schemes, schemes, allowed_g),
        "group_multi_repeat_centered_csls": compute_retrieval_metrics(sim_g_csls, g_schemes, schemes, allowed_g),
        "query_latency_ms": round(dt_raw_ms, 4),
        "n_items": n,
        "n_rugs": len(set(rids)),
        "n_groups": n_g,
        "n_groups_ge2": sum(1 for sz in g_sizes if sz >= 2),
        "n_schemes": len(set(schemes)),
    }

    # Failure diagnosis for A1 baseline
    fail_conf = Counter()
    fail_by_true = Counter()
    for _, ts, ps, _, _, _ in a1_raw_res.get("fails", []):
        fail_conf[(ts, ps)] += 1
        fail_by_true[ts] += 1
    a1_results["top_confusions"] = [
        {"true": a, "pred": b, "count": c} for (a, b), c in fail_conf.most_common(8)
    ]
    a1_results["top_failing_schemes"] = [
        {"scheme": s, "errors": c} for s, c in fail_by_true.most_common(8)
    ]

    # A2: Element-to-scheme retrieval against scheme_bridge_t108.npz
    b = np.load(T108_PATH, allow_pickle=True)
    bank = l2_norm(b["bank"].astype(np.float32))  # [1293, 8, 384]
    bids = [str(x) for x in b["ids"]]
    bidx = {s: i for i, s in enumerate(bids)}

    in_b = [i for i, s in enumerate(schemes) if s in bidx]
    qe = embs[in_b]
    qs = [schemes[i] for i in in_b]
    qr = [rids[i] for i in in_b]
    true_b = np.array([bidx[s] for s in qs])

    def eval_scheme_sim(smat: np.ndarray) -> Dict[str, Any]:
        ts = smat[np.arange(len(true_b)), true_b]
        ranks = np.sum(smat > ts[:, None], axis=1) + 1
        return {
            "n": int(len(ranks)),
            "top1": round(float(np.mean(ranks == 1)) * 100.0, 2),
            "top3": round(float(np.mean(ranks <= 3)) * 100.0, 2),
            "top5": round(float(np.mean(ranks <= 5)) * 100.0, 2),
            "top10": round(float(np.mean(ranks <= 10)) * 100.0, 2),
            "mrr": round(float(np.mean(1.0 / ranks)), 4),
            "med_rank": round(float(np.median(ranks)), 1),
        }

    t0 = time.perf_counter()
    s_all_raw = np.einsum("nd,mpd->nmp", qe, bank)
    s_raw_max = s_all_raw.max(axis=2)
    dt_s_ms = (time.perf_counter() - t0) * 1000.0 / len(in_b)

    s_sorted = np.sort(s_all_raw, axis=2)
    s_raw_top2 = 0.6 * s_sorted[:, :, -1] + 0.4 * s_sorted[:, :, -2]

    # Mean-centered both subspaces
    mu_q = qe.mean(axis=0, keepdims=True)
    mu_b = bank.mean(axis=(0, 1), keepdims=True)
    cos_means = float(l2_norm(mu_q[0]) @ l2_norm(mu_b[0, 0]))
    qe_c = l2_norm(qe - mu_q)
    bank_c = l2_norm(bank - mu_b)
    s_cen_all = np.einsum("nd,mpd->nmp", qe_c, bank_c)
    s_cen_max = s_cen_all.max(axis=2)
    s_cen_csls = compute_csls(s_cen_max, k=10)

    # Multi-repeat pooled (rug, scheme) -> scheme
    mr_e, _, _, _ = pool_by_rug_scheme(qe, qr, qs)
    mr_ec = l2_norm(mr_e - mu_q)
    s_mr_cen = np.einsum("nd,mpd->nmp", mr_ec, bank_c).max(axis=2)
    s_mr_csls = compute_csls(s_mr_cen, k=10)

    # Hubness diagnostic for raw vs centered
    top1_raw = Counter(bids[i] for i in s_raw_max.argmax(axis=1)).most_common(5)
    top1_cen = Counter(bids[i] for i in s_cen_max.argmax(axis=1)).most_common(5)

    # Leave-Scheme-Out 5-fold linear Ridge alignment diagnostic (zero scheme leakage!)
    unique_sc = sorted(set(qs))
    bank_mean_vec = l2_norm(bank_c.mean(axis=1))  # [1293, 384]
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(unique_sc))
    folds = np.array_split(perm, 5)
    lso_ranks: List[int] = []
    for f_idx in folds:
        test_sc = {unique_sc[k] for k in f_idx}
        tr = np.array([i for i, s in enumerate(qs) if s not in test_sc])
        te = np.array([i for i, s in enumerate(qs) if s in test_sc])
        if len(te) == 0 or len(tr) == 0:
            continue
        X_tr = qe_c[tr]
        Y_tr = bank_mean_vec[true_b[tr]]
        # Closed-form Ridge: W = (X^T X + lam I)^-1 X^T Y
        lam = 50.0
        W = np.linalg.solve(X_tr.T @ X_tr + lam * np.eye(X_tr.shape[1], dtype=np.float32), X_tr.T @ Y_tr)
        pred = l2_norm(qe_c[te] @ W)
        sims_te = np.einsum("nd,mpd->nmp", pred, bank_c).max(axis=2)
        ts_te = sims_te[np.arange(len(te)), true_b[te]]
        rk = np.sum(sims_te > ts_te[:, None], axis=1) + 1
        lso_ranks.extend(rk.tolist())
    lr = np.asarray(lso_ranks, dtype=np.float32)
    lso_ridge = {
        "n": int(len(lr)),
        "top1": round(float(np.mean(lr == 1)) * 100.0, 2),
        "top3": round(float(np.mean(lr <= 3)) * 100.0, 2),
        "top5": round(float(np.mean(lr <= 5)) * 100.0, 2),
        "top10": round(float(np.mean(lr <= 10)) * 100.0, 2),
        "mrr": round(float(np.mean(1.0 / lr)), 4),
        "med_rank": round(float(np.median(lr)), 1),
    }

    a2_results = {
        "note": "t109 (LoRA SupCon) and t108 (Sim-to-Real bridge) are distinct fine-tuned DINOv3-S subspaces",
        "cos_mean_vectors": round(cos_means, 4),
        "raw_max": eval_scheme_sim(s_raw_max),
        "raw_top2_blend": eval_scheme_sim(s_raw_top2),
        "mean_centered_max": eval_scheme_sim(s_cen_max),
        "mean_centered_csls_k10": eval_scheme_sim(s_cen_csls),
        "multi_repeat_centered_max": eval_scheme_sim(s_mr_cen),
        "multi_repeat_centered_csls_k10": eval_scheme_sim(s_mr_csls),
        "lso_5fold_ridge_diagnostic": lso_ridge,
        "top1_hubs_raw": [{"scheme": s, "count": c} for s, c in top1_raw],
        "top1_hubs_centered": [{"scheme": s, "count": c} for s, c in top1_cen],
        "query_latency_ms": round(dt_s_ms, 4),
    }

    return {"twin_thr": twin_thr, "label": label, "a1_elem2elem": a1_results, "a2_elem2scheme": a2_results}


# ---------------------------------------------------------------------------
# Part B: Pure-CPU visual descriptors on the 55 rectified rugs
# ---------------------------------------------------------------------------
def extract_cpu_v3_descriptor(img_bgr: np.ndarray) -> np.ndarray:
    """Improved pure-CPU descriptor (numpy + Pillow only, zero cv2/torch).

    Combines:
      1. Contrast-normalized luminance 8x8 structure grid (64-d)
      2. Multi-scale gradient magnitude & |gx|/|gy| energy 4x4 grids (48-d)
      3. Rotation-friendly radial ring luminance + gradient stats (16-d)
      4. Opponent color (R-G, Y-B) 4x4 grids + normalized RGB histogram (64-d)
      5. Signed/unsigned orientation histogram (32-d)
      6. Sobel-like fine edge density 4x4 (16-d)
    Total: 240-d, L2-normalized.
    """
    arr = np.asarray(Image.fromarray(img_bgr).resize((48, 48), Image.BILINEAR), dtype=np.float32) / 255.0
    # BGR channels
    b, g, r = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    gray = 0.114 * b + 0.587 * g + 0.299 * r
    # Robust contrast normalization (clip 2%..98% to suppress glare/wear outliers)
    lo, hi = float(np.percentile(gray, 2)), float(np.percentile(gray, 98))
    g_stretch = np.clip((gray - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
    g_norm = (g_stretch - float(g_stretch.mean())) / (float(g_stretch.std()) + 1e-4)

    # Gradients
    gy, gx = np.gradient(g_norm)
    mag = np.sqrt(gx * gx + gy * gy)

    # 1. Structure grid (8x8)
    lum_8 = ES2._resize_np(g_norm, (8, 8)).reshape(-1) * 1.15
    # 2. Gradient grids (4x4)
    gx_4 = ES2._resize_np(np.abs(gx).astype(np.float32), (4, 4)).reshape(-1) * 0.75
    gy_4 = ES2._resize_np(np.abs(gy).astype(np.float32), (4, 4)).reshape(-1) * 0.75
    mag_4 = ES2._resize_np(mag.astype(np.float32), (4, 4)).reshape(-1) * 0.90

    # 3. Radial ring profile (8 rings x [mean lum, mean mag]) — strictly rotation-invariant!
    yy, xx = np.mgrid[0:48, 0:48].astype(np.float32)
    rad = np.sqrt(((xx - 23.5) / 24.0) ** 2 + ((yy - 23.5) / 24.0) ** 2)
    ring_feats = []
    for k in range(8):
        rm = (rad >= k / 8.0) & (rad < (k + 1) / 8.0)
        if np.any(rm):
            ring_feats.append(float(g_norm[rm].mean()))
            ring_feats.append(float(mag[rm].mean()))
        else:
            ring_feats.extend([0.0, 0.0])
    radial = np.asarray(ring_feats, dtype=np.float32) * 0.6

    # 4. Opponent chromaticity (illumination-invariant) 4x4 + coarse chroma hist
    rg = (r - g) / (r + g + b + 0.15)
    yb = (0.5 * (r + g) - b) / (r + g + b + 0.15)
    rg_4 = ES2._resize_np(rg.astype(np.float32), (4, 4)).reshape(-1) * 1.4
    yb_4 = ES2._resize_np(yb.astype(np.float32), (4, 4)).reshape(-1) * 1.4
    # 16-bin hue/chroma + 16-bin intensity histograms
    sat = np.sqrt(rg * rg + yb * yb)
    hue = (np.arctan2(yb, rg) + np.pi) * (16.0 / (2.0 * np.pi))
    h_bins = np.clip(hue.astype(np.int32), 0, 15)
    h_hist = np.bincount(h_bins.reshape(-1), weights=sat.reshape(-1), minlength=16).astype(np.float32)
    h_hist = h_hist / (float(h_hist.sum()) + 1e-5) * 1.2
    l_bins = np.clip((g_stretch * 16.0).astype(np.int32), 0, 15)
    l_hist = np.bincount(l_bins.reshape(-1), minlength=16).astype(np.float32)
    l_hist = l_hist / (float(l_hist.sum()) + 1e-5) * 0.8

    # 5. Gradient orientation histogram (32 bins, weighted by mag)
    ang = (np.arctan2(gy, gx) + np.pi) * (16.0 / np.pi)
    o_bins = np.clip(ang.astype(np.int32), 0, 31)
    o_hist = np.bincount(o_bins.reshape(-1), weights=mag.reshape(-1), minlength=32).astype(np.float32)
    o_hist = o_hist / (float(o_hist.sum()) + 1e-5) * 1.0

    # 6. Coarse 4x4 fine-scale Laplacian/high-pass energy
    lap = (
        np.roll(g_norm, 1, 0) + np.roll(g_norm, -1, 0)
        + np.roll(g_norm, 1, 1) + np.roll(g_norm, -1, 1)
        - 4.0 * g_norm
    )
    lap_4 = ES2._resize_np(np.abs(lap).astype(np.float32), (4, 4)).reshape(-1) * 0.45

    vec = np.concatenate([lum_8, gx_4, gy_4, mag_4, radial, rg_4, yb_4, h_hist, l_hist, o_hist, lap_4]).astype(np.float32)
    n = float(np.linalg.norm(vec))
    return (vec / n) if n > 1e-8 else vec


def d4_views(img_bgr: np.ndarray) -> List[np.ndarray]:
    """8 dihedral D4 orientations (4 rotations x {no flip, horizontal flip})."""
    flip = img_bgr[:, ::-1, :].copy()
    return [np.rot90(img_bgr, k).copy() for k in range(4)] + [np.rot90(flip, k).copy() for k in range(4)]


def load_rect_marks() -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for jpg in sorted(RECT_DIR.glob("*.jpg")):
        rid = jpg.stem
        jp = RUGS_DIR / f"{rid}.json"
        if not jp.exists():
            continue
        d = json.loads(jp.read_text(encoding="utf-8"))
        marks = [mk for mk in (d.get("marks") or []) if mk.get("status") == "confirmed" and mk.get("scheme")]
        if not marks:
            continue
        img_rgb = np.asarray(Image.open(jpg).convert("RGB"))
        img_bgr = img_rgb[:, :, ::-1].copy()
        h, w = img_bgr.shape[:2]
        for mk in marks:
            box = mk.get("box")
            if not box or len(box) < 4 or float(box[2]) <= 0.005 or float(box[3]) <= 0.005:
                continue
            bx, by, bw, bh = [float(v) for v in box[:4]]
            ar = (bw * w) / max(bh * h, 1.0)
            ar_sym = max(ar, 1.0 / max(ar, 1e-4))
            z = str(mk.get("zone") or ES2.detect_zone(box))
            if z in ("medallion", "corner", "other"):
                z_norm = "field"
            elif z in ("border", "guard"):
                z_norm = "border"
            else:
                z_norm = "field"
            records.append({
                "rid": rid,
                "scheme": str(mk["scheme"]),
                "zone": z_norm,
                "box": box,
                "ar_sym": float(ar_sym),
                "crop": ES2.crop_zone_aware(img_bgr, box, z_norm, size=112),
            })
    return records


def run_part_b(records: List[Dict[str, Any]], twin_thr: float = 0.92) -> Dict[str, Any]:
    rids = [r["rid"] for r in records]
    schemes = [r["scheme"] for r in records]
    zones = [r["zone"] for r in records]
    ars = np.asarray([r["ar_sym"] for r in records], dtype=np.float32)

    excl = build_exclusion_map(sorted(set(rids)), twin_thr=twin_thr, use_same_ok=True)
    n = len(records)
    allowed = np.ones((n, n), dtype=bool)
    for i in range(n):
        ex = excl[rids[i]]
        for j in range(n):
            if rids[j] in ex:
                allowed[i, j] = False

    # Precompute aspect-ratio & zone multipliers
    log_ar_diff = np.abs(np.log(ars[:, None] / np.maximum(ars[None, :], 1e-4)))
    asp_mult = 0.70 + 0.30 * np.exp(-0.5 * log_ar_diff)
    zone_mult = np.where(np.asarray(zones)[:, None] == np.asarray(zones)[None, :], 1.0, 0.80).astype(np.float32)

    def embed_all(fn, views_mode: str) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        if views_mode == "1":
            vecs = np.stack([fn(r["crop"]) for r in records])[:, None, :]
        elif views_mode == "rot4":
            vecs = np.stack([np.stack([fn(v) for _, v in ES2.rot4_views(r["crop"])]) for r in records])
        elif views_mode == "d4":
            vecs = np.stack([np.stack([fn(v) for v in d4_views(r["crop"])]) for r in records])
        else:
            raise ValueError(views_mode)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n
        return vecs.astype(np.float32), dt_ms

    def sim_max_views(q_vecs: np.ndarray, g_vecs: np.ndarray) -> np.ndarray:
        # Compare query multi-views [N, V, D] against canonical gallery [N, 1, D] (fast: O(N*N*V))
        # Using einsum in float32 avoids macOS Accelerate fp64 matmul warnings
        return np.einsum("nvd,md->nvm", q_vecs, g_vecs[:, 0, :]).max(axis=1)

    def pool_sim_by_rug_scheme(sim: np.ndarray) -> np.ndarray:
        groups: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        for i, (r, s) in enumerate(zip(rids, schemes)):
            groups[(r, s)].append(i)
        out = np.empty_like(sim)
        for idxs in groups.values():
            avg = sim[idxs].mean(axis=0)
            out[idxs] = avg
        return out

    # 1. Baseline 192-d
    v192_1, dt192_1 = embed_all(ES2.extract_visual_descriptor, "1")
    v192_4, dt192_4 = embed_all(ES2.extract_visual_descriptor, "rot4")
    v192_8, dt192_8 = embed_all(ES2.extract_visual_descriptor, "d4")

    s192_1 = v192_1[:, 0, :] @ v192_1[:, 0, :].T
    s192_4 = sim_max_views(v192_4, v192_1)
    s192_8 = sim_max_views(v192_8, v192_1)

    # Mean-centered 192-d
    mu192 = v192_1[:, 0, :].mean(axis=0, keepdims=True)
    v192_1c = l2_norm(v192_1 - mu192[:, None, :])
    v192_8c = l2_norm(v192_8 - mu192[:, None, :])
    s192_8c = sim_max_views(v192_8c, v192_1c)

    # 2. Improved 240-d CPU v3 descriptor
    v3_1, dtv3_1 = embed_all(extract_cpu_v3_descriptor, "1")
    v3_8, dtv3_8 = embed_all(extract_cpu_v3_descriptor, "d4")

    sv3_1 = v3_1[:, 0, :] @ v3_1[:, 0, :].T
    sv3_8 = sim_max_views(v3_8, v3_1)

    mu3 = v3_1[:, 0, :].mean(axis=0, keepdims=True)
    v3_1c = l2_norm(v3_1 - mu3[:, None, :])
    v3_8c = l2_norm(v3_8 - mu3[:, None, :])
    sv3_8c = sim_max_views(v3_8c, v3_1c)
    sv3_8c_csls = compute_csls(sv3_8c, k=10, mask=allowed)

    res_base = compute_retrieval_metrics(s192_1, schemes, schemes, allowed, return_details=True)
    fail_conf = Counter((ts, ps) for _, ts, ps, _, _, _ in res_base.get("fails", []))

    metrics = {
        "n_marks": n,
        "n_rugs": len(set(rids)),
        "n_schemes": len(set(schemes)),
        "twin_thr": twin_thr,
        "baseline_192d_1view": {**{k: v for k, v in res_base.items() if k != "fails"}, "embed_ms": round(dt192_1, 3)},
        "192d_rot4": {**compute_retrieval_metrics(s192_4, schemes, schemes, allowed), "embed_ms": round(dt192_4, 3)},
        "192d_d4": {**compute_retrieval_metrics(s192_8, schemes, schemes, allowed), "embed_ms": round(dt192_8, 3)},
        "192d_d4_aspect": {**compute_retrieval_metrics(np.maximum(s192_8, 0.0) * asp_mult, schemes, schemes, allowed), "embed_ms": round(dt192_8, 3)},
        "192d_d4_aspect_zone": {**compute_retrieval_metrics(np.maximum(s192_8, 0.0) * asp_mult * zone_mult, schemes, schemes, allowed), "embed_ms": round(dt192_8, 3)},
        "192d_d4_centered": {**compute_retrieval_metrics(s192_8c, schemes, schemes, allowed), "embed_ms": round(dt192_8, 3)},
        "192d_d4_multi_repeat": {**compute_retrieval_metrics(pool_sim_by_rug_scheme(s192_8), schemes, schemes, allowed), "embed_ms": round(dt192_8, 3)},
        "192d_d4_aspect_zone_mr": {**compute_retrieval_metrics(pool_sim_by_rug_scheme(np.maximum(s192_8c, 0.0) * asp_mult * zone_mult), schemes, schemes, allowed), "embed_ms": round(dt192_8, 3)},
        "cpu_v3_240d_1view": {**compute_retrieval_metrics(sv3_1, schemes, schemes, allowed), "embed_ms": round(dtv3_1, 3)},
        "cpu_v3_240d_d4": {**compute_retrieval_metrics(sv3_8, schemes, schemes, allowed), "embed_ms": round(dtv3_8, 3)},
        "cpu_v3_240d_d4_centered": {**compute_retrieval_metrics(sv3_8c, schemes, schemes, allowed), "embed_ms": round(dtv3_8, 3)},
        "cpu_v3_240d_d4_csls": {**compute_retrieval_metrics(sv3_8c_csls, schemes, schemes, allowed), "embed_ms": round(dtv3_8, 3)},
        "cpu_v3_240d_d4_aspect_zone": {**compute_retrieval_metrics(np.maximum(sv3_8c, 0.0) * asp_mult * zone_mult, schemes, schemes, allowed), "embed_ms": round(dtv3_8, 3)},
        "cpu_v3_240d_d4_multi_repeat": {**compute_retrieval_metrics(pool_sim_by_rug_scheme(sv3_8), schemes, schemes, allowed), "embed_ms": round(dtv3_8, 3)},
        "cpu_v3_240d_d4_csls_mr": {**compute_retrieval_metrics(pool_sim_by_rug_scheme(sv3_8c_csls), schemes, schemes, allowed), "embed_ms": round(dtv3_8, 3)},
        "cpu_v3_240d_d4_aspect_zone_csls_mr": {**compute_retrieval_metrics(pool_sim_by_rug_scheme(compute_csls(np.maximum(sv3_8c, 0.0) * asp_mult * zone_mult, k=10, mask=allowed)), schemes, schemes, allowed), "embed_ms": round(dtv3_8, 3)},
        "top_confusions_baseline": [{"true": a, "pred": b, "count": c} for (a, b), c in fail_conf.most_common(8)],
    }
    return metrics


def main() -> None:
    print("=== Running Part A (t109 384-d DINOv3 bank & t108 bridge) ===")
    part_a_primary = run_part_a(twin_thr=0.92, label="primary_same_ok_plus_twin092")
    part_a_ultra = run_part_a(twin_thr=0.709, label="ultra_strict_twin0709")

    print("=== Running Part B (CPU visual descriptors on 55 rectified rugs) ===")
    records = load_rect_marks()
    part_b_primary = run_part_b(records, twin_thr=0.92)
    part_b_ultra = run_part_b(records, twin_thr=0.709)

    results = {
        "part_a_primary": part_a_primary,
        "part_a_ultra_strict": part_a_ultra,
        "part_b_primary": part_b_primary,
        "part_b_ultra_strict": part_b_ultra,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n--- PART A1 (t109 Cross-Carpet Elem->Elem, primary twin_thr=0.92) ---")
    for k, v in part_a_primary["a1_elem2elem"].items():
        if isinstance(v, dict) and "top1" in v:
            print(f"  {k:34s} n={v['n']:4d} T1={v['top1']:5.2f}% T3={v['top3']:5.2f}% T5={v['top5']:5.2f}% MRR={v['mrr']:.4f}")
    print("  Top confusions:", part_a_primary["a1_elem2elem"]["top_confusions"][:5])

    print("\n--- PART A1 ULTRA-STRICT (twin_thr=0.709) ---")
    for k in ("raw_cosine", "mean_centered", "centered_csls_k10", "multi_repeat_pool_centered_csls"):
        v = part_a_ultra["a1_elem2elem"][k]
        print(f"  {k:34s} n={v['n']:4d} T1={v['top1']:5.2f}% T3={v['top3']:5.2f}% T5={v['top5']:5.2f}% MRR={v['mrr']:.4f}")

    print("\n--- PART A2 (t109 -> t108 Elem->Scheme, 1293 schemes) ---")
    print("  cos(mean_t109, mean_t108) =", part_a_primary["a2_elem2scheme"]["cos_mean_vectors"])
    for k, v in part_a_primary["a2_elem2scheme"].items():
        if isinstance(v, dict) and "top1" in v:
            print(f"  {k:34s} n={v['n']:4d} T1={v['top1']:5.2f}% T3={v['top3']:5.2f}% T5={v['top5']:5.2f}% MRR={v['mrr']:.4f} med={v['med_rank']}")

    print("\n--- PART B (Rectified rugs CPU descriptors, primary twin_thr=0.92) ---")
    for k, v in part_b_primary.items():
        if isinstance(v, dict) and "top1" in v:
            print(f"  {k:36s} n={v['n']:3d} T1={v['top1']:5.2f}% T3={v['top3']:5.2f}% T5={v['top5']:5.2f}% MRR={v['mrr']:.4f} emb={v['embed_ms']:.3f}ms")
    print("  Top confusions:", part_b_primary["top_confusions_baseline"][:5])

    print("\n--- PART B ULTRA-STRICT (twin_thr=0.709) ---")
    for k in ("baseline_192d_1view", "192d_d4", "cpu_v3_240d_d4", "cpu_v3_240d_d4_aspect_zone_csls_mr"):
        v = part_b_ultra[k]
        print(f"  {k:36s} n={v['n']:3d} T1={v['top1']:5.2f}% T3={v['top3']:5.2f}% T5={v['top5']:5.2f}% MRR={v['mrr']:.4f}")
    print(f"\nSaved metrics JSON -> {OUT_JSON}")


if __name__ == "__main__":
    main()
