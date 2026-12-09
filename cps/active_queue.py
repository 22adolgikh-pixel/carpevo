"""T-106: порядок карточек для эксперта по активному обучению (TypiClust → margin).

Когда меток мало, «самые неуверенные первыми» работает плохо (холодный старт): модель
неуверенна почти везде, и эксперт получает выбросы. TypiClust (Hacohen et al., ICML 2022)
вместо этого берёт самые типичные ковры из кластеров, где меток ещё нет. Когда меток у задачи
набралось ~500, переходим на margin — ближе всего к 0,5 первыми (правило TCM, arXiv 2403.03728).
К любому порядку подмешиваем 30 % «лёгких» карточек: один эксперт устаёт от сплошь трудных.

Ковры бенчмарка T-104 (`cps/tools/bench/leak_exclude.json`) в очередь не попадают.
Только numpy.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

SWITCH_AT = 500  # меток на задачу, после которых TypiClust → margin
EASY_FRAC = 0.3


def kmeans(E: np.ndarray, k: int, iters: int = 30, seed: int = 0, n_init: int = 5) -> np.ndarray:
    """k-means++ на нормированных векторах (косинус), лучший из n_init запусков."""
    best, best_score = None, -np.inf
    X = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    for r in range(n_init):
        lab, C = _kmeans_once(E, k, iters, seed * 1000 + r)
        score = float((X * C[lab]).sum())
        if score > best_score:
            best, best_score = lab, score
    return best


def _kmeans_once(E: np.ndarray, k: int, iters: int, seed: int):
    rng = np.random.default_rng(seed)
    X = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    n = len(X)
    k = max(1, min(k, n))
    cent = [X[rng.integers(n)]]
    d2 = np.full(n, np.inf)
    for _ in range(1, k):
        d2 = np.minimum(d2, ((X - cent[-1]) ** 2).sum(1))
        p = d2 / d2.sum() if d2.sum() > 0 else None
        cent.append(X[rng.choice(n, p=p)])
    C = np.stack(cent)
    lab = np.zeros(n, dtype=int)
    for _ in range(iters):
        lab = (X @ C.T).argmax(1)
        newC = np.stack([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        newC /= np.linalg.norm(newC, axis=1, keepdims=True) + 1e-9
        if np.allclose(newC, C):
            break
        C = newC
    return lab, C


def typicality(E: np.ndarray, idx: np.ndarray, knn: int = 20) -> np.ndarray:
    """Типичность = 1 / среднее расстояние до k ближайших внутри кластера."""
    X = E[idx] / (np.linalg.norm(E[idx], axis=1, keepdims=True) + 1e-9)
    if len(X) == 1:
        return np.ones(1)
    D = 1 - X @ X.T
    np.fill_diagonal(D, np.inf)
    k = min(knn, len(X) - 1)
    return 1.0 / (np.sort(D, axis=1)[:, :k].mean(1) + 1e-9)


def typiclust_order(E: np.ndarray, labeled: Sequence[bool], budget: int, n_clusters: Optional[int] = None,
                    min_size: int = 5, seed: int = 0) -> List[int]:
    """Индексы неразмеченных в порядке TypiClust: по одному самому типичному из каждого кластера,
    начиная с больших кластеров без меток; затем следующий круг."""
    labeled = np.asarray(labeled, dtype=bool)
    n = len(E)
    k = n_clusters or max(2, min(n // max(min_size, 1), int(labeled.sum()) + budget))
    lab = kmeans(E, k, seed=seed)
    pools = []
    for j in range(k):
        idx = np.where(lab == j)[0]
        if len(idx) == 0:
            continue
        free = idx[~labeled[idx]]
        if len(free) == 0:
            continue
        t = typicality(E, idx)
        t_free = t[~labeled[idx]]
        order = free[np.argsort(-t_free)]
        pools.append((int(labeled[idx].sum()), -len(idx), j, list(order)))
    pools.sort()
    out: List[int] = []
    while len(out) < budget and any(p[3] for p in pools):
        for p in pools:
            if p[3] and len(out) < budget:
                out.append(int(p[3].pop(0)))
    return out


def margin_order(probs: Dict[str, float]) -> List[str]:
    return sorted(probs, key=lambda r: abs(probs[r] - 0.5))


def mix_easy(hard: List[str], easy: List[str], frac: float = EASY_FRAC) -> List[str]:
    """Каждая ~1/frac-я карточка — лёгкая (высокая уверенность машины)."""
    out, e = [], [x for x in easy if x not in set(hard)]
    step = max(2, int(round(1 / frac))) if frac > 0 else 0
    for i, h in enumerate(hard):
        if step and i and i % (step - 1) == 0 and e:
            out.append(e.pop(0))
        out.append(h)
    return out


def bench_exclude(path: Optional[str] = None) -> set:
    path = path or os.path.join(os.path.dirname(__file__), "tools", "bench", "leak_exclude.json")
    try:
        d = json.load(open(path, encoding="utf-8"))
        return set(d.get("test_clusters", [])) | set(d.get("dev_clusters", []))
    except (OSError, ValueError):
        return set()


def plan(ids: List[str], E: np.ndarray, labeled: Sequence[bool], n_labels_task: int, budget: int = 200,
         probs: Optional[Dict[str, float]] = None, exclude: Optional[set] = None, seed: int = 0) -> dict:
    """Порядок ковров для очереди задачи. Возвращает {"mode", "order"}."""
    exclude = exclude or set()
    keep = [i for i, r in enumerate(ids) if r not in exclude]
    ids_k = [ids[i] for i in keep]
    E_k = E[keep]
    lab_k = np.asarray(labeled, dtype=bool)[keep]
    if n_labels_task >= SWITCH_AT and probs:
        hard = [r for r in margin_order({r: p for r, p in probs.items() if r in set(ids_k)})]
        easy = sorted((r for r in hard), key=lambda r: -abs(probs[r] - 0.5))
        return {"mode": "margin", "order": mix_easy(hard[:budget], easy)[:budget]}
    order = [ids_k[i] for i in typiclust_order(E_k, lab_k, budget, seed=seed)]
    return {"mode": "typiclust", "order": order}


def load_order(path: str) -> Dict[str, int]:
    """Ранги ковров из файла очереди (DATA/active_queue.json): {kind: {"order": [...]}}."""
    try:
        d = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d


def reorder(cards: List[dict], ranks: Dict[str, int], key: str = "rid") -> List[dict]:
    """Стабильно поднимает карточки ковров из плана наверх; остальные — в прежнем порядке после них."""
    big = 10 ** 9
    return sorted(cards, key=lambda c: ranks.get(c.get(key), big))
