"""T-105: конформный автоприём машинных предложений с гарантией ошибки (Learn-Then-Test).

Идея. У каждой очереди (поиск повторов, сеть элементов, симметрия, «тот же элемент на
другом ковре» …) есть балл машины и решения эксперта «да / нет». Ищем порог λ, выше
которого доля ошибок среди принятых без человека не больше α (по умолчанию 2 %) с
вероятностью ≥ 1 − δ. Порог выбирается процедурой Learn-Then-Test с заранее заданной
сеткой порогов: для каждого λ проверяем гипотезу «риск > α» точным биномиальным тестом
с поправкой Бонферрони и берём самый мягкий из прошедших (Angelopoulos et al.).

Гарантия — относительно ответов этого эксперта и при условии, что новые предложения
похожи на калибровочные (те же источники, та же версия модели). Поэтому: перекалибровка
раз в неделю и аудит 5 % автопринятого (см. T-118).

Только стандартная библиотека; работает на CPU-сервере.
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ALPHA = 0.02
DELTA = 0.05
MIN_N = 30  # меньше — порог не ставим


def _log_binom_pmf(k: int, n: int, p: float) -> float:
    if p <= 0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1:
        return 0.0 if k == n else -math.inf
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + k * math.log(p) + (n - k) * math.log1p(-p))


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(Bin(n, p) ≤ k), устойчиво через log-sum-exp."""
    if k >= n:
        return 1.0
    logs = [_log_binom_pmf(i, n, p) for i in range(0, k + 1)]
    m = max(logs)
    return min(1.0, math.exp(m) * sum(math.exp(x - m) for x in logs))


def cp_upper(k: int, n: int, conf: float = 0.95) -> float:
    """Верхняя граница Клоппера–Пирсона для доли ошибок k/n (односторонняя)."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    a = 1 - conf
    for _ in range(60):
        mid = (lo + hi) / 2
        if binom_cdf(k, n, mid) > a:
            lo = mid
        else:
            hi = mid
    return hi


GRID = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8)  # доли автоприёма, задаются до ответов


def ltt_threshold(scores: Sequence[float], ok: Sequence[int], alpha: float = ALPHA,
                  delta: float = DELTA, min_n: int = MIN_N, grid: Sequence[float] = GRID) -> Optional[dict]:
    """Порог автоприёма по Learn-Then-Test с поправкой Бонферрони на сетке порогов.

    Кандидаты — пороги, отрезающие заранее заданные доли самых высоких баллов (сетка зависит
    только от баллов, не от ответов). Для каждого проверяется H0 «риск > α» точным биномиальным
    тестом на уровне δ/K; из прошедших берётся самый мягкий (наибольшее покрытие).
    Фиксированная последовательность «сверху вниз» здесь хуже: верхние пороги содержат мало
    примеров и отвергнуть H0 там почти невозможно, из-за чего процедура останавливается сразу.
    ok[i] = 1, если эксперт подтвердил предложение. None — автоприём для очереди выключен.
    """
    pairs = sorted(zip(scores, ok), key=lambda t: -t[0])
    if not pairs:
        return None
    level = delta / len(grid)
    best = None
    for frac in grid:
        k = max(1, int(round(frac * len(pairs))))
        thr = pairs[k - 1][0]
        acc = [o for s, o in pairs if s >= thr]  # одинаковые баллы входят вместе
        n = len(acc)
        err = n - sum(acc)
        if n < min_n:
            continue
        p_value = binom_cdf(err, n, alpha)  # H0: риск ≥ α
        if p_value <= level and (best is None or n > best["n_accept"]):
            best = {"threshold": thr, "n_accept": n, "errors": err, "p_value": p_value, "level": level}
    return best


def accept(model: dict, queue: str, score: Optional[float]) -> bool:
    q = (model.get("queues") or {}).get(queue)
    if not q or q.get("threshold") is None or score is None:
        return False
    return score >= q["threshold"]


def load_model(path: Optional[str] = None) -> dict:
    path = path or os.path.join(os.path.dirname(__file__), "models", "conformal_accept_v1.json")
    try:
        return json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return {}


# ---------- данные из карточек и журнала /m ----------

# «xfind» (ночной поиск) в карточках хранит только принятые находки — отклонённые там не
# остаются, поэтому по карточкам его калибровать нельзя (точность выглядела бы 100 %).
MARK_QUEUES = {"1": "repeats", "embed": "elem_net", "sym": "symmetry"}


def mark_examples(cards: Iterable[dict]) -> Dict[str, List[Tuple[float, int, int, str]]]:
    """(балл, 1=подтверждено, время, ковёр) по очередям рамок; «перенос с двойника» — балл 1."""
    out: Dict[str, List[Tuple[float, int, int, str]]] = {}
    for c in cards:
        for m in c.get("marks") or []:
            st = m.get("status")
            if st not in ("confirmed", "rejected"):
                continue
            if m.get("xfer"):
                q, s = "twin_transfer", 1.0
            else:
                q = MARK_QUEUES.get(str(m.get("machine")))
                s = m.get("score")
                if q is None or not isinstance(s, (int, float)):
                    continue
            t = m.get("confirmed_at") or m.get("fixed_at") or m.get("at") or 0
            out.setdefault(q, []).append((float(s), int(st == "confirmed"), int(t), c["id"]))
    return out


def xsame_examples(micro_rows: Iterable[dict]) -> List[Tuple[float, int, int, str]]:
    out = []
    for r in micro_rows:
        if r.get("type") == "xsame" and "sim" in r and r.get("a") in ("same", "diff", "similar"):
            out.append((float(r["sim"]), int(r["a"] == "same"), int(r.get("t", 0)), r.get("rid", "")))
    return out


def temporal_eval(rows: List[Tuple[float, int, int, str]], frac_cal: float = 0.6,
                  alpha: float = ALPHA, delta: float = DELTA) -> dict:
    """Калибруем на ранних решениях, проверяем на поздних (как в жизни)."""
    rows = sorted(rows, key=lambda r: r[2])
    k = int(len(rows) * frac_cal)
    cal, test = rows[:k], rows[k:]
    thr = ltt_threshold([r[0] for r in cal], [r[1] for r in cal], alpha, delta)
    res = {"n_cal": len(cal), "n_test": len(test), "base_precision_test": (sum(r[1] for r in test) / len(test)) if test else None}
    if not thr:
        res.update({"threshold": None, "coverage_test": 0.0})
        return res
    acc = [r for r in test if r[0] >= thr["threshold"]]
    err = sum(1 - r[1] for r in acc)
    res.update({
        "threshold": thr["threshold"], "coverage_cal": thr["n_accept"] / len(cal),
        "coverage_test": len(acc) / len(test) if test else 0.0, "n_accept_test": len(acc),
        "errors_test": err, "error_rate_test": err / len(acc) if acc else 0.0,
        "error_upper95_test": cp_upper(err, len(acc)) if acc else None,
    })
    return res
