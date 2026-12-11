"""T-105: признаки машинных предложений рамок для калибровки «эксперт подтвердит».

Признаки группы (без статуса): балл, отставание от лучшего в группе, ранг, размер и пропорции
относительно рамок человека, зона, флаги. Проверка 09.12.2026 (обучение на ранних решениях,
проверка на поздних): логистическая модель по этим признакам НЕ лучше сырого балла поиска
повторов (AUC 0,77 и 0,77), для сети элементов оба ниже 0,5. Модель в прод не выкладывается;
модуль оставлен для повторных замеров после T-107 / T-109 (`run_t105_conformal`).
"""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from typing import Dict, List, Optional

MACHINES = ("1", "embed", "sym")
ZONES = ("field", "border", "other", "corner", "minor")
FEATURES = ["score", "gap_to_best", "rank", "log_n_props", "n_human", "log_area_rel", "abs_log_aspect_rel",
            "no_human", "rotated", "flipped", "refined", "has_sam", "log_area"] + \
           [f"m_{m}" for m in MACHINES] + [f"z_{z}" for z in ZONES]


def _is_human(m: dict) -> bool:
    return "машина" not in str(m.get("by", "")) and str(m.get("machine")) in ("0", "None")


def group_features(marks: List[dict]) -> Dict[str, List[float]]:
    """Признаки для всех машинных предложений одной группы (без использования статуса)."""
    hum = [m for m in marks if _is_human(m)]
    props = [m for m in marks if str(m.get("machine")) in MACHINES and isinstance(m.get("score"), (int, float))]
    if not props:
        return {}
    sc = sorted((m["score"] for m in props), reverse=True)

    def med(xs):
        xs = sorted(xs)
        return xs[len(xs) // 2] if xs else None

    ex_area = med([m["box"][2] * m["box"][3] for m in hum])
    ex_ar = med([m["box"][2] / max(1e-6, m["box"][3]) for m in hum])
    out = {}
    for m in props:
        b = m.get("box0") or m["box"]
        area = max(1e-9, b[2] * b[3])
        ar = b[2] / max(1e-6, b[3])
        f = [m["score"], m["score"] - sc[0], sc.index(m["score"]) / max(1, len(sc) - 1), math.log(len(props)), len(hum),
             math.log(area / ex_area) if ex_area else 0.0, abs(math.log(ar / ex_ar)) if ex_ar else 0.0,
             float(ex_area is None), float(bool(m.get("angle"))), float(bool(m.get("flip"))),
             float(bool(m.get("refined"))), float(bool(m.get("sam"))), math.log(area + 1e-6)]
        f += [float(str(m.get("machine")) == k) for k in MACHINES]
        f += [float(m.get("zone") == z) for z in ZONES]
        out[m["id"]] = f
    return out


def card_features(card: dict) -> Dict[str, List[float]]:
    grp = defaultdict(list)
    for m in card.get("marks") or []:
        grp[m.get("group") or m["id"]].append(m)
    out = {}
    for ms in grp.values():
        out.update(group_features(ms))
    return out


def load(path: Optional[str] = None) -> dict:
    path = path or os.path.join(os.path.dirname(__file__), "models", "mark_calib_v1.json")
    try:
        return json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def prob(model: dict, f: List[float]) -> Optional[float]:
    if not model or "coef" not in model:
        return None
    z = model["intercept"] + sum((x - mu) / sd * w for x, mu, sd, w in zip(f, model["mean"], model["std"], model["coef"]))
    return 1 / (1 + math.exp(-max(-40, min(40, z))))
