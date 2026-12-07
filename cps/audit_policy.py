"""T-035: политика проверки машинных решений (v12.72 -> v12.73). Чистые функции, без Flask/диска, чтобы их проверял тест.

Разбор ответов владельца 2026-12-03 (claude/field_audit_analysis_2026-12-03.md):
  * автополе: 6 ошибок из 25 проверок (24 %), включая тир S: «двойной замок» не независим (field_net_v2 учена на ответах Gemini);
  * автоуглы: 0 из 10, данных мало; прежняя калибровка давала 8,8 % ошибок >2 % на smax <= 0,40 %, безопасным считался smax <= 0,20 %.
"""
import re

AQ_SAFE_S = 0.002          # автоугол принимается без человека только при smax <= 0,20 % (калибровка: 15 ковров из 384)
FRINGE_ASYM_MAX = 0.20     # относительная асимметрия торцевых кайм |top - bot| / mean >= 20% (Gold Pool: ловит 155 скрытых от TTA)


def fringe_asymmetry(field_box):
    """Относительная асимметрия торцевых (top/bot) и боковых (left/right) кайм по рамке поля [x0, y0, x1, y1].

    На 643 коврах Золотого пула боковые каймы симметричны (медиана 4.4%, >=20% только у 2.8%),
    а торцевые перекошены >=20% у 24.7% ковров (97.5% из них проходили TTA с smax <= 1.0%).
    """
    try:
        if not field_box or len(field_box) != 4:
            return None
        x0, y0, x1, y1 = [float(v) for v in field_box]
        ml, mt, mr, mb = x0, y0, 1.0 - x1, 1.0 - y1
        if min(ml, mt, mr, mb) < 0.005:
            return None
        tb_mean = 0.5 * (mt + mb)
        lr_mean = 0.5 * (ml + mr)
        tb_asym = abs(mt - mb) / max(tb_mean, 1e-6)
        lr_asym = abs(ml - mr) / max(lr_mean, 1e-6)
        if tb_asym >= FRINGE_ASYM_MAX:
            kind = "truncated_end" if (min(mt, mb) < 0.04 and max(mt, mb) >= 0.065) else "fringe_or_skew"
        else:
            kind = "ok"
        return {
            "tb_asym": round(tb_asym, 4),
            "lr_asym": round(lr_asym, 4),
            "fringe_suspect": tb_asym >= FRINGE_ASYM_MAX,
            "kind": kind,
        }
    except (TypeError, ValueError):
        return None


def aq_safe(item, field_box=None):
    """углы из auto_quad_tier_a.json можно принять без человека? Остальные идут человеку карточкой «да / поправить».

    Если передан `field_box` (рамка поля [x0,y0,x1,y1]), дополнительно срабатывает Fringe-Guard:
    при асимметрии торцов >= 20% автоприём блокируется, даже если TTA `smax` мал.
    """
    try:
        if item is None or float(item.get("s")) > AQ_SAFE_S:
            return False
    except (TypeError, ValueError):
        return False
    if field_box is not None:
        fa = fringe_asymmetry(field_box)
        if fa and fa["fringe_suspect"]:
            return False
    return True


_KIND = re.compile(r"embroider|textile|suzani|tapestry|silk_|prayer|namazl|mihrab|(?<![a-z])saf(?![a-z])|niche|kilim|palas|sumak|zili|verni|jejim|cecim", re.I)


def af_priority(rid, item):
    """чем больше, тем раньше человек должен посмотреть автополе. Эвристика по 6 ошибкам проверки: 4 из них попали бы в верхние 16 %."""
    s = 3 if _KIND.search(rid or "") else 0
    item = item or {}
    if item.get("t") == "tier_a": s += 1
    b = item.get("b")
    if b and len(b) == 4:
        x0, y0, x1, y1 = b
        ml, mr, mt, mb = x0, 1 - x1, y0, 1 - y1
        if min(ml, mr, mt, mb) < 0.06: s += 2                       # тонкая рамка: машина, скорее всего, взяла весь кадр
        if abs(ml - mr) > 0.05 or abs(mt - mb) > 0.05: s += 2       # несимметричные отступы
    return s


def af_deviation(F, it):
    """человек (layout.field) против машины (it: {"b": [x0,y0,x1,y1]}), в % меньшей стороны ковра.
    Знак «+»: рамка машины БОЛЬШЕ поля человека с этой стороны. None: сравнить нельзя."""
    try:
        C = (F or {}).get("curves") or {}
        w, h = float(F.get("w") or 0), float(F.get("h") or 0)
        b = it.get("b") or []
        if len(b) != 4 or not w or not h or not C: return None
        med = lambda v: sorted(v)[len(v) // 2] if v else 0
        hum = [med(C.get("left") or []) / w, med(C.get("top") or []) / h, 1 - med(C.get("right") or []) / w, 1 - med(C.get("bot") or []) / h]
        k = min(w, h)
        d = {"left": (hum[0] - b[0]) * w / k, "top": (hum[1] - b[1]) * h / k, "right": (b[2] - hum[2]) * w / k, "bot": (b[3] - hum[3]) * h / k}
        d = {s: round(100 * v, 2) for s, v in d.items()}
        d["max_abs"] = round(max(abs(v) for v in d.values()), 2)
        return d
    except (TypeError, ValueError, AttributeError):
        return None
