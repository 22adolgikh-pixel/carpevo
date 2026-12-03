"""T-035: политика проверки машинных решений (v12.72 -> v12.73). Чистые функции, без Flask/диска, чтобы их проверял тест.

Разбор ответов владельца 2026-12-03 (claude/field_audit_analysis_2026-12-03.md):
  * автополе: 6 ошибок из 25 проверок (24 %), включая тир S: «двойной замок» не независим (field_net_v2 учена на ответах Gemini);
  * автоуглы: 0 из 10, данных мало; прежняя калибровка давала 8,8 % ошибок >2 % на smax <= 0,40 %, безопасным считался smax <= 0,20 %.
"""
import re

AQ_SAFE_S = 0.002          # автоугол принимается без человека только при smax <= 0,20 % (калибровка: 15 ковров из 384)


def aq_safe(item):
    """углы из auto_quad_tier_a.json можно принять без человека? Остальные идут человеку карточкой «да / поправить»."""
    try:
        return item is not None and float(item.get("s")) <= AQ_SAFE_S
    except (TypeError, ValueError):
        return False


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
