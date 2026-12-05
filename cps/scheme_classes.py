"""T-038 п.2: смысловые классы схем («наша рубрикация»).
Класс схемы = класс понятия словаря, с которым схема связана (meta.site_id / название).
Классы понятий — models/scheme_classes.json (из site/model/classes_manual.json)."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
# порядок = порядок кнопок в Студии
CLASSES = [
    ("zoomorphic", "🐾", "звери"), ("bird", "🐦", "птицы"), ("vegetal", "🌿", "растения"), ("buta", "💧", "бута"),
    ("geometric", "◇", "геометрия"), ("structure", "▭", "каймы, структура"), ("objects", "🏺", "предметы"),
    ("anthropomorphic", "🧍", "человек"), ("arabesque", "〰", "арабеска"), ("astral", "✦", "светила"),
    ("epigraphic", "✒", "надписи"), ("tamga", "ᛉ", "тамги"), ("mythical", "🐉", "мифические"),
]
KEYS = [c[0] for c in CLASSES]
_ITEMS = None


def items():
    global _ITEMS
    if _ITEMS is None:
        try:
            with open(os.path.join(HERE, "models", "scheme_classes.json"), encoding="utf-8") as f: _ITEMS = json.load(f).get("items") or {}
        except Exception:
            _ITEMS = {}
    return _ITEMS


def by_figure(by_concept, its=None):
    """by_concept: {id понятия: [{"id": id схемы, …}]} → {id схемы: [классы в порядке CLASSES]}."""
    its = items() if its is None else its
    out = {}
    for cid, figs in (by_concept or {}).items():
        cl = [k for k in KEYS if k in (its.get(cid) or [])]
        if not cl: continue
        for f in figs:
            cur = out.setdefault(f["id"], [])
            for k in cl:
                if k not in cur: cur.append(k)
    for v in out.values(): v.sort(key=KEYS.index)
    return out


def payload(by_concept, its=None):
    fig = by_figure(by_concept, its)
    n = {k: 0 for k in KEYS}
    for v in fig.values():
        for k in v: n[k] += 1
    return {"classes": [{"k": k, "i": i, "n": l, "c": n[k]} for k, i, l in CLASSES if n[k]], "fig": fig}
