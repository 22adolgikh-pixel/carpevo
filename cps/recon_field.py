"""T-160: центральное поле реконструкции. Чистые функции, контракт — cps/RECON.md, раздел «Поле».

Три уровня, которые не смешиваются:
  field_sources[] — копия матрицы и палитры схемы; после записи не меняется, исходная схема тоже;
  field_items[]   — экземпляры на ковре: место, размер клетки, поворот, отражение;
  palette         — у каждого экземпляра своя (null — цвета схемы).
field_sets[] — правило связи: симметрия относительно оси и/или повтор с шагом. Экземпляр с `own` стоит отдельно от правила.

Координаты — rect px. `x, y` — левый верхний угол рамки на ковре, `sx, sy` — px на клетку по осям КОВРА.
Матрица хранится неповёрнутой; порядок на ковре: отражение слева направо, затем поворот по часовой (как у рамок шага ③).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from .recon import ReconError, _colors
except ImportError:
    from recon import ReconError, _colors

ACTIONS = ("field_place", "field_update", "field_set", "field_unlink", "field_copy", "field_delete")
AXES = {"none": 0, "v": 1, "h": 2, "both": 3}      # v — пара слева/справа (вертикальная ось), h — сверху/снизу
GROUNDS = ("none", "inside", "all")                # фон схемы: не красить / только внутри контура / весь
GEOM = ("x", "y", "sx", "sy", "angle", "flip")
ITEMS_MAX, COUNT_MAX, CELLS_MAX, COLORS_MAX = 400, 40, 250_000, 36
SCALE_MIN, SCALE_MAX = 0.1, 100.0


def _bad(text: str) -> ReconError:
    return ReconError("bad_field", text)


def _num(v: Any, name: str) -> float:
    try:
        f = float(v) if not isinstance(v, bool) else float("nan")
    except (TypeError, ValueError):
        f = float("nan")
    if not math.isfinite(f) or abs(f) > 100_000:
        raise _bad(f"{name}: не число")
    return round(f, 4)


# ---------- геометрия (та же в index.html: fdSize, fdMirror, fdMember, fdBase) ----------
def size(g: Dict[str, Any], src: Dict[str, Any]) -> Tuple[float, float]:
    w, h = (src["h"], src["w"]) if g["angle"] % 180 else (src["w"], src["h"])
    return w * g["sx"], h * g["sy"]


def mirror(g: Dict[str, Any], src: Dict[str, Any], axis: str, at: float) -> Dict[str, Any]:
    w, h = size(g, src)
    if axis == "v":
        return dict(g, x=2 * at - g["x"] - w, angle=-g["angle"] % 360, flip=1 - g["flip"])
    return dict(g, y=2 * at - g["y"] - h, angle=(180 - g["angle"]) % 360, flip=1 - g["flip"])


def _in_place(g, src, rule, k):
    return mirror(g, src, "v", g["x"] + size(g, src)[0] / 2) if rule["alt"] and k % 2 else g


def member(base: Dict[str, Any], src: Dict[str, Any], rule: Dict[str, Any], k: int, m: int) -> Dict[str, Any]:
    """Место k-го повтора (0 — исходный) в отражении m (бит 1 — слева/справа, бит 2 — сверху/снизу)."""
    g = _in_place(base, src, rule, k)
    g = dict(g, x=g["x"] + k * rule["dx"], y=g["y"] + k * rule["dy"])
    if m & 1:
        g = mirror(g, src, "v", rule["ax"])
    if m & 2:
        g = mirror(g, src, "h", rule["ay"])
    return g


def base_of(g: Dict[str, Any], src: Dict[str, Any], rule: Dict[str, Any], k: int, m: int) -> Dict[str, Any]:
    """Обратное к member: где должен стоять исходный, чтобы этот экземпляр был здесь."""
    if m & 2:
        g = mirror(g, src, "h", rule["ay"])
    if m & 1:
        g = mirror(g, src, "v", rule["ax"])
    g = dict(g, x=g["x"] - k * rule["dx"], y=g["y"] - k * rule["dy"])
    return _in_place(g, src, rule, k)


def _put(item: Dict[str, Any], g: Dict[str, Any]) -> None:
    item.update({k: int(g[k]) if k in ("angle", "flip") else round(g[k], 4) for k in GEOM})


def _geometry(data: Dict[str, Any], old: Dict[str, Any]) -> Dict[str, Any]:
    g = {k: old[k] for k in GEOM if k in old}
    for k in ("x", "y", "sx", "sy"):
        if k in data or k not in g:
            g[k] = _num(data.get(k), k)
    if not all(SCALE_MIN <= g[k] <= SCALE_MAX for k in ("sx", "sy")):
        raise _bad(f"размер клетки — от {SCALE_MIN:g} до {SCALE_MAX:g} px")
    angle, flip = data.get("angle", g.get("angle", 0)), data.get("flip", g.get("flip", 0))
    if angle not in (0, 90, 180, 270) or flip not in (0, 1):
        raise _bad("поворот — 0, 90, 180 или 270°, отражение — 0 или 1")
    g["angle"], g["flip"] = int(angle), int(flip)
    return g


# ---------- проект ----------
class _Field:
    def __init__(self, p: Dict[str, Any]):
        self.p, self.items, self.sets = p, p["field_items"], p["field_sets"]
        self.sources = {s["id"]: s for s in p["field_sources"]}

    def new_id(self, prefix: str) -> str:
        n = self.p["next_field"]
        self.p["next_field"] = n + 1
        return f"{prefix}{n}"

    def item(self, iid: Any) -> Dict[str, Any]:
        it = next((x for x in self.items if x["id"] == iid), None)
        if it is None:
            raise ReconError("no_item", "этой схемы на ковре уже нет — обновите вкладку", 409)
        return it

    def src(self, it) -> Dict[str, Any]:
        return self.sources[it["source"]]

    def rule(self, it) -> Optional[Dict[str, Any]]:
        return next((s for s in self.sets if s["id"] == it["set"]), None) if it["set"] else None

    def members(self, rule) -> List[Dict[str, Any]]:
        return [x for x in self.items if x["set"] == rule["id"]]

    def scope(self, it, body) -> List[Dict[str, Any]]:
        scope = body.get("scope", "one")
        if scope not in ("one", "set"):
            raise _bad("неизвестная область правки")
        rule = self.rule(it)
        return self.members(rule) if scope == "set" and rule else [it]

    def check(self, items) -> None:
        """Поле ограничено: центр каждой схемы — внутри него. Край может выступать, рисунок обрезается по полю."""
        fx, fy, fw, fh = self.p["frame"]["field"]
        for it in items:
            if it["off"]:
                continue
            w, h = size(it, self.src(it))
            if not (fx <= it["x"] + w / 2 <= fx + fw and fy <= it["y"] + h / 2 <= fy + fh):
                raise ReconError("outside_field", "центр схемы должен оставаться внутри центрального поля")

    def lay(self, rule, base) -> None:
        for x in self.members(rule):
            if not x["own"]:
                _put(x, member(base, self.src(x), rule, x["k"], x["m"]))

    def prune_sets(self) -> None:
        alive = {x["set"] for x in self.items if x["set"] and not x["off"]}
        self.items[:] = [x for x in self.items if not x["set"] or x["set"] in alive]
        self.sets[:] = [s for s in self.sets if s["id"] in alive]


def _source(f: _Field, sid: Any, scheme: Optional[Callable[[str], Optional[dict]]]) -> Dict[str, Any]:
    """Копия схемы в проекте. Та же матрица с той же палитрой второй раз не пишется; изменённая — новая копия."""
    x = scheme(str(sid)) if scheme else None
    if not x:
        raise ReconError("no_matrix", f"у схемы {sid} нет матрицы", 404)
    if x["w"] * x["h"] > CELLS_MAX:
        raise _bad("схема слишком большая для поля")
    rows = [r.ljust(x["w"], ".") for r in x["rows"]]
    palette = _colors([str(c) for c in x["palette"]], "палитра схемы", 1, COLORS_MAX)
    for s in f.p["field_sources"]:
        if s["scheme"] == x["id"] and s["rows"] == rows and s["palette"] == palette:
            return s
    s = {"id": f.new_id("s"), "scheme": x["id"], "name": x.get("name_az") or x["name"], "origin": x["source"],
         "local": x["local"], "w": x["w"], "h": x["h"], "rows": rows, "palette": palette}
    f.p["field_sources"].append(s)
    f.sources[s["id"]] = s
    return s


def _add(f: _Field, src, g, **kw) -> Dict[str, Any]:
    if len(f.items) >= ITEMS_MAX:
        raise _bad(f"на поле не больше {ITEMS_MAX} схем")
    it = {"id": f.new_id("p"), "source": src["id"], "palette": None, "ground": "inside",
          "set": None, "k": 0, "m": 0, "own": False, "off": False, "rect_key": f.p["rect"]["key"], **kw}
    _put(it, g)
    f.items.append(it)
    return it


def _look(body: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if "palette" in body:
        n = len(src["palette"])
        out["palette"] = None if body["palette"] is None else _colors(body["palette"], "палитра", n, n)
    if "ground" in body:
        if body["ground"] not in GROUNDS:
            raise _bad("неизвестный вид фона")
        out["ground"] = body["ground"]
    return out


def _set(f: _Field, it: Dict[str, Any], body: Dict[str, Any]) -> None:
    fx, fy, fw, fh = f.p["frame"]["field"]
    rule, src = f.rule(it), f.src(it)
    old = rule or {"axis": "none", "count": 1, "dx": 0, "dy": 0, "alt": False,
                   "ax": round(fx + fw / 2, 4), "ay": round(fy + fh / 2, 4)}
    new = {k: body.get(k, old[k]) for k in ("axis", "count", "alt")}
    new.update({k: _num(body.get(k, old[k]), k) for k in ("dx", "dy", "ax", "ay")})
    if not isinstance(new["axis"], str) or new["axis"] not in AXES:
        raise _bad("неизвестная ось симметрии")
    if type(new["count"]) is not int or not 1 <= new["count"] <= COUNT_MAX:
        raise _bad(f"повторов — от 1 до {COUNT_MAX}")
    if new["count"] > 1 and not (new["dx"] or new["dy"]):
        raise _bad("у повтора нужен шаг")
    new["alt"] = bool(new["alt"])
    # исходное место правила сохраняется; отдельно стоящий экземпляр его не задаёт
    lead = it if not it["own"] else next((x for x in f.members(rule) if not x["own"]), it)
    base = base_of({k: lead[k] for k in GEOM}, src, old, lead["k"], lead["m"])
    if rule is None:
        rule = {"id": f.new_id("t")}
        f.sets.append(rule)
        it.update(set=rule["id"], k=0, m=0, own=False)
    rule.update(new)
    bits = AXES[new["axis"]]
    want = [(k, m) for k in range(new["count"]) for m in range(4) if not m & ~bits]
    have = {(x["k"], x["m"]): x for x in f.members(rule)}
    gone = [x["id"] for key, x in have.items() if key not in want]
    f.items[:] = [x for x in f.items if x["id"] not in gone]
    for k, m in want:
        if (k, m) not in have:
            _add(f, src, member(base, src, rule, k, m), set=rule["id"], k=k, m=m,
                 palette=it["palette"], ground=it["ground"])
    f.lay(rule, base)
    f.check(f.members(rule))
    if len(want) == 1:                               # правила больше нет — остаётся одиночная схема
        for x in f.members(rule):
            x.update(set=None, k=0, m=0, own=False, off=False)
    f.prune_sets()


def action(p: Dict[str, Any], body: Dict[str, Any], name: str,
           scheme: Optional[Callable[[str], Optional[dict]]]) -> None:
    f = _Field(p)
    if name == "field_place":
        places = body.get("items")
        if not isinstance(places, list) or not 1 <= len(places) <= 100 or not all(isinstance(x, dict) for x in places):
            raise _bad("не указано место схемы")
        src = _source(f, body.get("scheme"), scheme)
        look = _look(body, src)
        f.check([_add(f, src, _geometry(x, {}), **look) for x in places])
        return

    it = f.item(body.get("id"))
    if name == "field_delete":
        many = f.scope(it, body)
        if it["set"] and len(many) == 1 and body.get("scope") != "set":
            it["off"] = True                         # место в правиле остаётся: его можно вернуть
        else:
            f.items[:] = [x for x in f.items if x not in many]
        f.prune_sets()
        return
    if it["rect_key"] != p["rect"]["key"]:
        raise ReconError("old_item", "схема поставлена по прежнему выпрямлению — её можно только удалить", 409)
    if name == "field_set":
        _set(f, it, body)
    elif name == "field_unlink":
        rule = f.rule(it)
        if rule:
            f.items[:] = [x for x in f.items if not (x["set"] == rule["id"] and x["off"])]
            for x in f.members(rule):
                x.update(set=None, k=0, m=0, own=False)
            f.sets.remove(rule)
    elif name == "field_copy":
        g = _geometry({"x": it["x"] + _num(body.get("dx", 0), "dx"), "y": it["y"] + _num(body.get("dy", 0), "dy")}, it)
        f.check([_add(f, f.src(it), g, palette=it["palette"], ground=it["ground"])])
    elif name == "field_update":
        many, rule, src = f.scope(it, body), f.rule(it), f.src(it)
        look = _look(body, src)
        for x in many:
            x.update(look)
        if "off" in body:
            it["off"] = bool(body["off"])
        if rule and body.get("own") is False:        # вернуть отдельно стоящий экземпляр в правило
            lead = next((x for x in f.members(rule) if not x["own"]), None)
            if lead:
                base = base_of({k: lead[k] for k in GEOM}, src, rule, lead["k"], lead["m"])
                _put(it, member(base, src, rule, it["k"], it["m"]))
            it["own"] = False
        if any(k in body for k in GEOM):
            g = _geometry(body, it)
            if rule and body.get("scope") == "set" and not it["own"]:
                f.lay(rule, base_of(g, src, rule, it["k"], it["m"]))
            else:
                _put(it, g)
                it["own"] = bool(rule)
        f.check(many)
        f.prune_sets()


def prune_sources(p: Dict[str, Any]) -> None:
    """Копии схем лежат вне истории отмены; ненужные убираем, только когда на них не ссылается и история."""
    used = {x["source"] for state in [p, *p["history"]] for x in state["field_items"]}
    p["field_sources"] = [s for s in p["field_sources"] if s["id"] in used]
